#!/usr/bin/env python3
"""Layer-by-layer streaming Official DeepSeek-V4.1-Flash-1214 (510 GB) Teacher on Apple M5 Ultra MPS.

Reads official FP8/MXFP4/BF16 safetensors shards using F_NOCACHE=1 + F_RDAHEAD=0 so OS page cache
stays clean (< 15 GB total process footprint), executes exact inference/model.py forward math on
PyTorch MPS, and emits raw contiguous float16 logits [total_tokens, vocab_size].
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gc
import hashlib
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
F_RDAHEAD = getattr(fcntl, "F_RDAHEAD", 45)
_ALIGN_16K = 16384
_BOUNCE_MAX_CHUNK = 8 * 1024 * 1024

_LIBC_PATH = ctypes.util.find_library("c") or "/usr/lib/libSystem.B.dylib"
_LIBC = ctypes.CDLL(_LIBC_PATH, use_errno=True)
_LIBC.posix_memalign.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_size_t]
_LIBC.posix_memalign.restype = ctypes.c_int
_LIBC.free.argtypes = [ctypes.c_void_p]
_LIBC.free.restype = None
_LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
_LIBC.pread.restype = ctypes.c_ssize_t

FP4_LUT_LIST = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


class _AlignedBounceBuffer:
    """16 KiB page-aligned bounce buffer matching miv/src/artifact.cpp for F_NOCACHE APFS I/O."""

    def __init__(self, initial_cap: int = 256 * 1024) -> None:
        self._ptr = ctypes.c_void_p()
        self._cap = 0
        self.ensure(initial_cap)

    def ensure(self, need: int) -> None:
        if need <= self._cap:
            return
        cap = ((max(need, _ALIGN_16K) + _ALIGN_16K - 1) // _ALIGN_16K) * _ALIGN_16K
        new_ptr = ctypes.c_void_p()
        rc = _LIBC.posix_memalign(ctypes.byref(new_ptr), _ALIGN_16K, cap)
        if rc != 0 or not new_ptr.value:
            raise MemoryError(f"posix_memalign(16384, {cap}) failed rc={rc}")
        if self._ptr.value:
            _LIBC.free(self._ptr)
        self._ptr = new_ptr
        self._cap = cap
        self._mv = memoryview((ctypes.c_ubyte * cap).from_address(self._ptr.value)).cast("B")

    def pread_exact(self, fd: int, length: int, offset: int, file_size: int) -> bytearray:
        if offset < 0 or offset + length > file_size:
            raise EOFError(f"Out of bounds pread: offset={offset} length={length} file_size={file_size}")
        out = bytearray(length)
        out_mv = memoryview(out)
        written = 0
        cur_off = offset
        rem = length
        while rem > 0:
            aligned_off = cur_off & ~(_ALIGN_16K - 1)
            lead = cur_off - aligned_off
            take = min(rem, _BOUNCE_MAX_CHUNK)
            raw_need = lead + take
            aligned_len = ((raw_need + _ALIGN_16K - 1) // _ALIGN_16K) * _ALIGN_16K
            read_len = min(aligned_len, file_size - aligned_off)
            self.ensure(read_len)
            done = 0
            base_addr = self._ptr.value
            assert base_addr is not None
            while done < read_len:
                n = _LIBC.pread(fd, ctypes.c_void_p(base_addr + done), read_len - done, aligned_off + done)
                if n < 0:
                    err = ctypes.get_errno()
                    if err == 4:  # EINTR
                        continue
                    raise OSError(err, os.strerror(err))
                if n == 0:
                    raise EOFError(f"Unexpected EOF preading aligned_off={aligned_off} len={read_len}")
                done += n
            out_mv[written : written + take] = memoryview(self._mv)[lead : lead + take]
            cur_off += take
            written += take
            rem -= take
        return out

    def close(self) -> None:
        if self._ptr.value:
            _LIBC.free(self._ptr)
            self._ptr = ctypes.c_void_p()
            self._cap = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_TLS_BOUNCE = threading.local()


def _get_tls_bounce() -> _AlignedBounceBuffer:
    b = getattr(_TLS_BOUNCE, "buf", None)
    if b is None:
        b = _AlignedBounceBuffer(256 * 1024)
        _TLS_BOUNCE.buf = b
    return b


def _pread_all_aligned(fd: int, length: int, offset: int, file_size: int) -> bytearray:
    return _get_tls_bounce().pread_exact(fd, length, offset, file_size)


class StreamingSafetensors:
    """F_NOCACHE=1 + F_RDAHEAD=0 + 16 KiB aligned bounce streaming safetensors reader."""

    def __init__(self, ckpt_dir: pathlib.Path) -> None:
        self.ckpt_dir = ckpt_dir
        idx = json.loads((ckpt_dir / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self._headers: dict[str, tuple[int, int, dict[str, Any]]] = {}
        self._active_shard: str | None = None
        self._active_fd: int | None = None
        self._active_size: int = 0

    def _open_nocache(self, path: pathlib.Path) -> tuple[int, int]:
        fd = os.open(path, os.O_RDONLY)
        try:
            fcntl.fcntl(fd, F_NOCACHE, 1)
            fcntl.fcntl(fd, F_RDAHEAD, 0)
            st = os.fstat(fd)
            return fd, int(st.st_size)
        except Exception:
            os.close(fd)
            raise

    def _ensure_header(self, shard: str) -> tuple[int, int, dict[str, Any]]:
        if shard in self._headers:
            return self._headers[shard]
        path = self.ckpt_dir / shard
        fd, fsize = self._open_nocache(path)
        try:
            hlen = struct.unpack("<Q", _pread_all_aligned(fd, 8, 0, fsize))[0]
            hdr = json.loads(bytes(_pread_all_aligned(fd, hlen, 8, fsize)).decode("utf-8"))
        finally:
            os.close(fd)
        res = (8 + hlen, fsize, hdr)
        self._headers[shard] = res
        return res

    def _get_fd_and_size(self, shard: str) -> tuple[int, int]:
        if self._active_shard == shard and self._active_fd is not None:
            return self._active_fd, self._active_size
        if self._active_fd is not None:
            os.close(self._active_fd)
            self._active_fd = None
            self._active_shard = None
            self._active_size = 0
        fd, fsize = self._open_nocache(self.ckpt_dir / shard)
        self._active_shard = shard
        self._active_fd = fd
        self._active_size = fsize
        return fd, fsize

    def close(self) -> None:
        if self._active_fd is not None:
            os.close(self._active_fd)
            self._active_fd = None
            self._active_shard = None
            self._active_size = 0

    def tensor_info(self, name: str) -> tuple[str, int, int, dict[str, Any]]:
        shard = self.weight_map[name]
        data_start, fsize, hdr = self._ensure_header(shard)
        return shard, data_start, fsize, hdr[name]

    def read_raw_bytes(self, name: str) -> tuple[str, list[int], bytearray]:
        shard, data_start, fsize, meta = self.tensor_info(name)
        s0, s1 = meta["data_offsets"]
        fd, fd_size = self._get_fd_and_size(shard)
        raw = _pread_all_aligned(fd, s1 - s0, data_start + s0, fd_size)
        return meta["dtype"], meta["shape"], raw

    def load_tensor_mps(
        self,
        base_name: str,
        *,
        device: torch.device,
        target_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, bool]:
        """Load weight (+ optional .scale) and dequantize on MPS. Returns (tensor, was_quantized)."""
        w_name = base_name if base_name in self.weight_map else (base_name + ".weight")
        dt, shape, raw = self.read_raw_bytes(w_name)
        nbytes = len(raw)

        if dt == "F32":
            t = torch.frombuffer(raw, dtype=torch.float32).clone().reshape(shape)
            return t.to(device=device, dtype=target_dtype), False
        if dt == "BF16":
            t = torch.frombuffer(raw, dtype=torch.bfloat16).clone().reshape(shape)
            return t.to(device=device, dtype=target_dtype), False
        if dt == "F16":
            t = torch.frombuffer(raw, dtype=torch.float16).clone().reshape(shape)
            return t.to(device=device, dtype=target_dtype), False

        s_name = w_name[:-7] + ".scale" if w_name.endswith(".weight") else w_name + ".scale"
        if dt == "F8_E4M3":
            # Cast uint8->e4m3fn->bf16 on CPU (every e4m3 value is exact in bf16), multiply on MPS
            w_bf16 = (
                torch.frombuffer(raw, dtype=torch.uint8)
                .view(torch.float8_e4m3fn)
                .to(torch.bfloat16)
                .reshape(shape)
                .to(device)
            )
            if s_name not in self.weight_map:
                return w_bf16.to(target_dtype), True
            sdt, sshape, sraw = self.read_raw_bytes(s_name)
            assert sdt == "F8_E8M0", f"Expected F8_E8M0 scale, got {sdt} for {s_name}"
            sc_bf16 = (
                torch.frombuffer(sraw, dtype=torch.uint8)
                .view(torch.float8_e8m0fnu)
                .to(torch.bfloat16)
                .reshape(sshape)
                .to(device)
            )
            b0 = shape[0] // sshape[0]
            b1 = shape[1] // sshape[1]
            out = (
                w_bf16.view(sshape[0], b0, sshape[1], b1).float()
                * sc_bf16[:, None, :, None].float()
            ).reshape(shape)
            return out.to(target_dtype), True

        if dt == "I8":
            sdt, sshape, sraw = self.read_raw_bytes(s_name)
            assert sdt == "F8_E8M0", f"Expected F8_E8M0 scale, got {sdt} for {s_name}"
            packed = torch.frombuffer(raw, dtype=torch.uint8).reshape(shape).to(device)
            sc = (
                torch.frombuffer(sraw, dtype=torch.uint8)
                .view(torch.float8_e8m0fnu)
                .to(torch.float32)
                .reshape(sshape)
                .to(device)
            )
            lut = torch.tensor(FP4_LUT_LIST, dtype=torch.float32, device=device)
            lo = packed.bitwise_and(0x0F).to(torch.long)
            hi = packed.bitwise_right_shift(4).to(torch.long)
            unpacked = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(shape[0], sshape[1], 32)
            out = (unpacked * sc.unsqueeze(-1)).reshape(shape[0], shape[1] * 2)
            return out.to(target_dtype), True

        raise ValueError(f"Unsupported safetensors dtype {dt} for {w_name}")

    def read_sparse_engram_rows_mps(
        self,
        layer_id: int,
        row_ids_cpu: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """16 KiB aligned F_NOCACHE+F_RDAHEAD pread of unique rows from model-00047/48."""
        w_key = f"layers.{layer_id}.engram.embed.weight"
        s_key = f"layers.{layer_id}.engram.embed.scale"
        w_shard, w_start, w_fsize, w_meta = self.tensor_info(w_key)
        s_shard, s_start, s_fsize, s_meta = self.tensor_info(s_key)
        assert w_shard == s_shard
        fd, fd_size = self._get_fd_and_size(w_shard)
        w_base = w_start + w_meta["data_offsets"][0]
        s_base = s_start + s_meta["data_offsets"][0]
        head_dim = int(w_meta["shape"][1])  # 256
        n_sc = int(s_meta["shape"][1])      # 8

        flat = row_ids_cpu.reshape(-1)
        uniq, inv = torch.unique(flat, return_inverse=True)
        uniq_list = uniq.tolist()
        nu = len(uniq_list)

        w_buf = bytearray(nu * head_dim)
        s_buf = bytearray(nu * n_sc)
        w_mv = memoryview(w_buf)
        s_mv = memoryview(s_buf)
        if nu > 0:
            workers = min(8, nu)

            def _read_chunk(rng: range) -> None:
                bounce = _get_tls_bounce()
                for i in rng:
                    rid = uniq_list[i]
                    w_mv[i * head_dim : (i + 1) * head_dim] = bounce.pread_exact(
                        fd, head_dim, w_base + rid * head_dim, fd_size
                    )
                    s_mv[i * n_sc : (i + 1) * n_sc] = bounce.pread_exact(
                        fd, n_sc, s_base + rid * n_sc, fd_size
                    )

            if workers <= 1:
                _read_chunk(range(nu))
            else:
                step = (nu + workers - 1) // workers
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    list(ex.map(_read_chunk, [range(s, min(s + step, nu)) for s in range(0, nu, step)]))

        w_u8 = torch.frombuffer(w_buf, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.bfloat16).reshape(nu, head_dim).to(device)
        s_u8 = torch.frombuffer(s_buf, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(torch.float32).reshape(nu, n_sc).to(device)
        deq = (w_u8.view(nu, n_sc, 32).float() * s_u8.unsqueeze(-1)).reshape(nu, head_dim).to(torch.bfloat16)
        return deq[inv.to(device)].reshape(*row_ids_cpu.shape, head_dim)

    def shard_sort_key(self, base_name: str) -> tuple[str, int]:
        w_name = base_name if base_name in self.weight_map else (base_name + ".weight")
        shard = self.weight_map[w_name]
        _, _, hdr = self._ensure_header(shard)
        return shard, int(hdr[w_name]["data_offsets"][0])


def sim_e4m3_mps(x: torch.Tensor) -> torch.Tensor:
    s = torch.sign(x)
    ax = x.abs().clamp_max(448.0)
    step = torch.where(
        ax < 0.015625,
        torch.full_like(ax, 2.0 ** -9),
        torch.exp2(torch.floor(torch.log2(ax.clamp_min(2.0 ** -12))) - 3.0),
    )
    q = torch.round(ax / step) * step
    return s * q.clamp_max(448.0)


def sim_e2m1_mps(x: torch.Tensor) -> torch.Tensor:
    s = torch.sign(x)
    ax = x.abs().clamp_max(6.0)
    out = torch.zeros_like(ax)
    out = torch.where(ax > 0.25, torch.full_like(ax, 0.5), out)
    out = torch.where(ax >= 0.75, torch.full_like(ax, 1.0), out)
    out = torch.where(ax > 1.25, torch.full_like(ax, 1.5), out)
    out = torch.where(ax >= 1.75, torch.full_like(ax, 2.0), out)
    out = torch.where(ax > 2.5, torch.full_like(ax, 3.0), out)
    out = torch.where(ax >= 3.5, torch.full_like(ax, 4.0), out)
    out = torch.where(ax > 5.0, torch.full_like(ax, 6.0), out)
    return s * out


def act_quant_bf16(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    orig_shape = x.shape
    xg = x.float().reshape(-1, block_size)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    sc = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = sim_e4m3_mps((xg / sc).clamp(-448.0, 448.0)) * sc
    return q.reshape(orig_shape).to(torch.bfloat16)


def fp4_act_quant_bf16(
    x: torch.Tensor, block_size: int = 32, *, scale_e4m3: bool = False
) -> torch.Tensor:
    orig_shape = x.shape
    xg = x.float().reshape(-1, block_size)
    if scale_e4m3:
        amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(6.0 * (2.0 ** -9))
        sc = sim_e4m3_mps(amax / 6.0).clamp_min(2.0 ** -9)
    else:
        amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(6.0 * (2.0 ** -126))
        sc = torch.exp2(torch.ceil(torch.log2(amax / 6.0)))
    q = sim_e2m1_mps((xg / sc).clamp(-6.0, 6.0)) * sc
    return q.reshape(orig_shape).to(torch.bfloat16)


def linear_q(
    x: torch.Tensor, w: torch.Tensor, quantized_w: bool, *, chunk_rows: int = 4096
) -> torch.Tensor:
    if x.shape[0] <= chunk_rows:
        xq = act_quant_bf16(x, 32) if quantized_w else x
        return F.linear(xq, w)
    outs = []
    for off in range(0, x.shape[0], chunk_rows):
        xs = x[off : off + chunk_rows]
        xq = act_quant_bf16(xs, 32) if quantized_w else xs
        outs.append(F.linear(xq, w))
    return torch.cat(outs, dim=0)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * r * w.float()).to(dt)


def precompute_rope_cs(
    rope_dim: int,
    max_seq_len: int,
    orig_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (base ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    if orig_seq_len > 0:
        def corr_dim(rots: float) -> float:
            return rope_dim * math.log(orig_seq_len / (rots * 2.0 * math.pi)) / (2.0 * math.log(base))
        low = max(math.floor(corr_dim(beta_fast)), 0)
        high = min(math.ceil(corr_dim(beta_slow)), rope_dim - 1)
        ramp = ((torch.arange(rope_dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    ang = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), freqs)
    return torch.cos(ang).to(device), torch.sin(ang).to(device)


def apply_rope(
    x: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    *,
    rope_dim: int,
    inverse: bool = False,
) -> torch.Tensor:
    dt = x.dtype
    tail = x[..., -rope_dim:].float()
    x0 = tail[..., 0::2]
    x1 = tail[..., 1::2]
    c = cos_t
    s = -sin_t if inverse else sin_t
    if tail.ndim == 3:  # [seq, heads, rope_dim]
        c = c[:, None, :]
        s = s[:, None, :]
    y0 = x0 * c - x1 * s
    y1 = x1 * c + x0 * s
    rot = torch.stack([y0, y1], dim=-1).flatten(-2).to(dt)
    out = x.clone()
    out[..., -rope_dim:] = rot
    return out


def hc_mixes_step(
    h_stream: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    iters: int,
    hc_eps: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xf = h_stream.flatten(1).float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + norm_eps)
    mixes = F.linear(xf, hc_fn.float()) * rstd
    sc = hc_scale.float()
    bs = hc_base.float()
    pre = torch.sigmoid(mixes[:, :hc_mult] * sc[0] + bs[:hc_mult]) + hc_eps
    post = 2.0 * torch.sigmoid(mixes[:, hc_mult : 2 * hc_mult] * sc[1] + bs[hc_mult : 2 * hc_mult])
    comb = (
        mixes[:, 2 * hc_mult :].reshape(-1, hc_mult, hc_mult) * sc[2]
        + bs[2 * hc_mult :].reshape(1, hc_mult, hc_mult)
    )
    comb = torch.softmax(comb, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    return pre, post, comb


def hc_mixes_chunked(
    h_stream: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    iters: int,
    hc_eps: float,
    norm_eps: float,
    chunk_rows: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if h_stream.shape[0] <= chunk_rows:
        return hc_mixes_step(
            h_stream, hc_fn, hc_scale, hc_base, hc_mult, iters, hc_eps, norm_eps
        )
    pres, posts, combs = [], [], []
    for off in range(0, h_stream.shape[0], chunk_rows):
        p0, p1, c0 = hc_mixes_step(
            h_stream[off : off + chunk_rows],
            hc_fn,
            hc_scale,
            hc_base,
            hc_mult,
            iters,
            hc_eps,
            norm_eps,
        )
        pres.append(p0)
        posts.append(p1)
        combs.append(c0)
    return torch.cat(pres, dim=0), torch.cat(posts, dim=0), torch.cat(combs, dim=0)


def hc_apply_pre(
    pre_mix: torch.Tensor, h_stream: torch.Tensor, chunk_rows: int = 4096
) -> torch.Tensor:
    out = torch.empty(
        h_stream.shape[0], h_stream.shape[2], dtype=torch.bfloat16, device=h_stream.device
    )
    for off in range(0, h_stream.shape[0], chunk_rows):
        end = off + chunk_rows
        out[off:end] = torch.sum(
            pre_mix[off:end].unsqueeze(-1) * h_stream[off:end].float(), dim=1
        ).to(torch.bfloat16)
    return out


def hc_apply_post(
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    branch_out: torch.Tensor,
    chunk_rows: int = 4096,
) -> torch.Tensor:
    out = torch.empty_like(residual)
    for off in range(0, residual.shape[0], chunk_rows):
        end = off + chunk_rows
        res_part = torch.bmm(comb[off:end].transpose(1, 2), residual[off:end].float())
        add_part = post[off:end].unsqueeze(-1) * branch_out[off:end].float().unsqueeze(-2)
        out[off:end] = (res_part + add_part).to(torch.bfloat16)
    return out


def compute_engram_hashes(
    docs: list[list[int]], ht: dict[str, Any]
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    n_el = len(ht["layer_ids"])
    max_ng = int(ht["max_ngram_size"])
    n_heads = int(ht["n_heads"])
    nh = int(ht["n_hash_cols"])
    pad_id = int(ht["pad_id"])
    tok_map = np.asarray(ht["token_map"], dtype=np.int64)
    mult = np.asarray(ht["multipliers"], dtype=np.int64)  # [2, 4]
    primes = np.asarray(ht["primes"], dtype=np.int64)      # [2, 24]
    offsets = np.asarray(ht["offsets"], dtype=np.int64)    # [2, 24]

    total_toks = sum(len(d) for d in docs)
    out = np.empty((n_el, total_toks, nh), dtype=np.int64)
    slices: list[tuple[int, int]] = []
    cur = 0
    for d in docs:
        n = len(d)
        slices.append((cur, cur + n))
        arr = tok_map[np.asarray(d, dtype=np.int64)]
        pos = np.arange(n, dtype=np.int64)
        shifted = np.empty((n, max_ng), dtype=np.int64)
        for sh in range(max_ng):
            idx = pos - sh
            shifted[:, sh] = np.where(idx >= 0, arr[np.maximum(idx, 0)], pad_id)
        for li in range(n_el):
            prods = shifted * mult[li][None, :]
            rolling = prods[:, 0].copy()
            for i in range(1, max_ng):
                rolling ^= prods[:, i]
                c0 = (i - 1) * n_heads
                c1 = i * n_heads
                out[li, cur : cur + n, c0:c1] = (rolling[:, None] % primes[li, c0:c1][None, :]) + offsets[li, c0:c1][None, :]
        cur += n
    return torch.from_numpy(out), slices


def select_candidate_blocks(
    logits: torch.Tensor, compress_lens: torch.Tensor, topk_blocks: int, block_size: int
) -> torch.Tensor:
    width = logits.size(-1)
    pad = (-width) % block_size
    scores = F.pad(logits, (0, pad), value=-torch.inf) if pad > 0 else logits
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    blk_arange = torch.arange(num_blocks, device=logits.device).view(1, num_blocks)
    scores = scores.masked_fill(blk_arange == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def load_ds7c(path: pathlib.Path) -> list[list[int]]:
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"DS7C":
            raise ValueError(f"Bad DS7C magic in {path}: {magic!r}")
        (ndocs,) = struct.unpack("<I", f.read(4))
        docs: list[list[int]] = []
        for _ in range(ndocs):
            (n,) = struct.unpack("<I", f.read(4))
            toks = list(struct.unpack(f"<{n}i", f.read(4 * n)))
            docs.append(toks)
    return docs


def _sample_file_backed_bytes() -> int:
    vs = subprocess.check_output(["vm_stat"], text=True)
    m = re.search(r"File-backed pages:\s+(\d+)", vs)
    return int(m.group(1)) * 16384 if m else 0


def run_ubc_probe(ckpt_dir: pathlib.Path, probe_gib: float) -> None:
    target_bytes = int(probe_gib * (1024 ** 3))
    reader = StreamingSafetensors(ckpt_dir)
    keys = list(reader.weight_map.keys())
    # Prefer large sequential tensors (experts/engram/weights)
    ordered = sorted(keys, key=lambda k: reader.shard_sort_key(k))
    try:
        fb0 = _sample_file_backed_bytes()
        t0 = time.time()
        total_read = 0
        for name in ordered:
            _, _, raw = reader.read_raw_bytes(name)
            total_read += len(raw)
            if total_read >= target_bytes:
                break
        dt = max(1e-6, time.time() - t0)
        fb1 = _sample_file_backed_bytes()
        delta_mib = (fb1 - fb0) / (1024 ** 2)
        gib = total_read / (1024 ** 3)
        print(
            json.dumps(
                {
                    "probe_read_gib": gib,
                    "elapsed_s": dt,
                    "throughput_gib_s": gib / dt,
                    "file_backed_before_mib": fb0 / (1024 ** 2),
                    "file_backed_after_mib": fb1 / (1024 ** 2),
                    "file_backed_delta_mib": delta_mib,
                },
                indent=2,
            ),
            flush=True,
        )
        if delta_mib > 5.0:
            raise RuntimeError(f"UBC file_backed_delta_mib={delta_mib:.2f} MiB > 5.0 MiB!")
    finally:
        reader.close()


def _save_npy(dump_dir: pathlib.Path | None, name: str, tensor: torch.Tensor) -> None:
    if dump_dir is None:
        return
    arr = tensor.detach().float().cpu().numpy() if tensor.is_floating_point() else tensor.detach().cpu().numpy()
    np.save(dump_dir / f"{name}.npy", arr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-dir", type=pathlib.Path, required=True)
    p.add_argument("--engram-hash-table", type=pathlib.Path, required=False)
    p.add_argument("--tokens-bin", type=pathlib.Path, required=False)
    p.add_argument("--out-logits", type=pathlib.Path, required=False)
    p.add_argument("--dump-calib-gram", type=pathlib.Path, default=None)
    p.add_argument("--max-docs", type=int, default=0)
    p.add_argument("--dump-layers", type=pathlib.Path, default=None)
    p.add_argument("--probe-ubc-gib", type=float, default=0.0)
    args = p.parse_args()

    if args.probe_ubc_gib > 0.0:
        run_ubc_probe(args.ckpt_dir, args.probe_ubc_gib)
        return

    if args.engram_hash_table is None or args.tokens_bin is None or (
        args.out_logits is None and args.dump_calib_gram is None
    ):
        raise SystemExit(
            "--engram-hash-table, --tokens-bin, and at least one of --out-logits or --dump-calib-gram are required"
        )

    calib_dir: pathlib.Path | None = args.dump_calib_gram
    tokens_bin_sha = ""
    if calib_dir is not None:
        calib_dir.mkdir(parents=True, exist_ok=True)
        tokens_bin_sha = hashlib.sha256(args.tokens_bin.read_bytes()).hexdigest()

    t_start = time.time()
    inf_cfg = json.loads((args.ckpt_dir / "inference/config.json").read_text())
    ht = json.loads(args.engram_hash_table.read_text())
    docs = load_ds7c(args.tokens_bin)
    if args.max_docs > 0:
        docs = docs[: args.max_docs]

    dump_dir: pathlib.Path | None = args.dump_layers
    probe_subop_layers = {0, 1, 2, 14, 20}
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("mps")
    dim = int(inf_cfg["dim"])
    moe_inter = int(inf_cfg["moe_inter_dim"])
    n_layers = int(inf_cfg["n_layers"])
    n_heads = int(inf_cfg["n_heads"])
    head_dim = int(inf_cfg["head_dim"])
    rope_dim = int(inf_cfg["rope_head_dim"])
    q_lora = int(inf_cfg["q_lora_rank"])
    o_lora = int(inf_cfg["o_lora_rank"])
    o_groups = int(inf_cfg["o_groups"])
    win_size = int(inf_cfg["window_size"])
    norm_eps = float(inf_cfg["norm_eps"])
    hc_mult = int(inf_cfg["hc_mult"])
    hc_iters = int(inf_cfg["hc_sinkhorn_iters"])
    hc_eps = float(inf_cfg["hc_eps"])
    compress_ratios = [int(x) for x in inf_cfg["compress_ratios"]]
    kv_sources = set(int(x) for x in inf_cfg["kv_source_layers"])
    idx_sources = set(int(x) for x in inf_cfg["index_source_layers"])
    idx_heads = int(inf_cfg["index_n_heads"])
    idx_hd = int(inf_cfg["index_head_dim"])
    idx_topk = int(inf_cfg["index_topk"])
    cand_src = int(inf_cfg["candidate_source_layer"])
    cand_topk_blk = int(inf_cfg["candidate_topk_blocks"])
    cand_blk_sz = int(inf_cfg["candidate_block_size"])
    n_experts = int(inf_cfg["n_routed_experts"])
    topk_exp = int(inf_cfg["n_activated_experts"])
    route_scale = float(inf_cfg.get("route_scale", 1.0))
    norm_topk_prob = bool(inf_cfg.get("norm_topk_prob", True))
    swiglu_limit = float(inf_cfg.get("swiglu_limit", 0.0))
    engram_layers = [int(x) for x in inf_cfg["engram_layer_ids"]]

    max_len = max(len(d) for d in docs)
    cos_std, sin_std = precompute_rope_cs(
        rope_dim, max_len, 0, float(inf_cfg["rope_theta"]), 1.0, 32.0, 1.0, device
    )
    cos_yarn, sin_yarn = precompute_rope_cs(
        rope_dim,
        max_len,
        int(inf_cfg["original_seq_len"]),
        float(inf_cfg["compress_rope_theta"]),
        float(inf_cfg["rope_factor"]),
        float(inf_cfg["beta_fast"]),
        float(inf_cfg["beta_slow"]),
        device,
    )

    eng_hashes_all, doc_slices = compute_engram_hashes(docs, ht)
    total_tokens = sum(len(d) for d in docs)
    flat_tokens = torch.tensor([t for d in docs for t in d], dtype=torch.long)

    if dump_dir is not None:
        (dump_dir / "meta.json").write_text(
            json.dumps({"docs": [len(d) for d in docs], "doc_slices": doc_slices, "total_tokens": total_tokens}, indent=2)
        )

    print(
        f"[teacher] docs={len(docs)} total_tokens={total_tokens} max_len={max_len} mps={torch.backends.mps.is_available()}",
        flush=True,
    )

    reader = StreamingSafetensors(args.ckpt_dir)
    try:
        # 1. Embed -> h_stream [N, hc, dim] BF16 + identity pre_mix
        emb_w, _ = reader.load_tensor_mps("embed.weight", device=device, target_dtype=torch.bfloat16)
        h_stream = emb_w[flat_tokens.to(device)].unsqueeze(1).repeat(1, hc_mult, 1).contiguous()
        _save_npy(dump_dir, "embed_hc0", h_stream[:, 0, :])
        _save_npy(dump_dir, "embed_mean", h_stream.float().mean(dim=1))
        del emb_w
        gc.collect()
        torch.mps.empty_cache()

        pre_mix = torch.zeros(total_tokens, hc_mult, dtype=torch.float32, device=device)
        pre_mix[:, 0] = 1.0

        shared_compress_kv: list[torch.Tensor | None] = [None] * len(docs)
        shared_index_k: list[torch.Tensor | None] = [None] * len(docs)
        shared_topk_idxs: list[torch.Tensor | None] = [None] * len(docs)
        shared_candidates: list[torch.Tensor | None] = [None] * len(docs)

        for l in range(n_layers):
            tl0 = time.time()
            lp = f"layers.{l}"
            ratio = compress_ratios[l]
            dump_sub = (dump_dir is not None) and (l in probe_subop_layers)

            # Engram before Block (layers 1, 14)
            if l in engram_layers:
                li = engram_layers.index(l)
                eng_emb = reader.read_sparse_engram_rows_mps(l, eng_hashes_all[li], device)
                if dump_sub:
                    _save_npy(dump_dir, f"L{l:02d}_eng_hashes", eng_hashes_all[li])
                    _save_npy(dump_dir, f"L{l:02d}_eng_raw", eng_emb.flatten(-2))
                eng_wkv, eng_q = reader.load_tensor_mps(f"{lp}.engram.wkv", device=device)
                eng_qw, _ = reader.load_tensor_mps(f"{lp}.engram.q_weight", device=device)
                eng_kw, _ = reader.load_tensor_mps(f"{lp}.engram.k_weight", device=device)
                prod_w = eng_qw.float() * eng_kw.float()
                for off in range(0, total_tokens, 4096):
                    end = min(off + 4096, total_tokens)
                    eng_in = eng_emb[off:end].flatten(-2)
                    kv = linear_q(eng_in, eng_wkv, eng_q)
                    key, value = kv.split([hc_mult * dim, dim], dim=-1)
                    key_f = key.float().unflatten(-1, (hc_mult, dim))
                    hf = h_stream[off:end].float()
                    rstd = torch.rsqrt(hf.square().mean(-1) + norm_eps) * torch.rsqrt(key_f.square().mean(-1) + norm_eps)
                    dot = (hf * prod_w * key_f).sum(-1) * rstd * (dim ** -0.5)
                    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
                    h_stream[off:end] = (hf + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(torch.bfloat16)
                    del eng_in, kv, key, value, key_f, hf, rstd, dot, gate
                _save_npy(dump_dir, f"L{l:02d}_after_engram_mean", h_stream.float().mean(dim=1))
                del eng_emb, eng_wkv, eng_qw, eng_kw, prod_w

            # Attention HC
            hc_attn_fn, _ = reader.load_tensor_mps(f"{lp}.hc_attn_fn", device=device, target_dtype=torch.float32)
            hc_attn_sc, _ = reader.load_tensor_mps(f"{lp}.hc_attn_scale", device=device, target_dtype=torch.float32)
            hc_attn_bs, _ = reader.load_tensor_mps(f"{lp}.hc_attn_base", device=device, target_dtype=torch.float32)
            attn_norm_w, _ = reader.load_tensor_mps(f"{lp}.attn_norm.weight", device=device, target_dtype=torch.float32)

            residual = h_stream
            attn_pre, attn_post, attn_comb = hc_mixes_chunked(
                h_stream, hc_attn_fn, hc_attn_sc, hc_attn_bs, hc_mult, hc_iters, hc_eps, norm_eps
            )
            x_in = hc_apply_pre(pre_mix, h_stream)
            x_norm = rms_norm(x_in, attn_norm_w, norm_eps)
            if dump_sub:
                _save_npy(dump_dir, f"L{l:02d}_attn_xnorm", x_norm)
            del hc_attn_fn, hc_attn_sc, hc_attn_bs, attn_norm_w, x_in

            # Attention weights
            wq_a, wq_a_q = reader.load_tensor_mps(f"{lp}.attn.wq_a", device=device)
            q_norm_w, _ = reader.load_tensor_mps(f"{lp}.attn.q_norm.weight", device=device, target_dtype=torch.float32)
            wq_b, wq_b_q = reader.load_tensor_mps(f"{lp}.attn.wq_b", device=device)
            wkv, wkv_q = reader.load_tensor_mps(f"{lp}.attn.wkv", device=device)
            kv_norm_w, _ = reader.load_tensor_mps(f"{lp}.attn.kv_norm.weight", device=device, target_dtype=torch.float32)
            wo_a, wo_a_q = reader.load_tensor_mps(f"{lp}.attn.wo_a", device=device)
            wo_b, wo_b_q = reader.load_tensor_mps(f"{lp}.attn.wo_b", device=device)
            attn_sink, _ = reader.load_tensor_mps(f"{lp}.attn.attn_sink", device=device, target_dtype=torch.float32)

            is_kv_src = l in kv_sources
            is_idx_src = l in idx_sources
            comp_wkv = comp_wgate = comp_norm_w = None
            comp_wkv_q = False
            if is_kv_src:
                comp_wkv, comp_wkv_q = reader.load_tensor_mps(
                    f"{lp}.attn.compressor.wkv",
                    device=device,
                    target_dtype=torch.float32 if ratio > 1 else torch.bfloat16,
                )
                comp_norm_w, _ = reader.load_tensor_mps(
                    f"{lp}.attn.compressor.norm.weight", device=device, target_dtype=torch.float32
                )
                if ratio > 1:
                    comp_wgate, _ = reader.load_tensor_mps(
                        f"{lp}.attn.compressor.wgate", device=device, target_dtype=torch.float32
                    )
            idx_wq_b = idx_wp = idx_wk = idx_kn = None
            idx_wq_b_q = idx_wp_q = False
            if is_idx_src:
                idx_wq_b, idx_wq_b_q = reader.load_tensor_mps(f"{lp}.attn.indexer.wq_b", device=device)
                idx_wp, idx_wp_q = reader.load_tensor_mps(f"{lp}.attn.indexer.weights_proj", device=device)
                if is_kv_src:
                    idx_wk, _ = reader.load_tensor_mps(f"{lp}.attn.indexer.wk", device=device)
                    idx_kn, _ = reader.load_tensor_mps(
                        f"{lp}.attn.indexer.k_norm.weight", device=device, target_dtype=torch.float32
                    )

            qr_all = rms_norm(linear_q(x_norm, wq_a, wq_a_q), q_norm_w, norm_eps)
            kv_all = rms_norm(linear_q(x_norm, wkv, wkv_q), kv_norm_w, norm_eps)

            cos_cur, sin_cur = (cos_yarn, sin_yarn) if ratio > 0 else (cos_std, sin_std)
            softmax_scale = head_dim ** -0.5
            idx_w_scale = (idx_hd ** -0.5) * (idx_heads ** -0.5)
            o_proj_in = torch.empty(total_tokens, o_groups * o_lora, dtype=torch.bfloat16, device=device)
            wo_a_v = wo_a.view(o_groups, o_lora, -1)
            q_rope_dump = torch.empty(total_tokens, n_heads * head_dim, dtype=torch.float32, device=device) if dump_sub else None
            kv_rope_dump = torch.empty(total_tokens, head_dim, dtype=torch.float32, device=device) if dump_sub else None
            attn_out_dump = torch.empty(total_tokens, n_heads * head_dim, dtype=torch.float32, device=device) if dump_sub else None

            # Process documents grouped linearly cleanly (per-doc attention/indexer)
            for di, (a, b) in enumerate(doc_slices):
                s = b - a
                xr = x_norm[a:b]
                qrd = qr_all[a:b]
                qd = linear_q(qrd, wq_b, wq_b_q).view(s, n_heads, head_dim)
                qd = apply_rope(qd, cos_cur[:s], sin_cur[:s], rope_dim=rope_dim, inverse=False)

                kvd = apply_rope(kv_all[a:b], cos_cur[:s], sin_cur[:s], rope_dim=rope_dim, inverse=False)
                kvd = act_quant_bf16(kvd, 32)
                if dump_sub:
                    q_rope_dump[a:b] = qd.reshape(s, n_heads * head_dim).float()
                    kv_rope_dump[a:b] = kvd.float()

                comp_kv_d = None
                comp_idxs_d = None
                if ratio > 0:
                    comp_len = s // ratio
                    latent_d = None
                    if is_kv_src:
                        if ratio == 1:
                            latent_d = rms_norm(F.linear(xr, comp_wkv), comp_norm_w, norm_eps)
                        else:
                            cutoff = s - (s % ratio)
                            if cutoff > 0:
                                c_kv = F.linear(xr[:cutoff].float(), comp_wkv).view(-1, ratio, head_dim)
                                c_sc = F.linear(xr[:cutoff].float(), comp_wgate).view(-1, ratio, head_dim)
                                pooled = (c_kv * torch.softmax(c_sc, dim=1)).sum(dim=1)
                                latent_d = rms_norm(pooled.to(torch.bfloat16), comp_norm_w, norm_eps)

                    if is_idx_src:
                        if is_kv_src and latent_d is not None:
                            k_i = rms_norm(F.linear(latent_d, idx_wk), idx_kn, norm_eps)
                            k_i = apply_rope(
                                k_i, cos_cur[: s - (s % ratio) : ratio], sin_cur[: s - (s % ratio) : ratio], rope_dim=rope_dim
                            )
                            k_i = fp4_act_quant_bf16(k_i, 32, scale_e4m3=False)
                            shared_index_k[di] = k_i

                        if comp_len > 0:
                            q_i = linear_q(qrd, idx_wq_b, idx_wq_b_q).view(s, idx_heads, idx_hd)
                            q_i = apply_rope(q_i, cos_cur[:s], sin_cur[:s], rope_dim=rope_dim)
                            q_i = fp4_act_quant_bf16(q_i, 32, scale_e4m3=False)
                            w_i = linear_q(xr, idx_wp, idx_wp_q).float() * idx_w_scale  # [s, idx_heads]
                            ik_d = shared_index_k[di]
                            assert ik_d is not None
                            raw_sc = torch.einsum("shd,td->sht", q_i.float(), ik_d.float()).relu_()
                            sc_d = (raw_sc * w_i.unsqueeze(-1)).sum(dim=1)  # [s, comp_len]
                            c_lens = (torch.arange(1, s + 1, device=device) // ratio).unsqueeze(-1)
                            c_pos = torch.arange(comp_len, device=device).unsqueeze(0)
                            sc_d = sc_d.masked_fill(c_pos >= c_lens, -torch.inf)
                            if l == cand_src:
                                shared_candidates[di] = select_candidate_blocks(sc_d, c_lens, cand_topk_blk, cand_blk_sz)
                            elif cand_src >= 0 and cand_src < l:
                                cand_m = shared_candidates[di]
                                assert cand_m is not None
                                sc_d = sc_d.masked_fill(~cand_m, -torch.inf)
                            tk = min(idx_topk, comp_len)
                            top_idx = sc_d.topk(tk, dim=-1, sorted=False).indices.sort(dim=-1).values
                            comp_idxs_d = torch.where(top_idx < c_lens, top_idx, -1)
                            shared_topk_idxs[di] = comp_idxs_d
                        else:
                            comp_idxs_d = torch.empty(s, 0, dtype=torch.long, device=device)
                            shared_topk_idxs[di] = comp_idxs_d
                    else:
                        comp_idxs_d = shared_topk_idxs[di]

                    if latent_d is not None:
                        latent_d = apply_rope(
                            latent_d, cos_cur[: s - (s % ratio) : ratio], sin_cur[: s - (s % ratio) : ratio], rope_dim=rope_dim
                        )
                        latent_d = fp4_act_quant_bf16(latent_d, 16, scale_e4m3=True)
                        shared_compress_kv[di] = latent_d
                    comp_kv_d = shared_compress_kv[di]

                # Exact sparse_attn over causal sliding window + compressed KV + attn_sink
                qf = qd.permute(1, 0, 2).float()   # [H, S, D]
                kv_wf = kvd.float()                # [S, D]
                w_logits = torch.matmul(qf, kv_wf.t()) * softmax_scale  # [H, S, S]
                t_pos = torch.arange(s, device=device).unsqueeze(1)
                k_pos = torch.arange(s, device=device).unsqueeze(0)
                w_mask = (k_pos > t_pos) | (t_pos - k_pos >= win_size)
                w_logits = w_logits.masked_fill(w_mask.unsqueeze(0), -1e30)

                has_comp = ratio > 0 and comp_idxs_d is not None and comp_idxs_d.numel() > 0 and comp_kv_d is not None
                if has_comp:
                    valid_c = comp_idxs_d >= 0
                    gathered_ckv = comp_kv_d[comp_idxs_d.clamp_min(0)].float()  # [S, K, D]
                    c_logits = torch.einsum("hsd,skd->hsk", qf, gathered_ckv) * softmax_scale
                    c_logits = c_logits.masked_fill(~valid_c.unsqueeze(0), -1e30)
                    sink_col = attn_sink.view(n_heads, 1, 1).expand(n_heads, s, 1)
                    cat_l = torch.cat([w_logits, c_logits, sink_col], dim=-1)
                    max_l = cat_l.max(dim=-1, keepdim=True).values
                    exp_l = torch.exp(cat_l - max_l)
                    probs = exp_l / exp_l.sum(dim=-1, keepdim=True)
                    w_probs = probs[..., :s]
                    c_probs = probs[..., s : s + comp_idxs_d.size(-1)]
                    o_f = torch.matmul(w_probs, kv_wf) + torch.einsum("hsk,skd->hsd", c_probs, gathered_ckv)
                else:
                    sink_col = attn_sink.view(n_heads, 1, 1).expand(n_heads, s, 1)
                    cat_l = torch.cat([w_logits, sink_col], dim=-1)
                    max_l = cat_l.max(dim=-1, keepdim=True).values
                    exp_l = torch.exp(cat_l - max_l)
                    probs = exp_l / exp_l.sum(dim=-1, keepdim=True)
                    o_f = torch.matmul(probs[..., :s], kv_wf)

                od = apply_rope(
                    o_f.permute(1, 0, 2).to(torch.bfloat16),
                    cos_cur[:s],
                    sin_cur[:s],
                    rope_dim=rope_dim,
                    inverse=True,
                )
                if dump_sub:
                    attn_out_dump[a:b] = od.reshape(s, n_heads * head_dim).float()
                o_grp = act_quant_bf16(od.reshape(s, o_groups, -1), 32)
                o_proj_in[a:b] = torch.einsum("sgd,grd->sgr", o_grp, wo_a_v).reshape(s, o_groups * o_lora)

            if dump_sub:
                assert q_rope_dump is not None and kv_rope_dump is not None and attn_out_dump is not None
                _save_npy(dump_dir, f"L{l:02d}_q_rope", q_rope_dump)
                _save_npy(dump_dir, f"L{l:02d}_kv_rope", kv_rope_dump)
                _save_npy(dump_dir, f"L{l:02d}_attn_out", attn_out_dump)
                _save_npy(dump_dir, f"L{l:02d}_wo_a_out", o_proj_in)
            del q_rope_dump, kv_rope_dump, attn_out_dump

            # wo_b + Attention HC post
            attn_res = linear_q(o_proj_in, wo_b, wo_b_q)
            h_stream = hc_apply_post(residual, attn_post, attn_comb, attn_res)
            if dump_sub:
                _save_npy(dump_dir, f"L{l:02d}_attn_res", attn_res)
            _save_npy(dump_dir, f"L{l:02d}_after_attn_mean", h_stream.float().mean(dim=1))

            del (
                wq_a, q_norm_w, wq_b, wkv, kv_norm_w, wo_a, wo_b, attn_sink,
                comp_wkv, comp_wgate, comp_norm_w, idx_wq_b, idx_wp, idx_wk, idx_kn,
                qr_all, kv_all, wo_a_v, o_proj_in, attn_res,
                residual, attn_post, attn_comb, x_norm,
            )

            # FFN HC
            hc_ffn_fn, _ = reader.load_tensor_mps(f"{lp}.hc_ffn_fn", device=device, target_dtype=torch.float32)
            hc_ffn_sc, _ = reader.load_tensor_mps(f"{lp}.hc_ffn_scale", device=device, target_dtype=torch.float32)
            hc_ffn_bs, _ = reader.load_tensor_mps(f"{lp}.hc_ffn_base", device=device, target_dtype=torch.float32)
            ffn_norm_w, _ = reader.load_tensor_mps(f"{lp}.ffn_norm.weight", device=device, target_dtype=torch.float32)

            residual = h_stream
            ffn_pre, ffn_post, ffn_comb = hc_mixes_chunked(
                h_stream, hc_ffn_fn, hc_ffn_sc, hc_ffn_bs, hc_mult, hc_iters, hc_eps, norm_eps
            )
            x_in = hc_apply_pre(attn_pre, h_stream)
            x_norm = rms_norm(x_in, ffn_norm_w, norm_eps)
            if dump_sub:
                _save_npy(dump_dir, f"L{l:02d}_moe_xnorm", x_norm)
            pre_mix = ffn_pre
            del hc_ffn_fn, hc_ffn_sc, hc_ffn_bs, ffn_norm_w, x_in, attn_pre

            h_ffn_gram_np = None
            h_diag_t = None
            if calib_dir is not None:
                h_ffn_acc = np.zeros((dim, dim), dtype=np.float64)
                for off in range(0, total_tokens, 2048):
                    xb_f64 = x_norm[off : off + 2048].float().cpu().numpy().astype(np.float64)
                    h_ffn_acc += xb_f64.T @ xb_f64
                h_ffn_gram_np = (h_ffn_acc / max(1, total_tokens)).astype(np.float32)
                h_diag_np = np.maximum(np.diag(h_ffn_acc / max(1, total_tokens)), 1e-6).astype(np.float32)
                h_diag_t = torch.from_numpy(h_diag_np).to(device=device, dtype=torch.float32)

            # Gate (sqrtsoftplus)
            gate_w, _ = reader.load_tensor_mps(f"{lp}.ffn.gate.weight", device=device, target_dtype=torch.float32)
            gate_b, _ = reader.load_tensor_mps(f"{lp}.ffn.gate.bias", device=device, target_dtype=torch.float32)
            scores = F.softplus(F.linear(x_norm.float(), gate_w)).sqrt()
            indices = (scores + gate_b).topk(topk_exp, dim=-1)[1]  # [N, 6]
            weights = scores.gather(1, indices)
            if norm_topk_prob and topk_exp > 1:
                weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            weights = weights * route_scale
            if dump_sub:
                _save_npy(dump_dir, f"L{l:02d}_gate_topk_ids", indices.to(torch.int32))
                _save_npy(dump_dir, f"L{l:02d}_gate_topk_w", weights)
            del gate_w, gate_b, scores

            # Shared expert
            sh_w1, sh_w1_q = reader.load_tensor_mps(f"{lp}.ffn.shared_experts.w1", device=device)
            sh_w2, sh_w2_q = reader.load_tensor_mps(f"{lp}.ffn.shared_experts.w2", device=device)
            sh_w3, sh_w3_q = reader.load_tensor_mps(f"{lp}.ffn.shared_experts.w3", device=device)
            moe_y = torch.zeros(total_tokens, dim, dtype=torch.float32, device=device)
            for off in range(0, total_tokens, 4096):
                xb = x_norm[off : off + 4096]
                g = linear_q(xb, sh_w1, sh_w1_q).float().clamp_max(swiglu_limit)
                u = linear_q(xb, sh_w3, sh_w3_q).float().clamp(-swiglu_limit, swiglu_limit)
                mid = (F.silu(g) * u).to(torch.bfloat16)
                moe_y[off : off + 4096] = linear_q(mid, sh_w2, sh_w2_q).float()
            if dump_sub:
                _save_npy(dump_dir, f"L{l:02d}_shared_out", moe_y)
            del sh_w1, sh_w2, sh_w3

            # Routed experts sorted by (shard, offset) for monotonic shard reading
            indices_cpu = indices.cpu()
            weights_f = weights
            active_e = torch.bincount(indices_cpu.reshape(-1), minlength=n_experts).tolist()
            bucket_tok: list[list[int]] = [[] for _ in range(n_experts)]
            bucket_top: list[list[int]] = [[] for _ in range(n_experts)]
            ind_list = indices_cpu.tolist()
            for ti, row in enumerate(ind_list):
                for ki, eid in enumerate(row):
                    bucket_tok[eid].append(ti)
                    bucket_top[eid].append(ki)

            active_eids = (
                list(range(n_experts))
                if calib_dir is not None
                else [eid for eid in range(n_experts) if active_e[eid] > 0]
            )
            active_eids.sort(key=lambda eid: reader.shard_sort_key(f"{lp}.ffn.experts.{eid}.w1"))

            exp_sens = np.zeros((n_experts, 3), dtype=np.float32) if calib_dir is not None else None
            ew2_col_energy = (
                np.zeros((n_experts, moe_inter), dtype=np.float64) if calib_dir is not None else None
            )
            h_w2_diag_acc = np.zeros((moe_inter,), dtype=np.float64) if calib_dir is not None else None
            h_w2_tok_weight = 0

            for eid in active_eids:
                epfx = f"{lp}.ffn.experts.{eid}"
                ew1, ew1_q = reader.load_tensor_mps(f"{epfx}.w1", device=device)
                ew3, ew3_q = reader.load_tensor_mps(f"{epfx}.w3", device=device)
                ew2, ew2_q = reader.load_tensor_mps(f"{epfx}.w2", device=device)
                if calib_dir is not None:
                    assert exp_sens is not None and ew2_col_energy is not None and h_diag_t is not None
                    exp_sens[eid, 0] = float((ew1.float().square().sum(dim=0) * h_diag_t).sum().item())
                    exp_sens[eid, 2] = float((ew3.float().square().sum(dim=0) * h_diag_t).sum().item())
                    ew2_col_energy[eid] = ew2.float().square().sum(dim=0).cpu().double().numpy()
                if active_e[eid] > 0:
                    t_idx = torch.tensor(bucket_tok[eid], dtype=torch.long, device=device)
                    k_idx = torch.tensor(bucket_top[eid], dtype=torch.long, device=device)
                    xe = x_norm[t_idx]
                    ge = linear_q(xe, ew1, ew1_q).float().clamp_max(swiglu_limit)
                    ue = linear_q(xe, ew3, ew3_q).float().clamp(-swiglu_limit, swiglu_limit)
                    h_act = F.silu(ge) * ue
                    if calib_dir is not None:
                        assert h_w2_diag_acc is not None
                        h_w2_diag_acc += h_act.square().sum(dim=0).cpu().double().numpy()
                        h_w2_tok_weight += len(bucket_tok[eid])
                    rw = weights_f[t_idx, k_idx].unsqueeze(-1)
                    mid_e = (h_act * rw).to(torch.bfloat16)
                    out_e = linear_q(mid_e, ew2, ew2_q).float()
                    moe_y.index_add_(0, t_idx, out_e)
                    del t_idx, k_idx, xe, ge, ue, h_act, rw, mid_e, out_e
                del ew1, ew2, ew3

            if calib_dir is not None:
                assert h_ffn_gram_np is not None and exp_sens is not None and ew2_col_energy is not None and h_w2_diag_acc is not None
                if h_w2_tok_weight > 0:
                    w2_diag = np.maximum(h_w2_diag_acc / float(h_w2_tok_weight), 1e-6)
                else:
                    w2_diag = np.ones((moe_inter,), dtype=np.float64)
                exp_sens[:, 1] = (ew2_col_energy @ w2_diag).astype(np.float32)
                tmp_npz = calib_dir / f".layer_{l:02d}.{os.getpid()}.npz"
                with tmp_npz.open("wb") as fh_npz:
                    np.savez(
                        fh_npz,
                        h_ffn_in=h_ffn_gram_np,
                        expert_sensitivity=exp_sens,
                        expert_hits=np.asarray(active_e, dtype=np.int64),
                        w1_w3_layer_sensitivity=np.array(
                            [float(0.5 * (np.mean(exp_sens[:, 0]) + np.mean(exp_sens[:, 2])))],
                            dtype=np.float32,
                        ),
                    )
                os.replace(tmp_npz, calib_dir / f"layer_{l:02d}.npz")
                del h_ffn_gram_np, h_diag_t, exp_sens, ew2_col_energy, h_w2_diag_acc

            if dump_sub:
                _save_npy(dump_dir, f"L{l:02d}_moe_y", moe_y)
            h_stream = hc_apply_post(residual, ffn_post, ffn_comb, moe_y)
            _save_npy(dump_dir, f"L{l:02d}_after_moe_mean", h_stream.float().mean(dim=1))
            del x_norm, indices, weights, moe_y, residual, ffn_post, ffn_comb
            torch.mps.empty_cache()

            print(
                f"[teacher] layer {l:02d}/{n_layers - 1} done in {time.time() - tl0:.2f}s (elapsed {time.time() - t_start:.1f}s)",
                flush=True,
            )

        # Final norm + head -> contiguous raw float16 logits [total_tokens, vocab_size]
        final_norm_w, _ = reader.load_tensor_mps("norm.weight", device=device, target_dtype=torch.float32)
        x_final = rms_norm(
            hc_apply_pre(pre_mix, h_stream),
            final_norm_w,
            norm_eps,
        )
        _save_npy(dump_dir, "final_norm", x_final)
        del h_stream, pre_mix, shared_compress_kv, shared_index_k, shared_topk_idxs, shared_candidates, final_norm_w
        torch.mps.empty_cache()
        if calib_dir is not None:
            man_payload = {
                "schema": "dsv41-official-calib-gram-v2",
                "num_layers": n_layers,
                "hidden_size": dim,
                "moe_intermediate_size": moe_inter,
                "num_experts": n_experts,
                "total_tokens": total_tokens,
                "num_docs": len(docs),
                "engram_included": bool(engram_layers),
                "csa2_included": True,
                "tokens_bin_sha256": tokens_bin_sha,
            }
            tmp_man = calib_dir / f".manifest.json.tmp.{os.getpid()}"
            tmp_man.write_text(json.dumps(man_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_man, calib_dir / "manifest.json")
            print(f"[teacher] wrote calib gram cache to {calib_dir} (total_tokens={total_tokens})", flush=True)

        if args.out_logits is not None:
            head_w, _ = reader.load_tensor_mps("head.weight", device=device, target_dtype=torch.bfloat16)
            head_w_f = head_w.float()
            del head_w
            args.out_logits.parent.mkdir(parents=True, exist_ok=True)
            with args.out_logits.open("wb") as out_f:
                for off in range(0, total_tokens, 256):
                    xf = x_final[off : off + 256].float()
                    logits_f16 = F.linear(xf, head_w_f).to(torch.float16).cpu()
                    if not torch.isfinite(logits_f16).all():
                        raise RuntimeError(f"Non-finite teacher logits at token offset {off}")
                    out_f.write(logits_f16.numpy().tobytes())
            print(
                f"[teacher] DONE: wrote {args.out_logits} ({args.out_logits.stat().st_size} bytes) in {time.time() - t_start:.1f}s",
                flush=True,
            )
        else:
            print(
                f"[teacher] DONE (--dump-calib-gram only) in {time.time() - t_start:.1f}s",
                flush=True,
            )
    finally:
        reader.close()


if __name__ == "__main__":
    main()
