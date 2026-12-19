#!/usr/bin/env python3
# [MODEL:DeepSeek-V4.1-Flash] Streaming offline MIVT2.5e encoder, 1214 Gram
# calibrator, <=205/210 GB bit-budget planner, Block-LDLQ + Metal Viterbi
# driver, atomic --resume packager, and 0-ULP Engram FP8 copier.

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import heapq
import json
import math
import os
import re
import resource
import struct
import sys
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKER_DIR = REPO_ROOT / "packer"
ENCODER_DIR = REPO_ROOT / "encoder"
if str(PACKER_DIR) not in sys.path:
    sys.path.insert(0, str(PACKER_DIR))
if str(ENCODER_DIR) not in sys.path:
    sys.path.insert(0, str(ENCODER_DIR))

import m5_artifact as ma  # noqa: E402
import m5_host_scheduler as hs  # noqa: E402
import m5_mivt_metal as mt  # noqa: E402

GB = 1_000_000_000
GIB = 1 << 30

_LAYER_EXPERT_W_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.weight$")
_MTP_EXPERT_W_RE = re.compile(r"^mtp\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.weight$")
_EXPERT_SCALE_RE = re.compile(r"^(layers|mtp)\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.scale$")

# [MODEL:DeepSeek-V4.1-Flash] Stage 4 v2 physical contract defaults (locked from WI4.0 evidence).
DEFAULT_ROT_BLOCK = 64
DEFAULT_WO_A_FORMAT = "q8"  # "q8" | "mivfp4"
DEFAULT_SHARE_W2_ISIGN = True
DEFAULT_MIVT_LAYOUT = "mivt_expert_tile16_q4_v1"

# Fragile tensors kept in native BF16 / F32 for DeepSeek-V4.1 numerical stability.
# Note: attn.wo_a is NOT fragile (natively F8_E4M3 [8192, 4096]); it belongs to Q8/MIVFP4e.
_FRAGILE_SUBSTRS = (
    "hc_attn_",
    "hc_ffn_",
    "attn.attn_sink",
    "attn.q_norm",
    "attn.kv_norm",
    "attn.compressor.",
    "attn.indexer.weights_proj",
    "attn.indexer.wk",
    "attn.indexer.k_norm",
    "ffn.gate",
    "engram.q_weight",
    "engram.k_weight",
    "_norm.",
    ".norm.",
    "confidence_head.",
)


def _current_rss_bytes() -> int:
    """Return process peak RSS in bytes (macOS ru_maxrss is in bytes; Linux is KiB)."""
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss
    return rss * 1024


def _f32_to_bf16_u16(values: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype("<u2")


def _bf16_u16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    u16 = np.asarray(raw_u16, dtype="<u2")
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _decode_fp8_block32_f32(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    """Exact 0-ULP decode of [R, C] F8_E4M3 with [ceil(R/32), ceil(C/32)] F8_E8M0."""
    w = np.asarray(w_u8, dtype=np.uint8)
    s = np.asarray(s_u8, dtype=np.uint8)
    if np.any(s == np.uint8(0xFF)):
        raise ValueError("FP8 block E8M0 NaN scale encountered")
    r, c = int(w.shape[0]), int(w.shape[1])
    vals = ma._F8_E4M3FN_LUT[w]
    sc_f32 = ma._E8M0_LUT[s]
    sc_exp = np.repeat(np.repeat(sc_f32, 32, axis=0), 32, axis=1)[:r, :c]
    return np.ascontiguousarray(vals * sc_exp, dtype=np.float32)


def _rms_norm_f32(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    inv = np.float32(1.0) / np.sqrt(
        np.mean(xf * xf, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps)
    )
    return xf * inv * weight.astype(np.float32, copy=False)


def _silu_f32(x: np.ndarray) -> np.ndarray:
    xf = np.clip(x.astype(np.float32, copy=False), -60.0, 60.0)
    return xf / (np.float32(1.0) + np.exp(-xf))


def _apply_rope_interleaved_f32(
    x: np.ndarray, rotary_dim: int, theta: float, pos_offset: int = 0
) -> np.ndarray:
    """Match inference/model.py & stage2 apply_rotary_emb interleaved pairs."""
    if rotary_dim <= 0:
        return x
    out = x.astype(np.float32, copy=True)
    *lead, seq, dim = out.shape
    half = rotary_dim // 2
    pos = (np.arange(seq, dtype=np.float32) + np.float32(pos_offset))[:, None]
    freqs = np.float32(1.0) / (
        np.float32(theta) ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim))
    )
    angles = pos * freqs[None, :]
    cos_v = np.cos(angles).astype(np.float32)
    sin_v = np.sin(angles).astype(np.float32)
    for _ in lead:
        cos_v = cos_v[None, ...]
        sin_v = sin_v[None, ...]
    xr = out[..., :rotary_dim].reshape(*lead, seq, half, 2)
    x0 = xr[..., 0]
    x1 = xr[..., 1]
    y0 = x0 * cos_v - x1 * sin_v
    y1 = x0 * sin_v + x1 * cos_v
    xr[..., 0] = y0
    xr[..., 1] = y1
    out[..., :rotary_dim] = xr.reshape(*lead, seq, rotary_dim)
    return out


def _simulate_apple10_a8_group(x_f32: np.ndarray, group_size: int = 64) -> np.ndarray:
    arr = np.asarray(x_f32, dtype=np.float32)
    rows, k = int(arr.shape[0]), int(arr.shape[1])
    g = k // group_size
    xg = arr.reshape(rows, g, group_size)
    amax = np.max(np.abs(xg), axis=2)
    sa = amax * np.float32(1.0 / 127.0)
    pos = sa > np.float32(0.0)
    inv_sa = np.where(pos, np.float32(1.0) / np.where(pos, sa, np.float32(1.0)), np.float32(0.0))
    qa = np.clip(np.rint(xg * inv_sa[:, :, None]), -127.0, 127.0).astype(np.int8)
    return (qa.astype(np.float32) * sa[:, :, None]).reshape(rows, k)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_bytes(path: Path, data: bytes | bytearray | memoryview) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    mv = memoryview(data)
    chunk_b = 64 * 1024 * 1024
    with tmp.open("wb") as fh:
        for off in range(0, len(mv), chunk_b):
            fh.write(mv[off : off + chunk_b])
    os.replace(tmp, path)


def generate_mivt_signs(seed_key: str, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically generate packed uint8 LSB-first bitmask [dim//8] & float32 signs [dim]."""
    if dim <= 0 or (dim % 8) != 0:
        raise ValueError(f"MIVT sign dim must be positive multiple of 8, got {dim}")
    n_bytes = dim // 8
    out = bytearray()
    ctr = 0
    while len(out) < n_bytes:
        digest = hashlib.sha256(f"{seed_key}:{ctr}".encode("utf-8")).digest()
        out.extend(digest)
        ctr += 1
    packed = np.frombuffer(bytes(out[:n_bytes]), dtype=np.uint8).copy()
    bits = np.unpackbits(packed, bitorder="little")[:dim]
    signs_f32 = np.where(bits != 0, np.float32(-1.0), np.float32(1.0)).astype(np.float32)
    return packed, signs_f32


def forward_dual_rotate_f32(
    w_orig: np.ndarray,
    isign_f32: np.ndarray,
    osign_f32: np.ndarray,
    rot_block: int,
    *,
    padded_n: int | None = None,
    padded_k: int | None = None,
) -> np.ndarray:
    """Exact orthogonal dual Hadamard rotation (inverse of artifact.cpp MIVT unrotate)."""
    w = np.asarray(w_orig, dtype=np.float32)
    n, k = int(w.shape[-2]), int(w.shape[-1])
    pn = ma.align_up(n, 16) if padded_n is None else int(padded_n)
    pk = ma.align_up(k, max(64, int(rot_block))) if padded_k is None else int(padded_k)
    if pn != n or pk != k:
        w_pad = np.zeros((*w.shape[:-2], pn, pk), dtype=np.float32)
        w_pad[..., :n, :k] = w
    else:
        w_pad = np.array(w, dtype=np.float32, copy=True)

    w_signed = w_pad * osign_f32[..., :, None] * isign_f32[..., None, :]
    # Column-wise FWHT-16 inside each 16-row panel (invertible & orthogonal).
    lead = w_signed.shape[:-2]
    nt = pn // 16
    panels = w_signed.reshape(*lead, nt, 16, pk)
    panels_t = np.ascontiguousarray(panels.swapaxes(-2, -1))
    ma.fwht_f32_inplace(panels_t, 16)
    w_colrot = np.ascontiguousarray(panels_t.swapaxes(-2, -1)).reshape(*lead, pn, pk)
    # Row-wise FWHT-{64,256}
    ma.fwht_f32_inplace(w_colrot, int(rot_block))
    return w_colrot


def unrotate_mivt_f32(
    w_rot: np.ndarray,
    isign_f32: np.ndarray,
    osign_f32: np.ndarray,
    rot_block: int,
    logical_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Exact inverse of `forward_dual_rotate_f32`, matching `artifact.cpp` decode."""
    wr = np.array(w_rot, dtype=np.float32, copy=True)
    pn, pk = int(wr.shape[-2]), int(wr.shape[-1])
    lead = wr.shape[:-2]
    ma.fwht_f32_inplace(wr, int(rot_block))
    panels_t = np.ascontiguousarray(wr.reshape(*lead, pn // 16, 16, pk).swapaxes(-2, -1))
    ma.fwht_f32_inplace(panels_t, 16)
    w_dec = panels_t.swapaxes(-2, -1).reshape(*lead, pn, pk)
    w_dec = w_dec * osign_f32[..., :, None] * isign_f32[..., None, :]
    if logical_shape is not None:
        return w_dec[..., : logical_shape[0], : logical_shape[1]]
    return w_dec


def rotate_input_gram_f32(
    h_in: np.ndarray, isign_f32: np.ndarray, rot_block: int, padded_k: int | None = None
) -> np.ndarray:
    """Transform input Gram H_in [K, K] -> H_rot = H_rot_op @ diag(isign) @ H_in @ diag(isign) @ H_rot_op."""
    h = np.asarray(h_in, dtype=np.float64)
    k = int(h.shape[0])
    pk = ma.align_up(k, max(64, int(rot_block))) if padded_k is None else int(padded_k)
    h_pad = np.zeros((pk, pk), dtype=np.float32)
    h_pad[:k, :k] = h.astype(np.float32)
    # Apply diag(isign) on both sides
    s = isign_f32[:pk].astype(np.float32)
    h_s = h_pad * s[:, None] * s[None, :]
    # Apply symmetric orthogonal FWHT on rows and cols
    work = np.ascontiguousarray(h_s, dtype=np.float32)
    ma.fwht_f32_inplace(work, int(rot_block))
    work_t = np.ascontiguousarray(work.T, dtype=np.float32)
    ma.fwht_f32_inplace(work_t, int(rot_block))
    return np.ascontiguousarray(0.5 * (work_t.T + work_t), dtype=np.float64)


def compute_block_udl(
    h_rot: np.ndarray, damp_ratio: float = 0.05
) -> tuple[list[np.ndarray], list[list[np.ndarray | None]]]:
    """Compute upper-triangular 16-col block LDLQ Cholesky factors for left-to-right error propagation.

    Includes an automatic rank-deficiency guard:
      - If effective rank < 25% of K, disables LDLQ feedback (returns uniform weights & no propagation)
        so severely rank-deficient calibration cannot negatively transfer to unseen domains.
      - If effective rank < 75% of K, raises damping conservatively.
    """
    k_dim = int(h_rot.shape[0])
    kt = k_dim // 16
    h_sym = 0.5 * (h_rot + h_rot.T)
    diag_mean = float(np.mean(np.diag(h_sym)))
    eigvals = np.linalg.eigvalsh(h_sym)
    max_eig = max(float(eigvals[-1]), 1e-12)
    eff_rank = int(np.sum(eigvals > 1e-6 * max_eig))
    rank_ratio = float(eff_rank) / float(max(1, k_dim))
    if rank_ratio < 0.25 or diag_mean <= 0.0:
        col_weights = [np.ones((16,), dtype=np.float32) for _ in range(kt)]
        u_empty: list[list[np.ndarray | None]] = [[None] * kt for _ in range(kt)]
        return col_weights, u_empty

    eff_damp_ratio = float(damp_ratio)
    if rank_ratio < 0.75:
        eff_damp_ratio = max(eff_damp_ratio, 0.10 + 0.15 * (1.0 - rank_ratio))
    damp = max(eff_damp_ratio * max(diag_mean, 1e-12), 1e-6)
    h_damped = h_sym + damp * np.eye(k_dim, dtype=np.float64)
    for _ in range(4):
        try:
            c_rev = np.linalg.cholesky(h_damped[::-1, ::-1])
            break
        except np.linalg.LinAlgError:
            damp *= 4.0
            h_damped = h_sym + damp * np.eye(k_dim, dtype=np.float64)
    else:
        c_rev = np.linalg.cholesky(np.eye(k_dim, dtype=np.float64) * max(diag_mean, 1.0))

    r_upper = np.ascontiguousarray(c_rev[::-1, ::-1], dtype=np.float64)
    bdiag = np.zeros((k_dim, k_dim), dtype=np.float64)
    col_weights: list[np.ndarray] = []
    for b in range(kt):
        sb = slice(b * 16, (b + 1) * 16)
        rbb = r_upper[sb, sb]
        bdiag[sb, sb] = rbb
        cw = np.sum(rbb * rbb, axis=1)
        mean_cw = max(float(np.mean(cw)), 1e-12)
        col_weights.append(np.maximum(cw / mean_cw, 1e-4).astype(np.float32))

    # Exact block-LDLQ feedback: F = I - block_diag(R) @ inv(R) guarantees
    # ((Eps @ (I - F)) @ R) == Eps @ block_diag(R) across all blocks 0..kt-1.
    f_upper = np.eye(k_dim, dtype=np.float64) - np.linalg.solve(r_upper.T, bdiag.T).T
    u_prop: list[list[np.ndarray | None]] = [[None] * kt for _ in range(kt)]
    for b in range(kt):
        for k in range(b + 1, kt):
            u_prop[b][k] = np.ascontiguousarray(
                f_upper[b * 16 : (b + 1) * 16, k * 16 : (k + 1) * 16], dtype=np.float32
            )
    return col_weights, u_prop


# ---------------------------------------------------------------------------
# Dynamic Host Resource Scheduling (m5_host_scheduler integration)
# ---------------------------------------------------------------------------


def _estimate_dsv41_layer_fp32_bytes(config: dict[str, Any] | None = None) -> int:
    """Estimate active FP32 streaming working set for a single DeepSeek-V4.1 layer slice."""
    cfg = (config or {}).get("text_config", config or {})
    h = int(cfg.get("hidden_size", 5120))
    inter = int(cfg.get("moe_intermediate_size", 1536))
    e_cnt = int(cfg.get("n_routed_experts", 384))
    slice_e = min(max(1, e_cnt), 24)
    # Gate/Up/Down 24-expert FP32 working slice (~3 tensors + rotated buffer), clamped [256 MiB, 8 GiB].
    est = slice_e * max(1, h) * max(1, inter) * 4 * 4
    return max(256 * (1 << 20), min(8 * GIB, int(est)))


def compute_mivt_chunk_experts(
    e_cnt: int,
    pn: int,
    pk: int,
    *,
    effective_rss_limit_bytes: int | None = None,
    workers: int = 1,
) -> int:
    """Choose expert slice chunk size dynamically from the host memory budget & worker count."""
    if e_cnt <= 0:
        return 1
    nt = max(1, int(pn) // 16)
    if effective_rss_limit_bytes is None:
        return min(e_cnt, min(24, max(8, 3072 // nt)))
    per_worker_scratch = max(
        256 * (1 << 20),
        int(0.10 * max(1, int(effective_rss_limit_bytes))) // max(1, int(workers)),
    )
    # ~3.5 float32 buffers per expert slice (source FP32 + rotated FP32 + LDLQ error/hessian)
    per_exp_bytes = max(1, int(3.5 * max(64, int(pn)) * max(64, int(pk)) * 4))
    dyn = per_worker_scratch // per_exp_bytes
    return min(e_cnt, max(8, min(64, dyn)))


@dataclass(frozen=True)
class MivtHostSchedule:
    """Resolved runtime resource plan backed by packer/m5_host_scheduler.py."""

    host_plan: hs.HostResourcePlan
    resource_profile: str
    tier: str
    total_mem_bytes: int
    available_mem_bytes: int
    effective_rss_limit_bytes: int
    workers: int
    prefetch_depth: int
    chunk_experts_cap: int
    windowed: bool
    worker_qos: str
    blas_threading_mode: str
    blas_threading: str | None
    blas_threading_enum: int
    rss_limit_overridden: bool
    workers_overridden: bool

    @property
    def effective_rss_limit_gib(self) -> float:
        return self.effective_rss_limit_bytes / float(GIB)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "resource_profile": self.resource_profile,
            "total_mem_bytes": int(self.total_mem_bytes),
            "total_mem_gib": round(self.total_mem_bytes / float(GIB), 2),
            "available_mem_bytes": int(self.available_mem_bytes),
            "available_mem_gib": round(self.available_mem_bytes / float(GIB), 2),
            "plan_mem_budget_bytes": int(self.host_plan.mem_budget_bytes),
            "plan_mem_budget_gib": round(self.host_plan.mem_budget_bytes / float(GIB), 2),
            "effective_rss_limit_bytes": int(self.effective_rss_limit_bytes),
            "effective_rss_limit_gib": round(self.effective_rss_limit_gib, 2),
            "workers": int(self.workers),
            "prefetch_depth": int(self.prefetch_depth),
            "chunk_experts_cap": int(self.chunk_experts_cap),
            "metal_slots": int(self.host_plan.metal_slots),
            "windowed": bool(self.windowed),
            "worker_qos": self.worker_qos,
            "blas_threading_mode": self.blas_threading_mode,
            "blas_threading": self.blas_threading or "multi_threaded",
            "blas_threading_enum": int(self.blas_threading_enum),
            "rss_limit_overridden": bool(self.rss_limit_overridden),
            "workers_overridden": bool(self.workers_overridden),
            "hardware": self.host_plan.hardware.to_dict(),
        }


def resolve_mivt_host_schedule(
    *,
    hw: hs.HostHardware | None = None,
    metal_dir: Path | None = None,
    use_metal: bool = True,
    source_bytes: int = 0,
    max_layer_fp32_bytes: int = 0,
    resource_profile: str = "auto",
    rss_limit_gib: float | None = None,
    workers: int | None = None,
    available_mem_bytes: int | None = None,
    self_footprint_bytes: int | None = None,
    windowed_override: bool | None = None,
    sample_pn: int = 1536,
    sample_pk: int = 5120,
    sample_e_cnt: int = 384,
) -> MivtHostSchedule:
    """Probe hardware + live available memory via m5_host_scheduler and derive encode limits."""
    hw_info = hw or hs.probe_host_hardware(
        metal_dir if use_metal else None,
        probe_metal=bool(use_metal and metal_dir is not None),
    )
    host_plan = hs.plan_host_resources(
        hw_info,
        source_bytes=int(source_bytes),
        max_layer_fp32_bytes=int(max_layer_fp32_bytes),
        resource_profile=resource_profile,
        memory_budget_gib=rss_limit_gib,
        jobs=workers,
        windowed_override=windowed_override,
        workload="encode",
    )
    if available_mem_bytes is None:
        metrics = hs.HostMetricsSampler(hw_info).sample()
        avail_b = int(metrics.available_mem_bytes)
        self_fp = (
            int(metrics.process_phys_footprint_bytes)
            if self_footprint_bytes is None
            else int(self_footprint_bytes)
        )
    else:
        avail_b = max(0, int(available_mem_bytes))
        self_fp = 0 if self_footprint_bytes is None else int(self_footprint_bytes)

    if rss_limit_gib is not None:
        eff_rss_b = max(GIB, int(round(float(rss_limit_gib) * GIB)))
        rss_overridden = True
    else:
        # Honor host_plan tier ceiling (compact=55%, pro=65%, max=72%, ultra=78%) while
        # adapting downward if live free host memory is lower.
        live_cap_b = max(4 * GIB, int(avail_b * 0.88) + self_fp)
        eff_rss_b = min(int(host_plan.mem_budget_bytes), live_cap_b)
        eff_rss_b = max(4 * GIB, eff_rss_b)
        rss_overridden = False

    if workers is not None and int(workers) > 0:
        eff_workers = max(1, int(workers))
        workers_overridden = True
    else:
        mem_worker_cap = max(1, int(eff_rss_b // (8 * GIB)))
        eff_workers = max(1, min(int(host_plan.target_workers), mem_worker_cap))
        if use_metal and hw_info.metal_available and host_plan.metal_slots > 0:
            eff_workers = min(eff_workers, max(1, int(host_plan.metal_slots)))
        workers_overridden = False

    prefetch_depth = 0 if eff_rss_b < 24 * GIB else int(host_plan.prefetch_depth)
    single_blas = eff_workers > 1
    blas_mode = "single_threaded_workers" if single_blas else "multi_threaded"
    blas_threading = "single_threaded" if single_blas else None
    blas_enum = (
        hs.BLAS_THREADING_SINGLE_THREADED
        if single_blas
        else hs.BLAS_THREADING_MULTI_THREADED
    )
    chunk_cap = compute_mivt_chunk_experts(
        sample_e_cnt,
        sample_pn,
        sample_pk,
        effective_rss_limit_bytes=eff_rss_b,
        workers=eff_workers,
    )
    return MivtHostSchedule(
        host_plan=host_plan,
        resource_profile=host_plan.resource_profile,
        tier=host_plan.tier,
        total_mem_bytes=int(hw_info.total_mem_bytes),
        available_mem_bytes=int(avail_b),
        effective_rss_limit_bytes=int(eff_rss_b),
        workers=int(eff_workers),
        prefetch_depth=int(prefetch_depth),
        chunk_experts_cap=int(chunk_cap),
        windowed=bool(host_plan.windowed),
        worker_qos=host_plan.worker_qos,
        blas_threading_mode=blas_mode,
        blas_threading=blas_threading,
        blas_threading_enum=int(blas_enum),
        rss_limit_overridden=rss_overridden,
        workers_overridden=workers_overridden,
    )


# ---------------------------------------------------------------------------
# WI4.1 — Streaming Official FP4/FP8 Decode
# ---------------------------------------------------------------------------


class StreamingDeepSeekV41Source:
    """Streaming decoder for official DeepSeek-V4.1 mixed FP4 / FP8-block32 / BF16 safetensors.

    Streams bounded layer groups with dynamic `m5_host_scheduler` RSS budgeting.
    """

    def __init__(
        self,
        model_dir: Path | str,
        *,
        resource_profile: str = "auto",
        rss_limit_gib: float | None = None,
        host_schedule: MivtHostSchedule | None = None,
        windowed: bool | None = None,
    ):
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.source = ma.SafeTensorSource(
            self.model_dir,
            windowed=windowed,
            resource_profile=resource_profile,
            memory_budget_gib=rss_limit_gib,
        )
        self.config = self.source.config
        self.text_cfg = self.config.get("text_config", self.config)
        self.num_layers = int(self.text_cfg.get("num_hidden_layers", 40))
        self.num_routed_experts = int(self.text_cfg.get("n_routed_experts", 384))
        self.num_mtp_layers = int(self.text_cfg.get("num_nextn_predict_layers", 0))
        self.engram_layers = tuple(int(v) for v in self.text_cfg.get("engram_layer_ids", []))
        if host_schedule is None:
            host_schedule = resolve_mivt_host_schedule(
                use_metal=False,
                source_bytes=int(getattr(self.source, "total_source_bytes", 0)),
                max_layer_fp32_bytes=_estimate_dsv41_layer_fp32_bytes(self.config),
                resource_profile=resource_profile,
                rss_limit_gib=rss_limit_gib,
                windowed_override=windowed,
            )
        self.host_schedule = host_schedule
        self.rss_limit_bytes = int(host_schedule.effective_rss_limit_bytes)
        self.rss_limit_gib = float(host_schedule.effective_rss_limit_gib)
        self.prefetch_depth = int(host_schedule.prefetch_depth)
        self.peak_rss_bytes = _current_rss_bytes()
        self._rss_lock = threading.Lock()

    def close(self) -> None:
        self.source.close()

    def __enter__(self) -> StreamingDeepSeekV41Source:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def check_rss(self, context: str = "") -> int:
        rss = _current_rss_bytes()
        with self._rss_lock:
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
        limit_bytes = int(self.rss_limit_bytes)
        if rss > limit_bytes:
            raise MemoryError(
                f"RSS limit exceeded ({rss / GIB:.2f} GiB > {self.rss_limit_gib:.1f} GiB) at {context}"
            )
        return rss

    def has_tensor(self, name: str) -> bool:
        return name in self.source.tensors

    def read_raw_array(self, name: str) -> np.ndarray:
        info = self.source.tensors[name]
        mv = self.source.view(name)
        dt_map: dict[str, Any] = {
            "F32": "<f4",
            "F16": "<f2",
            "BF16": "<u2",
            "I8": np.int8,
            "U8": np.uint8,
            "F8_E4M3": np.uint8,
            "F8_E8M0": np.uint8,
            "I32": "<i4",
            "U32": "<u4",
        }
        if info.dtype not in dt_map:
            raise ValueError(f"unsupported tensor dtype {info.dtype!r} for {name}")
        return np.frombuffer(mv, dtype=dt_map[info.dtype]).reshape(info.shape).copy()

    def decode_tensor_f32(self, name: str) -> np.ndarray:
        info = self.source.tensors[name]
        if info.dtype == "F32":
            return self.read_raw_array(name).astype(np.float32)
        if info.dtype == "BF16":
            return _bf16_u16_to_f32(self.read_raw_array(name))
        if info.dtype == "F16":
            return self.read_raw_array(name).astype(np.float32)
        if info.dtype == "F8_E4M3":
            scale_name = name[:-7] + ".scale" if name.endswith(".weight") else name + ".scale"
            if not self.has_tensor(scale_name):
                return ma._F8_E4M3FN_LUT[self.read_raw_array(name)].astype(np.float32)
            w_u8 = self.read_raw_array(name)
            s_u8 = self.read_raw_array(scale_name)
            if w_u8.ndim == 2 and s_u8.ndim == 2:
                return _decode_fp8_block32_f32(w_u8, s_u8)
            raise ValueError(f"unsupported FP8 scale shape {w_u8.shape} / {s_u8.shape} for {name}")
        if info.dtype == "I8":
            # Official DeepSeek-V4.1 MXFP4 routed experts (I8 packed pairs + F8_E8M0 per-32)
            scale_name = name[:-7] + ".scale" if name.endswith(".weight") else name + ".scale"
            w_u8 = self.read_raw_array(name).view(np.uint8)
            s_u8 = self.read_raw_array(scale_name)
            return ma._dequantize_mxfp4_u8_f32(w_u8, s_u8)
        raise ValueError(f"cannot decode dtype {info.dtype!r} for {name} to float32")

    def decode_module_f32(self, mod_base: str) -> np.ndarray:
        if self.has_tensor(mod_base + ".weight"):
            return self.decode_tensor_f32(mod_base + ".weight")
        if self.has_tensor(mod_base):
            return self.decode_tensor_f32(mod_base)
        raise KeyError(mod_base)

    def decode_expert_slice_f32(
        self, layer_prefix: str, proj: str, start_e: int, count: int
    ) -> np.ndarray:
        """Decode bounded [count, N, K] slice of routed/MTP experts without materializing all E."""
        first_w = f"{layer_prefix}.ffn.experts.{start_e}.{proj}.weight"
        t0 = self.decode_tensor_f32(first_w)
        out = np.empty((count, t0.shape[0], t0.shape[1]), dtype=np.float32)
        out[0] = t0
        for i in range(1, count):
            out[i] = self.decode_tensor_f32(f"{layer_prefix}.ffn.experts.{start_e + i}.{proj}.weight")
        self.check_rss(f"{layer_prefix}.ffn.experts.{proj}[{start_e}:{start_e + count}]")
        return out

    def decode_expert_stack_f32(
        self, layer_prefix: str, proj: str, num_experts: int
    ) -> np.ndarray:
        return self.decode_expert_slice_f32(layer_prefix, proj, 0, num_experts)

    def iter_layer_groups(self, group_size: int = 2) -> Iterator[list[int]]:
        """Yield transformer layer indices in bounded groups (default 2) with GC/RSS audit."""
        for start in range(0, self.num_layers, max(1, int(group_size))):
            group = list(range(start, min(self.num_layers, start + max(1, int(group_size)))))
            yield group
            gc.collect()
            self.check_rss(f"after_layer_group_{group[0]}_{group[-1]}")

    def stream_engram_chunks(
        self, layer_idx: int, *, format_mode: str = "fp8", chunk_rows: int = 65536
    ) -> Iterator[bytes]:
        """Yield row-interleaved Engram bytes via direct shard pread (zero huge mmap bloat)."""
        mod_w = f"layers.{layer_idx}.engram.embed.weight"
        mod_s = f"layers.{layer_idx}.engram.embed.scale"
        w_info = self.source.tensors[mod_w]
        rows, dim = int(w_info.shape[0]), int(w_info.shape[1])
        w_path = self.source.shards[w_info.shard].path
        w_fd = os.open(w_path, os.O_RDONLY)
        s_fd: int | None = None
        s_info: ma.TensorInfo | None = None
        if self.has_tensor(mod_s):
            s_info = self.source.tensors[mod_s]
            s_path = self.source.shards[s_info.shard].path
            s_fd = os.open(s_path, os.O_RDONLY)
        try:
            row_w_bytes = dim
            row_s_bytes = dim // 32
            for r0 in range(0, rows, chunk_rows):
                rc = min(chunk_rows, rows - r0)
                if w_info.dtype in ("F8_E4M3", "U8"):
                    w_raw = os.pread(w_fd, rc * row_w_bytes, w_info.data_offset + r0 * row_w_bytes)
                    w_chunk = np.frombuffer(w_raw, dtype=np.uint8).reshape(rc, dim)
                    if s_info is None or s_fd is None:
                        s_chunk = np.full((rc, row_s_bytes), 127, dtype=np.uint8)
                    else:
                        s_raw = os.pread(s_fd, rc * row_s_bytes, s_info.data_offset + r0 * row_s_bytes)
                        s_chunk = np.frombuffer(s_raw, dtype=np.uint8).reshape(rc, row_s_bytes)
                    if format_mode == "fp8":
                        yield ma.pack_engram_fp8_row_interleaved(w_chunk, s_chunk).tobytes()
                    else:
                        f32 = ma.decode_engram_row_interleaved_f32(
                            ma.pack_engram_fp8_row_interleaved(w_chunk, s_chunk),
                            dim,
                            "engram_fp8_e4m3_ue8m0_row_v1",
                        )
                        q_codes, q_sc, q_bi, _, _ = ma.quantize_oq_affine_f32(f32, 6, 64)
                        yield ma.pack_engram_q6_row_interleaved(q_codes, q_sc, q_bi).tobytes()
                else:
                    # Fallback if synthetic test provides BF16/F32 embeddings
                    f32_full = self.decode_tensor_f32(mod_w)[r0 : r0 + rc]
                    if format_mode != "q6":
                        raise ValueError(
                            f"non-FP8 Engram source dtype {w_info.dtype!r} cannot 0-ULP copy as fp8"
                        )
                    q_codes, q_sc, q_bi, _, _ = ma.quantize_oq_affine_f32(f32_full, 6, 64)
                    yield ma.pack_engram_q6_row_interleaved(q_codes, q_sc, q_bi).tobytes()
        finally:
            os.close(w_fd)
            if s_fd is not None:
                os.close(s_fd)


# ---------------------------------------------------------------------------
# WI4.2 — 1214 Calibration Corpus & Per-Layer Gram Collector
# ---------------------------------------------------------------------------


def _default_1214_calib_jsonl() -> Path:
    candidates = (
        REPO_ROOT / "docs" / "records" / "deepseek-v41-stage0" / "corpus" / "calib_1214_v1.jsonl",
        Path("/Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/docs/records/deepseek-v41-stage0/corpus/calib_1214_v1.jsonl"),
    )
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


def load_calib_token_batches(
    vocab_size: int,
    *,
    calib_jsonl: Path | str | None = None,
    token_batches: list[list[int]] | None = None,
    model_dir: Path | str | None = None,
    max_samples: int = 32,
    max_seq_len: int = 128,
) -> tuple[np.ndarray, str]:
    """Deterministically tokenize calibration JSONL (using real tokenizer when available) -> [B, S] int32."""
    if token_batches is not None:
        arr = np.asarray(token_batches, dtype=np.int32) % max(2, vocab_size)
        sha = hashlib.sha256(arr.tobytes()).hexdigest()
        return arr, sha

    path = Path(calib_jsonl) if calib_jsonl is not None else _default_1214_calib_jsonl()
    if path.is_file():
        raw_bytes = path.read_bytes()
        items = [json.loads(ln) for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
        # Round-robin across categories so every prompt type in calib_1214_v1 is represented.
        cats: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            cats.setdefault(str(it.get("category", "misc")), []).append(it)
        ordered: list[dict[str, Any]] = []
        cat_keys = sorted(cats.keys())
        c_idx = 0
        while len(ordered) < max_samples and any(c_idx < len(cats[k]) for k in cat_keys):
            for k in cat_keys:
                if c_idx < len(cats[k]):
                    ordered.append(cats[k][c_idx])
                    if len(ordered) >= max_samples:
                        break
            c_idx += 1

        tok = None
        tok_mode = "trigram"
        mdir = Path(model_dir).expanduser().resolve() if model_dir is not None else None
        if mdir is not None and (mdir / "tokenizer.json").is_file():
            try:
                from transformers import AutoTokenizer  # type: ignore

                tok = AutoTokenizer.from_pretrained(
                    str(mdir), local_files_only=True, trust_remote_code=True
                )
                tok_mode = "real_1214"
            except Exception:
                tok = None
                tok_mode = "trigram"

        sha = hashlib.sha256(
            raw_bytes + f"|{tok_mode}|{max_samples}|{max_seq_len}".encode("utf-8")
        ).hexdigest()
        rows: list[list[int]] = []
        for obj in ordered:
            if "input_ids" in obj and isinstance(obj["input_ids"], list):
                ids = [int(v) % vocab_size for v in obj["input_ids"][:max_seq_len]]
            elif tok is not None:
                raw_ids = None
                if "messages" in obj and isinstance(obj["messages"], list):
                    try:
                        templated = tok.apply_chat_template(
                            obj["messages"],
                            tools=obj.get("tools"),
                            tokenize=True,
                            add_generation_prompt=False,
                        )
                        if isinstance(templated, dict) or hasattr(templated, "get"):
                            raw_ids = templated.get("input_ids")
                        elif isinstance(templated, list):
                            raw_ids = templated
                    except Exception:
                        raw_ids = None
                if not raw_ids:
                    raw_ids = tok.encode(json.dumps(obj, ensure_ascii=False))
                ids = [int(v) % vocab_size for v in raw_ids[:max_seq_len]]
            else:
                text = json.dumps(obj, ensure_ascii=False, sort_keys=True)
                data = text.encode("utf-8")
                ids = []
                for idx in range(min(max_seq_len, max(16, len(data) // 4))):
                    b0 = data[(idx * 3) % len(data)]
                    b1 = data[(idx * 3 + 1) % len(data)]
                    b2 = data[(idx * 3 + 2) % len(data)]
                    tok_v = (b0 * 65537 + b1 * 257 + b2 + idx * 17) % vocab_size
                    ids.append(tok_v)
            if not ids:
                ids = [0]
            if len(ids) < max_seq_len:
                ids = (ids * ((max_seq_len + len(ids) - 1) // len(ids)))[:max_seq_len]
            rows.append(ids)
        return np.asarray(rows, dtype=np.int32), sha

    rng = np.random.default_rng(20261214)
    arr = rng.integers(0, vocab_size, size=(min(8, max_samples), min(64, max_seq_len)), dtype=np.int32)
    return arr, hashlib.sha256(arr.tobytes()).hexdigest()


def _sinkhorn_4stream(
    base: np.ndarray, fn: np.ndarray, scale: np.ndarray, h_in: np.ndarray, n_iters: int = 20, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 4-stream Sinkhorn HC mixing matrix matching DeepSeek-V4.1 Stage 2 & official kernel.py."""
    b, s, hc_hidden = h_in.shape
    hc_mult = max(1, int((math.isqrt(4 + 4 * base.shape[0]) - 2) // 2))
    rsqrt = np.float32(1.0) / np.sqrt(
        np.mean(h_in.astype(np.float32) ** 2, axis=-1, keepdims=True) + np.float32(1e-20)
    )
    mixes = (h_in.astype(np.float32) @ fn.astype(np.float32).T) * rsqrt
    sc0 = np.float32(scale[0]) if scale.size > 0 else np.float32(1.0)
    sc1 = np.float32(scale[1]) if scale.size > 1 else np.float32(1.0)
    sc2 = np.float32(scale[2]) if scale.size > 2 else np.float32(1.0)
    pre_logits = mixes[..., :hc_mult] * sc0 + base[:hc_mult][None, None, :]
    post_logits = mixes[..., hc_mult : 2 * hc_mult] * sc1 + base[hc_mult : 2 * hc_mult][None, None, :]
    comb = (
        mixes[..., 2 * hc_mult :].reshape(b, s, hc_mult, hc_mult) * sc2
        + base[2 * hc_mult :].reshape(1, 1, hc_mult, hc_mult)
    ).astype(np.float32)
    comb_max = np.max(comb, axis=-1, keepdims=True)
    p = np.exp(comb - comb_max)
    p = p / np.sum(p, axis=-1, keepdims=True) + np.float32(eps)
    p = p / (np.sum(p, axis=-2, keepdims=True) + np.float32(eps))
    for _ in range(max(0, n_iters - 1)):
        p = p / (np.sum(p, axis=-1, keepdims=True) + np.float32(eps))
        p = p / (np.sum(p, axis=-2, keepdims=True) + np.float32(eps))
    return pre_logits, post_logits, p


def collect_deepseek_v41_calibration(
    src: StreamingDeepSeekV41Source,
    calib_cache_dir: Path | str,
    *,
    calib_jsonl: Path | str | None = None,
    token_batches: list[list[int]] | None = None,
    max_samples: int = 16,
    max_seq_len: int = 64,
    max_act_rows: int = 128,
) -> dict[int, dict[str, np.ndarray]]:
    """Collect (or reload cached) per-layer Gram H = X^T X, expert sensitivity & sample activations."""
    cache_dir = Path(calib_cache_dir).expanduser().resolve()
    tcfg = src.text_cfg
    hidden = int(tcfg["hidden_size"])
    inter = int(tcfg["moe_intermediate_size"])
    vocab = int(tcfg["vocab_size"])
    num_layers = int(tcfg["num_hidden_layers"])
    num_experts = int(tcfg["n_routed_experts"])
    top_k = int(tcfg["num_experts_per_tok"])
    hc_mult = int(tcfg.get("hc_mult", 4))
    q_heads = int(tcfg["num_attention_heads"])
    head_dim = int(tcfg["head_dim"])
    rope_dim = int(tcfg.get("qk_rope_head_dim", 64))
    routed_scaling = float(tcfg.get("routed_scaling_factor", 1.5))
    swiglu_limit = float(tcfg.get("swiglu_limit", 10.0))
    rope_theta = float(tcfg.get("rope_theta", 10000.0))
    o_groups = int(tcfg.get("o_groups", 8))
    o_lora = int(tcfg.get("o_lora_rank", 1024))
    norm_eps = float(tcfg.get("rms_norm_eps", 1e-20))
    hc_eps = float(tcfg.get("hc_eps", 1e-6))

    tok_ids, corpus_sha = load_calib_token_batches(
        vocab,
        calib_jsonl=calib_jsonl,
        token_batches=token_batches,
        model_dir=src.model_dir,
        max_samples=max_samples,
        max_seq_len=max_seq_len,
    )
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.is_file():
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        is_official_v2 = meta.get("schema") == "dsv41-official-calib-gram-v2"
        if (
            (is_official_v2 or meta.get("corpus_sha256") == corpus_sha)
            and int(meta.get("num_layers", -1)) == num_layers
            and int(meta.get("hidden_size", -1)) == hidden
            and all((cache_dir / f"layer_{li:02d}.npz").is_file() for li in range(num_layers))
        ):
            out_cached: dict[int, dict[str, np.ndarray]] = {}
            for li in range(num_layers):
                with np.load(cache_dir / f"layer_{li:02d}.npz") as npz:
                    out_cached[li] = {k: npz[k].copy() for k in npz.files}
            return out_cached

    cache_dir.mkdir(parents=True, exist_ok=True)
    embed = src.decode_module_f32("embed")
    x = embed[tok_ids]  # [B, S, H]
    bsz, seqlen, _ = x.shape
    h_stream = np.repeat(x[:, :, None, :], hc_mult, axis=2).astype(np.float32)
    pre_mix_cur = np.zeros((bsz, seqlen, hc_mult), dtype=np.float32)
    pre_mix_cur[:, :, 0] = np.float32(1.0)
    del embed
    gc.collect()

    kv_cache_by_layer: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    kv_owners = tuple(int(v) for v in tcfg.get("kv_source_layer_ids", []))
    out_data: dict[int, dict[str, np.ndarray]] = {}

    for group in src.iter_layer_groups(2):
        for li in group:
            t_cal0 = time.perf_counter()
            lp = f"layers.{li}"
            # 1. HC pre-attention (staggered pre_mix matching inference/model.py Block.forward)
            hc_a_base = src.decode_tensor_f32(f"{lp}.hc_attn_base")
            hc_a_fn = src.decode_tensor_f32(f"{lp}.hc_attn_fn")
            hc_a_sc = src.decode_tensor_f32(f"{lp}.hc_attn_scale")
            h_flat = h_stream.reshape(bsz, seqlen, hc_mult * hidden)
            pre_logits, post_logits, mix_mat = _sinkhorn_4stream(
                hc_a_base, hc_a_fn, hc_a_sc, h_flat, eps=hc_eps
            )
            next_pre_w = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(pre_logits, -30.0, 30.0))) + np.float32(hc_eps)
            post_w = np.float32(2.0) / (np.float32(1.0) + np.exp(-np.clip(post_logits, -30.0, 30.0)))
            attn_in = np.einsum("bshd,bsh->bsd", h_stream, pre_mix_cur)
            h_attn_norm = _rms_norm_f32(attn_in, src.decode_tensor_f32(f"{lp}.attn_norm.weight"), eps=norm_eps)

            # 2. Compact MLA forward (trailing rope_dim + inverse RoPE + grouped wo_a)
            wq_a = src.decode_module_f32(f"{lp}.attn.wq_a")
            q_norm = src.decode_tensor_f32(f"{lp}.attn.q_norm.weight")
            wq_b = src.decode_module_f32(f"{lp}.attn.wq_b")
            q_lat = _rms_norm_f32(h_attn_norm @ wq_a.T, q_norm, eps=norm_eps)
            q_all = (q_lat @ wq_b.T).reshape(bsz, seqlen, q_heads, head_dim)
            q_all[..., -rope_dim:] = _apply_rope_interleaved_f32(q_all[..., -rope_dim:], rope_dim, rope_theta)

            wkv = src.decode_module_f32(f"{lp}.attn.wkv")
            kv_norm = src.decode_tensor_f32(f"{lp}.attn.kv_norm.weight")
            kv_cur = _rms_norm_f32(h_attn_norm @ wkv.T, kv_norm, eps=norm_eps)
            k_cur = kv_cur.copy()
            k_cur[..., -rope_dim:] = _apply_rope_interleaved_f32(k_cur[..., -rope_dim:], rope_dim, rope_theta)
            v_cur = kv_cur
            eligible_owners = [o for o in kv_owners if o <= li and o in kv_cache_by_layer]
            if not kv_owners or li in kv_owners or not eligible_owners:
                kv_cache_by_layer[li] = (k_cur, v_cur)
                k_use, v_use = k_cur, v_cur
            else:
                owner = max(eligible_owners)
                k_use, v_use = kv_cache_by_layer[owner]

            scores = np.einsum("bqhd,bkd->bhqk", q_all, k_use) / np.float32(math.sqrt(head_dim))
            causal = np.triu(np.full((seqlen, seqlen), -1e9, dtype=np.float32), k=1)
            scores = scores + causal[None, None, :, :]
            probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            probs = probs / (np.sum(probs, axis=-1, keepdims=True) + np.float32(1e-9))
            ctx = np.einsum("bhqk,bkd->bqhd", probs, v_use)
            # inverse RoPE on output tail before grouped wo_a
            half_r = rope_dim // 2
            pos_r = np.arange(seqlen, dtype=np.float32)[:, None]
            freqs_r = np.float32(1.0) / (
                np.float32(rope_theta) ** (np.arange(0, rope_dim, 2, dtype=np.float32) / np.float32(rope_dim))
            )
            ang_r = pos_r * freqs_r[None, :]
            cr, sr = np.cos(ang_r)[None, :, None, :].astype(np.float32), np.sin(ang_r)[None, :, None, :].astype(np.float32)
            o_tail = ctx[..., -rope_dim:].reshape(bsz, seqlen, q_heads, half_r, 2)
            o0, o1 = o_tail[..., 0], o_tail[..., 1]
            ctx[..., -rope_dim:] = np.stack([o0 * cr + o1 * sr, -o0 * sr + o1 * cr], axis=-1).reshape(
                bsz, seqlen, q_heads, rope_dim
            )

            wo_a = src.decode_module_f32(f"{lp}.attn.wo_a")
            wo_b = src.decode_module_f32(f"{lp}.attn.wo_b")
            ctx_flat = ctx.reshape(bsz, seqlen, q_heads * head_dim)
            if wo_a.shape[1] == (q_heads * head_dim) // max(1, o_groups) and wo_a.shape[0] == o_groups * o_lora:
                ctx_grp = ctx_flat.reshape(bsz, seqlen, o_groups, -1)
                wo_a_grp = wo_a.reshape(o_groups, o_lora, -1)
                o_proj = np.einsum("bsgd,grd->bsgr", ctx_grp, wo_a_grp).reshape(bsz, seqlen, o_groups * o_lora)
            else:
                o_proj = ctx_flat @ wo_a.T
            attn_out = o_proj @ wo_b.T

            h_stream = np.einsum("bsij,bsjd->bsid", mix_mat, h_stream) + attn_out[:, :, None, :] * post_w[:, :, :, None]

            # 3. HC pre-FFN + gather exact FFN input Gram H_ffn_in
            hc_f_base = src.decode_tensor_f32(f"{lp}.hc_ffn_base")
            hc_f_fn = src.decode_tensor_f32(f"{lp}.hc_ffn_fn")
            hc_f_sc = src.decode_tensor_f32(f"{lp}.hc_ffn_scale")
            pre_f, post_f, mix_f = _sinkhorn_4stream(
                hc_f_base, hc_f_fn, hc_f_sc, h_stream.reshape(bsz, seqlen, hc_mult * hidden), eps=hc_eps
            )
            pre_mix_next = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(pre_f, -30.0, 30.0))) + np.float32(hc_eps)
            post_fw = np.float32(2.0) / (np.float32(1.0) + np.exp(-np.clip(post_f, -30.0, 30.0)))
            ffn_in = np.einsum("bshd,bsh->bsd", h_stream, next_pre_w)
            pre_mix_cur = pre_mix_next
            h_ffn_norm = _rms_norm_f32(ffn_in, src.decode_tensor_f32(f"{lp}.ffn_norm.weight"), eps=norm_eps)

            x_ffn = h_ffn_norm.reshape(-1, hidden).astype(np.float32)
            inv_n = 1.0 / max(1, x_ffn.shape[0])
            h_ffn_gram = (x_ffn.astype(np.float64).T @ x_ffn.astype(np.float64)) * inv_n

            # 4. Shared expert + MoE routing (collect w2 input Gram & per-expert sensitivities)
            sw1 = src.decode_module_f32(f"{lp}.ffn.shared_experts.w1")
            sw2 = src.decode_module_f32(f"{lp}.ffn.shared_experts.w2")
            sw3 = src.decode_module_f32(f"{lp}.ffn.shared_experts.w3")
            sh = np.clip(_silu_f32(x_ffn @ sw1.T) * (x_ffn @ sw3.T), -swiglu_limit, swiglu_limit)
            ffn_out_flat = sh @ sw2.T

            gate_w = src.decode_module_f32(f"{lp}.ffn.gate")
            gate_b = src.decode_tensor_f32(f"{lp}.ffn.gate.bias")
            r_logits = x_ffn @ gate_w.T + gate_b[None, :]
            # sqrtsoftplus scoring
            r_scores = np.sqrt(np.log1p(np.exp(np.clip(r_logits, -30.0, 30.0))) + 1e-6)
            top_idx = np.argpartition(-r_scores, min(top_k, num_experts) - 1, axis=-1)[:, :top_k]
            top_sc = np.take_along_axis(r_scores, top_idx, axis=-1)
            top_sc = (top_sc / (np.sum(top_sc, axis=-1, keepdims=True) + 1e-12)) * np.float32(routed_scaling)

            h_w2_accum = np.zeros((inter, inter), dtype=np.float64)
            w2_sample_list: list[np.ndarray] = []
            w2_total_weight = 0.0
            exp_sens = np.zeros((num_experts, 3), dtype=np.float32)
            exp_hits = np.zeros((num_experts,), dtype=np.int64)
            ew2_col_energy = np.empty((num_experts, inter), dtype=np.float64)
            h_diag = np.maximum(np.diag(h_ffn_gram), 1e-6)

            for eid in range(num_experts):
                mask = top_idx == eid
                ew1 = src.decode_tensor_f32(f"{lp}.ffn.experts.{eid}.w1.weight")
                ew2 = src.decode_tensor_f32(f"{lp}.ffn.experts.{eid}.w2.weight")
                ew3 = src.decode_tensor_f32(f"{lp}.ffn.experts.{eid}.w3.weight")

                # Trace Hessian-weighted weight energy sensitivity
                exp_sens[eid, 0] = float(np.sum((ew1 * ew1) * h_diag[None, :], dtype=np.float64))
                exp_sens[eid, 2] = float(np.sum((ew3 * ew3) * h_diag[None, :], dtype=np.float64))
                ew2_col_energy[eid] = np.sum(ew2 * ew2, axis=0, dtype=np.float64)

                if np.any(mask):
                    tok_pos, k_pos = np.where(mask)
                    exp_hits[eid] = int(len(tok_pos))
                    xt = x_ffn[tok_pos]
                    wt = top_sc[tok_pos, k_pos][:, None]
                    h_act = np.clip(_silu_f32(xt @ ew1.T) * (xt @ ew3.T), -swiglu_limit, swiglu_limit)
                    w2_sample_list.append(h_act[: max(1, max_act_rows // 8)])
                    h_w2_accum += (h_act.astype(np.float64).T @ h_act.astype(np.float64)) * (len(tok_pos) / max(1, x_ffn.shape[0]))
                    w2_total_weight += float(len(tok_pos)) / max(1, x_ffn.shape[0])
                    out_e = (h_act @ ew2.T) * wt
                    np.add.at(ffn_out_flat, tok_pos, out_e)

            if w2_total_weight > 0.0:
                h_w2_gram = h_w2_accum / max(w2_total_weight, 1e-6)
            else:
                h_w2_gram = (sh.astype(np.float64).T @ sh.astype(np.float64)) * inv_n
            w2_diag = np.maximum(np.diag(h_w2_gram), 1e-6)
            exp_sens[:, 1] = (ew2_col_energy @ w2_diag).astype(np.float32)

            if w2_sample_list:
                x_w2_samp = np.concatenate(w2_sample_list, axis=0)[:max_act_rows].astype(np.float32)
            else:
                x_w2_samp = sh[:max_act_rows].astype(np.float32)

            h_stream = np.einsum("bsij,bsjd->bsid", mix_f, h_stream) + (
                ffn_out_flat.reshape(bsz, seqlen, hidden)[:, :, None, :] * post_fw[:, :, :, None]
            )

            layer_rec = {
                "h_ffn_in": h_ffn_gram.astype(np.float32),
                "h_w2_in": h_w2_gram.astype(np.float32),
                "x_ffn_sample": x_ffn[:max_act_rows].astype(np.float32),
                "x_w2_sample": x_w2_samp,
                "expert_sensitivity": exp_sens,
                "expert_hits": exp_hits,
                "w1_w3_layer_sensitivity": np.array([float(0.5 * (np.mean(exp_sens[:, 0]) + np.mean(exp_sens[:, 2])))], dtype=np.float32),
            }
            out_data[li] = layer_rec
            tmp_npz = cache_dir / f".layer_{li:02d}.{os.getpid()}.npz"
            with tmp_npz.open("wb") as fh:
                np.savez(fh, **layer_rec)
            os.replace(tmp_npz, cache_dir / f"layer_{li:02d}.npz")
            if num_layers > 4:
                nz_hits = int(np.sum(exp_hits > 0))
                print(
                    f"[CALIB] layer {li + 1}/{num_layers} elapsed={time.perf_counter() - t_cal0:.1f}s "
                    f"hits_nonzero={nz_hits}/{num_experts} rss={_current_rss_bytes() / GIB:.2f}GiB",
                    flush=True,
                )

    _atomic_write_json(
        manifest_path,
        {
            "corpus_sha256": corpus_sha,
            "num_layers": num_layers,
            "hidden_size": hidden,
            "moe_intermediate_size": inter,
            "num_experts": num_experts,
            "samples": int(bsz),
            "seq_len": int(seqlen),
        },
    )
    return out_data


# ---------------------------------------------------------------------------
# WI4.3 — <=205 GB / <=210 GB Global Bit-Budget Planner
# ---------------------------------------------------------------------------


@dataclass
class PlannedEntry:
    name: str
    category: str  # fragile_direct | sensitive_non_expert | routed_expert | companion_mtp | engram_ssd | vision
    format_id: str
    layout_id: str
    input_transform: str
    shape: tuple[int, ...]
    padded_k: int
    uma_bytes: int
    ssd_bytes: int = 0
    layer_idx: int = -1
    proj: str = ""
    no_t2: bool = False
    priority_score: float = 0.0
    sub_slice_count: int = 1
    target_artifact: str = "model"  # model | mtp | engram
    precision_tier: str = ""  # fragile_bf16 | sensitive_q8 | wide_mivfp4 | mivt | ssd_engram | vision_bf16


@dataclass
class BitBudgetPlan:
    tier: str
    target_resident_bytes: int
    rot_block: int
    with_mtp: bool
    with_vision: bool
    engram_format: str
    wo_a_format: str = DEFAULT_WO_A_FORMAT
    mivt_layout: str = DEFAULT_MIVT_LAYOUT
    entries: list[PlannedEntry] = field(default_factory=list)

    @property
    def total_uma_bytes(self) -> int:
        return sum(e.uma_bytes for e in self.entries)

    @property
    def model_uma_bytes(self) -> int:
        return sum(e.uma_bytes for e in self.entries if e.target_artifact == "model")

    @property
    def mtp_uma_bytes(self) -> int:
        return sum(e.uma_bytes for e in self.entries if e.target_artifact == "mtp")

    @property
    def total_ssd_bytes(self) -> int:
        return sum(e.ssd_bytes for e in self.entries)

    def breakdown_by_category(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.entries:
            out[e.category] = out.get(e.category, 0) + e.uma_bytes
        return out

    def breakdown_by_tier(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.entries:
            k = e.precision_tier or e.category
            out[k] = out.get(k, 0) + e.uma_bytes
        return out

    def routed_format_counts(self) -> dict[str, int]:
        out = {"mivt_syav_t3_v1": 0, "mivt_syav_t2p5_v1": 0, "mivt_syav_t2_v1": 0}
        for e in self.entries:
            if e.category == "routed_expert" and e.format_id in out:
                out[e.format_id] += 1
        return out

    def routed_by_proj_counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for proj in ("w1", "w2", "w3"):
            out[proj] = {"mivt_syav_t3_v1": 0, "mivt_syav_t2p5_v1": 0, "mivt_syav_t2_v1": 0}
        for e in self.entries:
            if e.category == "routed_expert" and e.proj in out and e.format_id in out[e.proj]:
                out[e.proj][e.format_id] += 1
        return out

    def pair_consistency_ok(self) -> bool:
        """Verify same-layer (w1, w3) routed experts always share identical MIVT format_id."""
        by_layer: dict[int, dict[str, str]] = {}
        for e in self.entries:
            if e.category == "routed_expert" and e.layer_idx >= 0 and e.proj in ("w1", "w3"):
                by_layer.setdefault(e.layer_idx, {})[e.proj] = e.format_id
        for _l, mp in by_layer.items():
            if "w1" in mp and "w3" in mp and mp["w1"] != mp["w3"]:
                return False
        return True


def _estimate_mivt_plane_bytes(
    shape: tuple[int, ...], format_id: str, rot_block: int
) -> tuple[int, int, int]:
    """Return (padded_k, total_aligned_plane_bytes, max_single_plane_bytes)."""
    _, w_words, _ = ma._MIVT_FORMATS[format_id]
    e_cnt = int(shape[0]) if len(shape) == 3 else 1
    n_dim = int(shape[-2])
    k_dim = int(shape[-1])
    pn = ma.align_up(n_dim, 16)
    pk = ma.align_up(k_dim, max(64, int(rot_block)))
    nt = pn // 16
    kt = pk // 16
    b_words = e_cnt * nt * kt * w_words * 4
    b_rscale = e_cnt * pn * 2
    b_isign = e_cnt * (pk // 8)
    b_osign = e_cnt * (pn // 8)
    total = (
        ma.align_up(b_words, 256)
        + ma.align_up(b_rscale, 256)
        + ma.align_up(b_isign, 256)
        + ma.align_up(b_osign, 256)
    )
    return pk, total, max(b_words, b_rscale, b_isign, b_osign)


def _estimate_mivfp4_plane_bytes(shape: tuple[int, ...]) -> tuple[int, int]:
    e_cnt = int(shape[0]) if len(shape) == 3 else 1
    n_dim = int(shape[-2])
    k_dim = int(shape[-1])
    pk = ma.align_up(k_dim, 64)
    bn = 32 if n_dim >= 65536 else 16
    pn = ma.align_up(n_dim, bn)
    b_codes = e_cnt * (pn * (pk // 2))
    b_ms = e_cnt * ((pk // 64) * pn * 4)
    return pk, ma.align_up(b_codes, 256) + ma.align_up(b_ms, 256)


def _estimate_q8_plane_bytes(shape: tuple[int, ...]) -> tuple[int, int]:
    e_cnt = int(shape[0]) if len(shape) == 3 else 1
    n_dim = int(shape[-2])
    k_dim = int(shape[-1])
    pk = ma.align_up(k_dim, 128)
    g64 = pk // 64
    b_codes = e_cnt * n_dim * pk
    b_sc = e_cnt * n_dim * g64 * 2
    b_bi = e_cnt * n_dim * g64 * 2
    return pk, ma.align_up(b_codes, 256) + ma.align_up(b_sc, 256) + ma.align_up(b_bi, 256)


def geometry_specs_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Generate exact tensor inventory descriptor matching official 1214 safetensors geometry."""
    tc = config.get("text_config", config)
    h = int(tc["hidden_size"])
    nl = int(tc["num_hidden_layers"])
    inter = int(tc["moe_intermediate_size"])
    vocab = int(tc["vocab_size"])
    qh = int(tc["num_attention_heads"])
    hd = int(tc["head_dim"])
    ql = int(tc["q_lora_rank"])
    ol = int(tc["o_lora_rank"])
    o_groups = int(tc.get("o_groups", 8))
    hc_mult = int(tc.get("hc_mult", 4))
    ne = int(tc["n_routed_experts"])
    compress_ratios = [int(v) for v in tc.get("compress_ratios", [1] * nl)]
    kv_owners = set(int(v) for v in tc.get("kv_source_layer_ids", []))
    idx_owners = set(int(v) for v in tc.get("index_source_layer_ids", []))
    idx_heads = int(tc.get("index_n_heads", 32))
    idx_dim = int(tc.get("index_head_dim", 128))
    engram_layers = tuple(int(v) for v in tc.get("engram_layer_ids", []))
    engram_counts = tuple(int(v) for v in tc.get("engram_num_embeddings", []))
    eng_ngram = int(tc.get("engram_max_ngram_size", 4))
    eng_heads = int(tc.get("engram_n_heads", 8))
    eng_hd = int(tc.get("engram_head_dim", 256))
    eng_hash_cols = max(1, (eng_ngram - 1) * eng_heads)
    n_mtp = int(tc.get("num_nextn_predict_layers", 0))
    n_mtp_exp = int(tc.get("dspark_n_routed_experts", tc.get("mtp_n_routed_experts", max(1, min(128, ne)))))
    n_mtp_inter = int(tc.get("mtp_moe_intermediate_size", inter))
    dspark_targets = tuple(tc.get("dspark_target_layer_ids", [nl - 3, nl - 2, nl - 1]))
    markov_rank = int(tc.get("dspark_markov_rank", 256))
    has_vision = "vision_config" in config and config["vision_config"] is not None

    wo_in_per_group = (qh * hd) // max(1, o_groups)
    wo_mid = o_groups * ol
    hc_mix_dim = (2 + hc_mult) * hc_mult

    specs: list[dict[str, Any]] = [
        {"name": "embed", "shape": (vocab, h), "dtype": "BF16"},
        {"name": "head", "shape": (vocab, h), "dtype": "BF16"},
        {"name": "norm.weight", "shape": (h,), "dtype": "BF16"},
    ]
    for l in range(nl):
        lp = f"layers.{l}"
        specs.extend(
            [
                {"name": f"{lp}.attn_norm.weight", "shape": (h,), "dtype": "BF16"},
                {"name": f"{lp}.ffn_norm.weight", "shape": (h,), "dtype": "BF16"},
                {"name": f"{lp}.hc_attn_base", "shape": (hc_mix_dim,), "dtype": "F32"},
                {"name": f"{lp}.hc_attn_fn", "shape": (hc_mix_dim, h * hc_mult), "dtype": "F32"},
                {"name": f"{lp}.hc_attn_scale", "shape": (3,), "dtype": "F32"},
                {"name": f"{lp}.hc_ffn_base", "shape": (hc_mix_dim,), "dtype": "F32"},
                {"name": f"{lp}.hc_ffn_fn", "shape": (hc_mix_dim, h * hc_mult), "dtype": "F32"},
                {"name": f"{lp}.hc_ffn_scale", "shape": (3,), "dtype": "F32"},
                {"name": f"{lp}.attn.wq_a", "shape": (ql, h), "dtype": "FP8"},
                {"name": f"{lp}.attn.q_norm.weight", "shape": (ql,), "dtype": "BF16"},
                {"name": f"{lp}.attn.wq_b", "shape": (qh * hd, ql), "dtype": "FP8"},
                {"name": f"{lp}.attn.wkv", "shape": (hd, h), "dtype": "FP8"},
                {"name": f"{lp}.attn.kv_norm.weight", "shape": (hd,), "dtype": "BF16"},
                {"name": f"{lp}.attn.wo_a", "shape": (wo_mid, wo_in_per_group), "dtype": "FP8"},
                {"name": f"{lp}.attn.wo_b", "shape": (h, wo_mid), "dtype": "FP8"},
                {"name": f"{lp}.attn.attn_sink", "shape": (qh,), "dtype": "F32"},
            ]
        )
        if not kv_owners or l in kv_owners:
            specs.append({"name": f"{lp}.attn.compressor.norm.weight", "shape": (hd,), "dtype": "BF16"})
            specs.append({"name": f"{lp}.attn.compressor.wkv", "shape": (hd, h), "dtype": "BF16"})
            if l < len(compress_ratios) and compress_ratios[l] > 1:
                specs.append({"name": f"{lp}.attn.compressor.wgate", "shape": (hd, h), "dtype": "BF16"})
        if l in idx_owners:
            specs.append({"name": f"{lp}.attn.indexer.weights_proj", "shape": (idx_heads, h), "dtype": "BF16"})
            specs.append({"name": f"{lp}.attn.indexer.wq_b", "shape": (idx_heads * idx_dim, ql), "dtype": "FP8"})
            if not kv_owners or l in kv_owners:
                specs.append({"name": f"{lp}.attn.indexer.wk", "shape": (idx_dim, hd), "dtype": "BF16"})
                specs.append({"name": f"{lp}.attn.indexer.k_norm.weight", "shape": (idx_dim,), "dtype": "BF16"})
        if l in engram_layers:
            ei = engram_layers.index(l)
            n_emb = engram_counts[ei] if ei < len(engram_counts) else 512
            specs.extend(
                [
                    {"name": f"{lp}.engram.embed", "shape": (n_emb, eng_hd), "dtype": "ENGRAM_FP8"},
                    {"name": f"{lp}.engram.wkv", "shape": ((hc_mult + 1) * h, eng_hash_cols * eng_hd), "dtype": "FP8"},
                    {"name": f"{lp}.engram.q_weight", "shape": (hc_mult, h), "dtype": "BF16"},
                    {"name": f"{lp}.engram.k_weight", "shape": (hc_mult, h), "dtype": "BF16"},
                ]
            )
        specs.extend(
            [
                {"name": f"{lp}.ffn.gate", "shape": (ne, h), "dtype": "BF16"},
                {"name": f"{lp}.ffn.gate.bias", "shape": (ne,), "dtype": "F32"},
                {"name": f"{lp}.ffn.gate.bias_vl", "shape": (ne,), "dtype": "F32"},
                {"name": f"{lp}.ffn.shared_experts.w1", "shape": (inter, h), "dtype": "FP8"},
                {"name": f"{lp}.ffn.shared_experts.w2", "shape": (h, inter), "dtype": "FP8"},
                {"name": f"{lp}.ffn.shared_experts.w3", "shape": (inter, h), "dtype": "FP8"},
                {"name": f"{lp}.ffn.experts.w1", "shape": (ne, inter, h), "dtype": "FP4", "layer": l, "proj": "w1"},
                {"name": f"{lp}.ffn.experts.w2", "shape": (ne, h, inter), "dtype": "FP4", "layer": l, "proj": "w2"},
                {"name": f"{lp}.ffn.experts.w3", "shape": (ne, inter, h), "dtype": "FP4", "layer": l, "proj": "w3"},
            ]
        )

    for m in range(n_mtp):
        mp = f"mtp.{m}"
        if m == 0:
            specs.extend(
                [
                    {"name": f"{mp}.main_proj", "shape": (h, h * max(1, len(dspark_targets))), "dtype": "FP8"},
                    {"name": f"{mp}.main_norm.weight", "shape": (h,), "dtype": "BF16"},
                ]
            )
        specs.extend(
            [
                {"name": f"{mp}.attn_norm.weight", "shape": (h,), "dtype": "BF16"},
                {"name": f"{mp}.ffn_norm.weight", "shape": (h,), "dtype": "BF16"},
                {"name": f"{mp}.hc_attn_base", "shape": (hc_mix_dim,), "dtype": "F32"},
                {"name": f"{mp}.hc_attn_fn", "shape": (hc_mix_dim, h * hc_mult), "dtype": "F32"},
                {"name": f"{mp}.hc_attn_scale", "shape": (3,), "dtype": "F32"},
                {"name": f"{mp}.hc_ffn_base", "shape": (hc_mix_dim,), "dtype": "F32"},
                {"name": f"{mp}.hc_ffn_fn", "shape": (hc_mix_dim, h * hc_mult), "dtype": "F32"},
                {"name": f"{mp}.hc_ffn_scale", "shape": (3,), "dtype": "F32"},
                {"name": f"{mp}.attn.wq_a", "shape": (ql, h), "dtype": "FP8"},
                {"name": f"{mp}.attn.q_norm.weight", "shape": (ql,), "dtype": "BF16"},
                {"name": f"{mp}.attn.wq_b", "shape": (qh * hd, ql), "dtype": "FP8"},
                {"name": f"{mp}.attn.wkv", "shape": (hd, h), "dtype": "FP8"},
                {"name": f"{mp}.attn.kv_norm.weight", "shape": (hd,), "dtype": "BF16"},
                {"name": f"{mp}.attn.wo_a", "shape": (wo_mid, wo_in_per_group), "dtype": "FP8"},
                {"name": f"{mp}.attn.wo_b", "shape": (h, wo_mid), "dtype": "FP8"},
                {"name": f"{mp}.attn.attn_sink", "shape": (qh,), "dtype": "F32"},
                {"name": f"{mp}.ffn.gate", "shape": (n_mtp_exp, h), "dtype": "BF16"},
                {"name": f"{mp}.ffn.gate.bias", "shape": (n_mtp_exp,), "dtype": "F32"},
                {"name": f"{mp}.ffn.gate.bias_vl", "shape": (n_mtp_exp,), "dtype": "F32"},
                {"name": f"{mp}.ffn.shared_experts.w1", "shape": (n_mtp_inter, h), "dtype": "FP8"},
                {"name": f"{mp}.ffn.shared_experts.w2", "shape": (h, n_mtp_inter), "dtype": "FP8"},
                {"name": f"{mp}.ffn.shared_experts.w3", "shape": (n_mtp_inter, h), "dtype": "FP8"},
                {"name": f"{mp}.ffn.experts.w1", "shape": (n_mtp_exp, n_mtp_inter, h), "dtype": "FP4"},
                {"name": f"{mp}.ffn.experts.w2", "shape": (n_mtp_exp, h, n_mtp_inter), "dtype": "FP4"},
                {"name": f"{mp}.ffn.experts.w3", "shape": (n_mtp_exp, n_mtp_inter, h), "dtype": "FP4"},
            ]
        )
        if m == n_mtp - 1:
            specs.extend(
                [
                    {"name": f"{mp}.norm.weight", "shape": (h,), "dtype": "BF16"},
                    {"name": f"{mp}.confidence_head.proj.weight", "shape": (1, h + markov_rank), "dtype": "BF16"},
                    {"name": f"{mp}.markov_head.embed", "shape": (vocab, markov_rank), "dtype": "BF16"},
                    {"name": f"{mp}.markov_head.head", "shape": (vocab, markov_rank), "dtype": "BF16"},
                ]
            )
    if has_vision:
        specs.append({"name": "vision.packed_weights", "shape": (279_500_000,), "dtype": "BF16"})

    return {"text_config": tc, "objects": specs}


def _group_source_objects(src: StreamingDeepSeekV41Source) -> dict[str, Any]:
    """Build object descriptor list from a real StreamingDeepSeekV41Source."""
    tc = src.text_cfg
    specs: list[dict[str, Any]] = []
    seen_experts: set[tuple[str, int, str]] = set()
    expert_counts: dict[tuple[str, int, str], int] = {}
    expert_shape: dict[tuple[str, int, str], tuple[int, int]] = {}
    vision_elems = 0

    for name, info in sorted(src.source.tensors.items()):
        if name.endswith(".scale") or name.endswith(".weight_scale") or name.endswith(".weight_scale_inv"):
            continue
        m_exp = _LAYER_EXPERT_W_RE.match(name)
        m_mtp = _MTP_EXPERT_W_RE.match(name)
        if m_exp is not None:
            l_idx, e_idx, proj = int(m_exp.group(1)), int(m_exp.group(2)), m_exp.group(3)
            key = ("layers", l_idx, proj)
            expert_counts[key] = max(expert_counts.get(key, 0), e_idx + 1)
            if key not in expert_shape:
                k_dim = info.shape[-1] * 2 if info.dtype == "I8" else info.shape[-1]
                expert_shape[key] = (int(info.shape[0]), int(k_dim))
            seen_experts.add(key)
            continue
        if m_mtp is not None:
            m_idx, e_idx, proj = int(m_mtp.group(1)), int(m_mtp.group(2)), m_mtp.group(3)
            key = ("mtp", m_idx, proj)
            expert_counts[key] = max(expert_counts.get(key, 0), e_idx + 1)
            if key not in expert_shape:
                k_dim = info.shape[-1] * 2 if info.dtype == "I8" else info.shape[-1]
                expert_shape[key] = (int(info.shape[0]), int(k_dim))
            seen_experts.add(key)
            continue
        if (
            name.startswith("vision.")
            or name.startswith("aligner.")
            or name in ("image_start", "image_end", "image_newline")
        ):
            vision_elems += ma.product(info.shape)
            continue

        # Canonicalize module name matching Stage 1/2/3 artifact loader contract
        if name in ("embed.weight", "head.weight") or name.endswith(
            (
                ".wq_a.weight",
                ".wq_b.weight",
                ".wkv.weight",
                ".wo_a.weight",
                ".wo_b.weight",
                ".wgate.weight",
                ".weights_proj.weight",
                ".wk.weight",
                ".shared_experts.w1.weight",
                ".shared_experts.w2.weight",
                ".shared_experts.w3.weight",
                ".engram.wkv.weight",
                ".engram.embed.weight",
                ".main_proj.weight",
                ".ffn.gate.weight",
                ".markov_head.embed.weight",
                ".markov_head.head.weight",
            )
        ):
            canon = name[:-7]
        else:
            canon = name
        dt_tag = "ENGRAM_FP8" if canon.endswith(".engram.embed") else info.dtype
        specs.append({"name": canon, "source_name": name, "shape": tuple(int(v) for v in info.shape), "dtype": dt_tag})

    for kind, idx, proj in sorted(seen_experts):
        cnt = expert_counts[(kind, idx, proj)]
        n_d, k_d = expert_shape[(kind, idx, proj)]
        obj_name = f"{kind}.{idx}.ffn.experts.{proj}"
        rec: dict[str, Any] = {
            "name": obj_name,
            "shape": (cnt, n_d, k_d),
            "dtype": "FP4",
            "proj": proj,
        }
        if kind == "layers":
            rec["layer"] = idx
        specs.append(rec)
    if vision_elems > 0:
        specs.append({"name": "vision.packed_weights", "shape": (vision_elems,), "dtype": "BF16"})
    return {"text_config": tc, "objects": specs}


def _classify_non_expert_entry(
    name: str, shape: tuple[int, ...], dtype: str, wo_a_format: str
) -> tuple[str, str, str, int, int, str]:
    """Return (format_id, layout_id, input_transform, padded_k, uma_bytes, precision_tier) for 4-tier non-expert policy."""
    # Tier 1: Fragile native BF16/F32 tensors
    if (
        any(sub in name for sub in _FRAGILE_SUBSTRS)
        or len(shape) == 1
        or name == "norm.weight"
        or ".ffn.gate" in name
    ):
        fmt = "direct_f32_v1" if dtype == "F32" else "direct_bf16_v1"
        elem_b = 4 if dtype == "F32" else 2
        return fmt, "contiguous_le_v1", "none", 0, ma.align_up(ma.product(shape) * elem_b, 256), "fragile_bf16"

    # Tier 2 / Optional Tier 3 for attn.wo_a (no longer misclassified as fragile BF16)
    can_q = len(shape) == 2 and (shape[1] % 64) == 0 and shape[0] >= 16
    if ".attn.wo_a" in name and can_q:
        if wo_a_format == "mivfp4":
            pk, uma_b = _estimate_mivfp4_plane_bytes(shape)
            return "mivfp4_gauss_g64_s16_v1", "mivfp4_nax_lane_g64_v2", "fwht64", pk, uma_b, "wide_mivfp4"
        pk, uma_b = _estimate_q8_plane_bytes(shape)
        return "oq_affine_q8_g64_bf16_v1", "oq_rowsplit_k128_v1", "none", pk, uma_b, "sensitive_q8"

    # Tier 2: Lossless Q8 (embed, head, wq_a, wkv, engram.wkv, indexer.wq_b, markov_head)
    is_q8_target = (
        name in ("embed", "head")
        or name.endswith((".attn.wq_a", ".attn.wkv", ".engram.wkv", ".attn.indexer.wq_b", ".markov_head.embed", ".markov_head.head"))
    )
    if is_q8_target and can_q:
        pk, uma_b = _estimate_q8_plane_bytes(shape)
        return "oq_affine_q8_g64_bf16_v1", "oq_rowsplit_k128_v1", "none", pk, uma_b, "sensitive_q8"

    # Tier 3: Wide dense matrices -> MIVFP4e (fwht64) for 174.9 TF w4a8_nax
    if can_q:
        pk, uma_b = _estimate_mivfp4_plane_bytes(shape)
        return "mivfp4_gauss_g64_s16_v1", "mivfp4_nax_lane_g64_v2", "fwht64", pk, uma_b, "wide_mivfp4"

    fmt = "direct_f32_v1" if dtype == "F32" else "direct_bf16_v1"
    elem_b = 4 if dtype == "F32" else 2
    return fmt, "contiguous_le_v1", "none", 0, ma.align_up(ma.product(shape) * elem_b, 256), "fragile_bf16"


def plan_mivt_bit_budget(
    config_or_source: dict[str, Any] | StreamingDeepSeekV41Source,
    *,
    tier: str = "A",
    target_resident_gb: float | None = None,
    rot_block: int = DEFAULT_ROT_BLOCK,
    wo_a_format: str = DEFAULT_WO_A_FORMAT,
    mivt_layout: str = DEFAULT_MIVT_LAYOUT,
    with_mtp: bool = True,
    with_vision: bool = False,
    engram_format: str = "fp8",
    calibration: dict[int, dict[str, np.ndarray]] | None = None,
) -> BitBudgetPlan:
    """Global bit-budget planner targeting <=205 GB (Tier A) / <=210 GB (Tier B/C) with paired (w1, w3) lock."""
    if wo_a_format not in ("q8", "mivfp4"):
        raise ValueError(f"wo_a_format must be 'q8' or 'mivfp4', got {wo_a_format!r}")
    tier_u = tier.upper()
    if tier_u == "C":
        with_mtp = False
    if target_resident_gb is None:
        target_gb = 205.0 if tier_u == "A" else 210.0
    else:
        target_gb = float(target_resident_gb)
    target_bytes = int(round(target_gb * float(GB)))

    if isinstance(config_or_source, StreamingDeepSeekV41Source):
        inv = _group_source_objects(config_or_source)
    elif "objects" in config_or_source:
        inv = config_or_source
    else:
        inv = geometry_specs_from_config(config_or_source)

    tc = inv["text_config"]
    num_layers = int(tc.get("num_hidden_layers", 40))
    entries: list[PlannedEntry] = []
    routed_indices: list[int] = []

    for rec in inv["objects"]:
        name = str(rec["name"])
        shape = tuple(int(v) for v in rec["shape"])
        dtype = str(rec.get("dtype", "BF16"))

        if name == "vision.packed_weights":
            if not with_vision:
                continue
            n_bytes = ma.product(shape) * 2
            entries.append(
                PlannedEntry(
                    name=name,
                    category="vision",
                    format_id="direct_bf16_v1",
                    layout_id="contiguous_le_v1",
                    input_transform="none",
                    shape=shape,
                    padded_k=0,
                    uma_bytes=n_bytes,
                    target_artifact="model",
                    precision_tier="vision_bf16",
                )
            )
            continue

        if name.startswith("mtp."):
            if not with_mtp:
                continue
            if ".ffn.experts." in name:
                pk, uma_b, max_p = _estimate_mivt_plane_bytes(shape, "mivt_syav_t3_v1", rot_block)
                sub_cnt = max(1, (max_p + int(1.5 * GIB) - 1) // int(1.5 * GIB))
                entries.append(
                    PlannedEntry(
                        name=name,
                        category="companion_mtp",
                        format_id="mivt_syav_t3_v1",
                        layout_id=mivt_layout,
                        input_transform=f"rht{rot_block}",
                        shape=shape,
                        padded_k=pk,
                        uma_bytes=uma_b,
                        sub_slice_count=sub_cnt,
                        target_artifact="mtp",
                        precision_tier="mivt",
                    )
                )
            else:
                fmt, lay, tfm, pk, uma_b, ptier = _classify_non_expert_entry(name, shape, dtype, wo_a_format)
                entries.append(
                    PlannedEntry(
                        name=name,
                        category="companion_mtp",
                        format_id=fmt,
                        layout_id=lay,
                        input_transform=tfm,
                        shape=shape,
                        padded_k=pk,
                        uma_bytes=uma_b,
                        target_artifact="mtp",
                        precision_tier=ptier,
                    )
                )
            continue

        if name.endswith(".engram.embed"):
            rows, dim = shape[0], shape[1]
            row_b = (dim + dim // 32) if engram_format == "fp8" else (dim // 2 + dim // 4 + (dim // 64) * 4)
            fmt = "engram_fp8_e4m3_ue8m0_row_v1" if engram_format == "fp8" else "engram_affine_q6_g64_row_v1"
            entries.append(
                PlannedEntry(
                    name=name,
                    category="engram_ssd",
                    format_id=fmt,
                    layout_id="engram_row_interleaved_v1",
                    input_transform="none",
                    shape=shape,
                    padded_k=dim,
                    uma_bytes=0,
                    ssd_bytes=rows * row_b,
                    target_artifact="engram",
                    precision_tier="ssd_engram",
                )
            )
            continue

        if ".ffn.experts." in name and len(shape) == 3:
            l_idx = int(rec.get("layer", -1))
            proj = str(rec.get("proj", name.rsplit(".", 1)[-1]))
            p_idx = {"w1": 0, "w2": 1, "w3": 2}.get(proj, 0)
            sens = 1.0
            if calibration is not None and l_idx in calibration and "expert_sensitivity" in calibration[l_idx]:
                sens = float(np.mean(calibration[l_idx]["expert_sensitivity"][:, p_idx]))
            edge_bonus = 2.5 if (l_idx < 4 or l_idx >= num_layers - 4) else (1.4 if l_idx < 8 else 1.0)
            proj_bonus = 1.25 if proj == "w2" else 1.0
            score = sens * edge_bonus * proj_bonus

            fmt_init = "mivt_syav_t2p5_v1"
            pk, uma_b, max_p = _estimate_mivt_plane_bytes(shape, fmt_init, rot_block)
            sub_cnt = max(1, (max_p + int(1.5 * GIB) - 1) // int(1.5 * GIB))
            routed_indices.append(len(entries))
            entries.append(
                PlannedEntry(
                    name=name,
                    category="routed_expert",
                    format_id=fmt_init,
                    layout_id=mivt_layout,
                    input_transform=f"rht{rot_block}",
                    shape=shape,
                    padded_k=pk,
                    uma_bytes=uma_b,
                    layer_idx=l_idx,
                    proj=proj,
                    no_t2=(l_idx < 4 or l_idx >= num_layers - 4),
                    priority_score=score,
                    sub_slice_count=sub_cnt,
                    target_artifact="model",
                    precision_tier="mivt",
                )
            )
            continue

        fmt, lay, tfm, pk, uma_b, ptier = _classify_non_expert_entry(name, shape, dtype, wo_a_format)
        cat = "fragile_direct" if ptier == "fragile_bf16" else "sensitive_non_expert"
        entries.append(
            PlannedEntry(
                name=name,
                category=cat,
                format_id=fmt,
                layout_id=lay,
                input_transform=tfm,
                shape=shape,
                padded_k=pk,
                uma_bytes=uma_b,
                target_artifact="model",
                precision_tier=ptier,
            )
        )

    # Pair (w1, w3) within each layer while keeping w2 independent (prioritized first for t3).
    if routed_indices:
        units_map: dict[tuple[int, str], list[int]] = {}
        for idx in routed_indices:
            e = entries[idx]
            grp = "w2" if e.proj == "w2" else "w1_w3"
            units_map.setdefault((e.layer_idx, grp), []).append(idx)

        units: list[dict[str, Any]] = []
        for (l_idx, grp), idxs in sorted(units_map.items()):
            unit_score = sum(entries[i].priority_score for i in idxs) / len(idxs)
            unit_no_t2 = any(entries[i].no_t2 for i in idxs)
            units.append(
                {
                    "layer_idx": l_idx,
                    "group": grp,
                    "is_w2": grp == "w2",
                    "indices": idxs,
                    "score": unit_score,
                    "no_t2": unit_no_t2,
                }
            )

        # Protect Top-10% highest-sensitivity units (no_t2=True, propagated to all entries in unit).
        sorted_units = sorted(units, key=lambda u: u["score"], reverse=True)
        top_keep = max(1, int(math.ceil(0.10 * len(sorted_units))))
        for u in sorted_units[:top_keep]:
            u["no_t2"] = True
            for i in u["indices"]:
                entries[i].no_t2 = True

        total_uma = sum(e.uma_bytes for e in entries)

        # Phase 1: If over budget even at all-t2p5, downgrade lowest-priority unprotected units -> t2 atomically.
        if total_uma > target_bytes:
            downgradable = [u for u in units if not u["no_t2"]]
            downgradable.sort(key=lambda u: (u["score"], -u["layer_idx"], 0 if not u["is_w2"] else 1))
            for u in downgradable:
                if total_uma <= target_bytes:
                    break
                for idx in u["indices"]:
                    e = entries[idx]
                    pk2, b2, max_p2 = _estimate_mivt_plane_bytes(e.shape, "mivt_syav_t2_v1", rot_block)
                    total_uma -= e.uma_bytes - b2
                    e.format_id = "mivt_syav_t2_v1"
                    e.padded_k = pk2
                    e.uma_bytes = b2
                    e.sub_slice_count = max(1, (max_p2 + int(1.5 * GIB) - 1) // int(1.5 * GIB))

        if total_uma > target_bytes:
            raise ValueError(
                f"target_resident_gb={target_gb:.3f} GB infeasible even after unprotected t2 downgrade: "
                f"minimum_resident={total_uma / GB:.3f} GB"
            )

        # Phase 2: Upgrade units t2p5 -> t3 atomically within remaining headroom (w2 prioritized first!).
        upgradable = sorted(
            units,
            key=lambda u: (1 if u["is_w2"] else 0, 1 if u["no_t2"] else 0, u["score"]),
            reverse=True,
        )
        for u in upgradable:
            if not all(entries[i].format_id == "mivt_syav_t2p5_v1" for i in u["indices"]):
                continue
            updates = []
            delta = 0
            for idx in u["indices"]:
                e = entries[idx]
                pk3, b3, max_p3 = _estimate_mivt_plane_bytes(e.shape, "mivt_syav_t3_v1", rot_block)
                delta += b3 - e.uma_bytes
                updates.append((idx, pk3, b3, max_p3))
            if total_uma + delta <= target_bytes:
                total_uma += delta
                for idx, pk3, b3, max_p3 in updates:
                    e = entries[idx]
                    e.format_id = "mivt_syav_t3_v1"
                    e.padded_k = pk3
                    e.uma_bytes = b3
                    e.sub_slice_count = max(1, (max_p3 + int(1.5 * GIB) - 1) // int(1.5 * GIB))

    plan = BitBudgetPlan(
        tier=tier_u,
        target_resident_bytes=target_bytes,
        rot_block=rot_block,
        with_mtp=with_mtp,
        with_vision=with_vision,
        engram_format=engram_format,
        wo_a_format=wo_a_format,
        mivt_layout=mivt_layout,
        entries=entries,
    )
    if not plan.pair_consistency_ok():
        raise AssertionError("Paired (w1, w3) precision invariant violated in BitBudgetPlan")
    return plan


# ---------------------------------------------------------------------------
# WI4.4 — Dual Hadamard + Block LDLQ + Metal GPU Tile Viterbi + Sim-A8 Refit
# ---------------------------------------------------------------------------


def _search_tiles_dispatch(
    tile_targets: np.ndarray,
    tile_rscales: np.ndarray,
    format_id: str,
    col_weights: np.ndarray | None,
    encoder: mt.MetalTrellisEncoder | None,
) -> tuple[np.ndarray, np.ndarray]:
    if encoder is not None:
        words, recon, _, _ = encoder.search_tiles(
            tile_targets, tile_rscales, format_id, col_weights, return_recon=True
        )
        assert recon is not None
        return words, recon
    words, recon, _, _ = mt.viterbi_search_tiles_cpu(
        tile_targets, tile_rscales, format_id, col_weights
    )
    return words, recon


def _refit_rscale_expert(
    w_rot_2d: np.ndarray,
    words_u32: np.ndarray,
    rscale_init_f16: np.ndarray,
    format_id: str,
    h_rot: np.ndarray | None,
    x_rot_sample: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-loop FP16 per-row rscale refit (exact Gram h_rot > large >=512-row Sim-A8 > L2)."""
    _, _, unit_val = ma._MIVT_FORMATS[format_id]
    pn, pk = int(w_rot_2d.shape[0]), int(w_rot_2d.shape[1])
    tiles_u8 = ma.decode_syav_tile_u8(words_u32, format_id).astype(np.float32)
    q_unit = (
        np.float32(unit_val)
        * (tiles_u8.transpose(0, 2, 1, 3).reshape(pn, pk) - np.float32(ma._MIVT_SYAV_CENTRE))
    )
    rs_old = rscale_init_f16.astype(np.float32)

    if h_rot is not None:
        qh = (q_unit.astype(np.float64) @ h_rot).astype(np.float64)
        num = np.sum(w_rot_2d.astype(np.float64) * qh, axis=1)
        den = np.sum(q_unit.astype(np.float64) * qh, axis=1)
    elif x_rot_sample is not None and x_rot_sample.shape[0] >= 512:
        x_f32 = np.zeros((x_rot_sample.shape[0], pk), dtype=np.float32)
        c_copy = min(pk, x_rot_sample.shape[1])
        x_f32[:, :c_copy] = x_rot_sample[:, :c_copy]
        x_a8 = _simulate_apple10_a8_group(x_f32, 64)
        yw = (x_f32 @ w_rot_2d.T).astype(np.float64)  # [S, pn]
        yq = (x_a8 @ q_unit.T).astype(np.float64)    # [S, pn]
        num = np.sum(yw * yq, axis=0)
        den = np.sum(yq * yq, axis=0)
    else:
        num = np.sum(w_rot_2d.astype(np.float64) * q_unit.astype(np.float64), axis=1)
        den = np.sum(q_unit.astype(np.float64) * q_unit.astype(np.float64), axis=1)

    r_new = np.where((rs_old > 0.0) & (den > 1e-18), num / np.maximum(den, 1e-18), rs_old)
    r_new = np.where(rs_old > 0.0, np.clip(r_new, 0.5 * rs_old, 2.0 * rs_old), 0.0)
    r_f16 = np.asarray(r_new, dtype="<f2")
    q_final = (r_f16.astype(np.float32)[:, None] * q_unit).astype(np.float32)
    return r_f16, q_final


def _build_u_tails(
    u_mat: list[list[np.ndarray | None]] | None, kt: int
) -> list[np.ndarray | None] | None:
    if u_mat is None:
        return None
    tails: list[np.ndarray | None] = [None] * kt
    for bb in range(kt - 1):
        blocks = [
            u_mat[bb][kk] if u_mat[bb][kk] is not None else np.zeros((16, 16), dtype=np.float32)
            for kk in range(bb + 1, kt)
        ]
        tails[bb] = np.ascontiguousarray(np.hstack(blocks), dtype=np.float32)
    return tails


def _quantize_mivt_chunk(
    arr_chunk: np.ndarray,
    e_offset: int,
    *,
    format_id: str,
    rot_block: int,
    pn: int,
    pk: int,
    encoder: mt.MetalTrellisEncoder | None,
    shared_isign: tuple[np.ndarray, np.ndarray] | None,
    h_in: np.ndarray | None,
    h_rot_shared: np.ndarray | None,
    h_rot_shared_f32: np.ndarray | None,
    colw_list: list[np.ndarray] | None,
    u_tails: list[np.ndarray | None] | None,
    x_sample: np.ndarray | None,
    x_rot_shared: np.ndarray | None,
    seed_prefix: str,
    ldlq_damp_ratio: float = 0.05,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
    float,
    float,
    float,
]:
    cnt, n_dim, k_dim = int(arr_chunk.shape[0]), int(arr_chunk.shape[1]), int(arr_chunk.shape[2])
    nt, kt = pn // 16, pk // 16
    _, w_words, _ = ma._MIVT_FORMATS[format_id]

    isign_bits = np.empty((cnt, pk // 8), dtype=np.uint8)
    isign_f32 = np.empty((cnt, pk), dtype=np.float32)
    osign_bits = np.empty((cnt, pn // 8), dtype=np.uint8)
    osign_f32 = np.empty((cnt, pn), dtype=np.float32)
    for i in range(cnt):
        eg = e_offset + i
        if shared_isign is not None:
            isign_bits[i], isign_f32[i] = shared_isign[0], shared_isign[1]
        else:
            isign_bits[i], isign_f32[i] = generate_mivt_signs(f"{seed_prefix}.e{eg}.isign", pk)
        osign_bits[i], osign_f32[i] = generate_mivt_signs(f"{seed_prefix}.e{eg}.osign", pn)

    w_rot_c = forward_dual_rotate_f32(
        arr_chunk, isign_f32, osign_f32, rot_block, padded_n=pn, padded_k=pk
    )
    w_cur = w_rot_c.copy()
    rms = np.sqrt(np.mean(w_rot_c * w_rot_c, axis=2))
    rscale_f16 = np.where(rms > 1e-8, rms, 0.0).astype("<f2")
    rscale_f32 = rscale_f16.astype(np.float32)

    words_c = np.empty((cnt, nt, kt, w_words), dtype=np.uint32)
    rscale_tile = rscale_f32.reshape(cnt * nt, 16)
    has_prop = (u_tails is not None) and any(t is not None for t in u_tails)

    if (h_in is None or shared_isign is not None) and not has_prop:
        # Pure Viterbi fast path: batch all independent tiles together in large GPU dispatches
        blocks_5d = np.ascontiguousarray(
            w_cur.reshape(cnt, nt, 16, kt, 16).transpose(0, 1, 3, 2, 4), dtype=np.float32
        )
        total_tiles = cnt * nt * kt
        flat_targets = blocks_5d.reshape(total_tiles, 16, 16)
        flat_rscales = np.ascontiguousarray(
            np.broadcast_to(rscale_f32.reshape(cnt, nt, 1, 16), (cnt, nt, kt, 16)),
            dtype=np.float32,
        ).reshape(total_tiles, 16)
        words_flat = np.empty((total_tiles, w_words), dtype=np.uint32)
        max_batch_tiles = 65536
        for t0 in range(0, total_tiles, max_batch_tiles):
            t1 = min(total_tiles, t0 + max_batch_tiles)
            b_words, _ = _search_tiles_dispatch(
                flat_targets[t0:t1],
                flat_rscales[t0:t1],
                format_id,
                None,
                encoder,
            )
            words_flat[t0:t1] = b_words
        words_c = words_flat.reshape(cnt, nt, kt, w_words).copy()
    elif h_in is None or shared_isign is not None:
        w_cur2d = w_cur.reshape(cnt * pn, pk)
        for b in range(kt):
            blk_targets = np.ascontiguousarray(
                w_cur[:, :, b * 16 : (b + 1) * 16].reshape(cnt, nt, 16, 16)
            )
            cw = colw_list[b] if colw_list is not None else None
            b_words, b_recon = _search_tiles_dispatch(
                blk_targets.reshape(cnt * nt, 16, 16),
                rscale_tile,
                format_id,
                cw,
                encoder,
            )
            words_c[:, :, b, :] = b_words.reshape(cnt, nt, w_words)
            if u_tails is not None and b + 1 < kt and u_tails[b] is not None:
                err_b = (blk_targets.reshape(cnt * pn, 16) - b_recon.reshape(cnt * pn, 16)).astype(
                    np.float32, copy=False
                )
                np.add(
                    w_cur2d[:, (b + 1) * 16 :],
                    err_b @ u_tails[b],
                    out=w_cur2d[:, (b + 1) * 16 :],
                )
    else:
        for i in range(cnt):
            h_rot_e = rotate_input_gram_f32(h_in, isign_f32[i], rot_block, pk)
            cw_e, u_e = compute_block_udl(h_rot_e, damp_ratio=ldlq_damp_ratio)
            u_tails_e = _build_u_tails(u_e, kt)
            rs_e = rscale_f32[i].reshape(nt, 16)
            w_cur_e2d = w_cur[i]
            if u_tails_e is None or not any(t is not None for t in u_tails_e):
                blocks_5d_e = np.ascontiguousarray(
                    w_cur[i].reshape(nt, 16, kt, 16).transpose(0, 2, 1, 3), dtype=np.float32
                )
                total_e = nt * kt
                flat_rs_e = np.ascontiguousarray(
                    np.broadcast_to(rs_e[:, None, :], (nt, kt, 16)), dtype=np.float32
                ).reshape(total_e, 16)
                b_w, _ = _search_tiles_dispatch(
                    blocks_5d_e.reshape(total_e, 16, 16), flat_rs_e, format_id, None, encoder
                )
                words_c[i] = b_w.reshape(nt, kt, w_words)
            else:
                for b in range(kt):
                    blk_t = np.ascontiguousarray(w_cur[i, :, b * 16 : (b + 1) * 16].reshape(nt, 16, 16))
                    b_w, b_r = _search_tiles_dispatch(blk_t, rs_e, format_id, cw_e[b], encoder)
                    words_c[i, :, b, :] = b_w
                    if u_tails_e is not None and b + 1 < kt and u_tails_e[b] is not None:
                        err_b = (blk_t.reshape(pn, 16) - b_r.reshape(pn, 16)).astype(np.float32, copy=False)
                        np.add(
                            w_cur_e2d[:, (b + 1) * 16 :],
                            err_b @ u_tails_e[b],
                            out=w_cur_e2d[:, (b + 1) * 16 :],
                        )
    del w_cur

    final_rscale_f16 = np.empty((cnt, pn), dtype="<f2")
    sse_unw = 0.0
    sig_unw = 0.0
    sse_hess = 0.0
    sig_hess = 0.0
    cos_sum = 0.0
    exact_ortho = (pn == n_dim) and (pk == k_dim)
    for i in range(cnt):
        h_rot_e = h_rot_shared
        x_rot_e = x_rot_shared
        if h_in is not None and h_rot_e is None:
            h_rot_e = rotate_input_gram_f32(h_in, isign_f32[i], rot_block, pk)
        if x_sample is not None and x_rot_e is None and x_sample.shape[0] > 0:
            xs = np.zeros((x_sample.shape[0], pk), dtype=np.float32)
            c_copy = min(pk, x_sample.shape[1])
            xs[:, :c_copy] = x_sample[:, :c_copy] * isign_f32[i, :c_copy][None, :]
            ma.fwht_f32_inplace(xs, int(rot_block))
            x_rot_e = xs
        rf16, q_rot = _refit_rscale_expert(
            w_rot_c[i], words_c[i], rscale_f16[i], format_id, h_rot_e, x_rot_e
        )
        final_rscale_f16[i] = rf16
        if exact_ortho:
            w_ref = w_rot_c[i]
            diff_r = (q_rot - w_ref).astype(np.float32, copy=False)
            e_sse = float(np.sum(diff_r * diff_r, dtype=np.float64))
            e_sig = float(np.sum(w_ref * w_ref, dtype=np.float64))
            e_q2 = float(np.sum(q_rot * q_rot, dtype=np.float64))
            sse_unw += e_sse
            sig_unw += e_sig
            n_ref = math.sqrt(max(e_sig, 1e-18))
            n_q = math.sqrt(max(e_q2, 1e-18))
            cos_sum += float(np.sum(w_ref * q_rot, dtype=np.float64)) / (n_ref * n_q)
            if h_rot_e is not None:
                h_r32 = h_rot_shared_f32 if h_rot_shared_f32 is not None else h_rot_e.astype(np.float32, copy=False)
                sse_hess += float(np.sum((diff_r @ h_r32) * diff_r, dtype=np.float64))
                sig_hess += float(np.sum((w_ref @ h_r32) * w_ref, dtype=np.float64))
        else:
            q_unrot = unrotate_mivt_f32(q_rot, isign_f32[i], osign_f32[i], rot_block, (n_dim, k_dim))
            diff = (q_unrot - arr_chunk[i]).astype(np.float64)
            ref = arr_chunk[i].astype(np.float64)
            sse_unw += float(np.sum(diff * diff))
            sig_unw += float(np.sum(ref * ref))
            n_ref = math.sqrt(max(float(np.sum(ref * ref)), 1e-18))
            n_q = math.sqrt(max(float(np.sum(q_unrot * q_unrot)), 1e-18))
            cos_sum += float(np.sum(ref * q_unrot)) / (n_ref * n_q)
            if h_in is not None:
                sse_hess += float(np.sum((diff @ h_in.astype(np.float64)) * diff))
                sig_hess += float(np.sum((ref @ h_in.astype(np.float64)) * ref))

    return words_c, final_rscale_f16, isign_bits, osign_bits, sse_unw, sig_unw, sse_hess, sig_hess, cos_sum


def _prepare_mivt_shared(
    n_dim: int,
    k_dim: int,
    format_id: str,
    rot_block: int,
    h_in: np.ndarray | None,
    x_sample: np.ndarray | None,
    shared_isign: tuple[np.ndarray, np.ndarray] | None,
    ldlq_damp_ratio: float = 0.05,
) -> tuple[
    int,
    int,
    np.ndarray | None,
    np.ndarray | None,
    list[np.ndarray] | None,
    list[np.ndarray | None] | None,
    np.ndarray | None,
]:
    pn = ma.align_up(n_dim, 16)
    pk = ma.align_up(k_dim, max(64, int(rot_block)))
    kt = pk // 16
    h_rot_shared: np.ndarray | None = None
    h_rot_shared_f32: np.ndarray | None = None
    colw_list: list[np.ndarray] | None = None
    u_tails: list[np.ndarray | None] | None = None
    if h_in is not None and shared_isign is not None:
        h_rot_shared = rotate_input_gram_f32(h_in, shared_isign[1], rot_block, pk)
        h_rot_shared_f32 = h_rot_shared.astype(np.float32, copy=False)
        colw_list, u_prop = compute_block_udl(h_rot_shared, damp_ratio=ldlq_damp_ratio)
        u_tails = _build_u_tails(u_prop, kt)
        if not any(t is not None for t in u_tails):
            h_rot_shared = None
            h_rot_shared_f32 = None
            colw_list = None
            u_tails = None
    x_rot_shared: np.ndarray | None = None
    if x_sample is not None and shared_isign is not None and x_sample.shape[0] > 0:
        xs = np.zeros((x_sample.shape[0], pk), dtype=np.float32)
        c_copy = min(pk, x_sample.shape[1])
        xs[:, :c_copy] = x_sample[:, :c_copy] * shared_isign[1][:c_copy][None, :]
        ma.fwht_f32_inplace(xs, int(rot_block))
        x_rot_shared = xs
    return pn, pk, h_rot_shared, h_rot_shared_f32, colw_list, u_tails, x_rot_shared


def quantize_mivt_expert_stack_streaming(
    e_cnt: int,
    n_dim: int,
    k_dim: int,
    decode_slice_fn: Any,
    format_id: str,
    rot_block: int,
    encoder: mt.MetalTrellisEncoder | None,
    *,
    h_in: np.ndarray | None = None,
    x_sample: np.ndarray | None = None,
    shared_isign: tuple[np.ndarray, np.ndarray] | None = None,
    seed_prefix: str = "mivt",
    workers: int = 2,
    chunk_experts: int | None = None,
    rss_limit_bytes: int | None = None,
    worker_qos: str | None = None,
    blas_threading: str | None = None,
    ldlq_damp_ratio: float = 0.05,
) -> tuple[list[tuple[str, np.ndarray]], dict[str, float]]:
    """Host-scheduled streaming + multi-slot pipelined MIVT quantizer (bit-identical to quantize_mivt_weights)."""
    _, w_words, _ = ma._MIVT_FORMATS[format_id]
    pn, pk, h_rot_shared, h_rot_shared_f32, colw_list, u_tails, x_rot_shared = _prepare_mivt_shared(
        n_dim, k_dim, format_id, rot_block, h_in, x_sample, shared_isign, ldlq_damp_ratio=ldlq_damp_ratio
    )
    nt, kt = pn // 16, pk // 16
    if chunk_experts is None:
        chunk_experts = compute_mivt_chunk_experts(
            e_cnt,
            pn,
            pk,
            effective_rss_limit_bytes=rss_limit_bytes,
            workers=max(1, int(workers)),
        )
    chunk_e = max(1, int(chunk_experts))

    words_all = np.empty((e_cnt, nt, kt, w_words), dtype=np.uint32)
    final_rscale_f16 = np.empty((e_cnt, pn), dtype="<f2")
    isign_bits = np.empty((e_cnt, pk // 8), dtype=np.uint8)
    osign_bits = np.empty((e_cnt, pn // 8), dtype=np.uint8)

    chunks = [(e0, min(chunk_e, e_cnt - e0)) for e0 in range(0, e_cnt, chunk_e)]
    n_workers = max(1, min(int(workers), len(chunks)))

    def _run_chunk(e0: int, cnt: int):
        arr_c = decode_slice_fn(e0, cnt)
        res = _quantize_mivt_chunk(
            arr_c,
            e0,
            format_id=format_id,
            rot_block=rot_block,
            pn=pn,
            pk=pk,
            encoder=encoder,
            shared_isign=shared_isign,
            h_in=h_in,
            h_rot_shared=h_rot_shared,
            h_rot_shared_f32=h_rot_shared_f32,
            colw_list=colw_list,
            u_tails=u_tails,
            x_sample=x_sample,
            x_rot_shared=x_rot_shared,
            seed_prefix=seed_prefix,
            ldlq_damp_ratio=ldlq_damp_ratio,
        )
        del arr_c
        return res

    sse_unw = 0.0
    sig_unw = 0.0
    sse_hess = 0.0
    sig_hess = 0.0
    cos_sum = 0.0
    if n_workers == 1:
        for e0, cnt in chunks:
            wc, rf16, ib, ob, su, gu, sh, gh, cs = _run_chunk(e0, cnt)
            words_all[e0 : e0 + cnt] = wc
            final_rscale_f16[e0 : e0 + cnt] = rf16
            isign_bits[e0 : e0 + cnt] = ib
            osign_bits[e0 : e0 + cnt] = ob
            sse_unw += su
            sig_unw += gu
            sse_hess += sh
            sig_hess += gh
            cos_sum += cs
    else:
        eff_blas = blas_threading or "single_threaded"
        if eff_blas == "single_threaded":
            # Activate m5_host_scheduler.BLAS_THREADING_SINGLE_THREADED inside worker threads
            # to prevent outer ThreadPool x Apple Accelerate BLAS thread contention.
            _ = hs.BLAS_THREADING_SINGLE_THREADED
        pool_init = hs.make_worker_initializer(
            worker_qos or "utility",
            blas_threading=eff_blas,
        )
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=n_workers,
            initializer=pool_init,
        ) as pool:
            futs = [(pool.submit(_run_chunk, e0, cnt), e0, cnt) for e0, cnt in chunks]
            for fut, e0, cnt in futs:
                wc, rf16, ib, ob, su, gu, sh, gh, cs = fut.result()
                words_all[e0 : e0 + cnt] = wc
                final_rscale_f16[e0 : e0 + cnt] = rf16
                isign_bits[e0 : e0 + cnt] = ib
                osign_bits[e0 : e0 + cnt] = ob
                sse_unw += su
                sig_unw += gu
                sse_hess += sh
                sig_hess += gh
                cos_sum += cs

    planes = ma.pack_mivt_planes(
        words_all,
        final_rscale_f16,
        isign_bits,
        osign_bits,
        (e_cnt, n_dim, k_dim),
        pk,
        format_id,
    )
    sqnr = 10.0 * math.log10(max(sig_unw, 1e-18) / max(sse_unw, 1e-18))
    h_sqnr = (
        10.0 * math.log10(max(sig_hess, 1e-18) / max(sse_hess, 1e-18))
        if h_in is not None and sig_hess > 0.0
        else sqnr
    )
    metrics = {
        "sqnr_db": sqnr,
        "hessian_sqnr_db": h_sqnr,
        "hessian_loss": sse_hess,
        "unweighted_sse": sse_unw,
        "cosine": cos_sum / max(1, e_cnt),
    }
    return planes, metrics


def quantize_mivt_weights(
    weights: np.ndarray,
    format_id: str,
    rot_block: int,
    encoder: mt.MetalTrellisEncoder | None,
    *,
    h_in: np.ndarray | None = None,
    x_sample: np.ndarray | None = None,
    shared_isign: tuple[np.ndarray, np.ndarray] | None = None,
    seed_prefix: str = "mivt",
    ldlq_damp_ratio: float = 0.05,
) -> tuple[list[tuple[str, np.ndarray]], dict[str, float]]:
    """Quantize 2D [N, K] or 3D [E, N, K] weight via Dual-RHT + Block-LDLQ + Metal Viterbi + rscale refit."""
    arr = np.asarray(weights, dtype=np.float32)
    is_3d = arr.ndim == 3
    if not is_3d:
        arr = arr[None, :, :]
    e_cnt, n_dim, k_dim = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    pn, pk, h_rot_shared, h_rot_shared_f32, colw_list, u_tails, x_rot_shared = _prepare_mivt_shared(
        n_dim, k_dim, format_id, rot_block, h_in, x_sample, shared_isign, ldlq_damp_ratio=ldlq_damp_ratio
    )
    words_all, final_rscale_f16, isign_bits, osign_bits, sse_unw, sig_unw, sse_hess, sig_hess, cos_sum = (
        _quantize_mivt_chunk(
            arr,
            0,
            format_id=format_id,
            rot_block=rot_block,
            pn=pn,
            pk=pk,
            encoder=encoder,
            shared_isign=shared_isign,
            h_in=h_in,
            h_rot_shared=h_rot_shared,
            h_rot_shared_f32=h_rot_shared_f32,
            colw_list=colw_list,
            u_tails=u_tails,
            x_sample=x_sample,
            x_rot_shared=x_rot_shared,
            seed_prefix=seed_prefix,
            ldlq_damp_ratio=ldlq_damp_ratio,
        )
    )
    shape_out = (e_cnt, n_dim, k_dim) if is_3d else (n_dim, k_dim)
    planes = ma.pack_mivt_planes(
        words_all if is_3d else words_all[0],
        final_rscale_f16 if is_3d else final_rscale_f16[0],
        isign_bits if is_3d else isign_bits[0],
        osign_bits if is_3d else osign_bits[0],
        shape_out,
        pk,
        format_id,
    )
    sqnr = 10.0 * math.log10(max(sig_unw, 1e-18) / max(sse_unw, 1e-18))
    h_sqnr = (
        10.0 * math.log10(max(sig_hess, 1e-18) / max(sse_hess, 1e-18))
        if h_in is not None and sig_hess > 0.0
        else sqnr
    )
    metrics = {
        "sqnr_db": sqnr,
        "hessian_sqnr_db": h_sqnr,
        "hessian_loss": sse_hess,
        "unweighted_sse": sse_unw,
        "cosine": cos_sum / max(1, e_cnt),
    }
    return planes, metrics


# ---------------------------------------------------------------------------
# WI4.5 — Staged Plane Assembly, --resume, and Canonical .miv v2 Serialization
# ---------------------------------------------------------------------------


def _stage_planes(
    stage_dir: Path,
    obj_meta: dict[str, Any],
    planes: list[tuple[str, bytes | bytearray | memoryview | np.ndarray]],
) -> dict[str, Any]:
    """Atomically stage object plane binaries & return verified object manifest stub."""
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", obj_meta["name"])
    plane_entries: list[dict[str, Any]] = []
    for pkind, pdata in planes:
        if isinstance(pdata, np.ndarray):
            raw = memoryview(np.ascontiguousarray(pdata).view(np.uint8).reshape(-1))
        else:
            raw = memoryview(pdata)
        bin_rel = f"planes/{safe_name}__{pkind}.bin"
        bin_path = stage_dir / bin_rel
        _atomic_write_bytes(bin_path, raw)
        crc = 0
        h = hashlib.sha256()
        for off in range(0, len(raw), 16 * 1024 * 1024):
            chunk = raw[off : off + 16 * 1024 * 1024]
            crc = zlib.crc32(chunk, crc)
            h.update(chunk)
        plane_entries.append(
            {
                "kind": pkind,
                "bin_rel": bin_rel,
                "bytes": len(raw),
                "alignment": 256,
                "crc32": f"{crc:08x}",
                "sha256": h.hexdigest(),
            }
        )
    rec = dict(obj_meta)
    rec["staged_planes"] = plane_entries
    _atomic_write_json(stage_dir / "objects" / f"{safe_name}.done.json", rec)
    return rec


def _try_load_staged(stage_dir: Path, name: str) -> dict[str, Any] | None:
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    done_path = stage_dir / "objects" / f"{safe_name}.done.json"
    if not done_path.is_file():
        return None
    rec = json.loads(done_path.read_text(encoding="utf-8"))
    for p in rec.get("staged_planes", []):
        pfile = stage_dir / p["bin_rel"]
        if not pfile.is_file() or pfile.stat().st_size != int(p["bytes"]):
            return None
        # Verify sha256 on resume integrity check
        h = hashlib.sha256()
        with pfile.open("rb") as fh:
            while chunk := fh.read(16 * 1024 * 1024):
                h.update(chunk)
        if h.hexdigest() != p["sha256"]:
            return None
    return rec


def _finalize_miv_v2_from_staged(
    out_miv: Path,
    staged_objs: list[dict[str, Any]],
    stage_dir: Path,
    *,
    source_repo: str,
    source_rev: str,
) -> dict[str, Any]:
    """Stream staged plane binaries in deterministic object order into canonical .miv v2."""
    staged_sorted = sorted(staged_objs, key=lambda r: str(r["name"]))
    manifest_objs: list[dict[str, Any]] = []
    copy_ops: list[tuple[int, Path, int]] = []
    payload_pos = 0

    for oid, rec in enumerate(staged_sorted):
        rem = payload_pos % 256
        if rem:
            payload_pos += 256 - rem
        o_off = payload_pos
        planes_meta = []
        single_plane = len(rec["staged_planes"]) == 1
        o_hash = hashlib.sha256() if not single_plane else None
        for sp in rec["staged_planes"]:
            rem_p = payload_pos % 256
            if rem_p:
                pad_b = 256 - rem_p
                if o_hash is not None:
                    o_hash.update(b"\x00" * pad_b)
                payload_pos += pad_b
            p_off = payload_pos
            p_len = int(sp["bytes"])
            p_path = stage_dir / sp["bin_rel"]
            if o_hash is not None:
                with p_path.open("rb") as fh:
                    while chunk := fh.read(16 * 1024 * 1024):
                        o_hash.update(chunk)
            copy_ops.append((p_off, p_path, p_len))
            planes_meta.append(
                {
                    "alignment": 256,
                    "bytes": p_len,
                    "crc32": sp["crc32"],
                    "kind": sp["kind"],
                    "offset": p_off,
                    "sha256": sp["sha256"],
                }
            )
            payload_pos += p_len
        o_bytes = payload_pos - o_off
        obj_sha = str(rec["staged_planes"][0]["sha256"]) if single_plane else o_hash.hexdigest()
        manifest_objs.append(
            {
                "format": rec["format"],
                "id": oid,
                "input_transform": rec["input_transform"],
                "layout": rec["layout"],
                "name": rec["name"],
                "object_bytes": o_bytes,
                "object_offset": o_off,
                "object_sha256": obj_sha,
                "padded_k": int(rec["padded_k"]),
                "planes": planes_meta,
                "shape": list(rec["shape"]),
                "source_tensors": list(rec.get("source_tensors", [rec["name"]])),
            }
        )

    bindings = []
    for obj in manifest_objs:
        if obj["format"].startswith("direct_"):
            continue
        shp = obj["shape"]
        bindings.append(
            {
                "activation_policy": "A16Only",
                "format": obj["format"],
                "in_features": int(shp[-1]),
                "leading_shape": list(shp[:-2]),
                "name": obj["name"],
                "object_id": int(obj["id"]),
                "out_features": int(shp[-2]),
                "use": ma.infer_weight_use(obj["name"]),
            }
        )

    flags, features = ma._compute_v2_flags_and_features(manifest_objs)
    manifest = {
        "bindings": bindings,
        "container_version": 2,
        "format_features": features,
        "model": {
            "source_profile": "deepseek_v41_fp8_fp4_mixed",
            "source_repo": source_repo,
            "source_revision": source_rev or "local",
        },
        "objects": manifest_objs,
        "payload_bytes": payload_pos,
        "schema": ma.SCHEMA_V2,
        "views": [],
    }
    m_bytes = ma.canonical_json(manifest)
    p_off_hdr = ma.align_up(ma.HEADER_BYTES + len(m_bytes), ma.PAYLOAD_ALIGNMENT)
    header_prefix = struct.pack(
        "<8sIIQQQQII",
        ma.MAGIC,
        2,
        ma.HEADER_BYTES,
        ma.HEADER_BYTES,
        len(m_bytes),
        p_off_hdr,
        payload_pos,
        len(manifest_objs),
        zlib.crc32(m_bytes) & 0xFFFFFFFF,
    )
    header_crc = zlib.crc32(header_prefix) & 0xFFFFFFFF
    header = header_prefix + struct.pack("<II", header_crc, flags)

    out_miv.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_miv.with_name(f".{out_miv.name}.tmp.{os.getpid()}")
    h_file = hashlib.sha256()
    with tmp_out.open("wb") as fh:
        fh.write(header)
        h_file.update(header)
        fh.write(m_bytes)
        h_file.update(m_bytes)
        cur_p = 0
        gap = p_off_hdr - ma.HEADER_BYTES - len(m_bytes)
        if gap > 0:
            z = b"\x00" * gap
            fh.write(z)
            h_file.update(z)
        for dst_off, src_path, length in copy_ops:
            if dst_off > cur_p:
                z = b"\x00" * (dst_off - cur_p)
                fh.write(z)
                h_file.update(z)
                cur_p = dst_off
            with src_path.open("rb") as pfh:
                while chunk := pfh.read(16 * 1024 * 1024):
                    fh.write(chunk)
                    h_file.update(chunk)
            cur_p += length
        fh.flush()
    os.replace(tmp_out, out_miv)
    return {
        "path": str(out_miv),
        "bytes": out_miv.stat().st_size,
        "sha256": h_file.hexdigest(),
        "object_count": len(manifest_objs),
        "flags": flags,
    }


class MivtCancelledError(RuntimeError):
    """Raised when cancel_check interrupts MIVT quantization (staging preserved for --resume)."""


def estimate_mivt_job(
    source_dir: Path | str,
    *,
    tier: str = "A",
    engram_format: str = "fp8",
    with_mtp: bool = True,
    with_vision: bool = False,
    rot_block: int = DEFAULT_ROT_BLOCK,
    wo_a_format: str = DEFAULT_WO_A_FORMAT,
    mivt_layout: str = DEFAULT_MIVT_LAYOUT,
    resource_profile: str = "auto",
    rss_limit_gib: float | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Predict 3-file (.miv + mtp.miv + engram.miv) sizes and host schedule without encoding."""
    norm_tier = "A" if str(tier).strip().lower() in ("a", "mivt25e", "256g", "balanced") else (
        "B" if str(tier).strip().lower() in ("b", "mivfp4e", "512g") else str(tier).strip().upper()
    )
    eff_engram = "q6" if str(engram_format).strip().lower() == "q6" else "fp8"
    with StreamingDeepSeekV41Source(
        source_dir,
        resource_profile=resource_profile,
        rss_limit_gib=rss_limit_gib,
    ) as src:
        host_schedule = resolve_mivt_host_schedule(
            metal_dir=None,
            use_metal=False,
            source_bytes=int(getattr(src.source, "total_source_bytes", 0)),
            max_layer_fp32_bytes=_estimate_dsv41_layer_fp32_bytes(src.config),
            resource_profile=resource_profile,
            rss_limit_gib=rss_limit_gib,
            workers=workers,
            sample_pn=max(64, int(src.text_cfg.get("moe_intermediate_size", 1536))),
            sample_pk=max(64, int(src.text_cfg.get("hidden_size", 5120))),
            sample_e_cnt=max(1, int(src.text_cfg.get("n_routed_experts", 384))),
        )
        plan = plan_mivt_bit_budget(
            src,
            tier=norm_tier,
            rot_block=rot_block,
            wo_a_format=wo_a_format,
            mivt_layout=mivt_layout,
            with_mtp=with_mtp,
            with_vision=with_vision,
            engram_format=eff_engram,
            calibration=None,
        )
    routed = plan.routed_format_counts()
    total_routed = max(1, sum(routed.values()))
    t3_cnt = int(routed.get("mivt_syav_t3_v1", 0))
    t2p5_cnt = int(routed.get("mivt_syav_t2p5_v1", 0))
    t2_cnt = int(routed.get("mivt_syav_t2_v1", 0))
    model_gb = float(plan.model_uma_bytes) / GB
    mtp_gb = float(plan.mtp_uma_bytes) / GB
    engram_gb = float(plan.total_ssd_bytes) / GB
    return {
        "tier": plan.tier,
        "recommended_tier": "mivt25e" if int(getattr(host_schedule, "total_ram_bytes", 256 * GIB)) <= 272 * GIB else "mivfp4e",
        "engram_format": plan.engram_format,
        "model_miv_bytes": int(plan.model_uma_bytes),
        "mtp_miv_bytes": int(plan.mtp_uma_bytes),
        "engram_miv_bytes": int(plan.total_ssd_bytes),
        "model_miv_gb": round(model_gb, 3),
        "mtp_miv_gb": round(mtp_gb, 3),
        "engram_miv_gb": round(engram_gb, 3),
        "total_resident_bytes": int(plan.total_uma_bytes),
        "total_resident_gb": round(float(plan.total_uma_bytes) / GB, 3),
        "total_disk_bytes": int(plan.total_uma_bytes + plan.total_ssd_bytes),
        "total_disk_gb": round((float(plan.total_uma_bytes + plan.total_ssd_bytes)) / GB, 3),
        "t3_ratio_pct": round(100.0 * t3_cnt / total_routed, 2),
        "t2p5_ratio_pct": round(100.0 * t2p5_cnt / total_routed, 2),
        "t2_ratio_pct": round(100.0 * t2_cnt / total_routed, 2),
        "routed_format_counts": routed,
        "peak_rss_limit_gib": float(host_schedule.effective_rss_limit_gib),
        "workers": int(host_schedule.workers),
        "effective_bpw": round(float(plan.effective_expert_bpw), 3) if hasattr(plan, "effective_expert_bpw") else 2.55,
    }


def quantize_deepseek_v41_to_mivt(
    source_dir: Path | str,
    output_dir: Path | str,
    *,
    tier: str = "A",
    target_resident_gb: float | None = None,
    rot_block: int = DEFAULT_ROT_BLOCK,
    wo_a_format: str = DEFAULT_WO_A_FORMAT,
    mivt_layout: str = DEFAULT_MIVT_LAYOUT,
    share_w2_isign: bool = DEFAULT_SHARE_W2_ISIGN,
    stage_dir: Path | str | None = None,
    calib_jsonl: Path | str | None = None,
    calib_cache_dir: Path | str | None = None,
    calib_samples: int = 16,
    calib_seq_len: int = 64,
    token_batches: list[list[int]] | None = None,
    engram_format: str = "fp8",
    with_mtp: bool = True,
    with_vision: bool = False,
    metal_dir: Path | str | None = None,
    use_metal: bool = True,
    resource_profile: str = "auto",
    workers: int | None = None,
    resume: bool = False,
    stop_after_layer: int | None = None,
    rss_limit_gib: float | None = None,
    ldlq_damp_ratio: float = 0.05,
    w2_ldlq: bool = False,
    no_ldlq: bool = False,
    skip_engram: bool = False,
    skip_mtp: bool = False,
    progress_cb: Any = None,
    cancel_check: Any = None,
) -> dict[str, Any]:
    """Full WI4.1–WI4.5 offline MIVT2.5e pipeline with streaming decode, 3-file output & atomic --resume."""
    t_start = time.perf_counter()
    src_path = Path(source_dir).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(stage_dir).expanduser().resolve() if stage_dir is not None else (out_dir / ".mivt_resume")
    stage_dir.mkdir(parents=True, exist_ok=True)
    calib_dir = Path(calib_cache_dir).expanduser().resolve() if calib_cache_dir else (out_dir / ".mivt_calib")

    trellis_dir = mt.discover_metal_trellis_dir(metal_dir) if use_metal else None
    with StreamingDeepSeekV41Source(
        src_path,
        resource_profile=resource_profile,
        rss_limit_gib=rss_limit_gib,
    ) as src:
        text_cfg = src.text_cfg
        host_schedule = resolve_mivt_host_schedule(
            metal_dir=trellis_dir,
            use_metal=trellis_dir is not None,
            source_bytes=int(getattr(src.source, "total_source_bytes", 0)),
            max_layer_fp32_bytes=_estimate_dsv41_layer_fp32_bytes(src.config),
            resource_profile=resource_profile,
            rss_limit_gib=rss_limit_gib,
            workers=workers,
            sample_pn=max(64, int(text_cfg.get("moe_intermediate_size", 1536))),
            sample_pk=max(64, int(text_cfg.get("hidden_size", 5120))),
            sample_e_cnt=max(1, int(text_cfg.get("n_routed_experts", 384))),
        )
        src.host_schedule = host_schedule
        src.rss_limit_bytes = int(host_schedule.effective_rss_limit_bytes)
        src.rss_limit_gib = float(host_schedule.effective_rss_limit_gib)
        src.prefetch_depth = int(host_schedule.prefetch_depth)

        calib = collect_deepseek_v41_calibration(
            src,
            calib_dir,
            calib_jsonl=calib_jsonl,
            token_batches=token_batches,
            max_samples=calib_samples,
            max_seq_len=calib_seq_len,
        )
        gc.collect()
        plan = plan_mivt_bit_budget(
            src,
            tier=tier,
            target_resident_gb=target_resident_gb,
            rot_block=rot_block,
            wo_a_format=wo_a_format,
            mivt_layout=mivt_layout,
            with_mtp=with_mtp,
            with_vision=with_vision,
            engram_format=engram_format,
            calibration=calib,
        )
        plan_sig = hashlib.sha256(
            json.dumps(
                {
                    "rot_block": int(rot_block),
                    "wo_a_format": wo_a_format,
                    "mivt_layout": mivt_layout,
                    "share_w2_isign": bool(share_w2_isign),
                    "ldlq_damp_ratio": float(ldlq_damp_ratio),
                    "w2_ldlq": bool(w2_ldlq),
                    "no_ldlq": bool(no_ldlq),
                    "entries": [
                        (e.name, e.format_id, e.layout_id, e.target_artifact, e.shape)
                        for e in plan.entries
                    ],
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        plan_json_path = stage_dir / "plan.json"
        if resume and plan_json_path.is_file():
            prev = json.loads(plan_json_path.read_text(encoding="utf-8"))
            if prev.get("plan_signature") != plan_sig:
                raise ValueError("Cannot --resume: plan configuration differs from previous staging directory")
        _atomic_write_json(
            plan_json_path,
            {
                "plan_signature": plan_sig,
                "tier": plan.tier,
                "rot_block": int(rot_block),
                "wo_a_format": wo_a_format,
                "mivt_layout": mivt_layout,
                "share_w2_isign": bool(share_w2_isign),
                "target_resident_bytes": plan.target_resident_bytes,
                "predicted_model_resident_bytes": plan.model_uma_bytes,
                "predicted_mtp_resident_bytes": plan.mtp_uma_bytes,
                "predicted_resident_bytes": plan.total_uma_bytes,
                "predicted_engram_ssd_bytes": plan.total_ssd_bytes,
                "pair_consistency_ok": plan.pair_consistency_ok(),
                "routed_format_counts": plan.routed_format_counts(),
                "host_resource_plan": host_schedule.to_dict(),
            },
        )

        trellis_cm = mt.MetalTrellisEncoder(trellis_dir) if trellis_dir is not None else None
        entries_by_name = {e.name: e for e in plan.entries}
        staged_model: list[dict[str, Any]] = []
        staged_mtp: list[dict[str, Any]] = []
        staged_engram: list[dict[str, Any]] = []
        layer_patrol: dict[str, dict[str, Any]] = {}
        shared_isigns: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        shared_isigns_w2: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        stopped_early = False

        try:
            encoder = trellis_cm.__enter__() if trellis_cm is not None else None
            global_entries = [
                e for e in plan.entries
                if not e.name.startswith("layers.") and not e.name.startswith("mtp.")
            ]
            layer_encode_entries = [
                e for e in plan.entries
                if e.name.startswith("layers.") and not (skip_engram and e.category == "engram_ssd")
            ]
            mtp_entries = [] if skip_mtp else [e for e in plan.entries if e.target_artifact == "mtp"]
            total_objects = max(1, len(global_entries) + len(layer_encode_entries) + len(mtp_entries))
            completed_objects = 0

            def _emit_progress(phase: str, current_object: str = "") -> None:
                if progress_cb is None:
                    return
                elapsed_s = max(0.0, time.perf_counter() - t_start)
                frac = min(0.99, float(completed_objects) / float(total_objects))
                eta_s = (
                    (elapsed_s * (1.0 - frac) / frac)
                    if (completed_objects > 0 and frac > 0.01)
                    else 0.0
                )
                try:
                    progress_cb(
                        {
                            "phase": phase,
                            "current_object": current_object,
                            "completed_objects": int(completed_objects),
                            "total_objects": int(total_objects),
                            "progress": round(5.0 + 90.0 * frac, 2),
                            "elapsed_s": round(elapsed_s, 1),
                            "eta_s": round(eta_s, 1),
                            "tier": plan.tier,
                            "engram_format": plan.engram_format,
                            "resume_stage_dir": str(stage_dir),
                        }
                    )
                except Exception:
                    pass

            _emit_progress("planning")

            def _encode_entry(e: PlannedEntry) -> tuple[dict[str, Any], dict[str, float] | None]:
                nonlocal completed_objects
                if cancel_check is not None and cancel_check():
                    raise MivtCancelledError(
                        f"MIVT encoding cancelled (staging preserved at {stage_dir} for --resume)"
                    )
                if resume:
                    cached = _try_load_staged(stage_dir, e.name)
                    if cached is not None:
                        completed_objects += 1
                        _emit_progress("resuming", e.name)
                        return cached, cached.get("metrics")

                if e.category == "engram_ssd":
                    # Stream directly from raw FP8 shard -> planes/<engram>.bin in chunks!
                    l_idx = int(e.name.split(".")[1])
                    bin_rel = f"planes/{re.sub(r'[^A-Za-z0-9._-]+', '_', e.name)}__data.bin"
                    bin_path = stage_dir / bin_rel
                    bin_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_path = bin_path.with_name(f".{bin_path.name}.tmp.{os.getpid()}")
                    h = hashlib.sha256()
                    crc = 0
                    total_b = 0
                    with tmp_path.open("wb", buffering=16 * 1024 * 1024) as fh:
                        chunk_i = 0
                        for chunk in src.stream_engram_chunks(l_idx, format_mode=plan.engram_format):
                            fh.write(chunk)
                            h.update(chunk)
                            crc = zlib.crc32(chunk, crc)
                            total_b += len(chunk)
                            chunk_i += 1
                            if e.shape[0] > 1_000_000 and (chunk_i % 1000 == 0):
                                print(
                                    f"[ENGRAM] {e.name} staged_gb={total_b / GB:.2f}/{e.ssd_bytes / GB:.2f}",
                                    flush=True,
                                )
                    os.replace(tmp_path, bin_path)
                    rec = {
                        "name": e.name,
                        "format": e.format_id,
                        "layout": e.layout_id,
                        "input_transform": e.input_transform,
                        "shape": list(e.shape),
                        "padded_k": e.padded_k,
                        "source_tensors": [e.name],
                        "staged_planes": [
                            {
                                "kind": "data",
                                "bin_rel": bin_rel,
                                "bytes": total_b,
                                "alignment": 256,
                                "crc32": f"{(crc & 0xFFFFFFFF):08x}",
                                "sha256": h.hexdigest(),
                            }
                        ],
                    }
                    _atomic_write_json(
                        stage_dir / "objects" / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', e.name)}.done.json",
                        rec,
                    )
                    return rec, {"sqnr_db": 99.0 if plan.engram_format == "fp8" else 34.0, "cosine": 1.0}

                if e.name == "vision.packed_weights":
                    return (
                        _stage_planes(
                            stage_dir,
                            {
                                "name": e.name,
                                "format": "direct_bf16_v1",
                                "layout": "contiguous_le_v1",
                                "input_transform": "none",
                                "shape": list(e.shape),
                                "padded_k": 0,
                                "source_tensors": [e.name],
                            },
                            [("data", np.zeros(e.shape, dtype="<u2"))],
                        ),
                        None,
                    )

                if e.format_id.startswith("mivt_syav_"):
                    t_enc0 = time.perf_counter()
                    prefix = e.name.split(".ffn.experts.")[0]
                    proj = e.name.rsplit(".", 1)[-1]
                    num_exp = int(e.shape[0])
                    is_layer = prefix.startswith("layers.")
                    l_idx = int(prefix.split(".")[1]) if is_layer else -1
                    h_in = None
                    x_samp = None
                    if not no_ldlq and is_layer and l_idx in calib:
                        if proj == "w2":
                            if w2_ldlq and "h_w2_in" in calib[l_idx]:
                                h_in = calib[l_idx]["h_w2_in"]
                        elif "h_ffn_in" in calib[l_idx]:
                            h_in = calib[l_idx]["h_ffn_in"]
                    sh_isign = None
                    if proj in ("w1", "w3"):
                        key_l = l_idx if is_layer else -(100 + int(prefix.split(".")[1]))
                        if key_l not in shared_isigns:
                            pk = ma.align_up(int(e.shape[-1]), max(64, int(rot_block)))
                            shared_isigns[key_l] = generate_mivt_signs(
                                f"{prefix}.ffn.experts.w1_w3.isign", pk
                            )
                        sh_isign = shared_isigns[key_l]
                    elif proj == "w2" and share_w2_isign:
                        key_l = l_idx if is_layer else -(100 + int(prefix.split(".")[1]))
                        if key_l not in shared_isigns_w2:
                            pk = ma.align_up(int(e.shape[-1]), max(64, int(rot_block)))
                            shared_isigns_w2[key_l] = generate_mivt_signs(
                                f"{prefix}.ffn.experts.w2.isign", pk
                            )
                        sh_isign = shared_isigns_w2[key_l]
                    if num_exp > 16:
                        planes, metrics = quantize_mivt_expert_stack_streaming(
                            num_exp,
                            int(e.shape[1]),
                            int(e.shape[2]),
                            lambda e0, cnt, p=prefix, pr=proj: src.decode_expert_slice_f32(p, pr, e0, cnt),
                            e.format_id,
                            rot_block,
                            encoder,
                            h_in=h_in,
                            x_sample=x_samp,
                            shared_isign=sh_isign,
                            seed_prefix=e.name,
                            workers=host_schedule.workers,
                            rss_limit_bytes=host_schedule.effective_rss_limit_bytes,
                            worker_qos=host_schedule.worker_qos,
                            blas_threading=host_schedule.blas_threading,
                            ldlq_damp_ratio=ldlq_damp_ratio,
                        )
                    else:
                        w3d = src.decode_expert_stack_f32(prefix, proj, num_exp)
                        planes, metrics = quantize_mivt_weights(
                            w3d,
                            e.format_id,
                            rot_block,
                            encoder,
                            h_in=h_in,
                            x_sample=x_samp,
                            shared_isign=sh_isign,
                            seed_prefix=e.name,
                            ldlq_damp_ratio=ldlq_damp_ratio,
                        )
                    if num_exp >= 64:
                        print(
                            f"[ENCODE] {e.name} fmt={e.format_id} sqnr={metrics['sqnr_db']:.2f}dB "
                            f"h_sqnr={metrics['hessian_sqnr_db']:.2f}dB cos={metrics['cosine']:.5f} "
                            f"dt={time.perf_counter() - t_enc0:.1f}s total={time.perf_counter() - t_start:.1f}s "
                            f"rss={_current_rss_bytes() / GIB:.2f}GiB",
                            flush=True,
                        )
                    gc.collect()
                    rec = _stage_planes(
                        stage_dir,
                        {
                            "name": e.name,
                            "format": e.format_id,
                            "layout": e.layout_id,
                            "input_transform": e.input_transform,
                            "shape": list(e.shape),
                            "padded_k": e.padded_k,
                            "source_tensors": [e.name],
                            "metrics": metrics,
                        },
                        planes,
                    )
                    return rec, metrics

                # Non-expert linear / direct tensor
                w = src.decode_module_f32(e.name)
                if e.format_id.startswith("direct_"):
                    raw_arr = w.astype("<f4") if e.format_id == "direct_f32_v1" else _f32_to_bf16_u16(w)
                    rec = _stage_planes(
                        stage_dir,
                        {
                            "name": e.name,
                            "format": e.format_id,
                            "layout": "contiguous_le_v1",
                            "input_transform": "none",
                            "shape": list(e.shape),
                            "padded_k": 0,
                            "source_tensors": [e.name],
                        },
                        [("data", raw_arr)],
                    )
                    return rec, None

                if e.format_id == "oq_affine_q8_g64_bf16_v1":
                    w_q8 = np.zeros((e.shape[0], e.padded_k), dtype=np.float32)
                    w_q8[:, : e.shape[1]] = w
                    q_codes, q_sc, q_bi, sse, sig = ma.quantize_oq_affine_f32(w_q8, 8, 64)
                    planes = ma._pack_rowsplit_affine_planes_from_codes(
                        q_codes, 8, e.padded_k
                    ) + [
                        ("scale", np.ascontiguousarray(q_sc, dtype="<u2")),
                        ("bias", np.ascontiguousarray(q_bi, dtype="<u2")),
                    ]
                    sqnr = 10.0 * math.log10(max(sig, 1e-18) / max(sse, 1e-18))
                    rec = _stage_planes(
                        stage_dir,
                        {
                            "name": e.name,
                            "format": e.format_id,
                            "layout": e.layout_id,
                            "input_transform": e.input_transform,
                            "shape": list(e.shape),
                            "padded_k": e.padded_k,
                            "source_tensors": [e.name],
                            "metrics": {"sqnr_db": sqnr, "cosine": 1.0 - sse / max(2.0 * sig, 1e-18)},
                        },
                        planes,
                    )
                    return rec, rec["metrics"]

                if e.format_id == "mivfp4_gauss_g64_s16_v1":
                    do_rot = e.input_transform == "fwht64"
                    w_work = np.zeros((e.shape[0], e.padded_k), dtype=np.float32)
                    w_work[:, : e.shape[1]] = w
                    if do_rot:
                        ma.fwht64_f32_inplace(w_work)
                    codes_u8, ms_u32, sse, sig = ma.quantize_mivfp4_f32(w_work, codebook="gauss")
                    planes = ma._pack_mivfp4_planes(codes_u8, ms_u32, e.shape, e.padded_k, e.layout_id)
                    sqnr = 10.0 * math.log10(max(sig, 1e-18) / max(sse, 1e-18))
                    rec = _stage_planes(
                        stage_dir,
                        {
                            "name": e.name,
                            "format": e.format_id,
                            "layout": e.layout_id,
                            "input_transform": e.input_transform,
                            "shape": list(e.shape),
                            "padded_k": e.padded_k,
                            "source_tensors": [e.name],
                            "metrics": {"sqnr_db": sqnr, "cosine": 1.0 - sse / max(2.0 * sig, 1e-18)},
                        },
                        planes,
                    )
                    return rec, rec["metrics"]

                raise ValueError(f"unsupported planned format {e.format_id!r} for {e.name}")

            # 1. Global non-layer entries (embed, head, norm)
            for e in global_entries:
                rec, _ = _encode_entry(e)
                staged_model.append(rec)
                completed_objects += 1
                _emit_progress("tile_beam_global", e.name)

            # 2. Transformer layers streamed with scheduler-derived prefetch grouping
            layer_group_size = max(1, min(4, 1 + int(host_schedule.prefetch_depth)))
            for group in src.iter_layer_groups(layer_group_size):
                for li in group:
                    lp = f"layers.{li}."
                    l_entries = [
                        e for e in plan.entries
                        if e.name.startswith(lp) and not (skip_engram and e.category == "engram_ssd")
                    ]
                    l_cosines: list[float] = []
                    l_sqnrs: list[float] = []
                    for e in l_entries:
                        rec, met = _encode_entry(e)
                        if e.category == "engram_ssd":
                            staged_engram.append(rec)
                        else:
                            staged_model.append(rec)
                        completed_objects += 1
                        _emit_progress("tile_beam_layer", e.name)
                        if met is not None:
                            l_sqnrs.append(float(met.get("sqnr_db", 0.0)))
                            l_cosines.append(float(met.get("cosine", 1.0)))
                    layer_patrol[f"layer_{li}"] = {
                        "min_cosine": min(l_cosines) if l_cosines else 1.0,
                        "mean_sqnr_db": sum(l_sqnrs) / len(l_sqnrs) if l_sqnrs else 0.0,
                    }
                    if src.num_layers > 4:
                        print(
                            f"[LAYER] {li + 1}/{src.num_layers} min_cos={layer_patrol[f'layer_{li}']['min_cosine']:.5f} "
                            f"mean_sqnr={layer_patrol[f'layer_{li}']['mean_sqnr_db']:.2f}dB "
                            f"elapsed={time.perf_counter() - t_start:.1f}s peak_rss={src.peak_rss_bytes / GIB:.2f}GiB",
                            flush=True,
                        )
                    if min(l_cosines, default=1.0) < 0.85:
                        raise RuntimeError(
                            f"Quality patrol failed on layer {li}: min_cosine={min(l_cosines):.4f}"
                        )
                    if stop_after_layer is not None and li >= stop_after_layer:
                        stopped_early = True
                        break
                if stopped_early:
                    break

            if stopped_early:
                return {
                    "status": "stopped_after_layer",
                    "stop_after_layer": stop_after_layer,
                    "stage_dir": str(stage_dir),
                    "peak_rss_bytes": src.peak_rss_bytes,
                }

            # 3. Companion DSpark MTP entries -> independent companion mtp.miv
            for e in mtp_entries:
                rec, _ = _encode_entry(e)
                staged_mtp.append(rec)
                completed_objects += 1
                _emit_progress("tile_beam_mtp", e.name)
        finally:
            if trellis_cm is not None:
                trellis_cm.__exit__(None, None, None)

        src_repo = str(src.config.get("_name_or_path", src_path.name))
        print(f"[FINALIZE] writing model.miv ({len(staged_model)} objects) ...", flush=True)
        model_info = _finalize_miv_v2_from_staged(
            out_dir / "model.miv",
            staged_model,
            stage_dir,
            source_repo=src_repo,
            source_rev=src.source.revision,
        )
        print(f"[FINALIZE] model.miv done bytes={model_info['bytes']} ({model_info['bytes'] / GB:.3f} GB)", flush=True)
        mtp_info = None
        if staged_mtp:
            print(f"[FINALIZE] writing mtp.miv ({len(staged_mtp)} objects) ...", flush=True)
            mtp_info = _finalize_miv_v2_from_staged(
                out_dir / "mtp.miv",
                staged_mtp,
                stage_dir,
                source_repo=src_repo,
                source_rev=src.source.revision,
            )
            print(f"[FINALIZE] mtp.miv done bytes={mtp_info['bytes']} ({mtp_info['bytes'] / GB:.3f} GB)", flush=True)
        engram_info = None
        if staged_engram:
            print(f"[FINALIZE] writing engram.miv ({len(staged_engram)} objects) ...", flush=True)
            engram_info = _finalize_miv_v2_from_staged(
                out_dir / "engram.miv",
                staged_engram,
                stage_dir,
                source_repo=src_repo,
                source_rev=src.source.revision,
            )
            print(f"[FINALIZE] engram.miv done bytes={engram_info['bytes']} ({engram_info['bytes'] / GB:.3f} GB)", flush=True)

        (out_dir / "config.json").write_text(
            json.dumps(src.config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        # Copy companion tokenizer / chat_template files if present on source and missing on output
        for extra_name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            src_extra = src_path / extra_name
            dst_extra = out_dir / extra_name
            if src_extra.is_file() and not dst_extra.exists():
                dst_extra.write_bytes(src_extra.read_bytes())
        engram_ht_info: dict[str, Any] | None = None
        if (src_path / "tokenizer.json").is_file() and src.text_cfg.get("engram_layer_ids"):
            try:
                import export_dsv41_engram_hash_table as eht  # type: ignore

                ht_out = out_dir / "engram_hash_table.json"
                ht_tmp = out_dir / f".engram_hash_table.json.tmp.{os.getpid()}"
                ht_payload = eht.export_engram_hash_table(src_path, ht_tmp)
                os.replace(ht_tmp, ht_out)
                engram_ht_info = {
                    "path": str(ht_out),
                    "bytes": int(ht_out.stat().st_size),
                    "compressed_vocab_size": int(ht_payload["compressed_vocab_size"]),
                    "n_hash_cols": int(ht_payload["n_hash_cols"]),
                }
            except ImportError:
                pass
        actual_model_b = int(model_info["bytes"])
        actual_mtp_b = (
            int(mtp_info["bytes"])
            if mtp_info
            else (int((out_dir / "mtp.miv").stat().st_size) if skip_mtp and (out_dir / "mtp.miv").is_file() else 0)
        )
        actual_engram_b = (
            int(engram_info["bytes"])
            if engram_info
            else (int((out_dir / "engram.miv").stat().st_size) if skip_engram and (out_dir / "engram.miv").is_file() else 0)
        )
        report = {
            "status": "completed",
            "tier": plan.tier,
            "rot_block": int(rot_block),
            "wo_a_format": wo_a_format,
            "mivt_layout": mivt_layout,
            "share_w2_isign": bool(share_w2_isign),
            "ldlq_damp_ratio": float(ldlq_damp_ratio),
            "w2_ldlq": bool(w2_ldlq),
            "no_ldlq": bool(no_ldlq),
            "skip_engram": bool(skip_engram),
            "skip_mtp": bool(skip_mtp),
            "stage_dir": str(stage_dir),
            "pair_consistency_ok": plan.pair_consistency_ok(),
            "target_resident_bytes": plan.target_resident_bytes,
            "actual_model_resident_bytes": actual_model_b,
            "actual_mtp_resident_bytes": actual_mtp_b,
            "actual_total_resident_bytes": actual_model_b + actual_mtp_b,
            "actual_engram_ssd_bytes": actual_engram_b,
            "routed_format_counts": plan.routed_format_counts(),
            "routed_by_proj_counts": plan.routed_by_proj_counts(),
            "category_budget_bytes": plan.breakdown_by_category(),
            "precision_tier_budget_bytes": plan.breakdown_by_tier(),
            "model_artifact": model_info,
            "mtp_artifact": mtp_info,
            "engram_artifact": engram_info,
            "engram_hash_table": engram_ht_info,
            "layer_patrol": layer_patrol,
            "host_resource_plan": host_schedule.to_dict(),
            "peak_rss_bytes": int(src.peak_rss_bytes),
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
        }
        _atomic_write_json(out_dir / "quant_report.json", report)
        return report


def _build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash MIVT2.5e Offline Encoder")
    p.add_argument("--source", type=Path, required=True, help="Official DeepSeek-V4.1 checkpoint or config.json path")
    p.add_argument("--output-dir", type=Path, required=False, help="Output .miv directory")
    p.add_argument("--stage-dir", type=Path, default=None, help="Optional staging directory (e.g. external SSD)")
    p.add_argument("--tier", choices=("A", "B", "C"), default="A")
    p.add_argument("--target-resident-gb", type=float, default=None)
    p.add_argument("--rot-block", type=int, choices=(64, 256), default=DEFAULT_ROT_BLOCK)
    p.add_argument("--wo-a-format", choices=("q8", "mivfp4"), default=DEFAULT_WO_A_FORMAT)
    p.add_argument("--share-w2-isign", action=argparse.BooleanOptionalAction, default=DEFAULT_SHARE_W2_ISIGN)
    p.add_argument("--calib-jsonl", type=Path, default=None)
    p.add_argument("--calib-cache", type=Path, default=None)
    p.add_argument("--calib-samples", type=int, default=16)
    p.add_argument("--calib-seq-len", type=int, default=64)
    p.add_argument("--engram-format", choices=("fp8", "q6"), default="fp8")
    p.add_argument("--no-mtp", action="store_true")
    p.add_argument("--with-vision", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after-layer", type=int, default=None)
    p.add_argument("--metal-dir", type=Path, default=None)
    p.add_argument("--no-metal", action="store_true")
    p.add_argument("--resource-profile", choices=hs.RESOURCE_PROFILES, default="auto")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--rss-limit-gib", type=float, default=None)
    p.add_argument("--ldlq-damp-ratio", type=float, default=0.05)
    p.add_argument("--w2-ldlq", action="store_true")
    p.add_argument("--no-ldlq", action="store_true")
    p.add_argument("--skip-engram", action="store_true")
    p.add_argument("--skip-mtp", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    if args.plan_only:
        cfg_file = args.source / "config.json" if args.source.is_dir() else args.source
        cfg = json.loads(Path(cfg_file).read_text(encoding="utf-8"))
        plan = plan_mivt_bit_budget(
            cfg,
            tier=args.tier,
            target_resident_gb=args.target_resident_gb,
            rot_block=args.rot_block,
            wo_a_format=args.wo_a_format,
            with_mtp=not args.no_mtp,
            with_vision=args.with_vision,
            engram_format=args.engram_format,
        )
        src_bytes = (
            sum(int(fp.stat().st_size) for fp in args.source.glob("*.safetensors") if fp.is_file())
            if args.source.is_dir()
            else 0
        )
        t_cfg = cfg.get("text_config", cfg)
        plan_trellis_dir = None if args.no_metal else mt.discover_metal_trellis_dir(args.metal_dir)
        host_schedule = resolve_mivt_host_schedule(
            metal_dir=plan_trellis_dir,
            use_metal=plan_trellis_dir is not None,
            source_bytes=src_bytes,
            max_layer_fp32_bytes=_estimate_dsv41_layer_fp32_bytes(cfg),
            resource_profile=args.resource_profile,
            rss_limit_gib=args.rss_limit_gib,
            workers=args.workers,
            sample_pn=max(64, int(t_cfg.get("moe_intermediate_size", 1536))),
            sample_pk=max(64, int(t_cfg.get("hidden_size", 5120))),
            sample_e_cnt=max(1, int(t_cfg.get("n_routed_experts", 384))),
        )
        print(
            json.dumps(
                {
                    "tier": plan.tier,
                    "rot_block": int(args.rot_block),
                    "wo_a_format": args.wo_a_format,
                    "share_w2_isign": bool(args.share_w2_isign),
                    "target_resident_gb": plan.target_resident_bytes / GB,
                    "planned_model_gb": round(plan.model_uma_bytes / GB, 4),
                    "planned_mtp_gb": round(plan.mtp_uma_bytes / GB, 4),
                    "planned_resident_gb": round(plan.total_uma_bytes / GB, 4),
                    "planned_resident_gib": round(plan.total_uma_bytes / GIB, 4),
                    "planned_engram_ssd_gb": round(plan.total_ssd_bytes / GB, 4),
                    "pair_consistency_ok": plan.pair_consistency_ok(),
                    "routed_format_counts": plan.routed_format_counts(),
                    "routed_by_proj_counts": plan.routed_by_proj_counts(),
                    "category_gb": {k: round(v / GB, 4) for k, v in plan.breakdown_by_category().items()},
                    "precision_tier_gb": {k: round(v / GB, 4) for k, v in plan.breakdown_by_tier().items()},
                    "host_resource_plan": host_schedule.to_dict(),
                },
                indent=2,
            )
        )
        return 0
    if args.output_dir is None:
        raise ValueError("--output-dir is required unless --plan-only is set")
    report = quantize_deepseek_v41_to_mivt(
        args.source,
        args.output_dir,
        tier=args.tier,
        target_resident_gb=args.target_resident_gb,
        rot_block=args.rot_block,
        wo_a_format=args.wo_a_format,
        share_w2_isign=args.share_w2_isign,
        stage_dir=args.stage_dir,
        calib_jsonl=args.calib_jsonl,
        calib_cache_dir=args.calib_cache,
        calib_samples=args.calib_samples,
        calib_seq_len=args.calib_seq_len,
        engram_format=args.engram_format,
        with_mtp=not args.no_mtp,
        with_vision=args.with_vision,
        metal_dir=args.metal_dir,
        use_metal=not args.no_metal,
        resource_profile=args.resource_profile,
        workers=args.workers,
        resume=args.resume,
        stop_after_layer=args.stop_after_layer,
        rss_limit_gib=args.rss_limit_gib,
        ldlq_damp_ratio=args.ldlq_damp_ratio,
        w2_ldlq=args.w2_ldlq,
        no_ldlq=args.no_ldlq,
        skip_engram=args.skip_engram,
        skip_mtp=args.skip_mtp,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
