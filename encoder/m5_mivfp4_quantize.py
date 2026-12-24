#!/usr/bin/env python3
"""M2: Native Apple M5 Ultra mivfp4 / mivfp4e 5-Stage Offline Quantizer & Closed-Loop Calibrator.

Implements Section 3 & Section 6.2 of `docs/roadmap/v0.05-mivfp4-native-plan.md`:
  - Stage 1: SpinQuant Cayley-SGD orthogonal rotations R_1 in SO(d_model) + ungated GQA R_2 in SO(d_head)
             with exact RMSNorm gamma absorption and companion MTP (`mtp.fc`) + DFlash2 (`dflash2.fc` /
             `dflash2.embed_tokens`) synchronous orthogonal absorption (0.00 ms runtime overhead).
  - Stage 2: AWQ / DuQuant exact channel smoothing on coupled `up_proj <-> down_proj` & `gdn_norm <-> out_proj`.
  - Stage 3: Canonical Pad-on-Pack (`align_up(K, 64)` & coupled FFN `align_up(N, 64)`) + full-projection `FWHT-64`.
  - Stage 4: Rotated-domain damped Cholesky GPTQ / LDLQ cross-group Hessian error propagation onto `MIV_GAUSS_I8`.
  - Stage 5: Simulated-A8 (`INT8 G=64`) `MACaQ` discrete coordinate flip (`nibble +- 1, u_s +- 1` + BF16 S_g refit)
             minimizing ||X_hat_A8 @ W_hat^T - X_fp @ W_fp^T||_F^2, plus `mivfp4e` (~4.65-4.75 bpw) mixed precision
             retaining `lm_head`, `moe_router`, `moe_shared_gate`, and top-K Hessian-sensitive layers in
             `oq_affine_q8_g64_bf16_v1` (`oq_nax_lane_g64_v2`).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Callable

import numpy as np

_HERE = Path(__file__).resolve().parent
for _packer_cand in (_HERE, _HERE.parent / "packer", _HERE.parent / "miv" / "tools"):
    if (_packer_cand / "m5_artifact.py").is_file() and str(_packer_cand) not in sys.path:
        sys.path.insert(0, str(_packer_cand))
        break
import m5_artifact as ma

ProgressCallback = Callable[[str, float, str, dict[str, Any] | None], None]

QWEN4_HC_QUANT_MODES = ("auto", "q8", "mivfp4_fwht64")
_QWEN4_HC_TARGET_USES = frozenset({"qwen4_hc_down", "qwen4_hc_up"})


def _current_peak_rss_bytes() -> int:
    """Return process peak RSS in bytes (macOS ru_maxrss is bytes; Linux is KiB)."""
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss
    return rss * 1024


def _check_rss_guardrail(rss_limit_gib: float | None, context: str) -> int:
    rss = _current_peak_rss_bytes()
    if rss_limit_gib is not None:
        limit_bytes = int(float(rss_limit_gib) * float(1 << 30))
        if rss > limit_bytes:
            raise MemoryError(
                f"RSS limit exceeded ({rss / float(1 << 30):.2f} GiB > {float(rss_limit_gib):.2f} GiB) at {context}"
            )
    return rss


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_savez(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Note: np.savez appends `.npz` if filename does not already end in `.npz`.
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.{threading.get_ident()}.npz")
    with tmp.open("wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _verify_payload_record_sha256(fd: int, file_size: int, rec: dict[str, Any]) -> bool:
    obj_end = int(rec.get("object_offset", 0)) + int(rec.get("object_bytes", 0))
    if obj_end > file_size:
        return False
    for pl in rec.get("planes", ()):
        p_off = int(pl["offset"])
        p_len = int(pl["bytes"])
        if p_off < 0 or p_len < 0 or p_off + p_len > file_size:
            return False
        h = hashlib.sha256()
        done = 0
        while done < p_len:
            chunk = os.pread(fd, min(16 * 1024 * 1024, p_len - done), p_off + done)
            if not chunk:
                return False
            h.update(chunk)
            done += len(chunk)
        if h.hexdigest() != str(pl["sha256"]):
            return False
    return True


def _resume_dir_for_target(out_target: Path, art_out: Path, emit_model_dir: bool) -> Path:
    if emit_model_dir:
        return out_target / ".mivfp4_resume"
    return art_out.parent / f".{art_out.stem}.mivfp4_resume"


def _normalize_quantize_qwen4_hc(mode: str | None) -> str:
    val = "auto" if mode is None else str(mode).strip().lower()
    if val not in QWEN4_HC_QUANT_MODES:
        raise ValueError(
            f"Unsupported quantize_qwen4_hc={mode!r}; expected one of {QWEN4_HC_QUANT_MODES}"
        )
    return val


def _resolve_quantize_qwen4_hc(
    mode: str | None,
    *,
    is_qwen4: bool = False,
    route: str = "mivfp4e",
) -> str:
    val = _normalize_quantize_qwen4_hc(mode)
    if val == "auto":
        return "mivfp4_fwht64" if (is_qwen4 and route != "transcode") else "q8"
    return val


def _resolve_colocate_moe_gate_up(
    colocate_moe_gate_up: bool | None,
    *,
    is_qwen4: bool,
    route: str,
    nax_pretile: bool,
) -> bool:
    if colocate_moe_gate_up is None:
        return bool(is_qwen4 and route in ("mivfp4e", "mivfp4") and nax_pretile)
    if colocate_moe_gate_up and not nax_pretile:
        raise ValueError("--colocate-moe-gate-up requires --nax-pretile")
    return bool(colocate_moe_gate_up)


def _is_qwen4_hc_forced_q8(
    name: str,
    shape: tuple[int, ...] | list[int],
    *,
    hc_mivfp4_fwht64: bool,
    keep_mtp_hc_q8: bool,
    route: str,
) -> bool:
    if route == "transcode" or len(shape) != 2:
        return False
    use = ma.infer_weight_use(name)
    if use == "qwen4_hc_inject":
        return bool(hc_mivfp4_fwht64 or route == "mivfp4e")
    if use in _QWEN4_HC_TARGET_USES:
        if hc_mivfp4_fwht64:
            k = int(shape[-1])
            return bool((keep_mtp_hc_q8 and ma._is_mtp_object_name(name)) or k < 64 or (k % 64) != 0)
        return route == "mivfp4e"
    return False


def _effective_linear_shape(
    raw_shape: tuple[int, ...] | list[int],
    pad_rule: tuple[str, int, int] | None,
) -> tuple[int, ...]:
    shp = tuple(int(d) for d in raw_shape)
    if pad_rule is None:
        return shp
    axis_role, _, f_pad = pad_rule
    if axis_role == "out":
        return (*shp[:-2], f_pad, shp[-1])
    return (*shp[:-1], f_pad)


def _discover_colocated_moe_pairs(
    linear_specs: dict[str, dict[str, Any]],
    *,
    coupled_pad_map: dict[str, tuple[str, int, int]],
    enabled: bool,
    nax_pretile: bool,
    route: str,
    q8_modules: set[str] | frozenset[str] = frozenset(),
) -> tuple[dict[str, str], dict[str, str]]:
    """Find routed 3D MoE `(gate_proj, up_proj)` pairs eligible for single-pass P3 co-location."""
    coloc_gate_to_up: dict[str, str] = {}
    coloc_up_to_gate: dict[str, str] = {}
    if not enabled or not nax_pretile or route == "transcode":
        return coloc_gate_to_up, coloc_up_to_gate
    for name in sorted(linear_specs):
        if name in q8_modules or not name.endswith(".gate_proj"):
            continue
        if ma.infer_weight_use(name) != "moe_expert_gate":
            continue
        gate_shape = _effective_linear_shape(
            linear_specs[name]["raw_shape"], coupled_pad_map.get(name)
        )
        if len(gate_shape) != 3:
            continue
        up_name = name[: -len(".gate_proj")] + ".up_proj"
        if up_name not in linear_specs or up_name in q8_modules:
            continue
        if ma.infer_weight_use(up_name) != "moe_expert_up":
            continue
        up_shape = _effective_linear_shape(
            linear_specs[up_name]["raw_shape"], coupled_pad_map.get(up_name)
        )
        if up_shape != gate_shape:
            continue
        coloc_gate_to_up[name] = up_name
        coloc_up_to_gate[up_name] = name
    return coloc_gate_to_up, coloc_up_to_gate


def _sqnr_db_from_sums(sig_sq: float, sse: float) -> float:
    if sse <= 0.0:
        return float("inf")
    if sig_sq <= 0.0:
        return 0.0
    return 10.0 * math.log10(sig_sq / sse)


def _resolve_hc_norm_tensor_name(
    source: ma.SafeTensorSource,
    hc_module_name: str,
) -> str | None:
    if "." not in hc_module_name:
        return None
    hc_prefix = hc_module_name.rsplit(".", 1)[0]
    for cand in (f"{hc_prefix}.hc_norm.weight", f"{hc_prefix}.hc_norm"):
        if cand in source.tensors:
            return cand
    return None


def _hc_module_prefix(name: str) -> str | None:
    """Return the HC module prefix for a Qwen4 HC down/up matrix, else None.

    Applies identically to both Qwen4 dual-model geometries:
    - Qwen4-35B-A3B: h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256
      (<2048, 256>), 256x8 MoE, 30L GDN + 10L QSA.
    - Qwen3.8-Flash-Next: h=2560, f=640, shared_f=640, hc_count=4, hc_lowrank=320
      (<2560, 320>), 512x10 MoE, 36L GDN + 12L QSA.
    """
    base = name[: -len(".weight")] if name.endswith(".weight") else name
    if "." not in base:
        return None
    if ma.infer_weight_use(base) not in _QWEN4_HC_TARGET_USES:
        return None
    return base.rsplit(".", 1)[0]


def _validate_qwen4_hc_fast_kernel_contract(
    object_records: list[dict[str, Any]],
    *,
    nax_pretile: bool,
) -> None:
    """Self-check Qwen4 HC manifest homogeneity against runtime fast-kernel gates.

    Covers both Qwen4-35B-A3B (<2048, 256>, 256x8 MoE, 30L GDN + 10L QSA) and
    Qwen3.8-Flash-Next (<2560, 320>, 512x10 MoE, 36L GDN + 12L QSA):
    - Under hc_mivfp4_fwht64, every HC module prefix's (down, up) pair must share
      identical (format, layout, input_transform): either both
      (mivfp4_gauss_g64_s16_v1, mivfp4_nax_lane_g64_v2, fwht64) for runtime
      pure_miv_fwht fast kernels, or both
      (oq_affine_q8_g64_bf16_v1, oq_nax_lane_g64_v2, none) for runtime q8_t512
      fast kernels (with rowsplit layouts when nax_pretile=False).
    - Every qwen4_hc_inject matrix must remain oq_affine_q8_g64_bf16_v1 with
      input_transform == "none".
    """
    exp_miv_layout = "mivfp4_nax_lane_g64_v2" if nax_pretile else "mivfp4_rowsplit_g64_v1"
    exp_q8_layout = "oq_nax_lane_g64_v2" if nax_pretile else "oq_rowsplit_k128_v1"
    allowed_miv = ("mivfp4_gauss_g64_s16_v1", exp_miv_layout, "fwht64")
    allowed_q8 = ("oq_affine_q8_g64_bf16_v1", exp_q8_layout, "none")

    hc_pairs: dict[str, dict[str, tuple[str, str, str, str]]] = {}
    for rec in object_records:
        name = str(rec.get("name", ""))
        use = ma.infer_weight_use(name)
        fmt = str(rec.get("format", ""))
        layout = str(rec.get("layout", ""))
        xform = str(rec.get("input_transform", "none"))
        if use == "qwen4_hc_inject":
            if fmt != "oq_affine_q8_g64_bf16_v1" or xform != "none":
                raise ValueError(
                    f"Qwen4 HC contract violation on {name}: expected "
                    f"oq_affine_q8_g64_bf16_v1 + input_transform='none', "
                    f"got format={fmt!r}, layout={layout!r}, input_transform={xform!r}"
                )
        elif use in _QWEN4_HC_TARGET_USES:
            sig = (fmt, layout, xform)
            if sig not in (allowed_miv, allowed_q8):
                raise ValueError(
                    f"Qwen4 HC contract violation on {name}: unexpected "
                    f"(format, layout, input_transform)={sig!r}; expected "
                    f"{allowed_miv!r} or {allowed_q8!r}"
                )
            hc_prefix = _hc_module_prefix(name)
            if hc_prefix is not None:
                hc_pairs.setdefault(hc_prefix, {})[use] = (name, fmt, layout, xform)

    for hc_prefix, members in sorted(hc_pairs.items()):
        if "qwen4_hc_down" in members and "qwen4_hc_up" in members:
            dn = members["qwen4_hc_down"]
            up = members["qwen4_hc_up"]
            if dn[1:] != up[1:]:
                raise ValueError(
                    f"Qwen4 HC pair homogeneity violation under {hc_prefix}: "
                    f"down={dn[0]} has {dn[1:]!r} while up={up[0]} has {up[1:]!r}"
                )

_TOKENIZER_SIDE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "generation_config.json",
    "merges.txt",
    "vocab.json",
    "tokenizer.model",
    "tiktoken.model",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
)


@dataclass(frozen=True)
class SourceClassification:
    kind: str  # "full_precision" | "fp8" | "mxfp4" | "nvfp4" | "mxfp4_fp8" | "nvfp4_fp8" | "oq_affine" | "miv" | "unsupported"
    recommended_tier: str  # "mivfp4e" | "transcode" | "blocked"
    allow_mivfp4: bool
    allow_transcode: bool
    allow_as_sensitivity: bool
    reason: str = ""


def classify_mivfp4_headers(
    cfg: dict[str, Any], tensor_headers: dict[str, Any]
) -> SourceClassification:
    """Pure in-memory O(1) classifier operating solely on config + tensor headers (zero weight I/O)."""
    tensors, _ = ma.coerce_tensor_headers(tensor_headers)
    text_cfg, _ = ma._normalize_model_config(cfg)
    has_hc = int(text_cfg.get("hc_count") or 1) > 1 or any(
        ".attn_hyper_connection." in ("." + n) for n in tensors
    )
    ple_only_affine = False
    if has_hc or any(".ple_embedding.ngram_embedding." in n for n in tensors):
        backbone = {n: t for n, t in tensors.items() if ".ple_embedding.ngram_embedding." not in n}
        ple_only_affine = any(n.endswith(".biases") for n in tensors) and not any(
            n.endswith(".biases") for n in backbone
        )
        if ple_only_affine:
            tensors = backbone
    if ma._is_dflash2_config(cfg):
        raw_ic = cfg.get("is_causal")
        if raw_ic is not None and not isinstance(raw_ic, bool):
            return SourceClassification(
                kind="unsupported",
                recommended_tier="blocked",
                allow_mivfp4=False,
                allow_transcode=False,
                allow_as_sensitivity=False,
                reason=f"DFlash2 config.json has non-boolean is_causal={raw_ic!r}.",
            )
        # [MODEL:Qwen4-35B-A3B] Lock native BF16 as recommended companion draft tier for Qwen4-35B-A3B DFlash2.
        df_sub = cfg.get("dflash_config") if isinstance(cfg.get("dflash_config"), dict) else {}
        is_qwen4_35b_a3b_df = (
            int(cfg.get("hidden_size") or 0) == 2048
            and int(cfg.get("intermediate_size") or 0) == 6144
            and int(cfg.get("num_hidden_layers") or 0) == 5
            and len(df_sub.get("target_layer_ids") or ()) == 5
        )
        return SourceClassification(
            kind="dflash2",
            recommended_tier="bf16" if is_qwen4_35b_a3b_df else "q8",
            allow_mivfp4=True,
            allow_transcode=False,
            allow_as_sensitivity=False,
            reason="DFlash2 speculative draft checkpoint -> eligible for BF16 / Q8 native .miv packing.",
        )
    qspec = ma.quant_spec(cfg, "")
    qmode = str(qspec.get("mode") or qspec.get("quant_method") or "").lower()
    has_packed = any(n.endswith(".weight_packed") for n in tensors)
    has_biases = any(n.endswith(".biases") for n in tensors)
    has_u8_4bit = any(
        n.endswith(".weight")
        and info.dtype in ("U8", "I8", "U32")
        and (
            (n[: -len(".weight")] + ".scales") in tensors
            or (n[: -len(".weight")] + ".weight_scale") in tensors
        )
        and (n[: -len(".weight")] + ".biases") not in tensors
        for n, info in tensors.items()
    )
    has_fp8_weights = any(
        n.endswith(".weight") and info.dtype in ma._FP8_DTYPES
        for n, info in tensors.items()
    )

    if has_biases or (qmode == "affine" and not ple_only_affine):
        return SourceClassification(
            kind="oq_affine",
            recommended_tier="blocked",
            allow_mivfp4=False,
            allow_transcode=False,
            allow_as_sensitivity=True,
            reason=(
                "[oq_requant_forbidden] oQ4e / MLX affine checkpoints already run natively at 163+ TFLOPS "
                "INT8xINT8 via oq_nax_lane_g64_v2; secondary 4-bit re-quantization to MIVFP4 is forbidden. "
                "Load directly or select as a 4x-lower-memory Sensitivity model."
            ),
        )

    if has_packed or has_u8_4bit or qmode in ("mxfp4", "nvfp4", "compressed-tensors"):
        is_nv = (
            qmode == "nvfp4"
            or any(
                n.endswith((".scales", ".weight_scale")) and info.dtype in ma._FP8_DTYPES
                for n, info in tensors.items()
            )
            or any(
                n.endswith(".weight_packed")
                and (n[: -len(".weight_packed")] + ".weight_scale") in tensors
                and int(tensors[n[: -len(".weight_packed")] + ".weight_scale"].shape[-1]) * 16
                == int(tensors[n].shape[-1]) * 2
                for n in tensors
            )
        )
        base_kind = "nvfp4" if is_nv else "mxfp4"
        if has_fp8_weights:
            kind = f"{base_kind}_fp8"
            return SourceClassification(
                kind=kind,
                recommended_tier="transcode",
                allow_mivfp4=False,
                allow_transcode=True,
                allow_as_sensitivity=True,
                reason=(
                    f"Mixed {base_kind.upper()} + FP8 source -> 4-bit layers transcode to "
                    "mivfp4_e2m1_g64_s16_v1 and FP8 sensitive layers promote to isomorphic "
                    "oq_affine_q8_g64_bf16_v1 (oq_nax_lane_g64_v2)."
                ),
            )
        return SourceClassification(
            kind=base_kind,
            recommended_tier="transcode",
            allow_mivfp4=False,
            allow_transcode=True,
            allow_as_sensitivity=True,
            reason=f"{base_kind.upper()} source -> eligible for fast lossless transcoding to mivfp4_e2m1_g64_s16_v1.",
        )

    if has_fp8_weights or qmode in ("fp8", "fbgemm_fp8", "finegrained_fp8", "quark"):
        return SourceClassification(
            kind="fp8",
            recommended_tier="mivfp4e",
            allow_mivfp4=True,
            allow_transcode=False,
            allow_as_sensitivity=True,
            reason="FP8 source checkpoint -> eligible for MIVFP4e / MIVFP4 SpinQuant+W4A8 quantization.",
        )

    has_float = any(
        n.endswith(".weight") and info.dtype in ("BF16", "F16", "F32")
        for n, info in tensors.items()
    )
    if has_float:
        return SourceClassification(
            kind="full_precision",
            recommended_tier="mivfp4e",
            allow_mivfp4=True,
            allow_transcode=False,
            allow_as_sensitivity=False,
            reason="Full-precision source -> eligible for MIVFP4e / MIVFP4 SpinQuant+W4A8 quantization.",
        )
    return SourceClassification(
        kind="unsupported",
        recommended_tier="blocked",
        allow_mivfp4=False,
        allow_transcode=False,
        allow_as_sensitivity=False,
        reason="Unrecognized weight tensor dtypes in source checkpoint.",
    )


def classify_mivfp4_source(model_dir: Path | str) -> SourceClassification:
    """O(1) (< 5 ms) header-only source classifier & guardrail for MIVFP4 UI and CLI (zero mmap)."""
    mdir = Path(model_dir).expanduser()
    if not mdir.is_dir() or not (mdir / "config.json").is_file():
        return SourceClassification(
            kind="unsupported",
            recommended_tier="blocked",
            allow_mivfp4=False,
            allow_transcode=False,
            allow_as_sensitivity=False,
            reason=f"Missing config.json in '{mdir}'",
        )

    has_st = any(
        f.is_file()
        and f.suffix.lower() == ".safetensors"
        and not f.name.startswith(".")
        and f.name.lower() != "miv_rotation_basis.safetensors"
        for f in mdir.iterdir()
    )
    has_miv = any(
        f.is_file()
        and f.suffix.lower() in (".miv", ".omlxm5")
        and f.name.lower() not in ("mtp.miv", "mtp.omlxm5", "engram.miv", "engram.omlxm5")
        and not f.name.lower().startswith("engram_")
        for f in mdir.iterdir()
    )
    if has_miv and not has_st:
        return SourceClassification(
            kind="miv",
            recommended_tier="blocked",
            allow_mivfp4=False,
            allow_transcode=False,
            allow_as_sensitivity=False,
            reason="Model is already packed in native .miv format.",
        )

    try:
        cfg, tensors = ma._read_checkpoint_headers_fast(mdir)
        return classify_mivfp4_headers(cfg, tensors)
    except Exception as exc:
        return SourceClassification(
            kind="unsupported",
            recommended_tier="blocked",
            allow_mivfp4=False,
            allow_transcode=False,
            allow_as_sensitivity=False,
            reason=str(exc),
        )


def simulate_apple10_a8_g64(x_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact software model of Apple10 runtime symmetric INT8 G=64 activation quantizer.

    Matches `omlx_m5_quantize_a8_g64` / `omlx_m5_fwht64_quantize_a8_g64`:
      sa_g = amax(|x_g|) / 127.0f
      qa_i = clamp(rint(x_i / sa_g), -127, 127)
      x_hat_i = sa_g * float(qa_i)

    Returns (x_hat_f32 [..., padded_k], qa_i8 [..., padded_k], sa_f32 [..., padded_k // 64]).
    """
    arr = np.asarray(x_f32, dtype=np.float32)
    leading = arr.shape[:-1]
    k = int(arr.shape[-1])
    padded_k = ma.align_up(k, 64)
    rows = ma.product(leading)
    x2d = arr.reshape(rows, k)
    if padded_k != k:
        pad = np.zeros((rows, padded_k), dtype=np.float32)
        pad[:, :k] = x2d
        x2d = pad
    g64 = padded_k // 64
    xg = x2d.reshape(rows, g64, 64)
    amax = np.max(np.abs(xg), axis=2)
    sa = amax * np.float32(1.0 / 127.0)
    pos = sa > np.float32(0.0)
    inv_sa = np.where(pos, np.float32(1.0) / np.where(pos, sa, np.float32(1.0)), np.float32(0.0))
    qa = np.clip(np.rint(xg * inv_sa[:, :, None]), -127.0, 127.0).astype(np.int8)
    x_hat = (qa.astype(np.float32) * sa[:, :, None]).reshape(*leading, padded_k)
    return x_hat, qa.reshape(*leading, padded_k), sa.reshape(*leading, g64)


def _sylvester_hadamard(n: int) -> np.ndarray:
    """Normalized n x n Sylvester Walsh-Hadamard matrix (n must be power of 2)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Sylvester Hadamard requires power-of-2 size, got {n}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h * np.float32(1.0 / math.sqrt(float(n)))


def _initial_so_matrix(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Construct an outlier-dispersing initial R_0 in SO(dim) (R_0^T R_0 = I, det(R_0) = +1) without O(dim^3) slogdet."""
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=dim)
    neg_parity = int(np.sum(signs < 0.0)) % 2
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        pow2 = dim & -dim
        if pow2 == dim and dim >= 2:
            # det(H_2) = -1; det(H_{2^k}) = +1 for all k >= 2 (Sylvester Kronecker product).
            base_neg = 1 if dim == 2 else 0
            if (neg_parity ^ base_neg) != 0:
                signs[-1] = -signs[-1]
            q = _sylvester_hadamard(dim).astype(np.float64) * signs[:, None]
        elif pow2 >= 16 and dim // pow2 <= 64:
            # det(q_small kron H_{pow2}) = det(q_small)^{pow2} * det(H_{pow2})^{blocks} = (+-1)^{even} * (+1) = +1.
            if neg_parity != 0:
                signs[-1] = -signs[-1]
            blocks = dim // pow2
            h_blk = _sylvester_hadamard(pow2).astype(np.float64)
            q_small, r_small = np.linalg.qr(rng.standard_normal((blocks, blocks)))
            diag_s = np.where(np.diag(r_small) >= 0.0, 1.0, -1.0)
            q_small = q_small * diag_s[None, :]
            q = np.kron(q_small, h_blk) * signs[:, None]
        else:
            z = rng.standard_normal((dim, dim))
            q, r = np.linalg.qr(z)
            diag_s = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
            q = (q * diag_s[None, :]) * signs[:, None]
            sign_det, _ = np.linalg.slogdet(q)
            if sign_det < 0.0:
                q[:, -1] = -q[:, -1]
    return np.ascontiguousarray(q, dtype=np.float64)


def _group_kurtosis_loss_and_dy(
    y_f64: np.ndarray, group_size: int
) -> tuple[float, np.ndarray]:
    """Normalized group-L4 kurtosis objective and dL/dY [M, dim] evaluated directly on Y = X @ R."""
    m, dim = y_f64.shape
    gw = min(group_size, dim)
    while dim % gw != 0 and gw > 1:
        gw //= 2
    if gw <= 1:
        return 0.0, np.zeros_like(y_f64)
    g_cnt = dim // gw
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        yg = y_f64.reshape(m, g_cnt, gw)
        y2 = yg * yg
        y4 = y2 * y2
        eps = 1e-8
        u = np.mean(y4, axis=2)  # [M, G]
        v = np.mean(y2, axis=2) + eps  # [M, G]
        inv_v2 = 1.0 / (v * v)
        loss = float(np.mean(u * inv_v2))
        scale = 4.0 / float(m * g_cnt * gw)
        dy_g = scale * inv_v2[:, :, None] * (yg * y2 - (u / v)[:, :, None] * yg)
    return loss, dy_g.reshape(m, dim)


def _group_kurtosis_loss_and_grad(
    x_f64: np.ndarray, r_f64: np.ndarray, group_size: int
) -> tuple[float, np.ndarray]:
    """Normalized group-L4 kurtosis objective and analytical Euclidean gradient dL/dR."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        y = x_f64 @ r_f64  # [M, dim]
        loss, dy = _group_kurtosis_loss_and_dy(y, group_size)
        grad_r = x_f64.T @ dy
    return loss, grad_r


def _newton_schulz_orthogonalize(
    r_f64: np.ndarray, *, max_iters: int = 6, tol: float = 1e-6
) -> tuple[np.ndarray, float]:
    """Fast GEMM-only Newton-Schulz orthogonal reprojection R <- 0.5 * R @ (3I - R^T R) preserving det=+1."""
    dim = int(r_f64.shape[0])
    r = r_f64
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        gram = r.T @ r
        gram.flat[:: dim + 1] -= 1.0
        ortho_err = float(np.max(np.abs(gram)))
        for _ in range(max_iters):
            if not math.isfinite(ortho_err) or ortho_err <= tol:
                break
            # gram currently holds (R^T R - I), so (3I - R^T R) = 2I - (R^T R - I) = -gram + 2I
            m_ns = -gram
            m_ns.flat[:: dim + 1] += 2.0
            r = 0.5 * (r @ m_ns)
            gram = r.T @ r
            gram.flat[:: dim + 1] -= 1.0
            ortho_err = float(np.max(np.abs(gram)))
        if not math.isfinite(ortho_err) or ortho_err > 1e-4:
            # Rare fallback only if Newton-Schulz diverges
            u_svd, _, vt_svd = np.linalg.svd(r, full_matrices=False)
            r = u_svd @ vt_svd
            if np.linalg.slogdet(r)[0] < 0.0:
                u_svd[:, -1] = -u_svd[:, -1]
                r = u_svd @ vt_svd
            gram = r.T @ r
            gram.flat[:: dim + 1] -= 1.0
            ortho_err = float(np.max(np.abs(gram)))
    return r, ortho_err


def learn_spinquant_orthogonal_cayley(
    samples_f32: np.ndarray,
    *,
    steps: int = 20,
    lr: float = 0.18,
    group_size: int = 64,
    seed: int = 20261128,
    progress_cb: ProgressCallback | None = None,
    progress_range: tuple[float, float] = (30.0, 34.0),
    label: str = "SpinQuant R_1",
) -> tuple[np.ndarray, dict[str, float]]:
    """Learn SpinQuant orthogonal rotation R in SO(dim) via low-rank Sherman-Morrison-Woodbury Cayley-SGD.

    Exploits rank(grad_r = X^T dY) <= M <= 512 so rank(A_skew = grad_r R^T - R grad_r^T) <= 2M:
      A_skew = U V^T,  U = [X^T, R dY^T] in R^{h x 2M},  V = [R dY^T, -X^T] in R^{h x 2M}
      (I + tau U V^T)^{-1} (I - tau U V^T) R = R - 2 tau U (I_{2M} + tau V^T U)^{-1} (V^T R)
    reducing linear solves from O(h^3) to O((2M)^3) + O(h^2 M), and finishes with GEMM-only
    Newton-Schulz orthogonal reprojection (avoiding h x h dense solve & SVD bottlenecks).
    """
    x = np.asarray(samples_f32, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError(f"samples_f32 must be 2D with dim >= 2, got {x.shape}")
    if x.shape[0] > 512:
        idx = np.linspace(0, x.shape[0] - 1, 512, dtype=np.int64)
        x = x[idx]
    row_rms = np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-12)
    x_norm = np.ascontiguousarray(x / np.maximum(row_rms, 1e-8), dtype=np.float64)

    m, dim = int(x_norm.shape[0]), int(x_norm.shape[1])
    total_steps = max(0, int(steps))
    rng = np.random.default_rng(seed)
    p0, p1 = float(progress_range[0]), float(progress_range[1])

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        eye_loss, _ = _group_kurtosis_loss_and_dy(x_norm, group_size)
        r_cur = _initial_so_matrix(dim, rng)
        y_cur = x_norm @ r_cur
        cur_loss, dy = _group_kurtosis_loss_and_dy(y_cur, group_size)
        init_loss = cur_loss

        use_woodbury = (2 * m) < dim
        if use_woodbury:
            p_mat = np.ascontiguousarray(x_norm.T)  # [dim, m]
            c_xx = x_norm @ p_mat  # [m, m]
            eye_2m = np.eye(2 * m, dtype=np.float64)
            w_mat = np.empty((2 * m, 2 * m), dtype=np.float64)
            for step_i in range(total_steps):
                if progress_cb is not None:
                    pct = p0 + (p1 - p0) * (step_i / max(total_steps, 1))
                    progress_cb(
                        "imatrix",
                        pct,
                        f"{label} SO({dim}) Cayley step {step_i + 1}/{total_steps} (kurt={cur_loss:.3f})",
                        None,
                    )
                q_mat = r_cur @ dy.T  # [dim, m]
                c_xq = y_cur @ dy.T  # [m, m] == X @ Q
                c_qq = q_mat.T @ q_mat  # [m, m]
                # W = V^T @ U = [[Q^T P, Q^T Q], [-P^T P, -P^T Q]]
                w_mat[:m, :m] = c_xq.T
                w_mat[:m, m:] = c_qq
                w_mat[m:, :m] = -c_xx
                w_mat[m:, m:] = -c_xq
                frob_sq = float(-np.sum(w_mat * w_mat.T))
                if not math.isfinite(frob_sq) or frob_sq <= 1e-24:
                    break
                frob = math.sqrt(frob_sq)

                vr = np.empty((2 * m, dim), dtype=np.float64)
                vr[:m, :] = q_mat.T @ r_cur
                vr[m:, :] = -y_cur
                xu = np.empty((m, 2 * m), dtype=np.float64)
                xu[:, :m] = c_xx
                xu[:, m:] = c_xq

                accepted = False
                step_eta = float(lr)
                for _bt in range(4):
                    tau = 0.5 * step_eta / frob
                    m_sys = eye_2m + tau * w_mat  # [2m, 2m]
                    try:
                        # Evaluate Y_cand = Y - 2*tau * (XU @ inv(I + tau W)) @ VR without touching R!
                        k_mat = np.linalg.solve(m_sys.T, xu.T).T  # [m, 2m]
                    except np.linalg.LinAlgError:
                        step_eta *= 0.4
                        continue
                    y_cand = y_cur - (2.0 * tau) * (k_mat @ vr)
                    cand_loss, cand_dy = _group_kurtosis_loss_and_dy(y_cand, group_size)
                    if math.isfinite(cand_loss) and cand_loss <= cur_loss:
                        z_mat = np.linalg.solve(m_sys, vr)  # [2m, dim]
                        r_cur -= (2.0 * tau) * (p_mat @ z_mat[:m, :] + q_mat @ z_mat[m:, :])
                        y_cur = y_cand
                        cur_loss = cand_loss
                        dy = cand_dy
                        accepted = True
                        break
                    step_eta *= 0.4
                if not accepted:
                    lr *= 0.5
                    if lr < 1e-4:
                        break
        else:
            eye = np.eye(dim, dtype=np.float64)
            grad_r = x_norm.T @ dy
            for step_i in range(total_steps):
                if progress_cb is not None:
                    pct = p0 + (p1 - p0) * (step_i / max(total_steps, 1))
                    progress_cb(
                        "imatrix",
                        pct,
                        f"{label} SO({dim}) Cayley step {step_i + 1}/{total_steps} (kurt={cur_loss:.3f})",
                        None,
                    )
                a_skew = grad_r @ r_cur.T - r_cur @ grad_r.T
                a_skew = 0.5 * (a_skew - a_skew.T)
                frob = float(np.linalg.norm(a_skew))
                if not math.isfinite(frob) or frob < 1e-12:
                    break
                a_unit = a_skew / frob
                accepted = False
                step_eta = float(lr)
                for _bt in range(4):
                    half_eta = 0.5 * step_eta
                    lhs = eye + half_eta * a_unit
                    rhs = (eye - half_eta * a_unit) @ r_cur
                    r_cand = np.linalg.solve(lhs, rhs)
                    cand_loss, cand_grad = _group_kurtosis_loss_and_grad(x_norm, r_cand, group_size)
                    if math.isfinite(cand_loss) and cand_loss <= cur_loss:
                        r_cur = r_cand
                        cur_loss = cand_loss
                        grad_r = cand_grad
                        accepted = True
                        break
                    step_eta *= 0.4
                if not accepted:
                    lr *= 0.5
                    if lr < 1e-4:
                        break

        r_cur, ortho_err = _newton_schulz_orthogonalize(r_cur, max_iters=6, tol=1e-6)
        if progress_cb is not None:
            progress_cb(
                "imatrix",
                p1,
                f"{label} SO({dim}) complete (kurt {eye_loss:.3f} -> {cur_loss:.3f}, ortho={ortho_err:.1e})",
                None,
            )

    if not np.all(np.isfinite(r_cur)):
        raise RuntimeError("SpinQuant Cayley-SGD produced non-finite rotation matrix")
    return np.ascontiguousarray(r_cur, dtype=np.float32), {
        "unrotated_kurtosis": eye_loss,
        "init_rotated_kurtosis": init_loss,
        "final_rotated_kurtosis": cur_loss,
        "orthogonality_max_err": ortho_err,
        "solver": "woodbury_lowrank" if use_woodbury else "dense_small",
    }


def absorb_r1_into_dflash2_arrays(
    fc_weight_f32: np.ndarray,
    r1_f32: np.ndarray,
    *,
    embed_weight_f32: np.ndarray | None = None,
    rotate_embed: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Synchronously absorb backbone SpinQuant R_1 into companion DFlash2 weights.

    `fc_weight_f32` has shape [h, K * h] (e.g. K = 5 target_layer_ids -> 5*h -> h).
    Right-multiplying by blkdiag(R_1, ..., R_1) maps rotated target hidden states
    [x_l1 R_1, ..., x_lK R_1] back to the exact original `context_raw` with 0.00 ms runtime cost:
      (x_li R_1) @ (W_fc,i R_1)^T = x_li R_1 R_1^T W_fc,i^T = x_li W_fc,i^T.
    Optionally also right-multiplies `embed_weight_f32` ([vocab, h]) by R_1 when requested.
    """
    fc = np.asarray(fc_weight_f32, dtype=np.float32)
    r1 = np.asarray(r1_f32, dtype=np.float32)
    h = int(r1.shape[0])
    if fc.ndim != 2 or fc.shape[0] != h or fc.shape[1] % h != 0:
        raise ValueError(f"dflash2.fc shape {fc.shape} incompatible with R_1 dim {h}")
    num_tap = fc.shape[1] // h
    fc_rot = (fc.reshape(h, num_tap, h) @ r1).reshape(h, num_tap * h)
    emb_rot: np.ndarray | None = None
    if embed_weight_f32 is not None:
        emb = np.asarray(embed_weight_f32, dtype=np.float32)
        emb_rot = np.ascontiguousarray(emb @ r1, dtype=np.float32) if rotate_embed else emb.copy()
    return np.ascontiguousarray(fc_rot, dtype=np.float32), emb_rot


def absorb_r1_into_mtp_fc(
    fc_weight_f32: np.ndarray,
    r1_f32: np.ndarray,
    *,
    gamma_emb_f32: np.ndarray | None = None,
    gamma_hid_f32: np.ndarray | None = None,
    left_unrotate_output: bool = True,
) -> np.ndarray:
    """Synchronously absorb SpinQuant blkdiag(R_1, R_1) (and optional stem norms) into `mtp.fc` ([h, 2*h])."""
    fc = np.asarray(fc_weight_f32, dtype=np.float32).copy()
    r1 = np.asarray(r1_f32, dtype=np.float32)
    h = int(r1.shape[0])
    if fc.shape != (h, 2 * h):
        raise ValueError(f"mtp.fc shape {fc.shape} != ({h}, {2 * h})")
    left_half = fc[:, :h]
    right_half = fc[:, h:]
    if gamma_emb_f32 is not None:
        left_half = left_half * np.asarray(gamma_emb_f32, dtype=np.float32)[None, :]
    if gamma_hid_f32 is not None:
        right_half = right_half * np.asarray(gamma_hid_f32, dtype=np.float32)[None, :]
    out = np.concatenate([left_half @ r1, right_half @ r1], axis=1)
    if left_unrotate_output:
        out = r1.T @ out
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_awq_coupled_smoothing(
    up_w_f32: np.ndarray,
    down_w_f32: np.ndarray,
    act_swiglu_f32: np.ndarray | None = None,
    *,
    alpha: float = 0.5,
    max_ratio: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stage 2: Exact AWQ / DuQuant channel smoothing on coupled `up_proj <-> down_proj`.

    For SwiGLU FFN `y = (SiLU(x @ W_gate^T) * (x @ W_up^T)) @ W_down^T`, scaling rows of `W_up`
    by `1 / s` and columns of `W_down` by `s` is a 100% algebraic identity even across nonlinear SiLU!
    Supports both 2D `[f, h]` / `[h, f]` and 3D MoE `[E, f, h]` / `[E, h, f]`.
    """
    up = np.asarray(up_w_f32, dtype=np.float32)
    down = np.asarray(down_w_f32, dtype=np.float32)
    eps = np.float32(1e-6)
    if up.ndim == 2:
        w_rms = np.sqrt(np.mean(down * down, axis=0) + eps)  # [f]
        if act_swiglu_f32 is not None and act_swiglu_f32.size > 0:
            a_rms = np.sqrt(np.mean(act_swiglu_f32.astype(np.float32) ** 2, axis=0) + eps)
        else:
            a_rms = np.sqrt(np.mean(up * up, axis=1) + eps)
        raw_s = np.power(np.maximum(a_rms, eps) / np.maximum(w_rms, eps), np.float32(alpha))
        med = np.median(raw_s)
        if med > 0:
            raw_s = raw_s / med
        scales = ma._snap_bf16_f32(np.clip(raw_s, np.float32(1.0 / max_ratio), np.float32(max_ratio)))
        scales = np.where(scales > np.float32(0.0), scales, np.float32(1.0))
        return (
            np.ascontiguousarray(up / scales[:, None], dtype=np.float32),
            np.ascontiguousarray(down * scales[None, :], dtype=np.float32),
            scales,
        )
    if up.ndim == 3:
        w_rms = np.sqrt(np.mean(down * down, axis=1) + eps)  # [E, f]
        a_rms = np.sqrt(np.mean(up * up, axis=2) + eps)  # [E, f]
        raw_s = np.power(np.maximum(a_rms, eps) / np.maximum(w_rms, eps), np.float32(alpha))
        med = np.median(raw_s, axis=1, keepdims=True)
        raw_s = raw_s / np.maximum(med, eps)
        scales = ma._snap_bf16_f32(np.clip(raw_s, np.float32(1.0 / max_ratio), np.float32(max_ratio)))
        scales = np.where(scales > np.float32(0.0), scales, np.float32(1.0))
        return (
            np.ascontiguousarray(up / scales[:, :, None], dtype=np.float32),
            np.ascontiguousarray(down * scales[:, None, :], dtype=np.float32),
            scales,
        )
    raise ValueError(f"Unsupported coupled FFN rank: up={up.shape}, down={down.shape}")


def gptq_mivfp4_quantize_2d(
    w_rot_f32: np.ndarray,
    gram_rot_f32: np.ndarray | None,
    *,
    x_rot_f32: np.ndarray | None = None,
    codebook: str = "gauss",
    damp_ratio: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Stage 4: Rotated-domain damped Block-64 Cholesky GPTQ / LDLQ onto `mivfp4_*_g64_s16_v1`.

    When low-rank calibration activations `x_rot_f32` (`T < padded_k`) are provided, runs an exact
    Woodbury low-rank Schur-complement block-64 GPTQ (`O(K * T^2)` instead of `O(K^3)`), which is
    mathematically identical to full dense Cholesky GPTQ while eliminating multi-GB Hessian buffers
    and 400x faster on `K = 17,408` FFN projections.
    """
    w_orig = np.asarray(w_rot_f32, dtype=np.float32)
    rows, logical_k = int(w_orig.shape[0]), int(w_orig.shape[1])
    padded_k = ma.align_up(logical_k, 64)
    sig_sq = ma._f64_sq_sum(w_orig)

    if x_rot_f32 is None and gram_rot_f32 is None:
        return ma.quantize_mivfp4_f32(w_orig, codebook=codebook)

    w_work = np.zeros((rows, padded_k), dtype=np.float32)
    w_work[:, :logical_k] = w_orig
    g64 = padded_k // 64
    out_codes = np.empty((rows, padded_k), dtype=np.uint8)
    out_ms = np.empty((rows, g64), dtype=np.uint32)

    # Fast exact Woodbury low-rank block-64 GPTQ when H = (1/T) X^T X + damp * I with T < padded_k!
    if x_rot_f32 is not None and x_rot_f32.ndim == 2 and 0 < x_rot_f32.shape[0] < padded_k:
        t_rows = int(x_rot_f32.shape[0])
        k_x = min(logical_k, int(x_rot_f32.shape[1]))
        z_f64 = np.zeros((t_rows, padded_k), dtype=np.float64)
        z_f64[:, :k_x] = np.asarray(x_rot_f32[:, :k_x], dtype=np.float64) * (1.0 / math.sqrt(float(t_rows)))
        col_diag = np.sum(z_f64 * z_f64, axis=0)
        diag_mean = float(np.mean(col_diag[:k_x])) if k_x > 0 else 1.0
        if not math.isfinite(diag_mean) or diag_mean <= 1e-12:
            return ma.quantize_mivfp4_f32(w_orig, codebook=codebook)
        damp = max(damp_ratio * diag_mean, 1e-7)
        inv_d = 1.0 / damp
        inv_d2 = inv_d * inv_d
        h_diag_f32 = np.maximum((col_diag + damp).astype(np.float32), np.float32(1e-6))
        z_f32 = np.ascontiguousarray(z_f64, dtype=np.float32)
        try:
            k_tt = np.eye(t_rows, dtype=np.float64) + inv_d * (z_f64 @ z_f64.T)
            l_tt = np.linalg.cholesky(0.5 * (k_tt + k_tt.T))
            m_mat = np.linalg.solve(l_tt.T, np.linalg.solve(l_tt, np.eye(t_rows, dtype=np.float64)))
            m_mat = 0.5 * (m_mat + m_mat.T)
            eye64 = np.eye(64, dtype=np.float64)
            # Lazy low-rank error accumulator: W_cur[:, c0:c1] == w_work[:, c0:c1] + acc_c @ Z[:, c0:c1]
            # Exact mathematical identity to full Cholesky GPTQ with O(K * T * rows) instead of O(K^2 * T * rows)!
            acc_c = np.zeros((rows, t_rows), dtype=np.float32)
            for g in range(g64):
                c0 = g * 64
                c1 = c0 + 64
                if g > 0:
                    w_blk = w_work[:, c0:c1] + acc_c @ z_f32[:, c0:c1]
                else:
                    w_blk = w_work[:, c0:c1]
                c_blk, m_blk, _, _ = ma.quantize_mivfp4_f32(
                    w_blk, codebook=codebook, hessian_diag=h_diag_f32[c0:c1], wls_iters=1, chunk_rows=rows
                )
                q_blk = ma.decode_mivfp4_arrays_f32(c_blk, m_blk, codebook)
                out_codes[:, c0:c1] = c_blk
                out_ms[:, g] = m_blk[:, 0]
                if c1 < padded_k:
                    z_g = z_f64[:, c0:c1]  # [T, 64]
                    p_g = m_mat @ z_g  # [T, 64]
                    hinv_gg = inv_d * eye64 - inv_d2 * (z_g.T @ p_g)
                    hinv_gg = 0.5 * (hinv_gg + hinv_gg.T)
                    l_gg = np.linalg.cholesky(hinv_gg)
                    err_blk = (w_blk - q_blk).astype(np.float64)  # [rows, 64]
                    s_err = np.linalg.solve(l_gg.T, np.linalg.solve(l_gg, err_blk.T)).T  # [rows, 64]
                    # Accumulate rank-T error update lazily (5 MB vs 356 MB per block!)
                    acc_c += (s_err @ p_g.T * inv_d2).astype(np.float32)
                    # Exact Schur complement update on T x T core matrix M!
                    v_g = np.linalg.solve(l_gg, p_g.T)  # [64, T]
                    m_mat = m_mat + inv_d2 * (v_g.T @ v_g)
                    m_mat = 0.5 * (m_mat + m_mat.T)
            recon = ma.decode_mivfp4_arrays_f32(out_codes, out_ms, codebook)[:, :logical_k]
            sse = ma._f64_sq_sum(recon - w_orig)
            return out_codes, out_ms, sse, sig_sq
        except np.linalg.LinAlgError:
            return ma.quantize_mivfp4_f32(w_work[:, :logical_k], codebook=codebook, hessian_diag=h_diag_f32[:logical_k])

    # Fallback dense Cholesky GPTQ when an explicit dense Gram matrix is provided directly
    h_mat = np.zeros((padded_k, padded_k), dtype=np.float64)
    g_in = (
        np.asarray(gram_rot_f32, dtype=np.float64)
        if gram_rot_f32 is not None
        else _gram_from_acts(x_rot_f32).astype(np.float64)
    )
    k_g = min(logical_k, g_in.shape[0])
    h_mat[:k_g, :k_g] = 0.5 * (g_in[:k_g, :k_g] + g_in[:k_g, :k_g].T)
    diag_mean = float(np.mean(np.diag(h_mat)[:k_g])) if k_g > 0 else 1.0
    if not math.isfinite(diag_mean) or diag_mean <= 1e-12:
        return ma.quantize_mivfp4_f32(w_orig, codebook=codebook)

    damp = max(damp_ratio * diag_mean, 1e-7)
    idx_diag = np.arange(padded_k)
    h_mat[idx_diag, idx_diag] += damp
    if padded_k > k_g:
        h_mat[k_g:, k_g:] = np.eye(padded_k - k_g, dtype=np.float64) * diag_mean

    try:
        l_chol = np.linalg.cholesky(h_mat)
        h_inv = np.linalg.solve(l_chol.T, np.linalg.solve(l_chol, np.eye(padded_k, dtype=np.float64)))
        # Upper Cholesky of H^-1: U^T @ U == H^-1 (classic GPTQ factor)
        u_inv = np.linalg.cholesky(0.5 * (h_inv + h_inv.T)).T
    except np.linalg.LinAlgError:
        h_diag = np.maximum(np.diag(h_mat).astype(np.float32), np.float32(1e-6))
        return ma.quantize_mivfp4_f32(w_work[:, :logical_k], codebook=codebook, hessian_diag=h_diag[:logical_k])

    h_diag_f32 = np.maximum(np.diag(h_mat).astype(np.float32), np.float32(1e-6))

    for g in range(g64):
        c0 = g * 64
        c1 = c0 + 64
        w_blk = w_work[:, c0:c1]
        c_blk, m_blk, _, _ = ma.quantize_mivfp4_f32(
            w_blk, codebook=codebook, hessian_diag=h_diag_f32[c0:c1], wls_iters=1, chunk_rows=rows
        )
        q_blk = ma.decode_mivfp4_arrays_f32(c_blk, m_blk, codebook)
        out_codes[:, c0:c1] = c_blk
        out_ms[:, g] = m_blk[:, 0]
        if c1 < padded_k:
            err_blk = (w_blk - q_blk).astype(np.float64)
            # Propagate block quantization error to remaining columns via U_inv[c0:c1, c1:]
            u_gg = u_inv[c0:c1, c0:c1]
            u_gr = u_inv[c0:c1, c1:]
            solved = np.linalg.solve(u_gg.T, err_blk.T).T  # err_blk @ inv(u_gg)
            w_work[:, c1:] -= (solved @ u_gr).astype(np.float32)

    recon = ma.decode_mivfp4_arrays_f32(out_codes, out_ms, codebook)[:, :logical_k]
    sse = ma._f64_sq_sum(recon - w_orig)
    return out_codes, out_ms, sse, sig_sq


def compute_block_udl_g64(
    h_in: np.ndarray,
    *,
    logical_k: int | None = None,
    damp_ratio: float = 0.015,
) -> tuple[list[np.ndarray], list[np.ndarray | None]]:
    """Compute block-64 reversed-Cholesky LDLQ factors for vectorized multi-expert propagation.

    Computes ``H_damped = R @ R^T`` where ``R`` is upper-triangular via reversed Cholesky.
    Returns ``(col_weights, u_tails)`` where ``col_weights[b]`` has length 64 and
    ``u_tails[b]`` is ``[64, (g64 - b - 1) * 64]`` so ``W[:, c1:] += (W_b - Q_b) @ u_tails[b]``
    satisfies ``((Eps @ (I - F)) @ R) == Eps @ block_diag(R)`` across all 64-col blocks.
    """
    g_in = np.asarray(h_in, dtype=np.float64)
    k_g = int(g_in.shape[0]) if logical_k is None else min(int(logical_k), int(g_in.shape[0]))
    padded_k = ma.align_up(k_g, 64)
    g64 = padded_k // 64
    h_sym = np.zeros((padded_k, padded_k), dtype=np.float64)
    if k_g > 0:
        h_sym[:k_g, :k_g] = 0.5 * (g_in[:k_g, :k_g] + g_in[:k_g, :k_g].T)
    diag_mean = float(np.mean(np.diag(h_sym)[:k_g])) if k_g > 0 else 1.0
    if not math.isfinite(diag_mean) or diag_mean <= 1e-12:
        diag_mean = 1.0
    if padded_k > k_g:
        h_sym[k_g:, k_g:] = np.eye(padded_k - k_g, dtype=np.float64) * diag_mean

    damp = max(damp_ratio * diag_mean, 1e-7)
    eye_k = np.eye(padded_k, dtype=np.float64)
    h_damped = h_sym + damp * eye_k
    for _ in range(4):
        try:
            c_rev = np.linalg.cholesky(h_damped[::-1, ::-1])
            break
        except np.linalg.LinAlgError:
            damp *= 4.0
            h_damped = h_sym + damp * eye_k
    else:
        c_rev = np.linalg.cholesky(eye_k * diag_mean)

    r_upper = np.ascontiguousarray(c_rev[::-1, ::-1], dtype=np.float64)
    bdiag = np.zeros((padded_k, padded_k), dtype=np.float64)
    col_weights: list[np.ndarray] = []
    for b in range(g64):
        sb = slice(b * 64, (b + 1) * 64)
        rbb = r_upper[sb, sb]
        bdiag[sb, sb] = rbb
        cw = np.sum(rbb * rbb, axis=1)
        mean_cw = max(float(np.mean(cw)), 1e-12)
        col_weights.append(np.maximum(cw / mean_cw, 1e-4).astype(np.float32))

    f_upper = eye_k - np.linalg.solve(r_upper.T, bdiag.T).T
    u_tails: list[np.ndarray | None] = [None] * g64
    for b in range(g64 - 1):
        u_tails[b] = np.ascontiguousarray(
            f_upper[b * 64 : (b + 1) * 64, (b + 1) * 64 :], dtype=np.float32
        )
    return col_weights, u_tails


def ldlq_mivfp4_quantize_2d(
    w_rot_f32: np.ndarray,
    col_weights: list[np.ndarray],
    u_tails: list[np.ndarray | None],
    *,
    codebook: str = "gauss",
    wls_iters: int = 1,
    quantize_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized block-64 LDLQ quantizer onto ``mivfp4_gauss_g64_s16_v1`` arrays."""
    w_cur = np.array(w_rot_f32, dtype=np.float32, copy=True)
    rows, padded_k = int(w_cur.shape[0]), int(w_cur.shape[1])
    g64 = padded_k // 64
    codes_u8 = np.empty((rows, padded_k), dtype=np.uint8)
    ms_u32 = np.empty((rows, g64), dtype=np.uint32)
    for b in range(g64):
        c0 = b * 64
        c1 = c0 + 64
        w_blk = np.ascontiguousarray(w_cur[:, c0:c1], dtype=np.float32)
        if quantize_fn is not None:
            c_blk, m_blk, _, _ = quantize_fn(w_blk)
        else:
            c_blk, m_blk, _, _ = ma.quantize_mivfp4_f32(
                w_blk,
                codebook=codebook,
                hessian_diag=col_weights[b],
                wls_iters=wls_iters,
                chunk_rows=rows,
            )
        codes_u8[:, c0:c1] = c_blk
        ms_u32[:, b] = m_blk[:, 0]
        if b + 1 < g64 and u_tails[b] is not None:
            q_blk = ma.decode_mivfp4_arrays_f32(c_blk, m_blk, codebook)
            err_b = (w_blk - q_blk).astype(np.float32, copy=False)
            np.add(w_cur[:, c1:], err_b @ u_tails[b], out=w_cur[:, c1:])
    return codes_u8, ms_u32


def refit_mivfp4_simulated_a8_scales_2d(
    w_fp_pad: np.ndarray,
    codes_u8: np.ndarray,
    ms_u32: np.ndarray,
    x_fp_pad: np.ndarray | None,
    *,
    codebook: str = "gauss",
    passes: int = 1,
) -> np.ndarray:
    """Block-64 closed-form Simulated-A8 (`INT8 G=64`) BF16 super-scale ``S_g`` refit.

    Preserves ``mivfp4_gauss_g64_s16_v1`` nibbles, sub-scales ``u_s``, and layout 100%,
    monotonically lowering ``||X_a8 @ W_q^T - X_fp @ W_fp^T||_F^2`` per row.
    """
    if x_fp_pad is None or x_fp_pad.shape[0] == 0:
        return ms_u32
    rows, padded_k = int(w_fp_pad.shape[0]), int(w_fp_pad.shape[1])
    g64 = padded_k // 64
    x_a8, _, _ = simulate_apple10_a8_g64(x_fp_pad)
    ms_out = np.array(ms_u32, dtype=np.uint32, copy=True)
    w_cur = ma.decode_mivfp4_arrays_f32(codes_u8, ms_out, codebook)
    res = (x_a8 @ w_cur.T - x_fp_pad @ w_fp_pad.T).astype(np.float32)
    row_loss = np.sum(res * res, axis=0, dtype=np.float64)

    for _ in range(max(1, int(passes))):
        for g in range(g64):
            c0 = g * 64
            c1 = c0 + 64
            s_cur = ((ms_out[:, g] & np.uint32(0xFFFF)) << np.uint32(16)).view(np.float32)
            valid_s = np.isfinite(s_cur) & (s_cur > np.float32(1e-12))
            q_norm_g = np.zeros((rows, 64), dtype=np.float32)
            if np.any(valid_s):
                q_norm_g[valid_s] = w_cur[valid_s, c0:c1] / s_cur[valid_s, None]
            v_g = (x_a8[:, c0:c1] @ q_norm_g.T).astype(np.float32)
            denom = np.sum(v_g * v_g, axis=0, dtype=np.float64)
            dot = np.sum(res * v_g, axis=0, dtype=np.float64)
            s_opt = s_cur.astype(np.float64) - np.where(
                denom > 1e-12, dot / np.maximum(denom, 1e-12), 0.0
            )
            s_cand = ma._snap_bf16_f32(np.clip(s_opt, 1e-7, 65504.0).astype(np.float32))
            delta_s = (s_cand - s_cur).astype(np.float32)
            new_loss = (
                row_loss
                + 2.0 * delta_s.astype(np.float64) * dot
                + (delta_s.astype(np.float64) ** 2) * denom
            )
            accept = (
                valid_s
                & (denom > 1e-12)
                & (s_opt > 1e-7)
                & (s_cand > np.float32(0.0))
                & (new_loss < row_loss - 1e-9)
            )
            if np.any(accept):
                res[:, accept] += v_g[:, accept] * delta_s[accept][None, :]
                w_cur[accept, c0:c1] = q_norm_g[accept] * s_cand[accept, None]
                row_loss[accept] = new_loss[accept]
                u16_s = ma._float32_to_bf16_u16(s_cand[accept]).astype(np.uint32)
                ms_out[accept, g] = (ms_out[accept, g] & np.uint32(0xFFFF0000)) | u16_s
    return ms_out


def macaq_simulated_a8_refine_2d(
    w_rot_f32: np.ndarray,
    codes_u8: np.ndarray,
    ms_u32: np.ndarray,
    x_rot_fp_f32: np.ndarray | None,
    *,
    codebook: str = "gauss",
    passes: int = 2,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Stage 5: Simulated-A8 (`INT8 G=64`) `MACaQ` discrete flip + BF16 S_g refit.

    Uses exact Block-64 Gram-projected residual updates (`grad_g = X_g^T @ R`, `G_g = X_g^T @ X_g`,
    single BLAS `R += X_g @ dW_g^T` per 64-col block) to eliminate per-column `[T, rows]` traffic
    while performing the exact coordinate-descent `(nibble +- 1, u_s +- 1, BF16 S_g)` minimization of:
      || X_hat_A8 @ W_hat^T - X_fp @ W_fp^T ||_F^2
    """
    if x_rot_fp_f32 is None or x_rot_fp_f32.shape[0] == 0:
        recon0 = ma.decode_mivfp4_arrays_f32(codes_u8, ms_u32, codebook)[:, : w_rot_f32.shape[1]]
        err0 = ma._f64_sq_sum(recon0 - w_rot_f32)
        return codes_u8, ms_u32, err0, err0

    _, unit_mag_i32, _, max_u, _ = ma._mivfp4_codebook_spec(codebook)
    pos_mags = unit_mag_i32[1:].astype(np.float32)
    levels_15 = np.concatenate([-pos_mags[::-1], np.array([0.0], dtype=np.float32), pos_mags])
    nib_to_lvl = np.array([7, 8, 9, 10, 11, 12, 13, 14, 7, 6, 5, 4, 3, 2, 1, 0], dtype=np.int32)
    lvl_to_nib = np.array([15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8)

    w_fp = np.asarray(w_rot_f32, dtype=np.float32)
    rows, logical_k = int(w_fp.shape[0]), int(w_fp.shape[1])
    padded_k = int(codes_u8.shape[1])
    g64 = padded_k // 64

    x_fp_pad = np.zeros((x_rot_fp_f32.shape[0], padded_k), dtype=np.float32)
    k_use = min(logical_k, x_rot_fp_f32.shape[1])
    x_fp_pad[:, :k_use] = x_rot_fp_f32[:, :k_use]
    x_a8, _, _ = simulate_apple10_a8_g64(x_fp_pad)  # [T, padded_k]

    w_fp_pad = np.zeros((rows, padded_k), dtype=np.float32)
    w_fp_pad[:, :logical_k] = w_fp

    y_fp = x_fp_pad @ w_fp_pad.T
    cur_codes = np.array(codes_u8, dtype=np.uint8, copy=True)
    cur_ms = np.array(ms_u32, dtype=np.uint32, copy=True)

    w_cur = ma.decode_mivfp4_arrays_f32(cur_codes, cur_ms, codebook)
    res = (x_a8 @ w_cur.T - y_fp).astype(np.float32)  # [T, rows]
    loss_before = ma._f64_sq_sum(res)

    lvl_idx = nib_to_lvl[cur_codes]  # [rows, padded_k]
    sg_f32 = ((cur_ms & np.uint32(0xFFFF)) << np.uint32(16)).view(np.float32)  # [rows, g64]
    u_sub = np.stack(
        [((cur_ms >> np.uint32(16 + 4 * s)) & np.uint32(0x0F)).astype(np.int32) for s in range(4)],
        axis=2,
    )  # [rows, g64, 4]

    # Precompute tiny 64x64 block Gram matrices once for all passes
    g_blks = [x_a8[:, g * 64 : (g + 1) * 64].T @ x_a8[:, g * 64 : (g + 1) * 64] for g in range(g64)]

    for _ in range(max(1, int(passes))):
        for g in range(g64):
            c0 = g * 64
            c1 = c0 + 64
            x_g = x_a8[:, c0:c1]  # [T, 64]
            gram_g = g_blks[g]  # [64, 64]
            # Exact initial gradient for all 64 cols in one BLAS call: grad_g = X_g^T @ R [64, rows]
            grad_g = x_g.T @ res
            sg_col = sg_f32[:, g].copy()
            u_g = u_sub[:, g, :].copy()  # [rows, 4]
            lvl_g = lvl_idx[:, c0:c1].copy()  # [rows, 64]

            w_old_g = (
                levels_15[lvl_g].reshape(rows, 4, 16)
                * (sg_col[:, None] * u_g.astype(np.float32))[:, :, None]
            ).reshape(rows, 64)
            dirty = False

            # 1) Exact coordinate nibble +-1 flips using 64x64 Gram projection
            for s in range(4):
                eff_scale = sg_col * u_g[:, s].astype(np.float32)
                s_base = s * 16
                for off in range(16):
                    k_loc = s_base + off
                    cn2 = gram_g[k_loc, k_loc]
                    if cn2 <= np.float32(1e-20):
                        continue
                    cur_l = lvl_g[:, k_loc]
                    cur_w = levels_15[cur_l] * eff_scale
                    grad_r = grad_g[k_loc]
                    dw_acc = np.zeros(rows, dtype=np.float32)
                    changed = False
                    for step_dir in (-1, 1):
                        cand_l = np.clip(cur_l + step_dir, 0, 14)
                        cand_w = levels_15[cand_l] * eff_scale
                        dw = cand_w - cur_w
                        delta_obj = np.float32(2.0) * dw * grad_r + (dw * dw) * cn2
                        take = (cand_l != cur_l) & (delta_obj < np.float32(-1e-12))
                        if np.any(take):
                            dw_take = np.where(take, dw, np.float32(0.0))
                            grad_r = grad_r + cn2 * dw_take
                            dw_acc += dw_take
                            cur_l = np.where(take, cand_l, cur_l)
                            cur_w = np.where(take, cand_w, cur_w)
                            changed = True
                    if changed:
                        lvl_g[:, k_loc] = cur_l
                        grad_g += gram_g[:, k_loc : k_loc + 1] * dw_acc[None, :]
                        dirty = True

            # 2) Sub-block u_s +-1 discrete flips (zero [T, rows] materialization!)
            for s in range(4):
                s0 = s * 16
                s1 = s0 + 16
                unit_sub = levels_15[lvl_g[:, s0:s1]]  # [rows, 16]
                g_sub = gram_g[s0:s1, s0:s1]  # [16, 16]
                v_norm2 = np.sum((unit_sub @ g_sub) * unit_sub, axis=1, dtype=np.float32)
                cur_u = u_g[:, s]
                ds_acc = np.zeros(rows, dtype=np.float32)
                changed_u = False
                for du in (-1, 1):
                    cand_u = np.clip(cur_u + du, 0, max_u)
                    ds_scale = sg_col * (cand_u - cur_u).astype(np.float32)
                    vr_dot = np.sum(unit_sub * grad_g[s0:s1].T, axis=1, dtype=np.float32)
                    delta_obj = np.float32(2.0) * ds_scale * vr_dot + (ds_scale * ds_scale) * v_norm2
                    take = (cand_u != cur_u) & (delta_obj < np.float32(-1e-12))
                    if np.any(take):
                        ds_take = np.where(take, ds_scale, np.float32(0.0))
                        grad_g[s0:s1] += (g_sub @ unit_sub.T) * ds_take[None, :]
                        ds_acc += ds_take
                        cur_u = np.where(take, cand_u, cur_u)
                        changed_u = True
                if changed_u:
                    u_g[:, s] = cur_u
                    # Propagate u_s change to the OTHER 3 sub-blocks in grad_g
                    if s0 > 0:
                        grad_g[:s0] += (gram_g[:s0, s0:s1] @ unit_sub.T) * ds_acc[None, :]
                    if s1 < 64:
                        grad_g[s1:] += (gram_g[s1:, s0:s1] @ unit_sub.T) * ds_acc[None, :]
                    dirty = True

            # 3) Closed-form BF16 S_g refit on full 64-col super-block (zero [T, rows] materialization!)
            prod_g = (
                levels_15[lvl_g].reshape(rows, 4, 16) * u_g[:, :, None].astype(np.float32)
            ).reshape(rows, 64)
            vg_norm2 = np.sum((prod_g @ gram_g) * prod_g, axis=1, dtype=np.float32)
            vg_res = np.sum(prod_g * grad_g.T, axis=1, dtype=np.float32)
            valid = vg_norm2 > np.float32(1e-18)
            sg_opt = ma._snap_bf16_f32(
                np.maximum(
                    sg_col - np.where(valid, vg_res / np.where(valid, vg_norm2, np.float32(1.0)), np.float32(0.0)),
                    np.float32(0.0),
                )
            )
            dsg = sg_opt - sg_col
            delta_sg = np.float32(2.0) * dsg * vg_res + (dsg * dsg) * vg_norm2
            take_sg = valid & (delta_sg < np.float32(-1e-12))
            if np.any(take_sg):
                sg_col = np.where(take_sg, sg_opt, sg_col)
                dirty = True

            if dirty:
                lvl_idx[:, c0:c1] = lvl_g
                u_sub[:, g, :] = u_g
                sg_f32[:, g] = sg_col
                w_new_g = (
                    levels_15[lvl_g].reshape(rows, 4, 16)
                    * (sg_col[:, None] * u_g.astype(np.float32))[:, :, None]
                ).reshape(rows, 64)
                # ONE single BLAS GEMM residual update for all 64 columns!
                res += x_g @ (w_new_g - w_old_g).T

    out_codes = lvl_to_nib[lvl_idx]
    sg_u16 = (sg_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint32)
    out_ms = (
        sg_u16
        | (u_sub[:, :, 0].astype(np.uint32) << np.uint32(16))
        | (u_sub[:, :, 1].astype(np.uint32) << np.uint32(20))
        | (u_sub[:, :, 2].astype(np.uint32) << np.uint32(24))
        | (u_sub[:, :, 3].astype(np.uint32) << np.uint32(28))
    )
    loss_after = ma._f64_sq_sum(res)
    if loss_after > loss_before:
        return codes_u8, ms_u32, loss_before, loss_before
    return out_codes, out_ms, loss_before, loss_after


def _load_tensor_f32(
    source: ma.SafeTensorSource,
    name: str,
    *,
    scale_inv_name: str | None = None,
    scale_name: str | None = None,
) -> np.ndarray:
    """Decode BF16 / F16 / F32 / FP8 (all 4 OCP/FNUZ LUTs + blockwise/channel/tensor scales) into float32."""
    return ma.decode_fp8_tensor_f32(
        source,
        name,
        scale_inv_name=scale_inv_name,
        scale_name=scale_name,
    )


def _detect_backbone_norm_offset(source: ma.SafeTensorSource, text_cfg: dict[str, Any]) -> float:
    """Match `qwen_forward.cpp` lines 705-788 exact RMSNorm weight_offset (+1.0 vs +0.0) detection."""
    if _qwen4_source(source):
        return 1.0
    # [MODEL:Muse-Glimmer-1.5-30B] Per-layer norms use CenteredRMSNorm (+1.0); final_norm uses +0.0.
    if ma._is_muse_glimmer_raw_config(source.config):
        return 1.0
    for name, info in source.tensors.items():
        if name.endswith("linear_attn.conv1d.weight") and len(info.shape) == 3:
            if info.shape[1] == 1:
                return 1.0
            if info.shape[2] == 1:
                return 0.0
    mtype = str(text_cfg.get("model_type") or source.config.get("model_type") or "").lower()
    is_delta = mtype.startswith(("qwen3_5", "qwen3_6", "qwen3_8", "qwen3.5", "qwen3.6", "qwen3.8"))
    if mtype and not is_delta:
        return 0.0
    for cand in ("model.norm.weight", "model.language_model.norm.weight"):
        if cand in source.tensors:
            w = _load_tensor_f32(source, cand)
            mean_v = float(np.mean(w, dtype=np.float64))
            return 1.0 if abs(mean_v) < abs(mean_v - 1.0) else 0.0
    return 0.0


def _load_calibration_token_batches(
    model_dir: Path,
    vocab_size: int,
    *,
    num_samples: int = 16,
    seq_len: int = 128,
    seed: int = 20261128,
) -> np.ndarray:
    """Load real tokenized calibration sequences when tokenizer.json is available, else deterministic tokens."""
    tok_json = model_dir / "tokenizer.json"
    if not tok_json.is_file():
        tok_json = model_dir / "tokenizer-compat" / "tokenizer.json"
    repo_root = Path(__file__).resolve().parents[1]
    cal_candidates = [
        repo_root / "miv-app" / "ModelTools" / "Snapshot" / "omlx" / "oq_calibration_data.json",
        repo_root / "omlx" / "oq_calibration_data.json",  # MIV.app bundled ModelTools/omlx/
        repo_root / "omlx" / "omlx" / "oq_calibration_data.json",
        repo_root / "omlx-extend" / "omlx" / "oq_calibration_data.json",
        Path(__file__).resolve().parent / "oq_calibration_data.json",
    ]
    texts: list[str] = []
    for cp in cal_candidates:
        if cp.is_file():
            try:
                raw = json.loads(cp.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for bucket in raw.values():
                        if isinstance(bucket, list):
                            texts.extend(str(t) for t in bucket if isinstance(t, str) and t.strip())
                elif isinstance(raw, list):
                    texts.extend(str(t) for t in raw if isinstance(t, str) and t.strip())
                break
            except Exception:
                pass

    if tok_json.is_file() and texts:
        try:
            from tokenizers import Tokenizer  # type: ignore

            tok = Tokenizer.from_file(str(tok_json))
            flat_ids: list[int] = []
            for txt in texts[: max(num_samples * 2, 16)]:
                ids = tok.encode(txt).ids
                flat_ids.extend(int(i) % vocab_size for i in ids)
                if len(flat_ids) >= num_samples * seq_len:
                    break
            if len(flat_ids) >= seq_len:
                need = num_samples * seq_len
                while len(flat_ids) < need:
                    flat_ids.extend(flat_ids[: need - len(flat_ids)])
                return np.asarray(flat_ids[:need], dtype=np.int32).reshape(num_samples, seq_len)
        except Exception:
            pass

    rng = np.random.default_rng(seed)
    # Structured Zipf-like token distribution so embedding & attention statistics remain realistic in unit fixtures
    probs = 1.0 / np.power(np.arange(1, vocab_size + 1, dtype=np.float64), 0.85)
    probs /= np.sum(probs)
    return rng.choice(vocab_size, size=(num_samples, seq_len), p=probs).astype(np.int32)


def _rms_norm_f32(x: np.ndarray, gamma: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    return (x64 * inv * gamma.astype(np.float64)).astype(np.float32)


def _silu_f32(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return (x / (1.0 + np.exp(-x_clip))).astype(np.float32)


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-x_clip))).astype(np.float32)


def _apply_rope_partial(x: np.ndarray, rotary_dim: int, theta: float, *, step: int = 1) -> np.ndarray:
    """Apply standard half-split RoPE to [B, S, H, D] on leading `rotary_dim` channels."""
    if rotary_dim <= 0:
        return x
    half = rotary_dim // 2
    seq = x.shape[1]
    pos = np.arange(seq, dtype=np.float32)[:, None] * step
    freqs = pos / np.power(np.float32(theta), np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim))
    cos = np.cos(freqs)[None, :, None, :]
    sin = np.sin(freqs)[None, :, None, :]
    out = x.copy()
    x1 = x[..., :half]
    x2 = x[..., half:rotary_dim]
    out[..., :half] = x1 * cos - x2 * sin
    out[..., half:rotary_dim] = x1 * sin + x2 * cos
    return out


def _read_any_module_f32(
    src: ma.SafeTensorSource,
    text_cfg: dict[str, Any],
    module: str,
    *,
    moe_groups: dict[str, dict[str, Any]] | None = None,
) -> np.ndarray:
    """Decode any linear/embedding weight from float/FP8, normalized HF MoE experts, or sensitivity quantized source."""
    if moe_groups is not None and module in moe_groups:
        grp = moe_groups[module]
        gmode = grp["mode"]
        gpart = grp["part"]
        if gmode == "unstacked":
            return np.ascontiguousarray(
                np.stack([_read_any_module_f32(src, text_cfg, em) for em in grp["expert_modules"]], axis=0),
                dtype=np.float32,
            )
        if gmode == "unstacked_fused_gate_up":
            slices = []
            for em in grp["expert_modules"]:
                full_gu = _read_any_module_f32(src, text_cfg, em)
                hn = full_gu.shape[0] // 2
                slices.append(full_gu[:hn] if gpart == "gate" else full_gu[hn:])
            return np.ascontiguousarray(np.stack(slices, axis=0), dtype=np.float32)
        if gmode == "stacked_fused_gate_up":
            full_gu = _read_any_module_f32(src, text_cfg, grp["expert_modules"][0])
            hn = full_gu.shape[1] // 2
            return np.ascontiguousarray(
                full_gu[:, :hn, :] if gpart == "gate" else full_gu[:, hn:, :], dtype=np.float32
            )
        return _read_any_module_f32(src, text_cfg, grp["expert_modules"][0])

    w_name = module + ".weight"
    if (module + ".weight_packed") in src.tensors:
        p_t = src.tensors[module + ".weight_packed"]
        s_t = src.tensors[module + ".weight_scale"]
        rows = ma.product(p_t.shape[:-1])
        k = int(p_t.shape[-1]) * 2
        pv = src.view(module + ".weight_packed")
        sv = src.view(module + ".weight_scale")
        try:
            pu8 = np.frombuffer(pv, dtype=np.uint8).reshape(rows, k // 2).copy()
            su8 = np.frombuffer(sv, dtype=np.uint8).copy()
        finally:
            pv.release()
            sv.release()
        if s_t.dtype in ma._FP8_DTYPES or int(s_t.shape[-1]) * 16 == k:
            gscale = 1.0
            if (module + ".weight_scale_2") in src.tensors:
                gscale *= float(ma._read_raw_float_or_fp8_f32(src, module + ".weight_scale_2").reshape(-1)[0])
            if (module + ".weight_global_scale") in src.tensors:
                denom = float(ma._read_raw_float_or_fp8_f32(src, module + ".weight_global_scale").reshape(-1)[0])
                if denom != 0.0:
                    gscale /= denom
            return ma._dequantize_nvfp4_u8_f32(
                pu8, su8.reshape(rows, k // 16), global_scale=gscale, scale_dtype=s_t.dtype
            ).reshape(*p_t.shape[:-1], k)
        return ma._dequantize_mxfp4_u8_f32(pu8, su8.reshape(rows, k // 32)).reshape(*p_t.shape[:-1], k)

    if w_name not in src.tensors:
        if module in src.tensors:
            w_name = module
        else:
            raise KeyError(f"Module weight not found: {module}")
    s_name = (
        module + ".scales"
        if (module + ".scales") in src.tensors
        else (module + ".weight_scale" if (module + ".weight_scale") in src.tensors else "")
    )
    if s_name and (module + ".biases") in src.tensors:
        wt = src.tensors[w_name]
        st = src.tensors[s_name]
        bt = src.tensors[module + ".biases"]
        bits, gs, k = ma._infer_module_affine_spec(src.config, text_cfg, module, wt, st, bt)
        rows = ma.product(st.shape[:-1])
        wv = src.view(w_name)
        sv = src.view(s_name)
        bv = src.view(module + ".biases")
        try:
            raw_u8 = np.frombuffer(wv, dtype=np.uint8).reshape(rows, k * bits // 8)
            codes = ma._unpack_packed_affine_codes_u8(raw_u8, k, bits)
            sc = (
                np.frombuffer(sv, dtype="<f2").astype(np.float32)
                if st.dtype == "F16"
                else ma._bf16_u16_to_float32(np.frombuffer(sv, dtype=np.uint16))
            ).reshape(rows, k // gs)
            bi = (
                np.frombuffer(bv, dtype="<f2").astype(np.float32)
                if bt.dtype == "F16"
                else ma._bf16_u16_to_float32(np.frombuffer(bv, dtype=np.uint16))
            ).reshape(rows, k // gs)
        finally:
            wv.release()
            sv.release()
            bv.release()
        out = (codes.astype(np.float32).reshape(rows, k // gs, gs) * sc[:, :, None] + bi[:, :, None]).reshape(
            *st.shape[:-1], k
        )
        return np.ascontiguousarray(out, dtype=np.float32)

    if s_name and src.tensors[w_name].dtype in ("U8", "I8", "U32"):
        wt = src.tensors[w_name]
        st = src.tensors[s_name]
        k = int(wt.shape[-1]) * (8 if wt.dtype == "U32" else 2)
        rows = ma.product(wt.shape[:-1])
        wv = src.view(w_name)
        sv = src.view(s_name)
        try:
            pu8 = np.frombuffer(wv, dtype=np.uint8).reshape(rows, k // 2).copy()
            su8 = np.frombuffer(sv, dtype=np.uint8).copy()
        finally:
            wv.release()
            sv.release()
        if st.dtype in ma._FP8_DTYPES or int(st.shape[-1]) * 16 == k:
            gscale = 1.0
            if (module + ".weight_scale_2") in src.tensors:
                gscale *= float(ma._read_raw_float_or_fp8_f32(src, module + ".weight_scale_2").reshape(-1)[0])
            if (module + ".weight_global_scale") in src.tensors:
                denom = float(ma._read_raw_float_or_fp8_f32(src, module + ".weight_global_scale").reshape(-1)[0])
                if denom != 0.0:
                    gscale /= denom
            return ma._dequantize_nvfp4_u8_f32(
                pu8, su8.reshape(rows, k // 16), global_scale=gscale, scale_dtype=st.dtype
            ).reshape(*wt.shape[:-1], k)
        return ma._dequantize_mxfp4_u8_f32(pu8, su8.reshape(rows, k // 32)).reshape(*wt.shape[:-1], k)

    return _load_tensor_f32(
        src,
        w_name,
        scale_inv_name=module + ".weight_scale_inv",
        scale_name=module + ".weight_scale",
    )


def _qwen4_source(source):
    cfg, _ = ma._normalize_model_config(source.config)
    return (
        cfg.get("model_type") in ("qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text")
        or int(cfg.get("hc_count", 1)) > 1
    )


def _canonicalize_qwen4_source(source):
    """Canonicalize raw HF bare fused/unstacked experts (e.g. Qwen3.5/3.6/3.8) and Engram shard_N."""
    for name in list(source.tensors):
        new = ma._canonicalize_qwen4_tensor_name(name)
        if new != name:
            if new in source.tensors:
                raise ValueError(f"Duplicate canonicalized source tensor {new}")
            info = source.tensors.pop(name)
            source.tensors[new] = replace(info, name=new) if hasattr(info, "name") else info


def _int64_metadata(src, name):
    if src.tensors[name].dtype != "I64":
        raise ValueError(f"{name} must be I64")
    with src.view(name) as data:
        return np.frombuffer(data, dtype="<i8").copy().reshape(src.tensors[name].shape)


def _ple_shard_rows(src, module, rows):
    name = module + ".weight"
    info = src.tensors[name]
    dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "U32": "<u4"}.get(info.dtype, "u1")
    with src.view(name) as data:
        raw = np.frombuffer(data, dtype=dtype).reshape(info.shape)[rows].copy()
    if info.dtype == "U32":

        def params(suffix):
            key = module + suffix
            with src.view(key) as buf:
                info = src.tensors[key]
                if info.dtype not in ("BF16", "F16"):
                    raise ValueError("invalid PLE affine metadata")
                dtype = "<u2" if info.dtype == "BF16" else "<f2"
                val = np.frombuffer(buf, dtype).reshape(info.shape)[rows].copy()
            return ma._bf16_u16_to_float32(val) if dtype == "<u2" else val.astype(np.float32)

        scales, biases = params(".scales"), params(".biases")
        width = scales.shape[-1] * 32
        bits = raw.shape[-1] * 32 // width
        if bits not in (4, 8):
            raise ValueError("invalid PLE affine bit width")
        codes = ma._unpack_packed_affine_codes_u8(raw.view(np.uint8), width, bits)
        return (codes.reshape(-1, width // 32, 32) * scales[..., None] + biases[..., None]).reshape(-1, width)
    if info.dtype == "BF16":
        return ma._bf16_u16_to_float32(raw)
    if info.dtype in ("F16", "F32"):
        return raw.astype(np.float32)
    if info.dtype in ma._FP8_DTYPES:
        vals = ma.decode_fp8_u8_f32(raw, info.dtype)
        for suffix in (".weight_scale_inv", ".weight_scale"):
            key = module + suffix
            if key in src.tensors:
                scale = ma._read_raw_float_or_fp8_f32(src, key)
                if scale.size == 1:
                    return vals * scale.item()
                rb = math.ceil(info.shape[0] / scale.shape[0])
                ids = np.arange(*rows.indices(info.shape[0])) if isinstance(rows, slice) else rows
                return ma._broadcast_or_repeat_scale(vals, scale[np.asarray(ids) // rb])
        return vals
    raise ValueError(f"Unsupported PLE shard dtype {info.dtype}")


def _iter_ple_shard_f32_chunks(
    src: ma.SafeTensorSource, module: str, chunk_rows: int = 16384
):
    """Stream a non-U32 PLE shard as FP32 row chunks using a single mmap view per shard."""
    name = module + ".weight"
    info = src.tensors[name]
    total_rows = int(info.shape[0])
    dtype_map = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}
    if info.dtype == "U32":
        for r0 in range(0, total_rows, chunk_rows):
            yield _ple_shard_rows(src, module, slice(r0, min(r0 + chunk_rows, total_rows)))
        return
    fp8_scale: np.ndarray | None = None
    if info.dtype in ma._FP8_DTYPES:
        for suffix in (".weight_scale_inv", ".weight_scale"):
            key = module + suffix
            if key in src.tensors:
                fp8_scale = ma._read_raw_float_or_fp8_f32(src, key)
                break
        raw_dt = "u1"
    elif info.dtype in dtype_map:
        raw_dt = dtype_map[info.dtype]
    else:
        raise ValueError(f"Unsupported PLE shard dtype {info.dtype}")

    with src.view(name) as data:
        arr = np.frombuffer(data, dtype=raw_dt).reshape(info.shape)
        for r0 in range(0, total_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, total_rows)
            raw_chunk = arr[r0:r1]
            if info.dtype == "BF16":
                yield ma._bf16_u16_to_float32(raw_chunk)
            elif info.dtype in ("F16", "F32"):
                yield raw_chunk.astype(np.float32, copy=False)
            else:
                vals = ma.decode_fp8_u8_f32(raw_chunk, info.dtype)
                if fp8_scale is None:
                    yield vals
                elif fp8_scale.size == 1:
                    yield vals * fp8_scale.item()
                else:
                    rb = math.ceil(total_rows / fp8_scale.shape[0])
                    ids = np.arange(r0, r1)
                    yield ma._broadcast_or_repeat_scale(vals, fp8_scale[ids // rb])


def _calibrate_qwen4_ple(src, cfg, prefix, tokens, hyper, samples, keep):
    h, n = int(cfg["hidden_size"]), int(cfg["ngram_size"])
    nh, streams = int(cfg["heads_per_ngram"]), int(cfg["hc_count"])
    ep = prefix + "ple_embedding."
    mul, off, size = [
        _int64_metadata(src, ep + key)
        for key in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
    ]
    eos_raw = cfg.get("eos_token_id", 0)
    eos = int(eos_raw[0] if isinstance(eos_raw, list | tuple) and eos_raw else (eos_raw or 0))
    history = np.full((len(tokens), n - 1), eos, dtype=np.int64)
    ids = np.empty((*tokens.shape, len(off)), dtype=np.int64)
    for t in range(tokens.shape[1]):
        cur = tokens[:, t].astype(np.int64)
        mixed = cur * mul[0]
        for order in range(1, n):
            mixed = np.bitwise_xor(mixed, history[:, -order] * mul[order])
            heads = slice((order - 1) * nh, order * nh)
            ids[:, t, heads] = mixed[:, None] % size[heads] + off[heads]
        history[:, :-1] = history[:, 1:]
        history[:, -1] = cur
        history[cur == eos] = eos
    heads = len(off)
    table = ep + "ngram_embedding."
    modules = [table + f"shards.{j}" for j in range(cfg["split_ngram_parts"])]
    ends = np.cumsum([src.tensors[m + ".weight"].shape[0] for m in modules])
    if ids.min() < 0 or ids.max() >= ends[-1]:
        raise ValueError("PLE row out of bounds")
    embed = np.empty((*ids.shape, cfg["ple_embed_dim"] // heads), dtype=np.float32)
    start = 0
    for mod, end in zip(modules, ends):
        mask = (ids >= start) & (ids < end)
        if mask.any():
            embed[mask] = _ple_shard_rows(src, mod, ids[mask] - start)
        start = end
    if table + "weight_scale" in src.tensors:
        embed *= _load_tensor_f32(src, table + "weight_scale").item()
    x = embed.reshape(*tokens.shape, -1)

    def norm(y, leaf):
        gamma = 1 + _load_tensor_f32(src, prefix + leaf + ".weight").reshape(streams, h)
        return _rms_norm_f32(y.reshape(*tokens.shape, streams, h), gamma, cfg.get("rms_norm_eps", 1e-6))

    for leaf in ("key_proj", "value_proj"):
        samples[prefix + leaf] = x.reshape(-1, x.shape[-1])[keep].copy()
    keys = norm(x @ _read_any_module_f32(src, cfg, prefix + "key_proj").T, "norm_key")
    values = x @ _read_any_module_f32(src, cfg, prefix + "value_proj").T
    dots = (keys * norm(hyper, "norm_query")).sum(-1, keepdims=True) / np.sqrt(np.float32(h))
    gated = _sigmoid_f32(np.sign(dots) * np.sqrt(np.maximum(np.abs(dots), 1e-6))) * values[..., None, :]
    normed = norm(gated, "norm_conv").reshape(*tokens.shape, -1)
    taps = int(cfg["ple_conv_kernel_size"])
    filt = _load_tensor_f32(src, prefix + "conv1d.weight").reshape(-1, taps)
    padded = np.pad(normed, ((0, 0), ((taps - 1) * n, 0), (0, 0)))
    convolved = sum(padded[:, k * n : k * n + tokens.shape[1]] * filt[:, k] for k in range(taps))
    return hyper + gated + _silu_f32(convolved).reshape(hyper.shape)


def _calibrate_qwen4_hc(src, cfg, prefix, hyper, samples, keep):
    h = hyper.shape[-1]
    streams = hyper.shape[-2]
    gamma = 1 + _load_tensor_f32(src, prefix + "hc_norm.weight").reshape(streams, h)
    norm = _rms_norm_f32(hyper, gamma, cfg.get("rms_norm_eps", 1e-6))
    flat = norm.reshape(*norm.shape[:-2], -1)

    def proj(leaf, x):
        mod = prefix + leaf
        samples[mod] = x.reshape(-1, x.shape[-1])[keep].copy()
        return x @ _read_any_module_f32(src, cfg, mod).T

    down = _silu_f32(proj("input_mix_weight_down", flat) / streams)
    mix = _sigmoid_f32(proj("input_mix_weight_up", down)).reshape(norm.shape)
    inject = (
        None
        if prefix.endswith("hyper_connection_mixer.")
        else 2 * _sigmoid_f32(proj("block_inject_weight", flat) / streams)
    )
    return (mix * norm).mean(axis=-2), inject


def _qsa_calibration_mask(src, cfg, ap, x, rotary_dim, theta, samples, keep):
    b, t, h = x.shape
    nh, d, r = cfg["indexer_n_heads"], cfg["indexer_head_dim"], cfg["indexer_compress_ratio"]
    k = cfg["indexer_budget"] // r
    mod = ap + "indexer.index_qk_proj"
    samples[mod] = x.reshape(-1, h)[keep].copy()
    causal = np.broadcast_to(np.triu(np.ones((t, t), dtype=bool), 1), (b, t, t)).copy()
    if t // r <= k:
        return causal
    qk = (x @ _read_any_module_f32(src, cfg, mod).T).reshape(b, t, nh + 1, d)
    eps = cfg.get("rms_norm_eps", 1e-6)
    q = _rms_norm_f32(qk[:, :, :nh], 1 + _load_tensor_f32(src, ap + "indexer.q_layernorm.weight"), eps)
    raw = qk[:, : t // r * r, nh].reshape(b, t // r, r, d).mean(2)
    bank = _rms_norm_f32(raw, 1 + _load_tensor_f32(src, ap + "indexer.k_layernorm.weight"), eps)
    bank = _apply_rope_partial(bank[:, :, None, :], rotary_dim, theta, step=r)[:, :, 0]
    q = _apply_rope_partial(q, rotary_dim, theta)
    scores = np.maximum(np.einsum("bthd,bjd->bthj", q, bank), 0).sum(2)
    for i in range(k * r, t):
        count = (i + 1) // r
        if count <= k:
            continue
        excluded = np.argsort(scores[:, i, :count], axis=-1, kind="stable")[:, : count - k]
        cols = (excluded[:, :, None] * r + np.arange(r)).reshape(b, -1)
        causal[np.arange(b)[:, None], i, cols] = True
    return causal


def _detect_model_prefix(tensors: dict[str, Any]) -> str:
    for p in ("model.language_model.", "language_model.model.", "model."):
        if (p + "embed_tokens.weight") in tensors or (p + "layers.0.input_layernorm.weight") in tensors:
            return p
    return "model."


def _collect_streaming_calibration_activations(
    cal_src: ma.SafeTensorSource,
    token_batches: np.ndarray,
    *,
    source_plan: ma.SourcePlan | None = None,
    collect_expert_grams: bool = True,
    progress_cb: ProgressCallback | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Stream 1 layer at a time to collect true per-projection activations & residual stream samples."""
    _canonicalize_qwen4_source(cal_src)
    plan = (
        source_plan
        if source_plan is not None
        else ma.resolve_source_plan(cal_src.config, cal_src.tensors).require_valid()
    )
    text_cfg = plan.text_config
    norm_off = _detect_backbone_norm_offset(cal_src, text_cfg)
    prefix = plan.backbone_prefix
    eps = float(text_cfg.get("rms_norm_eps", 1e-6))
    num_layers = len(plan.layers)
    h = int(text_cfg.get("hidden_size", 0))
    q_heads = int(text_cfg.get("num_attention_heads", 1))
    kv_heads = int(text_cfg.get("num_key_value_heads", q_heads))
    head_dim = int(text_cfg.get("head_dim") or (h // max(q_heads, 1)))
    rope_cfg = text_cfg.get("rope_parameters") or {}
    theta = float(rope_cfg.get("rope_theta", text_cfg.get("rope_theta", 10000.0)))
    prf = float(rope_cfg.get("partial_rotary_factor", text_cfg.get("partial_rotary_factor", 1.0)))
    rotary_dim = int(round(head_dim * prf)) // 2 * 2
    top_k = int(text_cfg.get("num_experts_per_tok") or text_cfg.get("top_k") or 8)
    is_mla = plan.is_mla
    kv_lora_rank = int(text_cfg.get("kv_lora_rank") or 0)
    q_lora_rank = int(text_cfg.get("q_lora_rank") or 0)
    qk_nope_head_dim = int(text_cfg.get("qk_nope_head_dim") or 0)
    qk_rope_head_dim = int(text_cfg.get("qk_rope_head_dim") or 0)
    v_head_dim = int(text_cfg.get("v_head_dim") or 0)
    scoring_func = str(text_cfg.get("scoring_func") or text_cfg.get("score_func") or ("sigmoid" if is_mla else "softmax")).lower()
    n_group = int(text_cfg.get("n_group") or 1)
    topk_group = int(text_cfg.get("topk_group") or 1)
    routed_scaling_factor = float(text_cfg.get("routed_scaling_factor") or text_cfg.get("route_scale") or 1.0)
    norm_topk_prob = bool(text_cfg.get("norm_topk_prob", True))
    has_hc = plan.has_hyper_connections
    is_muse_glimmer = ma._is_muse_glimmer_raw_config(cal_src.config)
    post_norm_eps = float(text_cfg.get("post_norm_eps") if text_cfg.get("post_norm_eps") is not None else 1e-8)
    qk_scale_factor = float(text_cfg.get("qk_scale_factor") if text_cfg.get("qk_scale_factor") is not None else 3.87)
    sliding_window = int(text_cfg.get("sliding_window") or 0) if is_muse_glimmer else int(text_cfg.get("sliding_window") or 2048)
    layer_rope_theta = text_cfg.get("layer_rope_theta")
    cal_moe_groups = plan.moe_expert_groups

    emb_mod = str(plan.global_slots["embed_tokens"])
    emb_w = _read_any_module_f32(cal_src, text_cfg, emb_mod)
    bsz, seq = token_batches.shape
    x = np.ascontiguousarray(emb_w[np.clip(token_batches, 0, emb_w.shape[0] - 1)], dtype=np.float32)  # [B, S, h]
    del emb_w
    # [MODEL:Muse-Glimmer-1.5-30B] Main model applies weightless RMSNorm to embeddings.
    if is_muse_glimmer:
        x = _rms_norm_f32(x, np.ones(h, dtype=np.float32), eps)
    total_tok = bsz * seq
    max_keep = min(total_tok, 512)
    keep_idx = np.linspace(0, total_tok - 1, max_keep, dtype=np.int64)
    # Keep bounded residual samples per layer so 64-layer 27B/122B calibration stays < 50 MB RAM
    res_per_tap = min(max_keep, max(16, 1024 // max(num_layers * 2 + 1, 1)))
    res_idx = np.linspace(0, total_tok - 1, res_per_tap, dtype=np.int64)

    res_samples: list[np.ndarray] = [x.reshape(total_tok, h)[res_idx].copy()]
    act_map: dict[str, np.ndarray] = {}
    expert_gram_map: dict[str, np.ndarray] = {}

    for l_idx, layer_plan in enumerate(plan.layers):
        if progress_cb is not None:
            progress_cb(
                "imatrix",
                8.0 + 20.0 * (l_idx / max(num_layers, 1)),
                f"Streaming calibration layer {l_idx + 1}/{num_layers}",
                None,
            )
        lp = str(layer_plan["prefix"])
        l_slots: dict[str, str] = layer_plan["slots"]
        attn_kind = str(layer_plan["attn_kind"])
        mlp_kind = str(layer_plan["mlp_kind"])

        if has_hc:
            if l_idx == 0:
                hyper = np.repeat(x[..., None, :], int(text_cfg["hc_count"]), axis=-2)
            if bool(layer_plan.get("has_ple")):
                hyper = _calibrate_qwen4_ple(
                    cal_src, text_cfg, lp + "ple.", token_batches, hyper, act_map, keep_idx
                )
            x_in, inject = _calibrate_qwen4_hc(
                cal_src, text_cfg, lp + "attn_hyper_connection.", hyper, act_map, keep_idx
            )
            act_map[f"layer.{l_idx}.in_unit"] = x_in.reshape(total_tok, h)[keep_idx].copy()
        else:
            in_norm_w = _load_tensor_f32(cal_src, l_slots["input_norm"]) + np.float32(norm_off)
            if is_muse_glimmer:
                # [MODEL:Muse-Glimmer-1.5-30B] SpinQuant R_1 is disabled; capture post-norm activations.
                x_in = _rms_norm_f32(x, in_norm_w, eps)
                act_map[f"layer.{l_idx}.in_unit"] = x_in.reshape(total_tok, h)[keep_idx].copy()
                del in_norm_w
            else:
                # Store unit-normalized pre-gamma input (since SpinQuant absorbs gamma into W_in!)
                x_in_unit = _rms_norm_f32(x, np.ones(h, dtype=np.float32), eps)
                act_map[f"layer.{l_idx}.in_unit"] = x_in_unit.reshape(total_tok, h)[keep_idx].copy()
                x_in = (x_in_unit * in_norm_w[None, None, :]).astype(np.float32)
                del x_in_unit, in_norm_w

        if attn_kind == "mla_attention":
            if "attn.q_a" in l_slots:
                w_qa = _read_any_module_f32(cal_src, text_cfg, l_slots["attn.q_a"])
                g_qa = _load_tensor_f32(cal_src, l_slots["attn.q_a_norm"]) + np.float32(norm_off)
                w_qb = _read_any_module_f32(cal_src, text_cfg, l_slots["attn.q_b"])
                q_lat = _rms_norm_f32(x_in @ w_qa.T, g_qa, eps)
                act_map[l_slots["attn.q_b"]] = q_lat.reshape(total_tok, q_lora_rank)[keep_idx].copy()
                q_full = (q_lat @ w_qb.T).reshape(bsz, seq, q_heads, qk_nope_head_dim + qk_rope_head_dim)
                del w_qa, g_qa, w_qb, q_lat
            else:
                wq = _read_any_module_f32(cal_src, text_cfg, l_slots["attn.q"])
                q_full = (x_in @ wq.T).reshape(bsz, seq, q_heads, qk_nope_head_dim + qk_rope_head_dim)
                del wq
            w_kva = _read_any_module_f32(cal_src, text_cfg, l_slots["attn.kv_a"])
            g_kva = _load_tensor_f32(cal_src, l_slots["attn.kv_a_norm"]) + np.float32(norm_off)
            w_kvb = _read_any_module_f32(cal_src, text_cfg, l_slots["attn.kv_b"])
            wo = _read_any_module_f32(cal_src, text_cfg, l_slots["attn.o"])

            kv_a = x_in @ w_kva.T
            c_kv = _rms_norm_f32(kv_a[..., :kv_lora_rank], g_kva, eps)
            k_pe = kv_a[..., kv_lora_rank:].reshape(bsz, seq, 1, qk_rope_head_dim)
            act_map[l_slots["attn.kv_b"]] = c_kv.reshape(total_tok, kv_lora_rank)[keep_idx].copy()
            kv_b = (c_kv @ w_kvb.T).reshape(bsz, seq, q_heads, qk_nope_head_dim + v_head_dim)
            k_nope = kv_b[..., :qk_nope_head_dim]
            v_t = kv_b[..., qk_nope_head_dim:]
            q_nope = q_full[..., :qk_nope_head_dim]
            q_pe = _apply_rope_partial(q_full[..., qk_nope_head_dim:], qk_rope_head_dim, theta)
            k_pe = _apply_rope_partial(k_pe, qk_rope_head_dim, theta)
            k_pe_rep = np.broadcast_to(k_pe, (bsz, seq, q_heads, qk_rope_head_dim))

            q_cat = np.concatenate([q_nope, q_pe], axis=-1).transpose(0, 2, 1, 3)
            k_cat = np.concatenate([k_nope, k_pe_rep], axis=-1).transpose(0, 2, 1, 3)
            vh = v_t.transpose(0, 2, 1, 3)
            scores = (q_cat @ k_cat.transpose(0, 1, 3, 2)) * np.float32(
                1.0 / math.sqrt(float(qk_nope_head_dim + qk_rope_head_dim))
            )
            causal = np.triu(np.ones((seq, seq), dtype=bool), k=1)
            scores = np.where(causal[None, None, :, :], np.float32(-1e9), scores)
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.maximum(np.sum(probs, axis=-1, keepdims=True), np.float32(1e-12))
            attn_flat = (probs @ vh).transpose(0, 2, 1, 3).reshape(total_tok, q_heads * v_head_dim)
            act_map[l_slots["attn.o"]] = attn_flat[keep_idx].copy()
            delta = (attn_flat @ wo.T).reshape(bsz, seq, h)
            del w_kva, g_kva, w_kvb, wo, kv_a, c_kv, k_pe, kv_b, k_nope, v_t, q_full, q_nope, q_pe, q_cat, k_cat, vh, scores, probs, attn_flat
        elif attn_kind in ("full_attention", "qsa_sparse_attention", "sliding_attention"):
            ap = lp + "self_attn."
            wq = _read_any_module_f32(cal_src, text_cfg, l_slots["attn.q"])
            wk = _read_any_module_f32(cal_src, text_cfg, l_slots["attn.k"])
            wv = _read_any_module_f32(cal_src, text_cfg, l_slots["attn.v"])
            wo = _read_any_module_f32(cal_src, text_cfg, l_slots["attn.o"])

            q_raw = x_in @ wq.T
            if is_muse_glimmer:
                # [MODEL:Muse-Glimmer-1.5-30B] Separate gate_proj + weightless FP32 QK-norm * qk_scale_factor + per-layer RoPE/NoPE.
                w_gate = _read_any_module_f32(cal_src, text_cfg, l_slots["attn.gate"])
                q_t = q_raw.reshape(bsz, seq, q_heads, head_dim)
                q_gate = (x_in @ w_gate.T).reshape(bsz, seq, q_heads, head_dim)
                del w_gate
                gated_q = True
            else:
                gated_q = q_raw.shape[-1] == 2 * q_heads * head_dim
                if gated_q:
                    qg = q_raw.reshape(bsz, seq, q_heads, 2, head_dim)
                    q_t, q_gate = qg[:, :, :, 0, :], qg[:, :, :, 1, :]
                else:
                    q_t = q_raw.reshape(bsz, seq, q_heads, head_dim)
                    q_gate = None
            k_t = (x_in @ wk.T).reshape(bsz, seq, kv_heads, head_dim)
            v_t = (x_in @ wv.T).reshape(bsz, seq, kv_heads, head_dim)
            del wq, wk, wv, q_raw

            if is_muse_glimmer:
                unit_hd = np.ones(head_dim, dtype=np.float32)
                q_t = _rms_norm_f32(q_t, unit_hd, eps) * np.float32(qk_scale_factor)
                k_t = _rms_norm_f32(k_t, unit_hd, eps)
                theta_l = (
                    float(layer_rope_theta[l_idx])
                    if (isinstance(layer_rope_theta, list) and l_idx < len(layer_rope_theta))
                    else theta
                )
                if theta_l > 0.0:
                    q_t = _apply_rope_partial(q_t, rotary_dim, theta_l)
                    k_t = _apply_rope_partial(k_t, rotary_dim, theta_l)
            else:
                if "attn.q_norm" in l_slots and "attn.k_norm" in l_slots:
                    qn = _load_tensor_f32(cal_src, l_slots["attn.q_norm"]) + np.float32(norm_off)
                    kn = _load_tensor_f32(cal_src, l_slots["attn.k_norm"]) + np.float32(norm_off)
                    q_t = _rms_norm_f32(q_t, qn, eps)
                    k_t = _rms_norm_f32(k_t, kn, eps)
                q_t = _apply_rope_partial(q_t, rotary_dim, theta)
                k_t = _apply_rope_partial(k_t, rotary_dim, theta)

            if not gated_q:
                act_map[f"layer.{l_idx}.v_heads"] = v_t.reshape(-1, head_dim)[: min(512, max_keep * 2)].copy()

            gqa_rep = max(1, q_heads // max(kv_heads, 1))
            k_rep = np.repeat(k_t, gqa_rep, axis=2) if gqa_rep > 1 else k_t
            v_rep = np.repeat(v_t, gqa_rep, axis=2) if gqa_rep > 1 else v_t
            qh = q_t.transpose(0, 2, 1, 3)
            kh = k_rep.transpose(0, 2, 1, 3)
            vh = v_rep.transpose(0, 2, 1, 3)
            scores = (qh @ kh.transpose(0, 1, 3, 2)) * np.float32(1.0 / math.sqrt(float(head_dim)))
            if attn_kind == "qsa_sparse_attention":
                causal = _qsa_calibration_mask(
                    cal_src, text_cfg, ap, x_in, rotary_dim, theta, act_map, keep_idx
                )[:, None]
            elif attn_kind == "sliding_attention" and sliding_window > 0:
                causal_2d = np.triu(np.ones((seq, seq), dtype=bool), k=1) | np.tril(
                    np.ones((seq, seq), dtype=bool), k=-sliding_window
                )
                causal = causal_2d[None, None]
            else:
                causal = np.triu(np.ones((seq, seq), dtype=bool), k=1)[None, None]
            scores = np.where(causal, np.float32(-1e9), scores)
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.maximum(np.sum(probs, axis=-1, keepdims=True), np.float32(1e-12))
            attn_out = (probs @ vh).transpose(0, 2, 1, 3)
            if q_gate is not None:
                attn_out = attn_out * _sigmoid_f32(q_gate)
            attn_flat = attn_out.reshape(total_tok, q_heads * head_dim)
            act_map[l_slots["attn.o"]] = attn_flat[keep_idx].copy()
            delta = (attn_flat @ wo.T).reshape(bsz, seq, h)
            del wo, q_t, k_t, v_t, k_rep, v_rep, qh, kh, vh, scores, probs, attn_out, attn_flat
        else:
            hk = int(text_cfg.get("linear_num_key_heads", 1))
            hv = int(text_cfg.get("linear_num_value_heads", 1))
            dk = int(text_cfg.get("linear_key_head_dim", 64))
            dv = int(text_cfg.get("linear_value_head_dim", 64))
            kern = int(text_cfg.get("linear_conv_kernel_dim", 4))
            wqkv = _read_any_module_f32(cal_src, text_cfg, l_slots["gdn.qkv"])
            wz = _read_any_module_f32(cal_src, text_cfg, l_slots["gdn.z"])
            wa = _read_any_module_f32(cal_src, text_cfg, l_slots["gdn.a"])
            wb = _read_any_module_f32(cal_src, text_cfg, l_slots["gdn.b"])
            wout = _read_any_module_f32(cal_src, text_cfg, l_slots["gdn.out"])
            conv_w = _load_tensor_f32(cal_src, l_slots["gdn.conv1d"]).reshape(-1, kern)
            dt_bias = _load_tensor_f32(cal_src, l_slots["gdn.dt_bias"])
            a_log = _load_tensor_f32(cal_src, l_slots["gdn.A_log"])
            gnorm = _load_tensor_f32(cal_src, l_slots["gdn.norm"])

            qkv = x_in @ wqkv.T
            z = (x_in @ wz.T).reshape(bsz, seq, hv, dv)
            a_proj = x_in @ wa.T
            b_proj = x_in @ wb.T
            del wqkv, wz, wa, wb
            qkv_pad = np.pad(qkv, ((0, 0), (kern - 1, 0), (0, 0)))
            conv_out = sum(qkv_pad[:, k_i : k_i + seq, :] * conv_w[:, k_i][None, None, :] for k_i in range(kern))
            conv_act = _silu_f32(conv_out)
            if has_hc:
                q0 = conv_act[:, :, : hk * dk].reshape(bsz, seq, hk, dk)
                k0 = conv_act[:, :, hk * dk : 2 * hk * dk].reshape(bsz, seq, hk, dk)
                q_g = q0 / np.sqrt(np.sum(q0 * q0, axis=-1, keepdims=True) + 1e-6) / np.sqrt(np.float32(dk))
                k_g = k0 / np.sqrt(np.sum(k0 * k0, axis=-1, keepdims=True) + 1e-6)
            else:
                q_g = _rms_norm_f32(
                    conv_act[:, :, : hk * dk].reshape(bsz, seq, hk, dk), np.ones(dk, dtype=np.float32), 1e-6
                ) / np.float32(dk)
                k_g = _rms_norm_f32(
                    conv_act[:, :, hk * dk : 2 * hk * dk].reshape(bsz, seq, hk, dk),
                    np.ones(dk, dtype=np.float32),
                    1e-6,
                ) / np.float32(math.sqrt(float(dk)))
            v_g = conv_act[:, :, 2 * hk * dk :].reshape(bsz, seq, hv, dv)
            g_rep = max(1, hv // max(hk, 1))
            q_gv = np.repeat(q_g, g_rep, axis=2) if g_rep > 1 else q_g
            k_gv = np.repeat(k_g, g_rep, axis=2) if g_rep > 1 else k_g
            state = np.zeros((bsz, hv, dv, dk), dtype=np.float32)
            rec = np.empty((bsz, seq, hv, dv), dtype=np.float32)
            exp_a = np.exp(a_log.astype(np.float32))
            for t_i in range(seq):
                act_t = a_proj[:, t_i, :] + dt_bias[None, :]
                decay = np.exp(-exp_a[None, :] * np.logaddexp(np.float32(0.0), act_t)).astype(np.float32)
                state = state * decay[:, :, None, None]
                kv_pred = np.einsum("bhvk,bhk->bhv", state, k_gv[:, t_i, :, :])
                beta = _sigmoid_f32(b_proj[:, t_i, :])
                upd = (v_g[:, t_i, :, :] - kv_pred) * beta[:, :, None]
                state = state + upd[:, :, :, None] * k_gv[:, t_i, :, None, :]
                rec[:, t_i, :, :] = np.einsum("bhvk,bhk->bhv", state, q_gv[:, t_i, :, :])
            gate_z = (
                _sigmoid_f32(z)
                if has_hc and text_cfg.get("output_gate_type", "sigmoid") == "sigmoid"
                else _silu_f32(z)
            )
            gdn_pre = (_rms_norm_f32(rec, gnorm, eps) * gate_z).reshape(total_tok, hv * dv)
            act_map[l_slots["gdn.out"]] = gdn_pre[keep_idx].copy()
            delta = (gdn_pre @ wout.T).reshape(bsz, seq, h)
            del wout, qkv, z, a_proj, a_log, dt_bias, gnorm, conv_w, b_proj, qkv_pad, conv_out, conv_act, q_g, k_g, v_g, q_gv, k_gv, state, rec, gdn_pre

        if has_hc:
            hyper += delta[..., None, :] * inject[..., None]
            x_post, inject = _calibrate_qwen4_hc(
                cal_src, text_cfg, lp + "mlp_hyper_connection.", hyper, act_map, keep_idx
            )
            act_map[f"layer.{l_idx}.post_unit"] = x_post.reshape(total_tok, h)[keep_idx].copy()
        elif is_muse_glimmer:
            # [MODEL:Muse-Glimmer-1.5-30B] Post-attention Sandwich norm (eps=post_norm_eps) + pre-FFN norm.
            post_attn_w = _load_tensor_f32(cal_src, l_slots["post_norm"]) + np.float32(1.0)
            delta = _rms_norm_f32(delta, post_attn_w, post_norm_eps)
            x = x + delta
            del delta, x_in, post_attn_w
            res_samples.append(x.reshape(total_tok, h)[res_idx].copy())

            pre_ffn_w = _load_tensor_f32(cal_src, l_slots["pre_ffn_norm"]) + np.float32(1.0)
            x_post = _rms_norm_f32(x, pre_ffn_w, eps)
            x_post_unit_flat = x_post.reshape(total_tok, h)
            act_map[f"layer.{l_idx}.post_unit"] = x_post_unit_flat[keep_idx].copy()
            del pre_ffn_w
        else:
            x = x + delta
            del delta, x_in
            res_samples.append(x.reshape(total_tok, h)[res_idx].copy())

            post_norm_w = _load_tensor_f32(cal_src, l_slots["post_norm"]) + np.float32(norm_off)
            x_post_unit = _rms_norm_f32(x, np.ones(h, dtype=np.float32), eps)
            x_post_unit_flat = x_post_unit.reshape(total_tok, h)
            act_map[f"layer.{l_idx}.post_unit"] = x_post_unit_flat[keep_idx].copy()
            x_post = (x_post_unit * post_norm_w[None, None, :]).astype(np.float32)
            del x_post_unit, post_norm_w

        if mlp_kind == "dense":
            wg = _read_any_module_f32(cal_src, text_cfg, l_slots["mlp.gate"])
            wu = _read_any_module_f32(cal_src, text_cfg, l_slots["mlp.up"])
            wd = _read_any_module_f32(cal_src, text_cfg, l_slots["mlp.down"])
            prod = _silu_f32(x_post @ wg.T) * (x_post @ wu.T)
            prod_flat = prod.reshape(total_tok, -1)
            act_map[l_slots["mlp.down"]] = prod_flat[keep_idx].copy()
            mlp_out = (prod_flat @ wd.T).reshape(bsz, seq, h)
            del wg, wu, wd, prod, prod_flat
        else:
            w_router = _read_any_module_f32(cal_src, text_cfg, l_slots["moe.router"])
            w_eg = _read_any_module_f32(
                cal_src, text_cfg, l_slots["moe.expert_gate"], moe_groups=cal_moe_groups
            )
            w_eu = _read_any_module_f32(
                cal_src, text_cfg, l_slots["moe.expert_up"], moe_groups=cal_moe_groups
            )
            w_ed = _read_any_module_f32(
                cal_src, text_cfg, l_slots["moe.expert_down"], moe_groups=cal_moe_groups
            )
            xp_flat = x_post.reshape(total_tok, h)
            if collect_expert_grams:
                xp_gram_src = xp_flat if has_hc else x_post_unit_flat
                s_idx = np.linspace(0, total_tok - 1, min(128, total_tok), dtype=np.int64)
                xp_g64 = xp_gram_src.astype(np.float64)
                expert_gram_map[f"layer.{l_idx}.h_ffn_in"] = np.ascontiguousarray(
                    (xp_g64.T @ xp_g64) / float(max(total_tok, 1)), dtype=np.float64
                )
                expert_gram_map[f"layer.{l_idx}.x_ffn_sample"] = np.ascontiguousarray(
                    xp_gram_src[s_idx], dtype=np.float32
                )
                del xp_g64
            if not has_hc:
                del x_post_unit_flat
            r_logits = xp_flat @ w_router.T
            k_eff = min(top_k, r_logits.shape[1])
            corr_bias_key = l_slots.get("moe.router_corr_bias")
            if scoring_func == "sigmoid" or corr_bias_key is not None:
                r_scores = _sigmoid_f32(r_logits)
                if corr_bias_key is not None:
                    e_bias = _load_tensor_f32(cal_src, corr_bias_key)
                    choice_scores = r_scores + e_bias[None, :]
                else:
                    choice_scores = r_scores
                if n_group > 1 and 0 < topk_group < n_group and (r_scores.shape[1] % n_group) == 0:
                    eg = r_scores.shape[1] // n_group
                    g_view = choice_scores.reshape(total_tok, n_group, eg)
                    if eg >= 2:
                        top2 = np.partition(g_view, kth=eg - 2, axis=2)[:, :, -2:]
                        g_scores = np.sum(top2, axis=2)
                    else:
                        g_scores = g_view[:, :, 0]
                    keep_g = np.argpartition(-g_scores, kth=topk_group - 1, axis=1)[:, :topk_group]
                    g_mask = np.zeros((total_tok, n_group), dtype=bool)
                    np.put_along_axis(g_mask, keep_g, True, axis=1)
                    masked_choice = np.where(np.repeat(g_mask, eg, axis=1), choice_scores, np.float32(-1e9))
                else:
                    masked_choice = choice_scores
                top_idx = np.argpartition(-masked_choice, kth=k_eff - 1, axis=1)[:, :k_eff]
                top_sc = np.take_along_axis(r_scores, top_idx, axis=1)
                if norm_topk_prob and k_eff > 1:
                    top_sc = top_sc / np.maximum(np.sum(top_sc, axis=1, keepdims=True), np.float32(1e-12))
                top_sc = (top_sc * np.float32(routed_scaling_factor)).astype(np.float32)
            else:
                top_idx = np.argpartition(-r_logits, kth=k_eff - 1, axis=1)[:, :k_eff]
                top_val = np.take_along_axis(r_logits, top_idx, axis=1)
                top_exp = np.exp(top_val - np.max(top_val, axis=1, keepdims=True))
                top_sc = top_exp / np.maximum(np.sum(top_exp, axis=1, keepdims=True), np.float32(1e-12))
            routed_out = np.zeros((total_tok, h), dtype=np.float32)
            f_moe = int(w_ed.shape[2])
            h_down_acc = (
                np.zeros((f_moe, f_moe), dtype=np.float64) if collect_expert_grams else None
            )
            down_cnt = 0
            down_sample_chunks: list[np.ndarray] = []
            for e_id in range(w_eg.shape[0]):
                hit_tok, hit_slot = np.nonzero(top_idx == e_id)
                if hit_tok.size == 0:
                    continue
                xe = xp_flat[hit_tok]
                pe = _silu_f32(xe @ w_eg[e_id].T) * (xe @ w_eu[e_id].T)
                if h_down_acc is not None:
                    pe64 = pe.astype(np.float64)
                    h_down_acc += pe64.T @ pe64
                    down_cnt += int(pe.shape[0])
                    pick = np.linspace(0, int(pe.shape[0]) - 1, min(2, int(pe.shape[0])), dtype=np.int64)
                    down_sample_chunks.append(pe[pick].copy())
                routed_out[hit_tok] += (pe @ w_ed[e_id].T) * top_sc[hit_tok, hit_slot][:, None]
            del w_router, w_eg, w_eu, w_ed
            s_prod_down: np.ndarray | None = None
            if "moe.shared_gate_proj" in l_slots:
                w_sg = _read_any_module_f32(cal_src, text_cfg, l_slots["moe.shared_gate_proj"])
                w_su = _read_any_module_f32(cal_src, text_cfg, l_slots["moe.shared_up_proj"])
                w_sd = _read_any_module_f32(cal_src, text_cfg, l_slots["moe.shared_down_proj"])
                s_prod = _silu_f32(xp_flat @ w_sg.T) * (xp_flat @ w_su.T)
                act_map[l_slots["moe.shared_down_proj"]] = s_prod[keep_idx].copy()
                if collect_expert_grams and down_cnt == 0 and int(w_sd.shape[1]) == f_moe:
                    s_prod_down = s_prod
                sh_out = s_prod @ w_sd.T
                del w_sg, w_su, w_sd, s_prod
                if "moe.shared_gate" in l_slots:
                    w_seg = _read_any_module_f32(cal_src, text_cfg, l_slots["moe.shared_gate"])
                    sh_out = sh_out * _sigmoid_f32(xp_flat @ w_seg.T)
                    del w_seg
                routed_out += sh_out
                del sh_out
            if collect_expert_grams:
                if h_down_acc is not None and down_cnt > 0:
                    expert_gram_map[f"layer.{l_idx}.h_down_in"] = np.ascontiguousarray(
                        h_down_acc / float(down_cnt), dtype=np.float64
                    )
                    stacked = np.concatenate(down_sample_chunks, axis=0)
                    ds_idx = np.linspace(0, int(stacked.shape[0]) - 1, min(128, int(stacked.shape[0])), dtype=np.int64)
                    expert_gram_map[f"layer.{l_idx}.x_down_sample"] = np.ascontiguousarray(
                        stacked[ds_idx], dtype=np.float32
                    )
                elif s_prod_down is not None and total_tok > 0:
                    sp64 = s_prod_down.astype(np.float64)
                    expert_gram_map[f"layer.{l_idx}.h_down_in"] = np.ascontiguousarray(
                        (sp64.T @ sp64) / float(total_tok), dtype=np.float64
                    )
                    ds_idx = np.linspace(0, total_tok - 1, min(128, total_tok), dtype=np.int64)
                    expert_gram_map[f"layer.{l_idx}.x_down_sample"] = np.ascontiguousarray(
                        s_prod_down[ds_idx], dtype=np.float32
                    )
                del s_prod_down, down_sample_chunks, h_down_acc
            mlp_out = routed_out.reshape(bsz, seq, h)
            del routed_out

        if has_hc:
            hyper += mlp_out[..., None, :] * inject[..., None]
            x = hyper.mean(axis=-2)
        elif is_muse_glimmer:
            post_ffn_w = _load_tensor_f32(cal_src, l_slots["post_ffn_norm"]) + np.float32(1.0)
            mlp_out = _rms_norm_f32(mlp_out, post_ffn_w, post_norm_eps)
            x = x + mlp_out
            del post_ffn_w
        else:
            x = x + mlp_out
        del mlp_out, x_post
        res_samples.append(x.reshape(total_tok, h)[res_idx].copy())
        if (l_idx + 1) % 4 == 0:
            gc.collect()

    if has_hc:
        x_final_unit = _calibrate_qwen4_hc(
            cal_src, text_cfg, prefix + "hyper_connection_mixer.", hyper, act_map, keep_idx
        )[0]
    elif is_muse_glimmer:
        # [MODEL:Muse-Glimmer-1.5-30B] final_norm is standard RMSNorm (offset 0.0) and unabsorbed.
        final_w = _load_tensor_f32(cal_src, plan.global_slots["final_norm"])
        x_final_unit = _rms_norm_f32(x, final_w, eps)
        del final_w
    else:
        x_final_unit = _rms_norm_f32(x, np.ones(h, dtype=np.float32), eps)
    act_map["final_unit"] = x_final_unit.reshape(total_tok, h)[keep_idx].copy()
    del x, x_final_unit
    return np.concatenate(res_samples, axis=0), act_map, expert_gram_map


def _gram_from_acts(x_f32: np.ndarray | None) -> np.ndarray | None:
    if x_f32 is None or x_f32.ndim != 2 or x_f32.shape[0] == 0:
        return None
    x64 = x_f32.astype(np.float64)
    return ((x64.T @ x64) * (2.0 / float(x64.shape[0]))).astype(np.float32)


def _rotate_fwht64_gram(gram: np.ndarray | None, padded_k: int) -> np.ndarray | None:
    if gram is None:
        return None
    k0 = min(padded_k, int(gram.shape[0]))
    g_pad = np.zeros((padded_k, padded_k), dtype=np.float32)
    g_pad[:k0, :k0] = gram[:k0, :k0]
    ma.fwht64_f32_inplace(g_pad)
    g_t = np.ascontiguousarray(g_pad.T, dtype=np.float32)
    ma.fwht64_f32_inplace(g_t)
    return (0.5 * (g_t + g_t.T)).astype(np.float32)


def rotate_companion_dflash2_checkpoint(
    dflash2_dir: Path | str,
    output_artifact: Path | str,
    r1_f32: np.ndarray | None = None,
    *,
    source_repo: str = "local/dflash2-r1",
    rotate_embed_tokens: bool = False,
    dflash2_quant: str = "bf16",
    target_config: dict[str, Any] | None = None,
    nax_pretile: bool = True,
    jobs: int | None = None,
    resource_profile: str = "auto",
    memory_budget_gib: float | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Rotate (optional `R_1`) and pack/quantize any DFlash2 checkpoint (`bf16` / `q8` / `mivfp4`) into `.miv`."""
    df_dir = Path(dflash2_dir).expanduser().resolve()
    out_target = Path(output_artifact).expanduser().resolve()
    emit_model_dir = out_target.suffix.lower() not in (".miv", ".omlxm5")
    art_out = (out_target / "model.miv") if emit_model_dir else out_target
    if emit_model_dir:
        out_target.mkdir(parents=True, exist_ok=True)
    else:
        art_out.parent.mkdir(parents=True, exist_ok=True)

    src = ma.SafeTensorSource(
        df_dir,
        None,
        resource_profile=resource_profile,
        memory_budget_gib=memory_budget_gib,
    )
    try:
        raw_ic = src.config.get("is_causal")
        if raw_ic is not None and not isinstance(raw_ic, bool):
            raise ValueError(
                f"DFlash2 draft requires boolean or null is_causal in config.json, got {raw_ic!r}"
            )
        rep = ma.write_dflash2_artifact(
            src,
            art_out,
            source_repo,
            dflash2_quant=dflash2_quant,
            r1_f32=r1_f32,
            target_config=target_config,
            rotate_embed_tokens=rotate_embed_tokens,
            nax_pretile=nax_pretile,
            jobs=jobs,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
            progress_cb=progress_cb,
        )
        if emit_model_dir or art_out.name == "model.miv":
            out_dir = art_out.parent
            ma._write_dflash2_model_dir_sidecars(
                src,
                out_dir,
                dflash2_quant=dflash2_quant,
                r1_applied=(r1_f32 is not None),
                effective_bpw=float(rep.get("effective_bpw", 16.0)),
            )
        rep = dict(rep)
        rep["output_path"] = str(out_target)
        return rep
    finally:
        src.close()


def estimate_mivfp4_job(
    model_path: str | Path,
    *,
    tier: str = "mivfp4e",
    closed_loop: bool = True,
    preserve_mtp: bool = False,
    strip_non_text: bool = False,
    sensitivity_model_path: str = "",
    dflash2_quant: str | None = None,
    quantize_qwen4_hc: str = "auto",
    keep_mtp_hc_q8: bool = True,
) -> dict[str, Any]:
    """Fast header-only bpw, disk size & peak memory estimator for MIVFP4 / DFlash2 UI and CLI."""
    hc_mode_raw = _normalize_quantize_qwen4_hc(quantize_qwen4_hc)
    mdir = Path(model_path).expanduser()
    cls = classify_mivfp4_source(mdir)
    if cls.kind == "dflash2":
        raw_dq = (dflash2_quant or tier or "q8").lower().removeprefix("dflash2_")
        eff_dq = raw_dq if raw_dq in ma._DFLASH2_QUANT_CHOICES else "q8"
        src = ma.SafeTensorSource(mdir, None)
        try:
            fixed_bytes = 0
            quant_bytes = 0
            quant_weights = 0
            for name, info in src.tensors.items():
                if ma._is_non_text_tensor_name(name):
                    continue
                shp = tuple(int(d) for d in info.shape)
                if eff_dq != "bf16" and ma._is_dflash2_quantizable_matrix(name, shp):
                    rows, k = shp[0], shp[1]
                    bn = 32 if rows >= 65536 else 16
                    padded_n = ma.align_up(rows, bn)
                    padded_k = ma.align_up(k, 64)
                    quant_weights += rows * padded_k
                    if eff_dq == "q8":
                        quant_bytes += padded_n * padded_k + padded_n * (padded_k // 64) * 4
                    else:
                        quant_bytes += padded_n * (padded_k // 2) + padded_n * (padded_k // 64) * 4
                else:
                    fixed_bytes += ma.product(shp) * 2
        finally:
            src.close()
        out_bytes = fixed_bytes + quant_bytes
        eff_bpw = (quant_bytes * 8.0 / float(quant_weights)) if quant_weights > 0 else 16.0
        raw_disk = sum(f.stat().st_size for f in mdir.glob("*.safetensors") if f.is_file())
        peak_mem = min(int(raw_disk * 0.50) + (512 << 20), 4 << 30)

        def _fmt_df(b: int) -> str:
            if b >= (1 << 30):
                return f"{b / float(1 << 30):.1f} GB"
            if b >= (1 << 20):
                return f"{b / float(1 << 20):.1f} MB"
            return f"{max(b, 0)} B"

        return {
            "source_kind": "dflash2",
            "recommended_tier": "q8",
            "effective_tier": eff_dq,
            "dflash2_quant": eff_dq,
            "effective_bpw": round(eff_bpw, 2),
            "output_size_bytes": out_bytes,
            "output_size_formatted": _fmt_df(out_bytes),
            "memory_streaming_bytes": peak_mem,
            "memory_streaming_formatted": _fmt_df(peak_mem),
        }

    if cls.kind == "oq_affine":
        raise ValueError(cls.reason)
    if cls.kind not in ("full_precision", "fp8", "mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8"):
        raise ValueError(cls.reason or f"Unsupported source checkpoint '{mdir}'")

    is_transcode = cls.kind in ("mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8")
    eff_tier = "transcode" if is_transcode else tier
    cfg, hdr_tensors = ma._read_checkpoint_headers_fast(mdir)
    est_text_cfg, _ = ma._normalize_model_config(cfg)
    est_is_qwen4 = (
        cfg.get("model_type") in ("qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text")
        or est_text_cfg.get("model_type") in ("qwen4_exp_text", "qwen4_text", "qwen4_moe_text", "qwen4_exp", "qwen4", "qwen4_moe")
        or int(est_text_cfg.get("hc_count") or 1) > 1
    )
    est_is_muse_glimmer = ma._is_muse_glimmer_raw_config(cfg)
    hc_quant_mode = _resolve_quantize_qwen4_hc(
        hc_mode_raw, is_qwen4=est_is_qwen4, route=eff_tier
    )
    hc_mivfp4_fwht64 = hc_quant_mode == "mivfp4_fwht64"
    fixed_bytes = 0
    quant_weights = 0
    ple_weights = 0
    q8_prot_weights = 0
    for name, info in hdr_tensors.items():
        if ma._is_non_text_tensor_name(name):
            if not strip_non_text:
                fixed_bytes += ma.product(info.shape) * (8 if info.dtype == "I64" else 2)
            continue
        if not preserve_mtp and ma._is_mtp_object_name(name):
            continue
        if name.endswith(
            (
                ".scales",
                ".biases",
                ".weight_scale",
                ".weight_scale_inv",
                ".weight_scale_2",
                ".weight_global_scale",
                ".weight_shape",
                *ma._IGNORED_RUNTIME_SCALE_SUFFIXES,
            )
        ):
            continue
        if name.endswith((".weight", ".weight_packed")) and len(info.shape) >= 2 and ".conv1d." not in name:
            mod = name[: -len(".weight_packed")] if name.endswith(".weight_packed") else name[: -len(".weight")]
            use = ma.infer_weight_use(mod)
            k = int(info.shape[-1]) * (2 if name.endswith(".weight_packed") or info.dtype in ("U8", "I8") else 1)
            n_w = ma.product(info.shape[:-1]) * ma.align_up(k, 64)
            if use == "qwen4_ple_ngram":
                raw_n = (
                    ma.product(hdr_tensors[mod + ".scales"].shape) * 32
                    if info.dtype == "U32"
                    else ma.product(info.shape)
                )
                ple_weights += raw_n
                fixed_bytes += raw_n * 5 // 8
            elif use == "embedding":
                if est_is_muse_glimmer and k >= 64:
                    q8_prot_weights += n_w
                    quant_weights += n_w
                elif k >= 64:
                    quant_weights += n_w
                else:
                    fixed_bytes += n_w * 2
            elif (
                eff_tier == "mivfp4e"
                and use
                in (
                    "moe_router",
                    "moe_shared_gate",
                    "mla_q_a",
                    "mla_kv_a",
                    "qwen4_ple_proj",
                    "qwen4_qsa_indexer",
                )
            ) or (
                est_is_muse_glimmer
                and eff_tier == "mivfp4e"
                and use in ("attention_k", "attention_v")
            ) or _is_qwen4_hc_forced_q8(
                mod,
                info.shape,
                hc_mivfp4_fwht64=hc_mivfp4_fwht64,
                keep_mtp_hc_q8=keep_mtp_hc_q8,
                route=eff_tier,
            ) or (cls.kind in ("mxfp4_fp8", "nvfp4_fp8") and info.dtype in ma._FP8_DTYPES):
                q8_prot_weights += n_w
                quant_weights += n_w
            else:
                quant_weights += n_w
        else:
            fixed_bytes += ma.product(info.shape) * (8 if info.dtype == "I64" else 2)

    if quant_weights <= 0:
        eff_bpw = 4.50
        out_bytes = fixed_bytes
    elif eff_tier == "mivfp4e":
        # Base 4.50 bpw + protected Q8 (8.50 bpw) + top-K non-concat sensitive layers (~4.56 bpw)
        base_bpw = (
            (quant_weights - q8_prot_weights) * 4.50 + q8_prot_weights * 8.50
        ) / float(quant_weights)
        eff_bpw = max(base_bpw, 4.56)
        out_bytes = fixed_bytes + int(round(quant_weights * eff_bpw / 8.0))
    elif q8_prot_weights > 0:
        eff_bpw = (
            (quant_weights - q8_prot_weights) * 4.50 + q8_prot_weights * 8.50
        ) / float(quant_weights)
        out_bytes = fixed_bytes + int(round(quant_weights * eff_bpw / 8.0))
    else:
        eff_bpw = 4.50
        out_bytes = fixed_bytes + int(round(quant_weights * 4.50 / 8.0))

    if ple_weights:
        eff_bpw = (eff_bpw * quant_weights + 5.0 * ple_weights) / (quant_weights + ple_weights)
    raw_disk = sum(f.stat().st_size for f in mdir.glob("*.safetensors") if f.is_file())
    # True layer-by-layer streaming keeps peak RAM bounded to ~1 layer + SpinQuant workspace!
    if eff_tier == "transcode":
        peak_mem = min(int(raw_disk * 0.20) + (1 << 30), 6 << 30)
    elif sensitivity_model_path and Path(sensitivity_model_path).is_dir():
        peak_mem = min(int(raw_disk * 0.12) + (2 << 30), 8 << 30)
    else:
        peak_mem = min(int(raw_disk * (0.14 if closed_loop else 0.10)) + (2 << 30), 10 << 30)

    def _fmt(b: int) -> str:
        if b >= (1 << 30):
            return f"{b / float(1 << 30):.1f} GB"
        if b >= (1 << 20):
            return f"{b / float(1 << 20):.1f} MB"
        return f"{max(b, 0)} B"

    return {
        "source_kind": cls.kind,
        "recommended_tier": cls.recommended_tier,
        "effective_tier": eff_tier,
        "effective_bpw": round(eff_bpw, 2),
        "output_size_bytes": out_bytes,
        "output_size_formatted": _fmt(out_bytes),
        "memory_streaming_bytes": peak_mem,
        "memory_streaming_formatted": _fmt(peak_mem),
    }


def _estimate_max_layer_fp32_bytes(linear_specs: dict[str, dict[str, Any]]) -> int:
    by_layer: dict[str, int] = {}
    for mod, spec in linear_specs.items():
        gk = _task_group_key(mod)
        if gk.startswith("layer."):
            elems = ma.product(tuple(int(d) for d in spec["raw_shape"]))
            by_layer[gk] = by_layer.get(gk, 0) + elems * 4
    return max(by_layer.values(), default=0)


def _discover_effective_metal_dir(metal_encoder_dir: Path | str | None) -> Path | None:
    if metal_encoder_dir is not None:
        return Path(metal_encoder_dir).expanduser().resolve()
    try:
        from m5_mivfp4_metal import discover_metal_encoder_dir

        return discover_metal_encoder_dir(None)
    except Exception:
        return None


_PLE_META_SUFFIXES = (
    ".ple.ple_embedding.layer_multipliers",
    ".ple.ple_embedding.ngram_heads_offsets",
    ".ple.ple_embedding.ngram_heads_vocab_sizes",
    ".ple.ple_embedding.ngram_embedding.weight_scale",
)


def _plan_direct_object_spec(
    name: str,
    dspec: dict[str, Any],
    prefix: str,
    *,
    quantize_embed_mivfp4: bool = True,
    embed_format: str = "mivfp4",
) -> tuple[str, str, int | None, list[tuple[str, int]], bool, Any]:
    """Resolve format, layout, padding, and plane sizes for a direct tensor object."""
    eff_shape = dspec["raw_shape"]
    src_dt = str(dspec["src_dtype"])
    if dspec.get("is_embed") and len(eff_shape) == 2 and int(eff_shape[-1]) >= 64:
        if embed_format == "oq_q8":
            fmt_id = "oq_affine_q8_g64_bf16_v1"
            target_layout = "oq_rowsplit_k128_v1"
            padded_k = ma.align_up(int(eff_shape[-1]), 128)
            plane_sizes = ma._plan_plane_specs(fmt_id, target_layout, eff_shape, padded_k)
            return fmt_id, target_layout, padded_k, plane_sizes, False, None
        if quantize_embed_mivfp4 and embed_format == "mivfp4":
            fmt_id = "mivfp4_gauss_g64_s16_v1"
            target_layout = "mivfp4_rowsplit_g64_v1"
            padded_k = ma.align_up(int(eff_shape[-1]), 64)
            plane_sizes = ma._plan_plane_specs(fmt_id, target_layout, eff_shape, padded_k)
            return fmt_id, target_layout, padded_k, plane_sizes, False, None

    if src_dt in ("BF16", "F16") or (
        src_dt == "F32" and name.endswith("norm.weight") and len(eff_shape) == 1
    ):
        keep_f32 = (
            src_dt == "F32"
            and not name.endswith("layernorm.weight")
            and name != (prefix + "norm.weight")
        )
    else:
        keep_f32 = src_dt == "F32"
    if name.endswith(".ple_embedding.ngram_embedding.weight_scale") or ma._is_non_text_tensor_name(name):
        keep_f32 = False
    keep_i64 = src_dt == "I64" and name.endswith(
        (
            ".ple_embedding.layer_multipliers",
            ".ple_embedding.ngram_heads_offsets",
            ".ple_embedding.ngram_heads_vocab_sizes",
        )
    )
    fmt_id = "direct_i64_v1" if keep_i64 else ("direct_f32_v1" if keep_f32 else "direct_bf16_v1")
    nbytes = ma.product(eff_shape) * (8 if keep_i64 else (4 if keep_f32 else 2))
    return fmt_id, "contiguous_le_v1", None, [("data", nbytes)], False, None


def _emit_ple_shard_object(
    source: ma.SafeTensorSource,
    task: dict[str, Any],
    writers: ma._ObjectStreamWriter,
) -> tuple[list[dict[str, Any]], str, float, float]:
    """Stream-quantize or repack a single PLE shard into a preallocated `_ObjectStreamWriter`."""
    name = str(task["name"])
    fmt_id = str(task["format_id"])
    sse_val = 0.0
    sig_sq_val = 0.0
    shard_src = source.tensors[name + ".weight"]
    if fmt_id in ma._ENGRAM_ROW_INTERLEAVED_FORMATS:
        if shard_src.dtype == "U32" and fmt_id == "oq_affine_q4_g32_bf16_row_v1":
            raw_rows = int(task["eff_shape"][0])
            width_k = int(task["eff_shape"][1])
            groups_g = width_k // 32
            sc_dt = source.tensors[name + ".scales"].dtype
            bi_dt = source.tensors[name + ".biases"].dtype

            def _f32_to_bf16_u16(f_arr: np.ndarray) -> np.ndarray:
                bits_u32 = f_arr.astype(np.float32, copy=False).view(np.uint32)
                rne = bits_u32 + np.uint32(0x7FFF) + ((bits_u32 >> np.uint32(16)) & np.uint32(1))
                return (rne >> np.uint32(16)).astype("<u2")

            with (
                source.view(name + ".weight") as w_v,
                source.view(name + ".scales") as s_v,
                source.view(name + ".biases") as b_v,
            ):
                w_arr = np.frombuffer(w_v, dtype=np.uint8).reshape(raw_rows, width_k // 2)
                s_arr = np.frombuffer(s_v, dtype="<f2" if sc_dt == "F16" else "<u2").reshape(
                    raw_rows, groups_g
                )
                b_arr = np.frombuffer(b_v, dtype="<f2" if bi_dt == "F16" else "<u2").reshape(
                    raw_rows, groups_g
                )
                chunk_r = 16384
                for r0 in range(0, raw_rows, chunk_r):
                    r1 = min(raw_rows, r0 + chunk_r)
                    sc_u16 = (
                        _f32_to_bf16_u16(s_arr[r0:r1].astype(np.float32))
                        if sc_dt == "F16"
                        else s_arr[r0:r1]
                    )
                    bi_u16 = (
                        _f32_to_bf16_u16(b_arr[r0:r1].astype(np.float32))
                        if bi_dt == "F16"
                        else b_arr[r0:r1]
                    )
                    writers["data"].write(
                        ma.pack_ple_row_interleaved_q4(w_arr[r0:r1], sc_u16, bi_u16)
                    )
        else:
            for x in _iter_ple_shard_f32_chunks(source, name, chunk_rows=16384):
                if fmt_id == "oq_affine_q4_g32_bf16_row_v1":
                    codes, sc, bi, err, sig = ma.quantize_oq_affine_f32(x, 4, 32)
                    base = (codes[:, ::2] & np.uint8(0x0F)) | (
                        (codes[:, 1::2] & np.uint8(0x0F)) << np.uint8(4)
                    )
                    writers["data"].write(ma.pack_ple_row_interleaved_q4(base, sc, bi))
                elif fmt_id == "oq_affine_q6_g32_bf16_row_v1":
                    codes, sc, bi, err, sig = ma.quantize_oq_affine_f32(x, 6, 32)
                    writers["data"].write(ma.pack_ple_row_interleaved_q6(codes, sc, bi))
                else:
                    packed_fp8, err, sig = ma.quantize_fp8_e4m3_ue8m0_g32_row(x)
                    writers["data"].write(packed_fp8)
                sse_val += err
                sig_sq_val += sig
        plane_records, obj_sha = writers.finish(name)
        return plane_records, obj_sha, sse_val, sig_sq_val

    if fmt_id == "oq_affine_q4_g32_bf16_v1":
        if shard_src.dtype == "U32":
            for leaf, kind in (("weight", "base_code"), ("scales", "scale"), ("biases", "bias")):
                with source.view(name + "." + leaf) as view:
                    if source.tensors[name + "." + leaf].dtype == "F16":
                        for chunk in ma._cast_bf16_chunks(view, "F16"):
                            writers[kind].write(chunk)
                    else:
                        for chunk in ma.bytes_chunks(view):
                            writers[kind].write(chunk)
        else:
            for x in _iter_ple_shard_f32_chunks(source, name, chunk_rows=16384):
                codes, sc, bi, err, sig = ma.quantize_oq_affine_f32(x, 4, 32)
                writers["base_code"].write(codes[:, ::2] | (codes[:, 1::2] << 4))
                writers["scale"].write(sc)
                writers["bias"].write(bi)
                sse_val += err
                sig_sq_val += sig
        plane_records, obj_sha = writers.finish(name)
        return plane_records, obj_sha, sse_val, sig_sq_val

    raise ValueError(f"Unsupported PLE shard format_id {fmt_id!r} for {name}")


def _build_base_model_meta(
    source: ma.SafeTensorSource,
    source_plan: ma.SourcePlan,
    *,
    source_repo: str,
    tier: str,
    direct_specs: dict[str, dict[str, Any]],
    linear_specs: dict[str, dict[str, Any]],
    active_set: set[str],
) -> dict[str, Any]:
    """Build deterministic `model` metadata dictionary shared by model, mtp, and engram containers."""
    text_cfg = source_plan.text_config
    h = int(text_cfg.get("hidden_size", 0))
    q_heads = int(text_cfg.get("num_attention_heads", 1))
    head_dim = int(text_cfg.get("head_dim") or (h // max(q_heads, 1)))
    is_mla_meta = source_plan.is_mla
    meta: dict[str, Any] = {
        "model_type": source.config.get("model_type", ""),
        "text_model_type": text_cfg.get("model_type", ""),
        "source_repo": source_repo,
        "source_revision": source.revision,
        "source_profile": tier,
        "source_config_sha256": ma.file_sha256_if_present(source.model_dir / "config.json"),
        "source_index_sha256": ma.file_sha256_if_present(
            source.model_dir / "model.safetensors.index.json"
        ),
        "source_tensor_count": len(source.tensors),
        "source_tensor_bytes": sum(t.nbytes for t in source.tensors.values()),
        "has_qk_norm": any(k.endswith(".q_norm.weight") for k in direct_specs),
        "has_shared_expert": any(
            "shared_expert." in k or "shared_experts." in k for k in linear_specs
        ),
        "has_attn_output_gate": any(
            k.endswith("self_attn.q_proj")
            and linear_specs[k]["raw_shape"][0] == 2 * q_heads * head_dim
            for k in linear_specs
        ),
        "is_mla": is_mla_meta,
        "skipped_non_text_count": sum(
            1 for n in source.tensors if n not in active_set and ma._is_non_text_tensor_name(n)
        ),
    }
    if is_mla_meta:
        meta["mla"] = {
            "kv_lora_rank": int(text_cfg.get("kv_lora_rank") or 0),
            "q_lora_rank": int(text_cfg.get("q_lora_rank") or 0),
            "qk_nope_head_dim": int(text_cfg.get("qk_nope_head_dim") or 0),
            "qk_rope_head_dim": int(text_cfg.get("qk_rope_head_dim") or 0),
            "v_head_dim": int(text_cfg.get("v_head_dim") or 0),
            "first_k_dense_replace": int(text_cfg.get("first_k_dense_replace") or 0),
        }
    if ma._is_muse_glimmer_raw_config(source.config):
        # [MODEL:Muse-Glimmer-1.5-30B] Emit exact norm, scaling, SWA, and softcap metadata.
        meta.update(
            {
                "has_attn_output_gate": True,
                "has_qk_norm": False,
                "has_weightless_qk_norm": True,
                "has_embed_norm": True,
                "has_sandwich_norm": True,
                "layer_norm_offset": 1.0,
                "final_norm_offset": 0.0,
                "post_norm_eps": float(text_cfg.get("post_norm_eps", 1e-8)),
                "qk_scale_factor": float(text_cfg.get("qk_scale_factor", 3.87)),
                "output_multiplier": float(
                    text_cfg.get("output_multiplier", 0.19611613513818404)
                ),
                "final_logit_softcapping": float(
                    text_cfg.get("final_logit_softcapping", 20.0)
                ),
                "sliding_window": int(text_cfg.get("sliding_window", 2048)),
                "rope_interleaved": False,
            }
        )
    return meta


def export_engram_artifact(
    source_dir: Path | str,
    output_path: Path | str,
    source_repo: str = "local/mivfp4",
    *,
    tier: str = "mivfp4e",
    mtp_output_mode: str | None = "separate",
    ple_layout: str = "auto",
    ple_format: str = "q4",
    preserve_mtp: bool | None = None,
    strip_non_text: bool = False,
    fwht64_o_proj: bool = True,
    jobs: int | None = None,
    resource_profile: str = "auto",
    memory_budget_gib: float | None = None,
    progress_cb: ProgressCallback | None = None,
    rss_limit_gib: float | None = None,
) -> dict[str, Any]:
    """Stream-export standalone companion `engram.miv` (or custom `.miv` path) directly from raw checkpoint weights.

    Skips trunk calibration, SpinQuant/AWQ, and 180B MoE quantization while guaranteeing
    bit-for-bit SHA-256 identity with full `quantize_to_mivfp4(..., ple_output_mode='separate')`.
    """
    t0 = time.monotonic()
    src_dir = Path(source_dir).expanduser().resolve()
    out_target = Path(output_path).expanduser().resolve()
    if out_target.is_dir() or out_target.suffix.lower() not in (".miv", ".omlxm5"):
        out_file = out_target / "engram.miv"
    else:
        out_file = out_target

    eff_mtp_mode, _ = _resolve_split_output_modes(
        mtp_output_mode,
        "separate",
        preserve_mtp=preserve_mtp,
        emit_model_dir=True,
    )
    eff_ple_layout, eff_ple_format, ple_fmt_id, ple_target_layout = _resolve_ple_storage_spec(
        ple_layout, ple_format, emit_model_dir=True
    )

    cls = classify_mivfp4_source(src_dir)
    if cls.kind not in ("full_precision", "fp8", "mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8"):
        raise ValueError(cls.reason or f"Unsupported source checkpoint '{src_dir}'")

    source = ma.SafeTensorSource(
        src_dir,
        None,
        resource_profile=resource_profile,
        memory_budget_gib=memory_budget_gib,
    )
    try:
        _canonicalize_qwen4_source(source)
        eff_preserve_mtp: bool | None = False if eff_mtp_mode == "none" else preserve_mtp
        source_plan = ma.resolve_source_plan(
            source.config,
            source.tensors,
            strip_non_text=strip_non_text,
            preserve_mtp=eff_preserve_mtp,
        ).require_valid()
        text_cfg = source_plan.text_config
        prefix = source_plan.backbone_prefix
        is_qwen4 = source_plan.has_hyper_connections
        linear_specs: dict[str, dict[str, Any]] = dict(source_plan.linear_modules)
        direct_specs: dict[str, dict[str, Any]] = dict(source_plan.direct_tensors)
        src_tensors_map: dict[str, list[str]] = {
            k: list(v["source_tensors"]) for k, v in {**direct_specs, **linear_specs}.items()
        }
        active_set = {
            s
            for v in (*direct_specs.values(), *linear_specs.values())
            for s in v["source_tensors"]
        }

        ple_mods = [
            mod for mod, mspec in linear_specs.items() if mspec.get("use") == "qwen4_ple_ngram"
        ]
        if not ple_mods:
            raise ValueError(f"Source checkpoint '{src_dir}' does not contain Qwen4 PLE ngram shards")

        for mod in ple_mods:
            mspec = linear_specs[mod]
            w_info = source.tensors[mspec.get("weight_tensor", mod + ".weight")]
            if w_info.dtype == "U32":
                bits, gs, _ = ma._infer_module_affine_spec(
                    source.config,
                    text_cfg,
                    mod,
                    w_info,
                    source.tensors[mod + ".scales"],
                    source.tensors[mod + ".biases"],
                )
                if bits != 4 or gs != 32:
                    raise ValueError(f"Unsupported prequantized PLE shard {mod}")

        if is_qwen4:
            for pid in source_plan.ple_layer_ids:
                name = prefix + f"layers.{pid - 1}.ple.ple_embedding.ngram_embedding.weight_scale"
                if name not in direct_specs:
                    direct_specs[name] = {"raw_shape": (1,), "src_dtype": "BF16", "unit_scale": True}
                    src_tensors_map[name] = [
                        prefix + f"layers.{pid - 1}.ple.ple_embedding.ngram_embedding.shards.0.weight"
                    ]

        peak_rss_bytes = _check_rss_guardrail(rss_limit_gib, "engram_only_init")
        hw = ma._hs.probe_host_hardware(None)
        max_raw_obj_bytes = max((int(t.nbytes) for t in source.tensors.values()), default=0)
        host_plan = ma._hs.plan_host_resources(
            hw,
            source_bytes=getattr(source, "total_source_bytes", 0),
            max_layer_fp32_bytes=0,
            max_object_bytes=max_raw_obj_bytes,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
            jobs=jobs,
            windowed_override=source.windowed,
            workload="encode",
        )
        ple_workers = max(1, int(host_plan.ple_workers))
        stream_buf_bytes = (32 if host_plan.tier in ("max", "ultra") else 16) * 1024 * 1024

        engram_items: list[tuple[str, str]] = []
        for k in sorted(direct_specs):
            if not ma._is_mtp_object_name(k) and k.endswith(_PLE_META_SUFFIXES):
                engram_items.append(("direct", k))
        for k in sorted(linear_specs):
            if ma.infer_weight_use(k) == "qwen4_ple_ngram":
                engram_items.append(("linear", k))
        engram_items.sort(key=lambda item: item[1])

        planned_tasks: list[dict[str, Any]] = []
        cursor = 0
        for oid, (item_kind, name) in enumerate(engram_items):
            if item_kind == "direct":
                dspec = direct_specs[name]
                eff_shape = dspec["raw_shape"]
                fmt_id, target_layout, padded_k, plane_sizes, _, _ = _plan_direct_object_spec(
                    name, dspec, prefix, quantize_embed_mivfp4=False
                )
            else:
                eff_shape = linear_specs[name]["raw_shape"]
                padded_k = int(eff_shape[-1])
                if padded_k % 32:
                    raise ValueError("PLE shard width must be divisible by 32")
                fmt_id = ple_fmt_id
                target_layout = ple_target_layout
                plane_sizes = ma._plan_plane_specs(fmt_id, target_layout, eff_shape, padded_k)

            cursor = ma.align_up(cursor, ma.OBJECT_ALIGNMENT)
            obj_begin = cursor
            plane_layouts: list[tuple[str, int, int, int]] = []
            for p_kind, p_bytes in plane_sizes:
                cursor = ma.align_up(cursor, ma.PLANE_ALIGNMENT)
                plane_layouts.append((p_kind, cursor, p_bytes, ma.PLANE_ALIGNMENT))
                cursor += p_bytes
            planned_tasks.append(
                {
                    "object_id": oid,
                    "item_kind": item_kind,
                    "name": name,
                    "eff_shape": eff_shape,
                    "format_id": fmt_id,
                    "target_layout": target_layout,
                    "padded_k": padded_k,
                    "object_begin": obj_begin,
                    "object_bytes": cursor - obj_begin,
                    "plane_layouts": plane_layouts,
                }
            )
        payload_bytes = cursor
        out_file.parent.mkdir(parents=True, exist_ok=True)
        p_fd, p_name = tempfile.mkstemp(prefix=out_file.name + ".payload.", dir=out_file.parent)
        fd_closed = False
        try:
            os.ftruncate(p_fd, payload_bytes)
            records_by_id: dict[int, dict[str, Any]] = {}
            bindings_by_id: dict[int, dict[str, Any]] = {}
            total_sse = 0.0
            total_sig_sq = 0.0
            n_shards = max(1, sum(1 for t in planned_tasks if t["item_kind"] == "linear"))
            done_shards = 0
            emit_lock = threading.Lock()

            def _emit_engram_task(task: dict[str, Any]) -> None:
                nonlocal done_shards, total_sse, total_sig_sq, peak_rss_bytes
                oid = int(task["object_id"])
                name = str(task["name"])
                eff_shape = task["eff_shape"]
                fmt_id = str(task["format_id"])
                target_layout = str(task["target_layout"])
                padded_k = task["padded_k"]
                obj_begin = int(task["object_begin"])
                obj_bytes = int(task["object_bytes"])
                plane_layouts = task["plane_layouts"]

                writers = ma._ObjectStreamWriter(
                    p_fd,
                    obj_begin,
                    obj_bytes,
                    plane_layouts,
                    max_buffer_bytes=stream_buf_bytes,
                )
                if task["item_kind"] == "direct":
                    if fmt_id == "direct_i64_v1":
                        arr = _int64_metadata(source, name)
                        writers["data"].write(arr.astype("<i8", copy=False))
                    elif direct_specs[name].get("unit_scale"):
                        arr = np.ones(1, np.float32)
                        writers["data"].write(ma._float32_to_bf16_u16(arr))
                    else:
                        arr = _load_tensor_f32(source, name)
                        if fmt_id == "direct_f32_v1":
                            writers["data"].write(np.ascontiguousarray(arr, dtype="<f4"))
                        else:
                            writers["data"].write(ma._float32_to_bf16_u16(arr))
                    plane_records, obj_sha = writers.finish(name)
                    sse_v, sig_v = 0.0, 0.0
                else:
                    plane_records, obj_sha, sse_v, sig_v = _emit_ple_shard_object(
                        source, task, writers
                    )
                    with emit_lock:
                        done_shards += 1
                        if progress_cb is not None and (
                            done_shards == 1 or done_shards == n_shards or done_shards % 4 == 0
                        ):
                            progress_cb(
                                "engram",
                                90.0 * done_shards / n_shards,
                                f"Exporting PLE shard {name} ({done_shards}/{n_shards})",
                                None,
                            )

                rec: dict[str, Any] = {
                    "id": oid,
                    "name": name,
                    "format": fmt_id,
                    "layout": target_layout,
                    "shape": list(eff_shape),
                    "object_offset": obj_begin,
                    "object_bytes": obj_bytes,
                    "object_sha256": obj_sha,
                    "planes": plane_records,
                    "source_tensors": [
                        source.tensors[n].name if n in source.tensors else n
                        for n in src_tensors_map.get(name, [name])
                    ],
                }
                if padded_k is not None:
                    rec["padded_k"] = padded_k
                with emit_lock:
                    total_sse += sse_v
                    total_sig_sq += sig_v
                    records_by_id[oid] = rec
                    if not fmt_id.startswith("direct_"):
                        use_name = name[: -len(".weight")] if name.endswith(".weight") else name
                        bindings_by_id[oid] = {
                            "name": name,
                            "object_id": oid,
                            "format": fmt_id,
                            "use": ma.infer_weight_use(use_name),
                            "activation_policy": "A16Only",
                            "leading_shape": list(eff_shape[:-2]),
                            "out_features": int(eff_shape[-2]),
                            "in_features": int(eff_shape[-1]),
                        }
                    peak_rss_bytes = max(
                        peak_rss_bytes, _check_rss_guardrail(rss_limit_gib, "engram_only_emit")
                    )

            with (
                np.errstate(divide="ignore", over="ignore", invalid="ignore"),
                ma._hs.AdaptiveResourceGuard(host_plan),
            ):
                eff_workers = min(ple_workers, len(planned_tasks))
                if eff_workers > 1:
                    with ThreadPoolExecutor(
                        max_workers=eff_workers,
                        initializer=ma._hs.make_worker_initializer(
                            host_plan.worker_qos, blas_threading="single_threaded"
                        ),
                    ) as pool:
                        futs = [pool.submit(_emit_engram_task, t) for t in planned_tasks]
                        for fut in futs:
                            fut.result()
                else:
                    for t in planned_tasks:
                        _emit_engram_task(t)

            os.fsync(p_fd)
            os.close(p_fd)
            fd_closed = True

            if progress_cb is not None:
                progress_cb("saving", 95.0, f"Writing {out_file.name} container...", None)

            n_art = len(planned_tasks)
            art_records = [records_by_id[i] for i in range(n_art)]
            art_bindings = [bindings_by_id[i] for i in range(n_art) if i in bindings_by_id]
            magic, schema_id, converter_name = ma._branding_for_write(ma.VERSION_V2)
            flags, format_features = ma._compute_v2_flags_and_features(
                art_records, fwht64_o_proj=fwht64_o_proj
            )
            format_features["mivfp4_tier"] = tier
            format_features["mtp_output_mode"] = eff_mtp_mode
            format_features["ple_output_mode"] = "separate"
            format_features["companion_role"] = "engram"

            art_model_meta = _build_base_model_meta(
                source,
                source_plan,
                source_repo=source_repo,
                tier=tier,
                direct_specs=direct_specs,
                linear_specs=linear_specs,
                active_set=active_set,
            )
            art_model_meta["companion_role"] = "engram"

            art_manifest: dict[str, Any] = {
                "schema": schema_id,
                "container_version": ma.VERSION_V2,
                "model": art_model_meta,
                "converter": {
                    "name": converter_name,
                    "version": ma.VERSION_V2,
                    "endianness": "little",
                },
                "format_registry": ma._format_registry_for_objects(art_records),
                "format_features": format_features,
                "objects": art_records,
                "views": [],
                "bindings": art_bindings,
                "payload_bytes": payload_bytes,
            }
            a_sha, m_crc, m_sha = ma._write_artifact_container(
                out_file,
                art_manifest,
                p_name,
                artifact_version=ma.VERSION_V2,
                flags=flags,
                magic=magic,
            )
            sqnr_db = (
                10.0 * math.log10(total_sig_sq / total_sse)
                if total_sse > 0.0 and total_sig_sq > 0.0
                else float("inf")
            )
            if progress_cb is not None:
                progress_cb("saving", 100.0, f"Completed {out_file.name}", None)
            return {
                "schema": "miv-engram-export-v1",
                "engram_artifact": str(out_file),
                "engram_artifact_bytes": out_file.stat().st_size,
                "engram_artifact_sha256": a_sha,
                "manifest_crc32": f"{m_crc:08x}",
                "manifest_sha256": m_sha,
                "ple_layout": eff_ple_layout,
                "ple_format": eff_ple_format,
                "ple_format_id": ple_fmt_id,
                "object_count": n_art,
                "shard_count": len(ple_mods),
                "sqnr_db": None if math.isinf(sqnr_db) else round(sqnr_db, 3),
                "peak_rss_bytes": int(peak_rss_bytes),
                "peak_rss_gib": round(peak_rss_bytes / float(1 << 30), 4),
                "elapsed_seconds": round(time.monotonic() - t0, 4),
            }
        finally:
            if not fd_closed:
                try:
                    os.close(p_fd)
                except OSError:
                    pass
            if os.path.exists(p_name):
                os.unlink(p_name)
    finally:
        source.close()


def _resolve_split_output_modes(
    mtp_output_mode: str | None,
    ple_output_mode: str | None,
    *,
    preserve_mtp: bool | None,
    emit_model_dir: bool,
) -> tuple[str, str]:
    """Resolve effective `(mtp_output_mode, ple_output_mode)` for three-file vs bundled packaging."""
    if preserve_mtp is False:
        if mtp_output_mode not in (None, "none"):
            raise ValueError(
                f"Conflicting arguments: preserve_mtp=False with mtp_output_mode={mtp_output_mode!r}"
            )
        eff_mtp = "none"
    elif mtp_output_mode is not None:
        if mtp_output_mode not in ("separate", "embedded", "none"):
            raise ValueError(f"Unsupported mtp_output_mode: {mtp_output_mode!r}")
        eff_mtp = str(mtp_output_mode)
    else:
        eff_mtp = "separate" if emit_model_dir else "embedded"

    if ple_output_mode is not None:
        if ple_output_mode not in ("separate", "embedded"):
            raise ValueError(f"Unsupported ple_output_mode: {ple_output_mode!r}")
        eff_ple = str(ple_output_mode)
    else:
        eff_ple = "separate" if emit_model_dir else "embedded"
    return eff_mtp, eff_ple


def _resolve_ple_storage_spec(
    ple_layout: str | None,
    ple_format: str | None,
    *,
    emit_model_dir: bool,
) -> tuple[str, str, str, str]:
    """Resolve `(eff_ple_layout, eff_ple_format, fmt_id, layout_id)` for PLE shard tables."""
    lay = "auto" if ple_layout is None else str(ple_layout)
    if lay not in ("auto", "row_interleaved", "split3"):
        raise ValueError(f"Unsupported ple_layout: {lay!r}")
    eff_lay = ("row_interleaved" if emit_model_dir else "split3") if lay == "auto" else lay
    fmt = "q4" if ple_format is None else str(ple_format)
    if fmt not in ("q4", "q6", "fp8"):
        raise ValueError(f"Unsupported ple_format: {fmt!r}")
    if eff_lay == "split3" and fmt != "q4":
        raise ValueError("--ple-format q6/fp8 requires --ple-layout row_interleaved")
    if eff_lay == "split3":
        return eff_lay, fmt, "oq_affine_q4_g32_bf16_v1", "oq_rowsplit_k32_v1"
    fmt_map = {
        "q4": "oq_affine_q4_g32_bf16_row_v1",
        "q6": "oq_affine_q6_g32_bf16_row_v1",
        "fp8": "fp8_e4m3_ue8m0_g32_row_v1",
    }
    return eff_lay, fmt, fmt_map[fmt], ma._ENGRAM_ROW_INTERLEAVED_LAYOUT


def plan_mivfp4_encode(
    source_dir_or_headers: Path | str | dict[str, Any],
    *,
    config: dict[str, Any] | None = None,
    tier: str = "mivfp4e",
    closed_loop: bool = True,
    expert_closed_loop: bool = True,
    mtp_output_mode: str | None = None,
    ple_output_mode: str | None = None,
    ple_layout: str = "auto",
    ple_format: str = "q4",
    emit_model_dir: bool = True,
    target_bpw: float = 4.52,
    preserve_mtp: bool | None = None,
    strip_non_text: bool = False,
    sensitivity_model_path: str | Path | None = None,
    dflash2_dir: Path | str | None = None,
    dflash2_quant: str = "bf16",
    fwht64: bool | None = None,
    fwht64_o_proj: bool = True,
    fwht64_gdn_out: bool = False,
    quantize_qwen4_hc: str = "auto",
    keep_mtp_hc_q8: bool = True,
    hc_snr_fallback_db: float = 18.0,
    colocate_moe_gate_up: bool | None = None,
    nax_pretile: bool = True,
    force_requant_mivfp4: bool = False,
    source_plan: ma.SourcePlan | None = None,
    metal_encoder_dir: Path | str | None = None,
    jobs: int | None = None,
    resource_profile: str = "auto",
    memory_budget_gib: float | None = None,
) -> dict[str, Any]:
    """Zero-weight (<50 ms) Pass 0 + Pass 1 + Pass 2 encoder dry-run preflight & layout planner."""
    hc_mode_raw = _normalize_quantize_qwen4_hc(quantize_qwen4_hc)
    t0 = time.perf_counter()
    src_path_str = ""
    if isinstance(source_dir_or_headers, dict):
        if config is None:
            raise ValueError("config is required when source_dir_or_headers is a header dict")
        raw_cfg = config
        raw_headers = (
            source_plan.canonical_tensors
            if source_plan is not None
            else ma.coerce_tensor_headers(source_dir_or_headers)[0]
        )
        cls = classify_mivfp4_headers(raw_cfg, raw_headers)
    else:
        src_dir = Path(source_dir_or_headers).expanduser().resolve()
        src_path_str = str(src_dir)
        cls = classify_mivfp4_source(src_dir)
        if cls.kind == "miv" or cls.kind == "unsupported":
            raise ValueError(cls.reason or f"Unsupported source checkpoint '{src_dir}'")
        raw_cfg, raw_headers = ma._read_checkpoint_headers_fast(src_dir)
        raw_headers, _ = ma.coerce_tensor_headers(raw_headers)

    if cls.kind == "oq_affine" and not force_requant_mivfp4:
        raise ValueError(cls.reason)
    if cls.kind not in ("dflash2", "full_precision", "fp8", "mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8") and not (
        cls.kind == "oq_affine" and force_requant_mivfp4
    ):
        raise ValueError(cls.reason or "Unsupported source checkpoint")

    eff_mtp_mode, eff_ple_mode = _resolve_split_output_modes(
        mtp_output_mode,
        ple_output_mode,
        preserve_mtp=preserve_mtp,
        emit_model_dir=emit_model_dir,
    )
    eff_preserve_mtp: bool | None = False if eff_mtp_mode == "none" else preserve_mtp

    src_plan = (
        source_plan.require_valid()
        if source_plan is not None
        else ma.resolve_source_plan(
            raw_cfg,
            raw_headers,
            strip_non_text=strip_non_text,
            preserve_mtp=eff_preserve_mtp,
        ).require_valid()
    )

    total_source_bytes = sum(int(t.nbytes) for t in raw_headers.values())
    max_raw_tensor_bytes = max((int(t.nbytes) for t in raw_headers.values()), default=0)
    eff_metal_dir = _discover_effective_metal_dir(metal_encoder_dir)

    if cls.kind == "dflash2":
        if dflash2_quant not in ma._DFLASH2_QUANT_CHOICES:
            raise ValueError(f"Unsupported dflash2_quant {dflash2_quant!r}")
        comp_objs = Counter({"speculative": len(src_plan.direct_tensors)})
        hw_plan_df = ma._hs.plan_host_resources(
            ma._hs.probe_host_hardware(eff_metal_dir),
            source_bytes=total_source_bytes,
            max_object_bytes=max_raw_tensor_bytes,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
            jobs=jobs,
            workload="pack",
        )
        return {
            "schema": "miv-encoder-dry-run-v1",
            "source_dir": src_path_str,
            "source_kind": "dflash2",
            "route": f"dflash2_{dflash2_quant}",
            "valid": True,
            "source_plan": src_plan.summary_dict(),
            "hardware_profile": hw_plan_df.to_dict(),
            "pass1_calibration": {"enabled": False, "validated": True, "layers": 0},
            "pass2_artifact": {
                "object_count": len(src_plan.direct_tensors),
                "component_object_counts": dict(comp_objs),
            },
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    if tier not in ("mivfp4e", "mivfp4", "transcode"):
        raise ValueError(f"Invalid MIVFP4 tier {tier!r}; expected 'mivfp4e', 'mivfp4', or 'transcode'")
    is_transcode = cls.kind in ("mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8")
    if (tier == "transcode") and not is_transcode and not force_requant_mivfp4:
        raise ValueError(
            f"Fast lossless transcoding requires an MXFP4 / NVFP4 (or mixed +FP8) source, got {cls.kind!r}."
        )
    route = "transcode" if (is_transcode or tier == "transcode") else tier
    eff_fwht64 = (False if route == "transcode" else True) if fwht64 is None else bool(fwht64)

    text_cfg = src_plan.text_config
    prefix = src_plan.backbone_prefix
    h = int(text_cfg.get("hidden_size", 0))
    vocab = int(text_cfg.get("vocab_size", 0))
    num_layers = len(src_plan.layers)
    has_hc = src_plan.has_hyper_connections
    is_qwen4 = has_hc
    is_muse_glimmer = (not is_qwen4) and ma._is_muse_glimmer_raw_config(raw_cfg)
    fwht64_all_projs = bool(is_muse_glimmer)
    embed_format = "oq_q8" if is_muse_glimmer else "mivfp4"
    hc_quant_mode = _resolve_quantize_qwen4_hc(
        hc_mode_raw, is_qwen4=is_qwen4, route=route
    )
    hc_mivfp4_fwht64 = hc_quant_mode == "mivfp4_fwht64"
    eff_colocate_moe_gate_up = _resolve_colocate_moe_gate_up(
        colocate_moe_gate_up,
        is_qwen4=is_qwen4,
        route=route,
        nax_pretile=nax_pretile,
    )
    r1_will_apply = bool(
        route != "transcode"
        and closed_loop
        and not has_hc
        and not is_muse_glimmer
        and h >= 16
        and num_layers > 0
        and vocab > 0
    )
    cal_will_run = bool(
        route != "transcode"
        and (r1_will_apply or ((has_hc or is_muse_glimmer) and closed_loop))
    )

    # Validate prequantized PLE shards if present
    for mod, mspec in src_plan.linear_modules.items():
        if mspec["use"] == "qwen4_ple_ngram":
            if int(mspec["raw_shape"][-1]) % 32 != 0:
                raise ValueError(f"PLE shard {mod} width {mspec['raw_shape'][-1]} must be divisible by 32")
            w_t = src_plan.canonical_tensors.get(mspec.get("weight_tensor", mod + ".weight"))
            if w_t is not None and w_t.dtype == "U32":
                bits, gs, _ = ma._infer_module_affine_spec(
                    raw_cfg,
                    text_cfg,
                    mod,
                    w_t,
                    src_plan.canonical_tensors[mod + ".scales"],
                    src_plan.canonical_tensors[mod + ".biases"],
                )
                if bits != 4 or gs != 32:
                    raise ValueError(f"Unsupported prequantized PLE shard {mod}: bits={bits}, gs={gs}")

    # Validate sensitivity model headers (if supplied) for Pass 1 calibration parity
    sens_summary: dict[str, Any] | None = None
    if cal_will_run and sensitivity_model_path and Path(sensitivity_model_path).is_dir():
        s_cfg, s_hdrs = ma._read_checkpoint_headers_fast(Path(sensitivity_model_path))
        s_plan = ma.resolve_source_plan(s_cfg, s_hdrs).require_valid()
        if len(s_plan.layers) != num_layers:
            raise ValueError(
                f"Sensitivity model layer count ({len(s_plan.layers)}) disagrees with source ({num_layers})"
            )
        sens_summary = s_plan.summary_dict()

    # Validate companion DFlash2 headers (if supplied)
    dflash_summary: dict[str, Any] | None = None
    if dflash2_dir is not None:
        df_cfg, df_hdrs = ma._read_checkpoint_headers_fast(Path(dflash2_dir))
        df_plan = ma.resolve_source_plan(df_cfg, df_hdrs).require_valid()
        dflash_summary = df_plan.summary_dict()

    # Build Pass 2 planned object specs (mirrors _quantize_to_mivfp4_body / transcode_to_mivfp4)
    linear_specs = dict(src_plan.linear_modules)
    direct_specs = dict(src_plan.direct_tensors)
    for name, dspec in list(direct_specs.items()):
        if (
            dspec.get("is_embed")
            and r1_will_apply
            and dspec.get("component") == "text"
            and dspec["raw_shape"][-1] == h
            and bool(text_cfg.get("tie_word_embeddings"))
            and src_plan.lm_head_module is None
        ):
            linear_specs["lm_head"] = {
                "kind": "tied_embed",
                "component": "text",
                "use": "lm_head",
                "quant_kind": dspec.get("quant_kind", "float"),
                "raw_shape": dspec["raw_shape"],
                "weight_tensor": name,
                "source_tensors": [name],
            }
    if has_hc:
        for pid in src_plan.ple_layer_ids:
            ws_name = prefix + f"layers.{pid - 1}.ple.ple_embedding.ngram_embedding.weight_scale"
            if ws_name not in direct_specs:
                direct_specs[ws_name] = {
                    "component": "text",
                    "raw_shape": (1,),
                    "src_dtype": "BF16",
                    "unit_scale": True,
                    "is_embed": False,
                    "source_tensors": [
                        prefix + f"layers.{pid - 1}.ple.ple_embedding.ngram_embedding.shards.0.weight"
                    ],
                }

    coupled_pad_map = ma._discover_coupled_ffn_pad64_map(
        {m: tuple(int(x) for x in s["raw_shape"]) for m, s in linear_specs.items()}
    )
    coloc_gate_to_up, coloc_up_to_gate = _discover_colocated_moe_pairs(
        linear_specs,
        coupled_pad_map=coupled_pad_map,
        enabled=eff_colocate_moe_gate_up,
        nax_pretile=nax_pretile,
        route=route,
    )
    prot_q8_uses = {
        "moe_router",
        "moe_shared_gate",
        "mla_q_a",
        "mla_kv_a",
        "qwen4_ple_proj",
        "qwen4_qsa_indexer",
    }
    if is_muse_glimmer:
        prot_q8_uses.update({"attention_k", "attention_v"})
    comp_obj_counts: Counter[str] = Counter()
    fmt_hist: Counter[str] = Counter()
    lay_hist: Counter[str] = Counter()
    cursor = 0
    pretiled_count = 0
    fwht64_count = 0
    binding_count = 0

    _eff_ple_lay, _eff_ple_fmt, _ple_fmt_id, _ple_target_lay = _resolve_ple_storage_spec(
        ple_layout, ple_format, emit_model_dir=emit_model_dir
    )
    all_items: list[tuple[str, str]] = [("direct", k) for k in direct_specs] + [
        ("linear", k) for k in linear_specs
    ]
    all_items.sort(key=lambda pair: pair[1])
    for item_kind, name in all_items:
        comp = ma.classify_component_name(name)
        comp_obj_counts[comp] += 1
        if item_kind == "direct":
            dspec = direct_specs[name]
            eff_shape = tuple(int(d) for d in dspec["raw_shape"])
            src_dt = str(dspec["src_dtype"])
            if (
                route != "transcode"
                and dspec.get("is_embed")
                and len(eff_shape) == 2
                and int(eff_shape[-1]) >= 64
            ):
                if embed_format == "oq_q8":
                    fmt_id = "oq_affine_q8_g64_bf16_v1"
                    target_lay = "oq_rowsplit_k128_v1"
                    padded_k: int | None = ma.align_up(int(eff_shape[-1]), 128)
                else:
                    fmt_id = "mivfp4_gauss_g64_s16_v1"
                    target_lay = "mivfp4_rowsplit_g64_v1"
                    padded_k = ma.align_up(int(eff_shape[-1]), 64)
                plane_sizes = ma._plan_plane_specs(fmt_id, target_lay, eff_shape, padded_k)
                binding_count += 1
            elif route == "transcode" and dspec.get("is_embed") and len(eff_shape) == 2 and int(eff_shape[-1]) >= 64:
                qkind_e = str(dspec.get("quant_kind", "float"))
                fmt_id = (
                    "oq_affine_q8_g64_bf16_v1"
                    if qkind_e in ("affine", "fp8")
                    else ("mivfp4_e2m1_g64_s16_v1" if qkind_e in ("nvfp4", "mxfp4") else "mivfp4_gauss_g64_s16_v1")
                )
                target_lay = "oq_rowsplit_k128_v1" if fmt_id.startswith("oq_affine_") else "mivfp4_rowsplit_g64_v1"
                padded_k = ma.align_up(int(eff_shape[-1]), 128 if fmt_id.startswith("oq_affine_") else 64)
                plane_sizes = ma._plan_plane_specs(fmt_id, target_lay, eff_shape, padded_k)
                binding_count += 1
            else:
                keep_i64 = src_dt == "I64" and name.endswith(
                    (
                        ".ple_embedding.layer_multipliers",
                        ".ple_embedding.ngram_heads_offsets",
                        ".ple_embedding.ngram_heads_vocab_sizes",
                    )
                )
                keep_f32 = (
                    src_dt == "F32"
                    and not ma._is_non_text_tensor_name(name)
                    and not name.endswith(".ple_embedding.ngram_embedding.weight_scale")
                    and not (name.endswith("layernorm.weight") or name == (prefix + "norm.weight"))
                )
                fmt_id = (
                    "direct_i64_v1"
                    if keep_i64
                    else ("direct_f32_v1" if keep_f32 else "direct_bf16_v1")
                )
                target_lay = "contiguous_le_v1"
                padded_k = None
                nbytes = ma.product(eff_shape) * (8 if keep_i64 else (4 if keep_f32 else 2))
                plane_sizes = [("data", nbytes)]
        else:
            lspec = linear_specs[name]
            raw_shape = tuple(int(d) for d in lspec["raw_shape"])
            pad_rule = coupled_pad_map.get(name)
            if pad_rule is not None:
                axis_role, _, f_pad = pad_rule
                eff_shape = (
                    (*raw_shape[:-2], f_pad, raw_shape[-1])
                    if axis_role == "out"
                    else (*raw_shape[:-1], f_pad)
                )
            else:
                eff_shape = raw_shape
            use = ma.infer_weight_use(name)
            qkind = str(lspec.get("quant_kind", "float"))
            is_prot_q8 = (
                (route == "mivfp4e" and len(eff_shape) == 2 and use in prot_q8_uses)
                or _is_qwen4_hc_forced_q8(
                    name,
                    eff_shape,
                    hc_mivfp4_fwht64=hc_mivfp4_fwht64,
                    keep_mtp_hc_q8=keep_mtp_hc_q8,
                    route=route,
                )
                or (route == "transcode" and qkind in ("fp8", "affine"))
            )
            is_lm_head_q4 = (
                route != "transcode"
                and not is_prot_q8
                and use == "lm_head"
                and len(eff_shape) == 2
                and (int(eff_shape[-1]) % 64) == 0
            )
            if use == "qwen4_ple_ngram":
                fmt_id = _ple_fmt_id
                target_lay = _ple_target_lay
                padded_k = int(eff_shape[-1])
                do_rot = False
            elif is_prot_q8 or is_lm_head_q4:
                fmt_id = "oq_affine_q8_g64_bf16_v1" if is_prot_q8 else "oq_affine_q4_g64_bf16_v1"
                base_lay = "oq_rowsplit_k128_v1" if len(eff_shape) == 2 else "oq_expert_rowsplit_k128_v1"
                target_lay, did_pt = ma._target_layout_for_object(
                    name,
                    fmt_id,
                    base_lay,
                    eff_shape,
                    nax_pretile=nax_pretile,
                    artifact_version=ma.VERSION_V2,
                    is_embedding=False,
                )
                if (
                    target_lay == base_lay
                    and nax_pretile
                    and len(eff_shape) == 2
                    and use not in ("moe_router", "moe_shared_gate", "qwen4_hc_inject")
                ):
                    target_lay, did_pt = "oq_nax_lane_g64_v2", True
                if did_pt:
                    pretiled_count += 1
                padded_k = (
                    ma.align_up(int(eff_shape[-1]), 64)
                    if target_lay == "oq_nax_lane_g64_v2"
                    else ma.align_up(int(eff_shape[-1]), 128)
                )
                do_rot = ma.is_fwht64_eligible(
                    name,
                    eff_shape,
                    fmt_id,
                    profile="oq_affine",
                    fwht64=eff_fwht64,
                    fwht64_o_proj=fwht64_o_proj,
                    fwht64_gdn_out=fwht64_gdn_out,
                    fwht64_all_projections=fwht64_all_projs,
                    allow_pad64=(target_lay == "oq_nax_lane_g64_v2"),
                )
            else:
                fmt_id = (
                    "mivfp4_e2m1_g64_s16_v1"
                    if (route == "transcode" and qkind in ("nvfp4", "mxfp4"))
                    else "mivfp4_gauss_g64_s16_v1"
                )
                if name in coloc_gate_to_up:
                    target_lay, did_pt = ma._MIVFP4_COLOCATED_LAYOUT, True
                elif name in coloc_up_to_gate:
                    target_lay, did_pt = ma._MIVFP4_COLOCATED_ALIAS_LAYOUT, True
                else:
                    base_lay = (
                        "mivfp4_rowsplit_g64_v1"
                        if len(eff_shape) == 2
                        else "mivfp4_expert_rowsplit_g64_v1"
                    )
                    target_lay, did_pt = ma._target_layout_for_object(
                        name,
                        fmt_id,
                        base_lay,
                        eff_shape,
                        nax_pretile=nax_pretile,
                        artifact_version=ma.VERSION_V2,
                        is_embedding=False,
                    )
                if did_pt:
                    pretiled_count += 1
                padded_k = ma.align_up(int(eff_shape[-1]), 64)
                hc_force_fwht = hc_mivfp4_fwht64 and use in _QWEN4_HC_TARGET_USES
                do_rot = ma.is_fwht64_eligible(
                    name,
                    eff_shape,
                    fmt_id,
                    profile="oq_affine",
                    fwht64=(eff_fwht64 or hc_force_fwht),
                    fwht64_o_proj=fwht64_o_proj,
                    fwht64_gdn_out=fwht64_gdn_out,
                    fwht64_qwen4_hc=hc_mivfp4_fwht64,
                    fwht64_all_projections=fwht64_all_projs,
                    allow_pad64=True,
                )
            if do_rot:
                fwht64_count += 1
            plane_sizes = ma._plan_plane_specs(fmt_id, target_lay, eff_shape, padded_k)
            binding_count += 1

        fmt_hist[fmt_id] += 1
        lay_hist[target_lay] += 1
        cursor = ma.align_up(cursor, ma.OBJECT_ALIGNMENT)
        for _, p_bytes in plane_sizes:
            cursor = ma.align_up(cursor, ma.PLANE_ALIGNMENT)
            cursor += p_bytes

    max_layer_fp32 = _estimate_max_layer_fp32_bytes(linear_specs)
    hw_plan = ma._hs.plan_host_resources(
        ma._hs.probe_host_hardware(eff_metal_dir),
        source_bytes=total_source_bytes,
        max_layer_fp32_bytes=max_layer_fp32,
        max_object_bytes=max_raw_tensor_bytes,
        resource_profile=resource_profile,
        memory_budget_gib=memory_budget_gib,
        jobs=jobs,
        workload=("transcode" if route == "transcode" else "encode"),
    )

    plan_features: dict[str, Any] = {
        "colocated_moe_gate_up": bool(coloc_gate_to_up),
        "expert_closed_loop": bool(closed_loop and expert_closed_loop),
        "mtp_output_mode": (
            "embedded"
            if (route == "transcode" and eff_mtp_mode == "separate")
            else eff_mtp_mode
        ),
        "ple_output_mode": (
            "embedded"
            if (route == "transcode" and eff_ple_mode == "separate")
            else eff_ple_mode
        ),
    }
    if hc_mivfp4_fwht64 and is_qwen4:
        plan_features["qwen4_hc_quant"] = hc_quant_mode
        plan_features["keep_mtp_hc_q8"] = bool(keep_mtp_hc_q8)
        plan_features["hc_snr_fallback_db"] = float(hc_snr_fallback_db)

    return {
        "schema": "miv-encoder-dry-run-v1",
        "source_dir": src_path_str,
        "source_kind": cls.kind,
        "route": route,
        "target_bpw": float(target_bpw),
        "valid": True,
        "features": plan_features,
        "source_plan": src_plan.summary_dict(),
        "hardware_profile": hw_plan.to_dict(),
        "sensitivity_source_plan": sens_summary,
        "companion_dflash2_plan": dflash_summary,
        "pass1_calibration": {
            "enabled": cal_will_run,
            "spinquant_r1": r1_will_apply,
            "validated": True,
            "layers": num_layers,
        },
        "pass2_artifact": {
            "container_version": ma.VERSION_V2,
            "object_count": len(all_items),
            "binding_count": binding_count,
            "pretiled_objects": pretiled_count,
            "fwht64_objects": fwht64_count,
            "colocated_moe_pairs": len(coloc_gate_to_up),
            "coupled_ffn_padded_modules": len(coupled_pad_map),
            "base_payload_bytes": cursor,
            "component_object_counts": dict(sorted(comp_obj_counts.items())),
            "format_histogram": dict(sorted(fmt_hist.items())),
            "layout_histogram": dict(sorted(lay_hist.items())),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def quantize_to_mivfp4(
    source_dir: Path | str,
    output_path: Path | str,
    source_repo: str = "local/mivfp4",
    *,
    tier: str = "mivfp4e",
    closed_loop: bool = True,
    expert_closed_loop: bool = True,
    mtp_output_mode: str | None = None,
    ple_output_mode: str | None = None,
    ple_layout: str = "auto",
    ple_format: str = "q4",
    target_bpw: float = 4.52,
    preserve_mtp: bool | None = None,
    strip_non_text: bool = False,
    sensitivity_model_path: str | Path | None = None,
    dflash2_dir: Path | str | None = None,
    dflash2_output: Path | str | None = None,
    dflash2_rotate_embed: bool = False,
    dflash2_quant: str = "bf16",
    rotation_basis: Path | str | None = None,
    target_model_dir: Path | str | None = None,
    fwht64: bool | None = None,
    fwht64_o_proj: bool = True,
    fwht64_gdn_out: bool = False,
    quantize_qwen4_hc: str = "auto",
    keep_mtp_hc_q8: bool = True,
    hc_snr_fallback_db: float = 18.0,
    colocate_moe_gate_up: bool | None = None,
    nax_pretile: bool = True,
    calibration_samples: int = 12,
    calibration_seq_len: int = 96,
    spinquant_steps: int = 18,
    force_requant_mivfp4: bool = False,
    jobs: int | None = None,
    resource_profile: str = "auto",
    memory_budget_gib: float | None = None,
    progress_cb: ProgressCallback | None = None,
    metal_encoder_dir: Path | str | None = None,
    resume: bool = False,
    stop_after_layer: int | None = None,
    rss_limit_gib: float | None = None,
) -> dict[str, Any]:
    """Run full 5-stage MIVFP4 / MIVFP4e pipeline (or fast lossless transcode / DFlash2 pack) and write `.miv` or model dir."""
    hc_mode_raw = _normalize_quantize_qwen4_hc(quantize_qwen4_hc)
    t0 = time.monotonic()
    src_dir = Path(source_dir).expanduser().resolve()
    out_target = Path(output_path).expanduser().resolve()
    emit_model_dir = out_target.suffix.lower() not in (".miv", ".omlxm5")
    art_out = (out_target / "model.miv") if emit_model_dir else out_target

    eff_mtp_mode, eff_ple_mode = _resolve_split_output_modes(
        mtp_output_mode,
        ple_output_mode,
        preserve_mtp=preserve_mtp,
        emit_model_dir=emit_model_dir,
    )
    eff_preserve_mtp: bool | None = False if eff_mtp_mode == "none" else preserve_mtp

    # Mandatory <50 ms zero-I/O structural preflight (Pass 0 + Pass 1 + Pass 2 slot/layout check)
    plan_mivfp4_encode(
        src_dir,
        tier=tier,
        closed_loop=closed_loop,
        expert_closed_loop=expert_closed_loop,
        mtp_output_mode=eff_mtp_mode,
        ple_output_mode=eff_ple_mode,
        ple_layout=ple_layout,
        ple_format=ple_format,
        emit_model_dir=emit_model_dir,
        target_bpw=target_bpw,
        preserve_mtp=eff_preserve_mtp,
        strip_non_text=strip_non_text,
        sensitivity_model_path=sensitivity_model_path,
        dflash2_dir=dflash2_dir,
        dflash2_quant=dflash2_quant,
        fwht64=fwht64,
        fwht64_o_proj=fwht64_o_proj,
        fwht64_gdn_out=fwht64_gdn_out,
        quantize_qwen4_hc=hc_mode_raw,
        keep_mtp_hc_q8=keep_mtp_hc_q8,
        hc_snr_fallback_db=hc_snr_fallback_db,
        colocate_moe_gate_up=colocate_moe_gate_up,
        nax_pretile=nax_pretile,
        force_requant_mivfp4=force_requant_mivfp4,
        metal_encoder_dir=metal_encoder_dir,
        jobs=jobs,
        resource_profile=resource_profile,
        memory_budget_gib=memory_budget_gib,
    )

    cls = classify_mivfp4_source(src_dir)
    if cls.kind == "dflash2":
        target_cfg, r1_f32 = ma.resolve_dflash2_target_model(target_model_dir, rotation_basis)
        return rotate_companion_dflash2_checkpoint(
            src_dir,
            out_target,
            r1_f32,
            source_repo=source_repo,
            rotate_embed_tokens=dflash2_rotate_embed,
            dflash2_quant=dflash2_quant,
            target_config=target_cfg,
            nax_pretile=nax_pretile,
            jobs=jobs,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
            progress_cb=progress_cb,
        )
    if cls.kind == "oq_affine" and not force_requant_mivfp4:
        raise ValueError(cls.reason)
    if cls.kind not in ("full_precision", "fp8", "mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8") and not (
        cls.kind == "oq_affine" and force_requant_mivfp4
    ):
        raise ValueError(cls.reason or f"Unsupported source checkpoint '{src_dir}'")

    if tier not in ("mivfp4e", "mivfp4", "transcode"):
        raise ValueError(f"Invalid MIVFP4 tier {tier!r}; expected 'mivfp4e', 'mivfp4', or 'transcode'")

    # Fast lossless transcode route for MXFP4 / NVFP4 (and mixed MXFP4+FP8 / NVFP4+FP8)
    is_transcode_src = cls.kind in ("mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8")
    if is_transcode_src or tier == "transcode":
        if not is_transcode_src and not force_requant_mivfp4:
            raise ValueError(
                f"Fast lossless transcoding requires an MXFP4 / NVFP4 (or mixed +FP8) source, got {cls.kind!r}."
            )
        # Preserve exact 0-ULP MXFP4 / 36-40 dB NVFP4 lattice by default (no lossy 4-bit FWHT re-quant)
        eff_fwht64_transcode = False if fwht64 is None else bool(fwht64)
        if progress_cb is not None:
            progress_cb(
                "quantizing",
                25.0,
                f"Transcoding {cls.kind.upper()} -> mivfp4_e2m1_g64_s16_v1"
                + (" (+ Q8 for FP8 sensitive layers)" if cls.kind.endswith("_fp8") else ""),
                None,
            )
        if emit_model_dir:
            out_target.mkdir(parents=True, exist_ok=True)
        def _tc_cb(phase: str, pct: float, detail: str = "") -> None:
            if progress_cb is not None:
                progress_cb(phase, pct, detail, None)

        rep = ma.transcode_to_mivfp4(
            src_dir,
            art_out,
            source_repo,
            nax_pretile=nax_pretile,
            fwht64=eff_fwht64_transcode,
            fwht64_o_proj=fwht64_o_proj,
            fwht64_gdn_out=fwht64_gdn_out,
            force_requant_mivfp4=force_requant_mivfp4,
            jobs=jobs,
            progress_cb=_tc_cb if progress_cb is not None else None,
            strip_non_text=strip_non_text,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
        )
        if emit_model_dir:
            is_mixed_fp8 = cls.kind.endswith("_fp8")
            tier_lbl = "mivfp4e" if is_mixed_fp8 else "mivfp4"
            _populate_miv_model_directory(
                src_dir,
                out_target,
                tier_label=tier_lbl,
                effective_bpw=float(rep.get("effective_bpw", 4.70 if is_mixed_fp8 else 4.50)),
            )
        if progress_cb is not None:
            progress_cb("saving", 100.0, "Completed MIVFP4 transcode", None)
        return rep

    eff_fwht64 = True if fwht64 is None else bool(fwht64)

    # Run BLAS/LAPACK-heavy pipeline with Accelerate speculative SIMD FP-flag noise suppressed;
    # main thread keeps multi-threaded BLAS for serial calibration/SpinQuant/layer-prep while
    # multi-worker pools switch thread-locally to single-threaded BLAS to prevent oversubscription.
    with (
        np.errstate(divide="ignore", over="ignore", invalid="ignore"),
        ma._hs.blas_threading_scope("multi_threaded"),
    ):
        return _quantize_to_mivfp4_body(
            src_dir=src_dir,
            out_target=out_target,
            art_out=art_out,
            emit_model_dir=emit_model_dir,
            source_repo=source_repo,
            tier=tier,
            closed_loop=closed_loop,
            expert_closed_loop=expert_closed_loop,
            mtp_output_mode=eff_mtp_mode,
            ple_output_mode=eff_ple_mode,
            ple_layout=ple_layout,
            ple_format=ple_format,
            target_bpw=target_bpw,
            preserve_mtp=eff_preserve_mtp,
            strip_non_text=strip_non_text,
            sensitivity_model_path=sensitivity_model_path,
            dflash2_dir=dflash2_dir,
            dflash2_output=dflash2_output,
            dflash2_rotate_embed=dflash2_rotate_embed,
            dflash2_quant=dflash2_quant,
            fwht64=eff_fwht64,
            fwht64_o_proj=fwht64_o_proj,
            fwht64_gdn_out=fwht64_gdn_out,
            quantize_qwen4_hc=hc_mode_raw,
            keep_mtp_hc_q8=keep_mtp_hc_q8,
            hc_snr_fallback_db=hc_snr_fallback_db,
            colocate_moe_gate_up=colocate_moe_gate_up,
            nax_pretile=nax_pretile,
            calibration_samples=calibration_samples,
            calibration_seq_len=calibration_seq_len,
            spinquant_steps=spinquant_steps,
            jobs=jobs,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
            progress_cb=progress_cb,
            metal_encoder_dir=metal_encoder_dir,
            resume=bool(resume),
            stop_after_layer=stop_after_layer,
            rss_limit_gib=rss_limit_gib,
            t0=t0,
        )


_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _write_rotation_basis_safetensors(
    basis_path: Path,
    *,
    h: int,
    num_layers: int,
    norm_off: float,
    r1_f32: np.ndarray | None,
    r2_by_layer: dict[int, np.ndarray],
    in_gammas: dict[int, np.ndarray],
    post_gammas: dict[int, np.ndarray],
    final_gamma: np.ndarray | None,
    layer_awq_scales: dict[str, np.ndarray],
    layer_gdn_scales: dict[str, np.ndarray],
    coupled_pad_map: dict[str, tuple[str, int, int]],
    linear_specs: dict[str, dict[str, Any]],
) -> tuple[Path, str] | None:
    """Persist read-only `miv_rotation_basis.safetensors` alongside `.miv` (0 B GPU inference overhead).

    Stores SpinQuant R_1/R_2, absorbed RMSNorm gammas, AWQ smoothing vectors, and Pad64 raw shapes so
    external standard HF PEFT / MLX LoRA adapters can be projected into exact rotated coordinates at load time,
    and QLoRA fine-tuned adapters can be inverse-rotated back to standard HF/MLX coordinates.
    """
    tensors: dict[str, np.ndarray] = {}
    if r1_f32 is not None:
        tensors["spinquant.r1"] = np.ascontiguousarray(r1_f32, dtype="<f4")
    for l_idx, r2_l in sorted(r2_by_layer.items()):
        tensors[f"spinquant.r2.layer.{l_idx}"] = np.ascontiguousarray(r2_l, dtype="<f4")
    for l_idx, g_in in sorted(in_gammas.items()):
        tensors[f"norm.layer.{l_idx}.input_layernorm"] = np.ascontiguousarray(g_in, dtype="<f4")
    for l_idx, g_post in sorted(post_gammas.items()):
        tensors[f"norm.layer.{l_idx}.post_attention_layernorm"] = np.ascontiguousarray(g_post, dtype="<f4")
    if final_gamma is not None:
        tensors["norm.final"] = np.ascontiguousarray(final_gamma, dtype="<f4")

    for dk, sc in sorted(layer_awq_scales.items()):
        m = _LAYER_IDX_RE.search(dk)
        if m is None:
            continue
        l_idx = int(m.group(1))
        if dk.endswith(".mlp.down_proj"):
            tensors[f"awq.layer.{l_idx}.mlp_down"] = np.ascontiguousarray(sc, dtype="<f4")
        elif dk.endswith((".mlp.shared_expert.down_proj", ".mlp.shared_experts.down_proj")):
            tensors[f"awq.layer.{l_idx}.moe_shared_mlp_down"] = np.ascontiguousarray(sc, dtype="<f4")
        elif dk.endswith(".mlp.switch_mlp.down_proj"):
            tensors[f"awq.layer.{l_idx}.moe_switch_mlp_down"] = np.ascontiguousarray(sc, dtype="<f4")
        elif dk.endswith(".input_layernorm.weight"):
            tensors[f"awq.layer.{l_idx}.input_layernorm"] = np.ascontiguousarray(sc, dtype="<f4")
        elif dk.endswith(".pre_feedforward_layernorm.weight"):
            tensors[f"awq.layer.{l_idx}.pre_feedforward_layernorm"] = np.ascontiguousarray(sc, dtype="<f4")

    for go_k, s_gdn in sorted(layer_gdn_scales.items()):
        m = _LAYER_IDX_RE.search(go_k)
        if m is None:
            continue
        l_idx = int(m.group(1))
        tensors[f"awq.layer.{l_idx}.gdn_out"] = np.ascontiguousarray(s_gdn, dtype="<f4")

    if not tensors:
        return None

    pad_meta = {
        mod: [int(d) for d in linear_specs[mod]["raw_shape"]]
        for mod in sorted(coupled_pad_map)
        if mod in linear_specs
    }
    header: dict[str, Any] = {
        "__metadata__": {
            "schema": "miv-rotation-basis-v1",
            "hidden_size": str(h),
            "num_layers": str(num_layers),
            "norm_offset": f"{norm_off:.6f}",
            "pad64_raw_shapes": json.dumps(pad_meta, separators=(",", ":"), sort_keys=True),
        }
    }
    sorted_keys = sorted(tensors.keys())
    raw_chunks: list[bytes] = []
    off = 0
    for k in sorted_keys:
        arr = tensors[k]
        raw_b = arr.tobytes(order="C")
        header[k] = {
            "dtype": "F32",
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [off, off + len(raw_b)],
        }
        raw_chunks.append(raw_b)
        off += len(raw_b)

    hdr_b = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    hdr_b += b" " * (-len(hdr_b) % 8)
    basis_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = basis_path.with_name(basis_path.name + ".tmp")
    hasher = hashlib.sha256()
    prefix_b = ma.struct.pack("<Q", len(hdr_b))
    with tmp_path.open("wb") as fh:
        fh.write(prefix_b)
        hasher.update(prefix_b)
        fh.write(hdr_b)
        hasher.update(hdr_b)
        for chunk in raw_chunks:
            fh.write(chunk)
            hasher.update(chunk)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, basis_path)
    return basis_path, hasher.hexdigest()


def _task_group_key(name: str) -> str:
    if ma.infer_weight_use(name) == "qwen4_ple_ngram":
        return "ple_shards"
    if ma._is_mtp_object_name(name):
        return "mtp"
    if ma._is_non_text_tensor_name(name):
        return "vision"
    m = _LAYER_IDX_RE.search(name)
    if m is not None:
        return f"layer.{int(m.group(1))}"
    return "global"


def _quantize_to_mivfp4_body(
    *,
    src_dir: Path,
    out_target: Path,
    art_out: Path,
    emit_model_dir: bool,
    source_repo: str,
    tier: str,
    closed_loop: bool,
    expert_closed_loop: bool = True,
    mtp_output_mode: str = "embedded",
    ple_output_mode: str = "embedded",
    ple_layout: str = "auto",
    ple_format: str = "q4",
    target_bpw: float,
    preserve_mtp: bool | None,
    strip_non_text: bool,
    sensitivity_model_path: str | Path | None,
    dflash2_dir: Path | str | None,
    dflash2_output: Path | str | None,
    dflash2_rotate_embed: bool,
    dflash2_quant: str,
    fwht64: bool,
    fwht64_o_proj: bool,
    fwht64_gdn_out: bool,
    quantize_qwen4_hc: str = "auto",
    keep_mtp_hc_q8: bool = True,
    hc_snr_fallback_db: float = 18.0,
    colocate_moe_gate_up: bool | None = None,
    nax_pretile: bool,
    calibration_samples: int,
    calibration_seq_len: int,
    spinquant_steps: int,
    jobs: int | None,
    resource_profile: str,
    memory_budget_gib: float | None,
    progress_cb: ProgressCallback | None,
    metal_encoder_dir: Path | str | None,
    resume: bool = False,
    stop_after_layer: int | None = None,
    rss_limit_gib: float | None = None,
    t0: float,
) -> dict[str, Any]:
    # Full 5-stage pipeline on BF16 / FP16 / F32 / FP8 source using TRUE two-pass layer-by-layer streaming
    # (peak RAM bounded to ~1 single transformer layer + SpinQuant workspace instead of full FP32 model).
    hc_mode_raw = _normalize_quantize_qwen4_hc(quantize_qwen4_hc)
    metal_fitter = None
    source = ma.SafeTensorSource(
        src_dir,
        None,
        resource_profile=resource_profile,
        memory_budget_gib=memory_budget_gib,
    )
    cal_source: ma.SafeTensorSource | None = None
    try:
        _canonicalize_qwen4_source(source)
        source_plan = ma.resolve_source_plan(
            source.config,
            source.tensors,
            strip_non_text=strip_non_text,
            preserve_mtp=preserve_mtp,
        ).require_valid()
        text_cfg = source_plan.text_config
        prefix = source_plan.backbone_prefix
        h = int(text_cfg.get("hidden_size", 0))
        vocab = int(text_cfg.get("vocab_size", 0))
        num_layers = len(source_plan.layers)
        q_heads = int(text_cfg.get("num_attention_heads", 1))
        kv_heads = int(text_cfg.get("num_key_value_heads", q_heads))
        head_dim = int(text_cfg.get("head_dim") or (h // max(q_heads, 1)))
        norm_off = _detect_backbone_norm_offset(source, text_cfg)
        unit_norm_stored = np.float32(1.0 - norm_off)
        is_qwen4 = source_plan.has_hyper_connections
        is_muse_glimmer = (not is_qwen4) and ma._is_muse_glimmer_raw_config(source.config)
        fwht64_all_projs = bool(is_muse_glimmer)
        embed_format = "oq_q8" if is_muse_glimmer else "mivfp4"
        hc_quant_mode = _resolve_quantize_qwen4_hc(
            hc_mode_raw, is_qwen4=is_qwen4, route=tier
        )
        hc_mivfp4_fwht64 = hc_quant_mode == "mivfp4_fwht64"
        eff_colocate_moe_gate_up = _resolve_colocate_moe_gate_up(
            colocate_moe_gate_up,
            is_qwen4=is_qwen4,
            route=tier,
            nax_pretile=nax_pretile,
        )
        r1_will_apply = bool(
            closed_loop and not is_qwen4 and not is_muse_glimmer and h >= 16 and num_layers > 0 and vocab > 0
        )

        use_resume_staging = bool(resume or stop_after_layer is not None)
        resume_dir = _resume_dir_for_target(out_target, art_out, emit_model_dir)
        resume_groups_dir = resume_dir / "groups"
        if use_resume_staging:
            if not resume and resume_dir.exists():
                shutil.rmtree(resume_dir, ignore_errors=True)
            resume_groups_dir.mkdir(parents=True, exist_ok=True)
        eff_ple_layout, eff_ple_format, ple_fmt_id, ple_target_layout = _resolve_ple_storage_spec(
            ple_layout, ple_format, emit_model_dir=emit_model_dir
        )
        peak_rss_bytes = _check_rss_guardrail(rss_limit_gib, "pass0_init")

        # ------------------------------------------------------------------
        # PASS 0: Unified SourcePlan inventory (0 bytes of weights in RAM)
        # ------------------------------------------------------------------
        moe_groups = source_plan.moe_expert_groups
        linear_specs: dict[str, dict[str, Any]] = dict(source_plan.linear_modules)
        direct_specs: dict[str, dict[str, Any]] = dict(source_plan.direct_tensors)
        src_tensors_map: dict[str, list[str]] = {
            k: list(v["source_tensors"]) for k, v in {**direct_specs, **linear_specs}.items()
        }
        active_set = {
            s
            for v in (*direct_specs.values(), *linear_specs.values())
            for s in v["source_tensors"]
        }

        for mod, mspec in linear_specs.items():
            if mspec["use"] == "qwen4_ple_ngram":
                w_info = source.tensors[mspec.get("weight_tensor", mod + ".weight")]
                if w_info.dtype == "U32":
                    bits, gs, _ = ma._infer_module_affine_spec(
                        source.config,
                        text_cfg,
                        mod,
                        w_info,
                        source.tensors[mod + ".scales"],
                        source.tensors[mod + ".biases"],
                    )
                    if bits != 4 or gs != 32:
                        raise ValueError(f"Unsupported prequantized PLE shard {mod}")

        for name, dspec in list(direct_specs.items()):
            if (
                dspec.get("is_embed")
                and r1_will_apply
                and dspec.get("component") == "text"
                and dspec["raw_shape"][-1] == h
                and bool(text_cfg.get("tie_word_embeddings"))
                and source_plan.lm_head_module is None
            ):
                linear_specs["lm_head"] = {
                    "kind": "tied_embed",
                    "raw_shape": dspec["raw_shape"],
                    "weight_tensor": name,
                    "source_tensors": [name],
                }
                src_tensors_map["lm_head"] = [name]

        if is_qwen4:
            for pid in source_plan.ple_layer_ids:
                name = prefix + f"layers.{pid - 1}.ple.ple_embedding.ngram_embedding.weight_scale"
                if name not in direct_specs:
                    direct_specs[name] = {"raw_shape": (1,), "src_dtype": "BF16", "unit_scale": True}
                    src_tensors_map[name] = [
                        prefix + f"layers.{pid - 1}.ple.ple_embedding.ngram_embedding.shards.0.weight"
                    ]
        has_qk_norm_meta = any(k.endswith(".q_norm.weight") for k in direct_specs)
        has_shared_expert_meta = any(
            "shared_expert." in k or "shared_experts." in k for k in linear_specs
        )
        is_mla_meta = source_plan.is_mla
        has_attn_output_gate_meta = any(
            k.endswith("self_attn.q_proj") and linear_specs[k]["raw_shape"][0] == 2 * q_heads * head_dim
            for k in linear_specs
        )

        # Build host-adapted resource plan & initialize multi-slot Metal encoder
        eff_metal_dir = _discover_effective_metal_dir(metal_encoder_dir)
        hw = ma._hs.probe_host_hardware(eff_metal_dir)
        max_layer_fp32 = _estimate_max_layer_fp32_bytes(linear_specs)
        max_raw_obj_bytes = max((int(t.nbytes) for t in source.tensors.values()), default=0)
        host_plan = ma._hs.plan_host_resources(
            hw,
            source_bytes=getattr(source, "total_source_bytes", 0),
            max_layer_fp32_bytes=max_layer_fp32,
            max_object_bytes=max_raw_obj_bytes,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
            jobs=jobs,
            windowed_override=source.windowed,
            workload="encode",
        )
        if eff_metal_dir is not None:
            if metal_encoder_dir is not None:
                from m5_mivfp4_metal import MetalGaussEncoder

                metal_fitter = MetalGaussEncoder(
                    eff_metal_dir, slots=max(1, int(host_plan.metal_slots or 2))
                )
            else:
                try:
                    from m5_mivfp4_metal import MetalGaussEncoder

                    metal_fitter = MetalGaussEncoder(
                        eff_metal_dir, slots=max(1, int(host_plan.metal_slots or 2))
                    )
                except Exception:
                    metal_fitter = None
        quantize_plain_gauss = metal_fitter.quantize if metal_fitter is not None else ma.quantize_mivfp4_f32

        # ------------------------------------------------------------------
        # PASS 1: Streaming Calibration + Low-Rank Woodbury SpinQuant R_1/R_2
        # ------------------------------------------------------------------
        use_expert_closed_loop = bool(closed_loop and expert_closed_loop)
        src_config_sha256 = ma.file_sha256_if_present(source.model_dir / "config.json")
        src_index_sha256 = ma.file_sha256_if_present(source.model_dir / "model.safetensors.index.json")
        src_tensor_count = len(source.tensors)
        src_tensor_bytes = sum(t.nbytes for t in source.tensors.values())
        calib_signature = hashlib.sha256(
            json.dumps(
                {
                    "src_config_sha256": src_config_sha256,
                    "src_index_sha256": src_index_sha256,
                    "src_tensor_count": src_tensor_count,
                    "src_tensor_bytes": src_tensor_bytes,
                    "tier": tier,
                    "closed_loop": bool(closed_loop),
                    "use_expert_closed_loop": bool(use_expert_closed_loop),
                    "target_bpw": float(target_bpw),
                    "r1_will_apply": bool(r1_will_apply),
                    "calibration_samples": int(calibration_samples),
                    "calibration_seq_len": int(calibration_seq_len),
                    "spinquant_steps": int(spinquant_steps),
                    "sensitivity_model_path": str(Path(sensitivity_model_path).expanduser().resolve())
                    if sensitivity_model_path
                    else None,
                    "fwht64": bool(fwht64),
                    "fwht64_o_proj": bool(fwht64_o_proj),
                    "fwht64_gdn_out": bool(fwht64_gdn_out),
                    "is_muse_glimmer": bool(is_muse_glimmer),
                    "fwht64_all_projs": bool(fwht64_all_projs),
                    "embed_format": str(embed_format),
                    "hc_mivfp4_fwht64": bool(hc_mivfp4_fwht64),
                    "keep_mtp_hc_q8": bool(keep_mtp_hc_q8),
                    "hc_snr_fallback_db": float(hc_snr_fallback_db),
                    "nax_pretile": bool(nax_pretile),
                    "mtp_output_mode": str(mtp_output_mode),
                    "ple_output_mode": str(ple_output_mode),
                    "ple_layout": str(eff_ple_layout),
                    "ple_format": str(eff_ple_format),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        r1_f32: np.ndarray | None = None
        r2_by_layer: dict[int, np.ndarray] = {}
        act_map: dict[str, np.ndarray] = {}
        expert_gram_map: dict[str, np.ndarray] = {}
        layer_awq_scales: dict[str, np.ndarray] = {}
        layer_gdn_scales: dict[str, np.ndarray] = {}
        awq_applied_layers: set[int] = set()
        spinquant_stats: dict[str, Any] = {"enabled": bool(closed_loop)}
        q8_modules: set[str] = set()
        calib_loaded_from_cache = False

        calib_meta_path = resume_dir / "calib_meta.json"
        calib_state_path = resume_dir / "calib_state.npz"
        if resume and calib_meta_path.is_file() and calib_state_path.is_file():
            calib_meta = json.loads(calib_meta_path.read_text(encoding="utf-8"))
            if calib_meta.get("calib_signature") != calib_signature:
                raise ValueError(
                    "Cannot --resume: calibration/quantization configuration differs from previous staging directory"
                )
            with np.load(calib_state_path, allow_pickle=False) as npz:
                if bool(calib_meta.get("has_r1")) and "r1" in npz.files:
                    r1_f32 = np.array(npz["r1"], dtype=np.float32, copy=True)
                for npz_k, l_idx_s in calib_meta.get("r2_keys", {}).items():
                    r2_by_layer[int(l_idx_s)] = np.array(npz[npz_k], dtype=np.float32, copy=True)
                for npz_k, orig_k in calib_meta.get("act_keys", {}).items():
                    act_map[str(orig_k)] = np.array(npz[npz_k], copy=True)
                for npz_k, orig_k in calib_meta.get("gram_keys", {}).items():
                    expert_gram_map[str(orig_k)] = np.array(npz[npz_k], copy=True)
                for npz_k, orig_k in calib_meta.get("awq_keys", {}).items():
                    layer_awq_scales[str(orig_k)] = np.array(npz[npz_k], dtype=np.float32, copy=True)
                for npz_k, orig_k in calib_meta.get("gdn_keys", {}).items():
                    layer_gdn_scales[str(orig_k)] = np.array(npz[npz_k], dtype=np.float32, copy=True)
            awq_applied_layers = {int(x) for x in calib_meta.get("awq_applied_layers", ())}
            q8_modules = {str(x) for x in calib_meta.get("q8_modules", ())}
            spinquant_stats = dict(calib_meta.get("spinquant_stats", spinquant_stats))
            calib_loaded_from_cache = True
            peak_rss_bytes = max(peak_rss_bytes, _check_rss_guardrail(rss_limit_gib, "resume_calib_loaded"))

        if not calib_loaded_from_cache and (r1_will_apply or ((is_qwen4 or is_muse_glimmer) and closed_loop)):
            if progress_cb is not None:
                progress_cb("imatrix", 5.0, "Collecting calibration activations (streaming)...", None)
            cal_plan: ma.SourcePlan = source_plan
            if sensitivity_model_path and Path(sensitivity_model_path).is_dir():
                cal_source = ma.SafeTensorSource(Path(sensitivity_model_path), None)
                cal_plan = ma.resolve_source_plan(cal_source.config, cal_source.tensors).require_valid()
            tok_batches = _load_calibration_token_batches(
                src_dir, vocab, num_samples=calibration_samples, seq_len=calibration_seq_len
            )
            res_samples, act_map, expert_gram_map = _collect_streaming_calibration_activations(
                cal_source if cal_source is not None else source,
                tok_batches,
                source_plan=cal_plan,
                collect_expert_grams=use_expert_closed_loop,
                progress_cb=progress_cb,
            )
            if cal_source is not None:
                cal_prefix = cal_plan.backbone_prefix
                if cal_prefix != prefix:
                    act_map = {
                        prefix + k[len(cal_prefix) :] if k.startswith(cal_prefix) else k: v
                        for k, v in act_map.items()
                    }
            if cal_source is not None:
                cal_source.close()
                cal_source = None
            gc.collect()

        if not calib_loaded_from_cache and is_qwen4:
            spinquant_stats.update(enabled=False, spinquant_r1_skipped_reason="qwen4_exp_hyper_connections")
        if not calib_loaded_from_cache and is_muse_glimmer:
            spinquant_stats.update(enabled=False, spinquant_r1_skipped_reason="muse_glimmer_sandwich_norm")
        if not calib_loaded_from_cache and r1_will_apply:
            if progress_cb is not None:
                progress_cb("imatrix", 28.0, f"Learning SpinQuant R_1 in SO({h}) via low-rank Woodbury Cayley-SGD...", None)
            r1_f32, r1_meta = learn_spinquant_orthogonal_cayley(
                res_samples,
                steps=spinquant_steps,
                seed=20261128,
                progress_cb=progress_cb,
                progress_range=(28.0, 33.0),
                label="SpinQuant R_1",
            )
            del res_samples
            spinquant_stats.update(r1_meta)

            # Rotate pre-collected residual unit activations by R_1 so Stage 4/5 Grams & MACaQ match rotated inputs!
            for k_act in list(act_map.keys()):
                if k_act.endswith((".in_unit", ".post_unit")) or k_act == "final_unit":
                    act_map[k_act] = np.ascontiguousarray(act_map[k_act] @ r1_f32, dtype=np.float32)
            r1_f64 = r1_f32.astype(np.float64)
            for k_gram in list(expert_gram_map.keys()):
                if k_gram.endswith(".h_ffn_in"):
                    expert_gram_map[k_gram] = np.ascontiguousarray(
                        r1_f64.T @ expert_gram_map[k_gram] @ r1_f64, dtype=np.float64
                    )
                elif k_gram.endswith(".x_ffn_sample"):
                    expert_gram_map[k_gram] = np.ascontiguousarray(
                        expert_gram_map[k_gram] @ r1_f32, dtype=np.float32
                    )

            # Learn head-internal R_2 in SO(head_dim) for ungated GQA layers
            r2_candidates = [l_idx for l_idx in range(num_layers) if f"layer.{l_idx}.v_heads" in act_map and head_dim >= 8]
            for r2_i, l_idx in enumerate(r2_candidates):
                vh_key = f"layer.{l_idx}.v_heads"
                r2_l, _ = learn_spinquant_orthogonal_cayley(
                    act_map.pop(vh_key),
                    steps=12,
                    group_size=min(64, head_dim),
                    seed=20261128 + l_idx + 1,
                    progress_cb=progress_cb if len(r2_candidates) <= 8 else None,
                    progress_range=(
                        33.0 + 2.0 * (r2_i / max(len(r2_candidates), 1)),
                        33.0 + 2.0 * ((r2_i + 1) / max(len(r2_candidates), 1)),
                    ),
                    label=f"SpinQuant R_2 L{l_idx}",
                )
                r2_by_layer[l_idx] = r2_l
                ap_o = f"{prefix}layers.{l_idx}.self_attn.o_proj"
                if ap_o in act_map:
                    ao = act_map[ap_o].reshape(-1, q_heads, head_dim)
                    act_map[ap_o] = (ao @ r2_l).reshape(-1, q_heads * head_dim)
            spinquant_stats["r2_layers"] = len(r2_by_layer)
        if not calib_loaded_from_cache:
            peak_rss_bytes = max(
                peak_rss_bytes, _check_rss_guardrail(rss_limit_gib, "post_pass1_calibration")
            )

        # Load tiny 1D RMSNorm gammas (< 2 MB across 64 layers) when SpinQuant R_1 is active
        in_gammas: dict[int, np.ndarray] = {}
        post_gammas: dict[int, np.ndarray] = {}
        final_gamma: np.ndarray | None = None
        if r1_f32 is not None:
            for l_idx in range(num_layers):
                lp = f"{prefix}layers.{l_idx}."
                if (lp + "input_layernorm.weight") in source.tensors:
                    in_gammas[l_idx] = _load_tensor_f32(source, lp + "input_layernorm.weight") + np.float32(norm_off)
                if (lp + "post_attention_layernorm.weight") in source.tensors:
                    post_gammas[l_idx] = _load_tensor_f32(source, lp + "post_attention_layernorm.weight") + np.float32(norm_off)
            fn_name = prefix + "norm.weight"
            if fn_name in source.tensors:
                final_gamma = _load_tensor_f32(source, fn_name) + np.float32(norm_off)

        # Index linear modules by group key for O(1) layerwise streaming
        linears_by_group: dict[str, list[str]] = {}
        for mod in sorted(linear_specs):
            linears_by_group.setdefault(_task_group_key(mod), []).append(mod)

        def _load_linear_raw_f32(mod: str) -> np.ndarray:
            spec = linear_specs[mod]
            kind = spec["kind"]
            if kind == "expert_group":
                return _read_any_module_f32(source, text_cfg, mod, moe_groups=moe_groups)
            w_name = spec["weight_tensor"]
            if kind == "tied_embed":
                return _load_tensor_f32(
                    source,
                    w_name,
                    scale_inv_name=w_name[: -len(".weight")] + ".weight_scale_inv",
                    scale_name=w_name[: -len(".weight")] + ".weight_scale",
                )
            return _load_tensor_f32(
                source,
                w_name,
                scale_inv_name=mod + ".weight_scale_inv",
                scale_name=mod + ".weight_scale",
            )

        # Saved tiny 1D AWQ smoothing vectors (so Pass 1 sensitivity & Pass 2 streaming stay 100% consistent)
        act_map_lock = threading.Lock()

        def _prepare_layer_tensors(
            l_idx: int,
            *,
            include_3d_experts: bool = True,
        ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
            """Load ONLY layer `l_idx` into FP32, apply Stage 1 (R1/R2/gamma) + Stage 2 (AWQ), and return dicts.

            When `include_3d_experts=False` (used during Stage 5a `mivfp4e` sensitivity scoring),
            3D MoE expert tensors are skipped entirely since sensitivity promotion only considers
            2D projections — saving tens to hundreds of GB of redundant disk reads and R_1 GEMMs.
            """
            lp = f"{prefix}layers.{l_idx}."
            layer_lin: dict[str, np.ndarray] = {}
            layer_dir: dict[str, np.ndarray] = {}
            for mod in linears_by_group.get(f"layer.{l_idx}", ()):
                if not include_3d_experts and len(linear_specs[mod]["raw_shape"]) != 2:
                    continue
                layer_lin[mod] = _load_linear_raw_f32(mod)

            if r1_f32 is not None:
                g_in = in_gammas.get(l_idx)
                g_post = post_gammas.get(l_idx)
                if (lp + "input_layernorm.weight") in direct_specs:
                    layer_dir[lp + "input_layernorm.weight"] = np.full(h, unit_norm_stored, dtype=np.float32)
                if (lp + "post_attention_layernorm.weight") in direct_specs:
                    layer_dir[lp + "post_attention_layernorm.weight"] = np.full(h, unit_norm_stored, dtype=np.float32)

                for in_suf in (
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.q_a_proj",
                    "self_attn.kv_a_proj_with_mqa",
                    "linear_attn.in_proj_qkv",
                    "linear_attn.in_proj_z",
                    "linear_attn.in_proj_a",
                    "linear_attn.in_proj_b",
                ):
                    m_key = lp + in_suf
                    if m_key in layer_lin:
                        w_m = layer_lin[m_key]
                        if g_in is not None:
                            w_m = w_m * g_in[None, :]
                        layer_lin[m_key] = np.ascontiguousarray(w_m @ r1_f32, dtype=np.float32)

                if l_idx in r2_by_layer:
                    r2 = r2_by_layer[l_idx]
                    v_key = lp + "self_attn.v_proj"
                    o_key = lp + "self_attn.o_proj"
                    if v_key in layer_lin and o_key in layer_lin:
                        wv = layer_lin[v_key].reshape(kv_heads, head_dim, h)
                        layer_lin[v_key] = np.ascontiguousarray(
                            np.einsum("dc,kdh->kch", r2, wv).reshape(kv_heads * head_dim, h),
                            dtype=np.float32,
                        )
                        wo = layer_lin[o_key].reshape(h, q_heads, head_dim)
                        layer_lin[o_key] = np.ascontiguousarray(
                            (wo @ r2).reshape(h, q_heads * head_dim), dtype=np.float32
                        )

                for post_suf in (
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.gate",
                    "mlp.shared_expert_gate",
                    "mlp.shared_expert.gate_proj",
                    "mlp.shared_expert.up_proj",
                    "mlp.shared_experts.gate_proj",
                    "mlp.shared_experts.up_proj",
                    "mlp.switch_mlp.gate_proj",
                    "mlp.switch_mlp.up_proj",
                ):
                    m_key = lp + post_suf
                    if m_key in layer_lin:
                        w_m = layer_lin[m_key]
                        if g_post is not None:
                            w_m = w_m * g_post[..., None, :] if w_m.ndim == 3 else w_m * g_post[None, :]
                        layer_lin[m_key] = np.ascontiguousarray(
                            (w_m.reshape(-1, h) @ r1_f32).reshape(w_m.shape), dtype=np.float32
                        )

                for out_suf in (
                    "self_attn.o_proj",
                    "linear_attn.out_proj",
                    "mlp.down_proj",
                    "mlp.shared_expert.down_proj",
                    "mlp.shared_experts.down_proj",
                    "mlp.switch_mlp.down_proj",
                ):
                    m_key = lp + out_suf
                    if m_key in layer_lin:
                        w_m = layer_lin[m_key]
                        if w_m.ndim == 2:
                            layer_lin[m_key] = np.ascontiguousarray(r1_f32.T @ w_m, dtype=np.float32)
                        elif w_m.ndim == 3:
                            out_hef = (
                                r1_f32.T @ np.ascontiguousarray(np.swapaxes(w_m, 0, 1)).reshape(h, -1)
                            ).reshape(h, w_m.shape[0], w_m.shape[2])
                            layer_lin[m_key] = np.ascontiguousarray(np.swapaxes(out_hef, 0, 1), dtype=np.float32)

            if closed_loop:
                already_awq = l_idx in awq_applied_layers
                if is_muse_glimmer:
                    # [MODEL:Muse-Glimmer-1.5-30B] Pre-Norm AWQ across CenteredRMSNorm (+1.0) boundaries.
                    def _compute_prenorm_awq_scales(
                        x_act_f32: np.ndarray | None,
                        target_weights: list[np.ndarray],
                        gamma_f32: np.ndarray,
                        *,
                        alpha: float = 0.5,
                        max_ratio: float = 4.0,
                    ) -> np.ndarray:
                        eps_awq = np.float32(1e-6)
                        col_sq_sum = np.zeros(gamma_f32.shape, dtype=np.float64)
                        total_rows = 0
                        for tw in target_weights:
                            tw64 = tw.astype(np.float64, copy=False)
                            col_sq_sum += np.sum(tw64 * tw64, axis=0)
                            total_rows += int(tw.shape[0])
                        w_rms = np.sqrt((col_sq_sum / float(max(total_rows, 1))) + float(eps_awq)).astype(np.float32)
                        if x_act_f32 is not None and x_act_f32.ndim == 2 and x_act_f32.shape[0] > 0:
                            a_rms = np.sqrt(np.mean(x_act_f32 * x_act_f32, axis=0, dtype=np.float32) + eps_awq)
                        else:
                            a_rms = np.ones(gamma_f32.shape, dtype=np.float32)
                        raw_s = np.power(np.maximum(a_rms, eps_awq) / np.maximum(w_rms, eps_awq), np.float32(alpha))
                        med = float(np.median(raw_s))
                        if med > 0.0 and math.isfinite(med):
                            raw_s = raw_s / np.float32(med)
                        s = ma._snap_bf16_f32(np.clip(raw_s, np.float32(1.0 / max_ratio), np.float32(max_ratio)))
                        bad = (~np.isfinite(s)) | (s <= np.float32(0.0)) | (~np.isfinite(gamma_f32)) | (np.abs(gamma_f32) < np.float32(1e-3))
                        return np.where(bad, np.float32(1.0), s).astype(np.float32)

                    in_norm_k = lp + "input_layernorm.weight"
                    if in_norm_k in direct_specs and (lp + "self_attn.q_proj") in layer_lin:
                        gamma_in = _load_tensor_f32(source, in_norm_k) + np.float32(1.0)
                        if already_awq and in_norm_k in layer_awq_scales:
                            s_in = layer_awq_scales[in_norm_k]
                        else:
                            with act_map_lock:
                                x_in_awq = act_map.get(f"layer.{l_idx}.in_unit")
                            tw_attn = [
                                layer_lin[lp + sfx]
                                for sfx in ("self_attn.q_proj", "self_attn.gate_proj")
                                if (lp + sfx) in layer_lin
                            ]
                            s_in = _compute_prenorm_awq_scales(x_in_awq, tw_attn, gamma_in)
                            layer_awq_scales[in_norm_k] = s_in
                            if x_in_awq is not None:
                                with act_map_lock:
                                    act_map[f"layer.{l_idx}.in_unit"] = np.ascontiguousarray(
                                        x_in_awq / s_in[None, :], dtype=np.float32
                                    )
                        layer_dir[in_norm_k] = np.ascontiguousarray(
                            (gamma_in / s_in) - np.float32(1.0), dtype=np.float32
                        )
                        for sfx in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj"):
                            mk = lp + sfx
                            if mk in layer_lin:
                                layer_lin[mk] = np.ascontiguousarray(layer_lin[mk] * s_in[None, :], dtype=np.float32)

                    ffn_norm_k = lp + "pre_feedforward_layernorm.weight"
                    if ffn_norm_k in direct_specs and (lp + "mlp.gate_proj") in layer_lin:
                        gamma_ffn = _load_tensor_f32(source, ffn_norm_k) + np.float32(1.0)
                        if already_awq and ffn_norm_k in layer_awq_scales:
                            s_ffn = layer_awq_scales[ffn_norm_k]
                        else:
                            with act_map_lock:
                                x_ffn_awq = act_map.get(f"layer.{l_idx}.post_unit")
                            tw_ffn = [
                                layer_lin[lp + sfx]
                                for sfx in ("mlp.gate_proj", "mlp.up_proj")
                                if (lp + sfx) in layer_lin
                            ]
                            s_ffn = _compute_prenorm_awq_scales(x_ffn_awq, tw_ffn, gamma_ffn)
                            layer_awq_scales[ffn_norm_k] = s_ffn
                            if x_ffn_awq is not None:
                                with act_map_lock:
                                    act_map[f"layer.{l_idx}.post_unit"] = np.ascontiguousarray(
                                        x_ffn_awq / s_ffn[None, :], dtype=np.float32
                                    )
                        layer_dir[ffn_norm_k] = np.ascontiguousarray(
                            (gamma_ffn / s_ffn) - np.float32(1.0), dtype=np.float32
                        )
                        for sfx in ("mlp.gate_proj", "mlp.up_proj"):
                            mk = lp + sfx
                            if mk in layer_lin:
                                layer_lin[mk] = np.ascontiguousarray(layer_lin[mk] * s_ffn[None, :], dtype=np.float32)

                for up_s, dn_s in (
                    ("mlp.up_proj", "mlp.down_proj"),
                    ("mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"),
                    ("mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj"),
                    ("mlp.switch_mlp.up_proj", "mlp.switch_mlp.down_proj"),
                ):
                    uk, dk = lp + up_s, lp + dn_s
                    if uk in layer_lin and dk in layer_lin:
                        if already_awq and dk in layer_awq_scales:
                            scales = layer_awq_scales[dk]
                            if layer_lin[uk].ndim == 2:
                                layer_lin[uk] = np.ascontiguousarray(layer_lin[uk] / scales[:, None], dtype=np.float32)
                                layer_lin[dk] = np.ascontiguousarray(layer_lin[dk] * scales[None, :], dtype=np.float32)
                            else:
                                layer_lin[uk] = np.ascontiguousarray(layer_lin[uk] / scales[:, :, None], dtype=np.float32)
                                layer_lin[dk] = np.ascontiguousarray(layer_lin[dk] * scales[:, None, :], dtype=np.float32)
                        else:
                            with act_map_lock:
                                a_swi = act_map.get(dk)
                            up_sm, dn_sm, scales = apply_awq_coupled_smoothing(
                                layer_lin[uk], layer_lin[dk], a_swi
                            )
                            layer_lin[uk] = up_sm
                            layer_lin[dk] = dn_sm
                            layer_awq_scales[dk] = scales
                            if a_swi is not None and scales.ndim == 1:
                                with act_map_lock:
                                    act_map[dk] = np.ascontiguousarray(a_swi / scales[None, :], dtype=np.float32)

                gn_k = lp + "linear_attn.norm.weight"
                go_k = lp + "linear_attn.out_proj"
                if gn_k in direct_specs and go_k in layer_lin:
                    gn_w = _load_tensor_f32(source, gn_k)
                    go_w = layer_lin[go_k]
                    dv = int(gn_w.shape[0])
                    if dv > 0 and go_w.shape[1] % dv == 0:
                        hv = go_w.shape[1] // dv
                        if already_awq and go_k in layer_gdn_scales:
                            s_gdn = layer_gdn_scales[go_k]
                        else:
                            w_col_rms = np.sqrt(np.mean(go_w.reshape(go_w.shape[0], hv, dv) ** 2, axis=(0, 1)) + 1e-6)
                            s_gdn = ma._snap_bf16_f32(
                                np.clip(np.power(1.0 / np.maximum(w_col_rms, 1e-4), 0.35), 0.5, 2.0)
                            )
                            layer_gdn_scales[go_k] = s_gdn
                            with act_map_lock:
                                if go_k in act_map:
                                    s_rep0 = np.tile(s_gdn, hv)
                                    act_map[go_k] = np.ascontiguousarray(act_map[go_k] / s_rep0[None, :], dtype=np.float32)
                        s_rep = np.tile(s_gdn, hv)
                        layer_dir[gn_k] = np.ascontiguousarray(gn_w / s_gdn, dtype=np.float32)
                        layer_lin[go_k] = np.ascontiguousarray(go_w * s_rep[None, :], dtype=np.float32)
                awq_applied_layers.add(l_idx)

            return layer_lin, layer_dir

        def _acts_for_module(mod: str) -> np.ndarray | None:
            with act_map_lock:
                if mod in act_map:
                    return act_map[mod]
                if mod in ("lm_head", prefix + "lm_head"):
                    return act_map.get("final_unit")
                m = _LAYER_IDX_RE.search(mod)
                if m is not None and not ma._is_mtp_object_name(mod):
                    l_idx = int(m.group(1))
                    lp = f"{prefix}layers.{l_idx}."
                    if mod.startswith(lp + "self_attn.") or mod.startswith(lp + "linear_attn.in_proj"):
                        return act_map.get(f"layer.{l_idx}.in_unit")
                    if mod.startswith(lp + "mlp.") and not mod.endswith(".down_proj"):
                        return act_map.get(f"layer.{l_idx}.post_unit")
                return None

        def _score_candidate_module(mod: str, w_arr: np.ndarray) -> tuple[float, str, int]:
            use = ma.infer_weight_use(mod)
            w_cnt = int(w_arr.shape[0]) * ma.align_up(int(w_arr.shape[1]), 64)
            extra_bits = w_cnt * 4.0  # 8.50 - 4.50 = +4.0 bpw
            x_act = _acts_for_module(mod)
            role_boost = (
                2.4
                if use in ("attention_v", "attention_o", "gdn_out")
                else (1.6 if use in ("mlp_down", "moe_shared_down") else 1.0)
            )
            for b_l in (0, 1, max(0, num_layers - 2), max(0, num_layers - 1)):
                if f"layers.{b_l}." in mod:
                    role_boost *= 1.35
                    break
            sample_rows = min(int(w_arr.shape[0]), 64)
            w_sub = w_arr[:sample_rows].copy()
            pk_s = ma.align_up(int(w_sub.shape[1]), 64)
            if pk_s != w_sub.shape[1]:
                wp = np.zeros((sample_rows, pk_s), dtype=np.float32)
                wp[:, : w_sub.shape[1]] = w_sub
                w_sub = wp
            ma.fwht64_f32_inplace(w_sub)
            c_s, m_s, sse_s, _ = ma.quantize_mivfp4_f32(w_sub, codebook="gauss", wls_iters=1)
            if x_act is not None and x_act.shape[0] > 0:
                xa_pad = np.zeros((min(64, x_act.shape[0]), pk_s), dtype=np.float32)
                kc = min(int(w_arr.shape[1]), x_act.shape[1])
                xa_pad[:, :kc] = x_act[: xa_pad.shape[0], :kc]
                ma.fwht64_f32_inplace(xa_pad)
                xa_q, _, _ = simulate_apple10_a8_g64(xa_pad)
                w_rec = ma.decode_mivfp4_arrays_f32(c_s, m_s, "gauss")
                diff_y = xa_q @ (w_rec - w_sub).T
                emp_err = ma._f64_sq_sum(diff_y) * (float(w_arr.shape[0]) / float(sample_rows))
            else:
                emp_err = sse_s * (float(w_arr.shape[0]) / float(sample_rows))
            score = (emp_err * role_boost) / max(extra_bits, 1.0)
            return (score, mod, int(extra_bits))

        # Stage 5a: Streaming `mivfp4e` mixed-precision Q8 selection (1 layer in RAM at a time!)
        # P3 Compact Head + Hybrid Sibling Protection:
        #   - Keep `lm_head` in compact 4.5-bpw `oq_affine_q4_g64_bf16_v1` (matching oQ4e 4-bit
        #     head bandwidth & 0-ULP AR/Verify parity: -0.60 ms AR, -2.0 ms MTP draft, -0.59 GiB UMA).
        #   - Allow tiny high-sensitivity `gdn_a`, `gdn_b`, and `attention_v` projections (~27 MB
        #     total on 27B, fused natively by hybrid concat3/concat4 T=1 kernels) to promote to Q8,
        #     while keeping huge QKV/GDN/SwiGLU projections in homogeneous 4-bit mivfp4_gauss.
        #   - Keep MTP layers in 4-bit mivfp4_gauss for minimal draft latency.
        _Q8_EXCLUDED_USES = frozenset(
            {
                "lm_head",
                "embedding",
                "attention_q",
                "attention_k",
                "gdn_qkv",
                "gdn_z",
                "mlp_gate",
                "mlp_up",
                "moe_expert_gate",
                "moe_expert_up",
                "moe_shared_expert_gate",
                "moe_shared_expert_up",
            }
        )
        q8_excluded_uses = (
            _Q8_EXCLUDED_USES | frozenset({"qwen4_hc_down", "qwen4_hc_up"})
            if hc_mivfp4_fwht64
            else (
                _Q8_EXCLUDED_USES | frozenset({"attention_gate"})
                if is_muse_glimmer
                else _Q8_EXCLUDED_USES
            )
        )
        if not calib_loaded_from_cache:
            q8_modules = set()
            total_quant_weights = sum(
                ma.product(spec["raw_shape"][:-1]) * ma.align_up(int(spec["raw_shape"][-1]), 64)
                for spec in linear_specs.values()
            )
            for mod, spec in linear_specs.items():
                if _is_qwen4_hc_forced_q8(
                    mod,
                    spec["raw_shape"],
                    hc_mivfp4_fwht64=hc_mivfp4_fwht64,
                    keep_mtp_hc_q8=keep_mtp_hc_q8,
                    route=tier,
                ):
                    q8_modules.add(mod)
            # Couple forced-Q8 across same HC module prefix (down, up) so both
            # Qwen4-35B-A3B (<2048, 256>) and Qwen3.8-Flash-Next (<2560, 320>)
            # never plan mixed Q8/MIVFP4 HC pairs before Pass 2.
            if hc_mivfp4_fwht64:
                forced_hc_prefixes = {
                    p for m in q8_modules if (p := _hc_module_prefix(m)) is not None
                }
                if forced_hc_prefixes:
                    for mod in linear_specs:
                        if _hc_module_prefix(mod) in forced_hc_prefixes:
                            q8_modules.add(mod)
            if tier == "mivfp4e" and total_quant_weights > 0:
                for mod, spec in linear_specs.items():
                    use = ma.infer_weight_use(mod)
                    if (
                        (
                            use
                            in (
                                "moe_router",
                                "moe_shared_gate",
                                "mla_q_a",
                                "mla_kv_a",
                                "qwen4_ple_proj",
                                "qwen4_qsa_indexer",
                            )
                            or (is_muse_glimmer and use in ("attention_k", "attention_v"))
                        )
                        and len(spec["raw_shape"]) == 2
                    ):
                        q8_modules.add(mod)

                cur_q_bits = sum(
                    ma.product(spec["raw_shape"][:-1])
                    * ma.align_up(int(spec["raw_shape"][-1]), 64)
                    * (8.50 if mod in q8_modules else 4.50)
                    for mod, spec in linear_specs.items()
                )
                budget_bits = float(total_quant_weights) * float(target_bpw)

                if cur_q_bits < budget_bits:
                    sens_candidates: list[tuple[float, str, int]] = []
                    for l_idx in range(num_layers):
                        if progress_cb is not None:
                            progress_cb(
                                "imatrix",
                                35.0 + 5.0 * (l_idx / max(num_layers, 1)),
                                f"Scoring mivfp4e layer sensitivity {l_idx + 1}/{num_layers}",
                                None,
                            )
                        layer_lin, _ = _prepare_layer_tensors(l_idx, include_3d_experts=False)
                        for mod, w_arr in layer_lin.items():
                            if (
                                mod in q8_modules
                                or w_arr.ndim != 2
                                or ma._is_mtp_object_name(mod)
                                or ma.infer_weight_use(mod) in q8_excluded_uses
                            ):
                                continue
                            sens_candidates.append(_score_candidate_module(mod, w_arr))
                        del layer_lin
                        if (l_idx + 1) % 4 == 0:
                            gc.collect()

                    # Score any non-layer 2D candidates (excluding lm_head & MTP) one tensor at a time
                    for g_key, g_mods in linears_by_group.items():
                        if g_key.startswith("layer.") or g_key in ("mtp", "ple_shards"):
                            continue
                        for mod in g_mods:
                            if (
                                mod in q8_modules
                                or len(linear_specs[mod]["raw_shape"]) != 2
                                or ma._is_mtp_object_name(mod)
                                or ma.infer_weight_use(mod) in q8_excluded_uses
                            ):
                                continue
                            w_arr = _load_linear_raw_f32(mod)
                            sens_candidates.append(_score_candidate_module(mod, w_arr))
                            del w_arr

                    sens_candidates.sort(key=lambda item: item[0], reverse=True)
                    for _, mod_c, add_b in sens_candidates:
                        if cur_q_bits + add_b <= budget_bits:
                            q8_modules.add(mod_c)
                            cur_q_bits += add_b
                    gc.collect()

            peak_rss_bytes = max(
                peak_rss_bytes, _check_rss_guardrail(rss_limit_gib, "post_stage5a_sensitivity")
            )
            if use_resume_staging:
                calib_arrays: dict[str, np.ndarray] = {}
                r2_keys: dict[str, int] = {}
                act_keys: dict[str, str] = {}
                gram_keys: dict[str, str] = {}
                awq_keys: dict[str, str] = {}
                gdn_keys: dict[str, str] = {}
                if r1_f32 is not None:
                    calib_arrays["r1"] = np.ascontiguousarray(r1_f32, dtype=np.float32)
                for idx, (l_i, arr_r2) in enumerate(sorted(r2_by_layer.items())):
                    ak = f"r2_{idx}"
                    calib_arrays[ak] = np.ascontiguousarray(arr_r2, dtype=np.float32)
                    r2_keys[ak] = int(l_i)
                for idx, (k_a, arr_a) in enumerate(sorted(act_map.items())):
                    ak = f"act_{idx}"
                    calib_arrays[ak] = arr_a
                    act_keys[ak] = str(k_a)
                for idx, (k_g, arr_g) in enumerate(sorted(expert_gram_map.items())):
                    ak = f"gram_{idx}"
                    calib_arrays[ak] = arr_g
                    gram_keys[ak] = str(k_g)
                for idx, (k_aw, arr_aw) in enumerate(sorted(layer_awq_scales.items())):
                    ak = f"awq_{idx}"
                    calib_arrays[ak] = np.ascontiguousarray(arr_aw, dtype=np.float32)
                    awq_keys[ak] = str(k_aw)
                for idx, (k_gd, arr_gd) in enumerate(sorted(layer_gdn_scales.items())):
                    ak = f"gdn_{idx}"
                    calib_arrays[ak] = np.ascontiguousarray(arr_gd, dtype=np.float32)
                    gdn_keys[ak] = str(k_gd)
                _atomic_savez(calib_state_path, calib_arrays)
                _atomic_write_json(
                    calib_meta_path,
                    {
                        "calib_signature": calib_signature,
                        "has_r1": r1_f32 is not None,
                        "r2_keys": r2_keys,
                        "act_keys": act_keys,
                        "gram_keys": gram_keys,
                        "awq_keys": awq_keys,
                        "gdn_keys": gdn_keys,
                        "awq_applied_layers": sorted(int(x) for x in awq_applied_layers),
                        "q8_modules": sorted(q8_modules),
                        "spinquant_stats": spinquant_stats,
                    },
                )

        # ------------------------------------------------------------------
        # PASS 2: Plan offsets from headers -> Stream group-by-group & pwrite
        # ------------------------------------------------------------------
        coupled_pad_map = ma._discover_coupled_ffn_pad64_map(
            {m: spec["raw_shape"] for m, spec in linear_specs.items()}
        )
        coloc_gate_to_up, coloc_up_to_gate = _discover_colocated_moe_pairs(
            linear_specs,
            coupled_pad_map=coupled_pad_map,
            enabled=eff_colocate_moe_gate_up,
            nax_pretile=nax_pretile,
            route=tier,
            q8_modules=q8_modules,
        )

        all_items: list[tuple[str, str, str]] = []
        has_ple_shards = any(ma.infer_weight_use(k) == "qwen4_ple_ngram" for k in linear_specs)
        for k in sorted(direct_specs):
            art_k = "mtp" if (mtp_output_mode == "separate" and ma._is_mtp_object_name(k)) else "model"
            all_items.append(("direct", k, art_k))
            if (
                ple_output_mode == "separate"
                and has_ple_shards
                and art_k == "model"
                and k.endswith(_PLE_META_SUFFIXES)
            ):
                all_items.append(("direct", k, "engram"))
        for k in sorted(linear_specs):
            if mtp_output_mode == "separate" and ma._is_mtp_object_name(k):
                art_k = "mtp"
            elif ple_output_mode == "separate" and ma.infer_weight_use(k) == "qwen4_ple_ngram":
                art_k = "engram"
            else:
                art_k = "model"
            all_items.append(("linear", k, art_k))
        all_items.sort(key=lambda item: (item[2], item[1]))

        planned_tasks: list[dict[str, Any]] = []
        cursors_by_art: dict[str, int] = {}
        oids_by_art: dict[str, int] = {}
        pretiled_count = 0
        for item_kind, name, target_art in all_items:
            oid = oids_by_art.get(target_art, 0)
            oids_by_art[target_art] = oid + 1
            cursor = cursors_by_art.get(target_art, 0)
            colocated_up_name: str | None = None
            colocated_with: str | None = None
            if item_kind == "direct":
                dspec = direct_specs[name]
                eff_shape = dspec["raw_shape"]
                fmt_id, target_layout, padded_k, plane_sizes, do_rot, pad_rule = (
                    _plan_direct_object_spec(name, dspec, prefix, embed_format=embed_format)
                )
            else:
                raw_shape = linear_specs[name]["raw_shape"]
                pad_rule = coupled_pad_map.get(name)
                if pad_rule is not None:
                    axis_role, _, f_pad = pad_rule
                    eff_shape = (
                        (*raw_shape[:-2], f_pad, raw_shape[-1])
                        if axis_role == "out"
                        else (*raw_shape[:-1], f_pad)
                    )
                else:
                    eff_shape = raw_shape

                is_q8 = name in q8_modules
                is_lm_head_q4 = (
                    not is_q8
                    and ma.infer_weight_use(name) == "lm_head"
                    and len(eff_shape) == 2
                    and (int(eff_shape[-1]) % 64) == 0
                )
                if ma.infer_weight_use(name) == "qwen4_ple_ngram":
                    fmt_id = ple_fmt_id
                    padded_k = int(eff_shape[-1])
                    if padded_k % 32:
                        raise ValueError("PLE shard width must be divisible by 32")
                    target_layout = ple_target_layout
                    do_rot = False
                elif is_q8 or is_lm_head_q4:
                    fmt_id = "oq_affine_q8_g64_bf16_v1" if is_q8 else "oq_affine_q4_g64_bf16_v1"
                    base_lay = "oq_rowsplit_k128_v1"
                    target_layout, did_pt = ma._target_layout_for_object(
                        name,
                        fmt_id,
                        base_lay,
                        eff_shape,
                        nax_pretile=nax_pretile,
                        artifact_version=ma.VERSION_V2,
                        is_embedding=False,
                    )
                    if (
                        target_layout == base_lay
                        and nax_pretile
                        and len(eff_shape) == 2
                        and ma.infer_weight_use(name) not in ("moe_router", "moe_shared_gate", "qwen4_hc_inject")
                    ):
                        target_layout, did_pt = "oq_nax_lane_g64_v2", True
                    if did_pt:
                        pretiled_count += 1
                    padded_k = (
                        ma.align_up(int(eff_shape[-1]), 64)
                        if target_layout == "oq_nax_lane_g64_v2"
                        else ma.align_up(int(eff_shape[-1]), 128)
                    )
                    do_rot = ma.is_fwht64_eligible(
                        name,
                        eff_shape,
                        fmt_id,
                        profile="oq_affine",
                        fwht64=fwht64,
                        fwht64_o_proj=fwht64_o_proj,
                        fwht64_gdn_out=fwht64_gdn_out,
                        fwht64_all_projections=fwht64_all_projs,
                        allow_pad64=(target_layout == "oq_nax_lane_g64_v2"),
                    )
                else:
                    fmt_id = "mivfp4_gauss_g64_s16_v1"
                    if name in coloc_gate_to_up:
                        target_layout, did_pt = ma._MIVFP4_COLOCATED_LAYOUT, True
                        colocated_up_name = coloc_gate_to_up[name]
                    elif name in coloc_up_to_gate:
                        target_layout, did_pt = ma._MIVFP4_COLOCATED_ALIAS_LAYOUT, True
                        colocated_with = coloc_up_to_gate[name]
                    else:
                        base_lay = (
                            "mivfp4_rowsplit_g64_v1"
                            if len(eff_shape) == 2
                            else "mivfp4_expert_rowsplit_g64_v1"
                        )
                        target_layout, did_pt = ma._target_layout_for_object(
                            name,
                            fmt_id,
                            base_lay,
                            eff_shape,
                            nax_pretile=nax_pretile,
                            artifact_version=ma.VERSION_V2,
                            is_embedding=False,
                        )
                    if did_pt:
                        pretiled_count += 1
                    padded_k = ma.align_up(int(eff_shape[-1]), 64)
                    hc_force_fwht = hc_mivfp4_fwht64 and ma.infer_weight_use(name) in _QWEN4_HC_TARGET_USES
                    do_rot = ma.is_fwht64_eligible(
                        name,
                        eff_shape,
                        fmt_id,
                        profile="oq_affine",
                        fwht64=(fwht64 or hc_force_fwht),
                        fwht64_o_proj=fwht64_o_proj,
                        fwht64_gdn_out=fwht64_gdn_out,
                        fwht64_qwen4_hc=hc_mivfp4_fwht64,
                        fwht64_all_projections=fwht64_all_projs,
                        allow_pad64=True,
                    )
                plane_sizes = ma._plan_plane_specs(fmt_id, target_layout, eff_shape, padded_k)

            cursor = ma.align_up(cursor, ma.OBJECT_ALIGNMENT)
            obj_begin = cursor
            plane_layouts: list[tuple[str, int, int, int]] = []
            for p_kind, p_bytes in plane_sizes:
                cursor = ma.align_up(cursor, ma.PLANE_ALIGNMENT)
                plane_layouts.append((p_kind, cursor, p_bytes, ma.PLANE_ALIGNMENT))
                cursor += p_bytes
            cursors_by_art[target_art] = cursor
            planned_tasks.append(
                {
                    "object_id": oid,
                    "target_artifact": target_art,
                    "item_kind": item_kind,
                    "group_key": _task_group_key(name),
                    "name": name,
                    "eff_shape": eff_shape,
                    "pad_rule": pad_rule,
                    "format_id": fmt_id,
                    "target_layout": target_layout,
                    "padded_k": padded_k,
                    "do_rot": do_rot,
                    "input_transform": "fwht64" if do_rot else "none",
                    "object_begin": obj_begin,
                    "object_bytes": cursor - obj_begin,
                    "plane_layouts": plane_layouts,
                    "colocated_up_name": colocated_up_name,
                    "colocated_with": colocated_with,
                }
            )
        payload_bytes_by_art: dict[str, int] = {
            art: cursors_by_art.get(art, 0) for art in ("model", "mtp", "engram") if art in oids_by_art
        }

        if emit_model_dir:
            out_target.mkdir(parents=True, exist_ok=True)
        else:
            art_out.parent.mkdir(parents=True, exist_ok=True)

        artifact_out_paths: dict[str, Path] = {"model": art_out}
        if "mtp" in oids_by_art:
            artifact_out_paths["mtp"] = art_out.parent / "mtp.miv"
        if "engram" in oids_by_art:
            artifact_out_paths["engram"] = art_out.parent / "engram.miv"

        plan_signature = hashlib.sha256(
            json.dumps(
                {
                    "calib_signature": calib_signature,
                    "colocate_moe_gate_up": bool(eff_colocate_moe_gate_up),
                    "tasks": [
                        [
                            str(t["target_artifact"]),
                            int(t["object_id"]),
                            str(t["name"]),
                            str(t["format_id"]),
                            str(t["target_layout"]),
                            int(t["object_begin"]),
                            int(t["object_bytes"]),
                        ]
                        for t in planned_tasks
                    ],
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        plan_json_path = resume_dir / "plan.json"
        if use_resume_staging:
            if resume and plan_json_path.is_file():
                prev_plan = json.loads(plan_json_path.read_text(encoding="utf-8"))
                if prev_plan.get("plan_signature") != plan_signature:
                    raise ValueError(
                        "Cannot --resume: plan configuration differs from previous staging directory"
                    )
            _atomic_write_json(
                plan_json_path,
                {
                    "plan_signature": plan_signature,
                    "calib_signature": calib_signature,
                    "payload_bytes_by_art": {k: int(v) for k, v in payload_bytes_by_art.items()},
                },
            )

        payload_fds: dict[str, int] = {}
        payload_names: dict[str, str] = {}
        try:
            for art, p_bytes in payload_bytes_by_art.items():
                if use_resume_staging:
                    p_path = resume_dir / f"payload_{art}.bin"
                    p_fd = os.open(str(p_path), os.O_RDWR | os.O_CREAT, 0o600)
                    st_sz = int(os.fstat(p_fd).st_size)
                    if (not resume) or st_sz < p_bytes:
                        os.ftruncate(p_fd, p_bytes)
                    payload_fds[art] = p_fd
                    payload_names[art] = str(p_path)
                else:
                    out_p = artifact_out_paths[art]
                    p_fd, p_name = tempfile.mkstemp(prefix=out_p.name + ".payload.", dir=out_p.parent)
                    os.ftruncate(p_fd, p_bytes)
                    payload_fds[art] = p_fd
                    payload_names[art] = p_name

            records_by_art: dict[str, dict[int, dict[str, Any]]] = {art: {} for art in payload_bytes_by_art}
            bindings_by_art: dict[str, dict[int, dict[str, Any]]] = {art: {} for art in payload_bytes_by_art}
            total_sse_by_art: dict[str, float] = {art: 0.0 for art in payload_bytes_by_art}
            total_sig_sq_by_art: dict[str, float] = {art: 0.0 for art in payload_bytes_by_art}
            fwht64_count = 0
            hc_quantized_mivfp4_count = 0
            spill_cursors_by_art: dict[str, int] = {
                art: ma.align_up(p_bytes, ma.OBJECT_ALIGNMENT)
                for art, p_bytes in payload_bytes_by_art.items()
            }
            fallback_src_offsets_by_art: dict[str, dict[int, int]] = {
                art: {} for art in payload_bytes_by_art
            }
            hc_snr_fallbacks: list[dict[str, Any]] = []
            n_linear = max(1, sum(1 for t in planned_tasks if t["item_kind"] == "linear"))
            done_linear = 0
            emit_lock = threading.Lock()
            layer_workers = max(1, int(host_plan.target_workers))
            ple_workers = max(1, int(host_plan.ple_workers))
            stream_buf_bytes = (32 if host_plan.tier in ("max", "ultra") else 16) * 1024 * 1024

            def _quantize_and_write_affine_2d(
                writers: ma._ObjectStreamWriter,
                w_in: np.ndarray,
                x_in: np.ndarray | None,
                *,
                raw_arr_for_sig: np.ndarray,
                eff_rows: int,
                padded_k_aff: int,
                aff_bits: int,
                aff_layout: str,
            ) -> tuple[float, float]:
                raw_r = int(w_in.shape[0])
                if eff_rows > raw_r:
                    w_q = np.zeros((eff_rows, padded_k_aff), dtype=np.float32)
                    w_q[:raw_r] = w_in
                else:
                    w_q = w_in
                h_diag = (
                    np.mean(x_in * x_in, axis=0, dtype=np.float32)
                    if x_in is not None
                    else None
                )
                if eff_rows > 32768:
                    codes_use = np.empty((eff_rows, padded_k_aff), dtype=np.uint8)
                    sc_use = np.empty((eff_rows, padded_k_aff // 64), dtype=np.uint16)
                    bi_use = np.empty((eff_rows, padded_k_aff // 64), dtype=np.uint16)
                    sse_a = 0.0
                    sig_sq_a = ma._f64_sq_sum(raw_arr_for_sig)
                    for r0 in range(0, eff_rows, 16384):
                        r1 = min(eff_rows, r0 + 16384)
                        sub = np.ascontiguousarray(w_q[r0:r1], dtype=np.float32)
                        if h_diag is not None and closed_loop:
                            c_c, s_c, b_c, e_c = ma.quantize_affine_oqe(sub, aff_bits, 64, h_diag)
                        else:
                            c_c, s_c, b_c, e_c, _ = ma.quantize_oq_affine_f32(sub, aff_bits, 64)
                        codes_use[r0:r1] = c_c
                        sc_use[r0:r1] = s_c
                        bi_use[r0:r1] = b_c
                        sse_a += float(e_c)
                elif h_diag is not None and closed_loop:
                    codes_use, sc_use, bi_use, sse_a = ma.quantize_affine_oqe(
                        w_q, aff_bits, 64, h_diag
                    )
                    sig_sq_a = ma._f64_sq_sum(raw_arr_for_sig)
                else:
                    codes_use, sc_use, bi_use, sse_a, sig_sq_a = ma.quantize_oq_affine_f32(
                        w_q, aff_bits, 64
                    )
                if aff_layout == "oq_nax_lane_g64_v2":
                    bn = 32 if eff_rows >= 65536 else 16
                    padded_n = ma.align_up(eff_rows, bn)
                    if padded_n > eff_rows:
                        c_pad = np.zeros((padded_n, padded_k_aff), dtype=np.uint8)
                        c_pad[:eff_rows] = codes_use
                        codes_p = c_pad
                    else:
                        codes_p = codes_use
                    for p_kind, arr_p in ma._pack_nax_affine_code_tiles(codes_p, aff_bits, bn, True):
                        writers[p_kind].write(arr_p)
                    sb_buf = np.zeros((padded_k_aff // 64, padded_n), dtype=np.uint32)
                    sb_buf[:, :eff_rows] = (
                        sc_use.astype(np.uint32) | (bi_use.astype(np.uint32) << np.uint32(16))
                    ).T
                    writers["nax_sb"].write(sb_buf)
                else:
                    for p_kind, arr_p in ma._pack_rowsplit_affine_planes_from_codes(
                        codes_use, aff_bits, padded_k_aff
                    ):
                        writers[p_kind].write(arr_p)
                    writers["scale"].write(sc_use)
                    writers["bias"].write(bi_use)
                return float(sse_a), float(sig_sq_a)

            with ma._hs.AdaptiveResourceGuard(host_plan) as guard:
                def _compute_hc_effective_sqnr_db(
                    name: str,
                    use_lin: str,
                    codes_u8: np.ndarray,
                    ms_u32: np.ndarray,
                    w_work: np.ndarray,
                    raw_k: int,
                    x_rot: np.ndarray | None,
                ) -> float:
                    recon_rot = ma.decode_mivfp4_arrays_f32(
                        codes_u8, ms_u32, "gauss"
                    )[:, :raw_k]
                    w_rot_k = w_work[:, :raw_k]
                    diff_rot = recon_rot - w_rot_k
                    w_sqnr_db = _sqnr_db_from_sums(
                        ma._f64_sq_sum(w_rot_k), ma._f64_sq_sum(diff_rot)
                    )
                    if x_rot is not None and x_rot.shape[0] > 0:
                        x64 = x_rot[:, :raw_k].astype(np.float64)
                        y_ref = x64 @ w_rot_k.astype(np.float64).T
                        y_err = x64 @ diff_rot.astype(np.float64).T
                        wt_sqnr_db = _sqnr_db_from_sums(
                            float(np.sum(y_ref * y_ref)),
                            float(np.sum(y_err * y_err)),
                        )
                    elif use_lin == "qwen4_hc_down":
                        norm_t = _resolve_hc_norm_tensor_name(source, name)
                        if (
                            norm_t is not None
                            and source.tensors[norm_t].dtype in ("BF16", "F16", "F32")
                        ):
                            gamma = ma._read_raw_float_or_fp8_f32(
                                source, norm_t
                            ).reshape(-1)
                            if gamma.size == raw_k:
                                g_eff = np.float32(1.0) + gamma
                                h_pre = np.maximum(g_eff * g_eff, np.float32(1e-8))
                                h_rot_diag = np.repeat(
                                    np.mean(h_pre.reshape(-1, 64), axis=1), 64
                                ).astype(np.float64)
                                w64 = w_rot_k.astype(np.float64)
                                d64 = diff_rot.astype(np.float64)
                                wt_sqnr_db = _sqnr_db_from_sums(
                                    float(np.sum((w64 * w64) * h_rot_diag[None, :])),
                                    float(np.sum((d64 * d64) * h_rot_diag[None, :])),
                                )
                            else:
                                wt_sqnr_db = w_sqnr_db
                        else:
                            wt_sqnr_db = w_sqnr_db
                    else:
                        wt_sqnr_db = w_sqnr_db
                    return min(w_sqnr_db, wt_sqnr_db)

                def _write_hc_q8_fallback_object(
                    task: dict[str, Any],
                    arr: np.ndarray,
                    x_act: np.ndarray | None,
                    use_lin: str,
                    eff_sqnr_db: float,
                    *,
                    coupled_pair_of: str | None = None,
                ) -> tuple[str, str, int, str, int, int, list[dict[str, Any]], str, float, float]:
                    art = str(task["target_artifact"])
                    oid = int(task["object_id"])
                    name = str(task["name"])
                    eff_shape = task["eff_shape"]
                    raw_shape = arr.shape
                    raw_rows = ma.product(raw_shape[:-1])
                    raw_k = int(raw_shape[-1])
                    fmt_id = "oq_affine_q8_g64_bf16_v1"
                    base_q8 = "oq_rowsplit_k128_v1"
                    target_layout, _ = ma._target_layout_for_object(
                        name,
                        fmt_id,
                        base_q8,
                        eff_shape,
                        nax_pretile=nax_pretile,
                        artifact_version=ma.VERSION_V2,
                        is_embedding=False,
                    )
                    if target_layout == base_q8 and nax_pretile:
                        target_layout = "oq_nax_lane_g64_v2"
                    padded_k_fb = (
                        ma.align_up(int(eff_shape[-1]), 64)
                        if target_layout == "oq_nax_lane_g64_v2"
                        else ma.align_up(int(eff_shape[-1]), 128)
                    )
                    input_transform = "none"
                    q8_specs = ma._plan_plane_specs(
                        fmt_id, target_layout, eff_shape, padded_k_fb
                    )
                    fb_entry: dict[str, Any] = {
                        "name": name,
                        "use": use_lin,
                        "effective_sqnr_db": round(float(eff_sqnr_db), 3),
                        "threshold_db": float(hc_snr_fallback_db),
                    }
                    if coupled_pair_of is not None:
                        fb_entry["coupled_pair_of"] = str(coupled_pair_of)
                    with emit_lock:
                        spill_begin = ma.align_up(spill_cursors_by_art[art], ma.OBJECT_ALIGNMENT)
                        p_cur = spill_begin
                        q8_plane_layouts: list[tuple[str, int, int, int]] = []
                        for p_k, p_b in q8_specs:
                            p_cur = ma.align_up(p_cur, ma.PLANE_ALIGNMENT)
                            q8_plane_layouts.append(
                                (p_k, p_cur, p_b, ma.PLANE_ALIGNMENT)
                            )
                            p_cur += p_b
                        q8_obj_bytes = p_cur - spill_begin
                        spill_cursors_by_art[art] = p_cur
                        os.ftruncate(payload_fds[art], spill_cursors_by_art[art])
                        fallback_src_offsets_by_art[art][oid] = spill_begin
                        q8_modules.add(name)
                        hc_snr_fallbacks.append(fb_entry)
                    w_unrot = np.zeros((raw_rows, padded_k_fb), dtype=np.float32)
                    w_unrot[:, :raw_k] = arr.reshape(raw_rows, raw_k)
                    x_unrot: np.ndarray | None = None
                    if x_act is not None and x_act.shape[0] > 0:
                        x_unrot = np.zeros((x_act.shape[0], padded_k_fb), dtype=np.float32)
                        kc_u = min(raw_k, x_act.shape[1])
                        x_unrot[:, :kc_u] = x_act[:, :kc_u]
                    writers = ma._ObjectStreamWriter(
                        payload_fds[art],
                        spill_begin,
                        q8_obj_bytes,
                        q8_plane_layouts,
                        max_buffer_bytes=stream_buf_bytes,
                    )
                    sse_fb, sig_sq_fb = _quantize_and_write_affine_2d(
                        writers,
                        w_unrot,
                        x_unrot,
                        raw_arr_for_sig=arr,
                        eff_rows=ma.product(eff_shape[:-1]),
                        padded_k_aff=padded_k_fb,
                        aff_bits=8,
                        aff_layout=target_layout,
                    )
                    plane_records, obj_sha = writers.finish(name)
                    return (
                        fmt_id,
                        target_layout,
                        padded_k_fb,
                        input_transform,
                        spill_begin,
                        q8_obj_bytes,
                        plane_records,
                        obj_sha,
                        float(sse_fb),
                        float(sig_sq_fb),
                    )

                def _record_emitted_object(
                    task: dict[str, Any],
                    *,
                    fmt_id: str,
                    target_layout: str,
                    padded_k: int | None,
                    input_transform: str,
                    obj_begin: int,
                    obj_bytes: int,
                    plane_records: list[dict[str, Any]],
                    obj_sha: str,
                    sse_val: float,
                    sig_sq_val: float,
                ) -> None:
                    nonlocal fwht64_count
                    art = str(task["target_artifact"])
                    oid = int(task["object_id"])
                    name = str(task["name"])
                    eff_shape = task["eff_shape"]
                    rec: dict[str, Any] = {
                        "id": oid,
                        "name": name,
                        "format": fmt_id,
                        "layout": target_layout,
                        "shape": list(eff_shape),
                        "object_offset": obj_begin,
                        "object_bytes": obj_bytes,
                        "object_sha256": obj_sha,
                        "planes": plane_records,
                        "source_tensors": [
                            source.tensors[n].name if n in source.tensors else n
                            for n in src_tensors_map.get(name, [name])
                        ],
                    }
                    if task.get("colocated_with") is not None:
                        rec["colocated_with"] = str(task["colocated_with"])
                    if padded_k is not None:
                        rec["padded_k"] = padded_k
                    if input_transform == "fwht64":
                        rec["input_transform"] = "fwht64"
                    with emit_lock:
                        total_sse_by_art[art] += sse_val
                        total_sig_sq_by_art[art] += sig_sq_val
                        if input_transform == "fwht64":
                            fwht64_count += 1
                        records_by_art[art][oid] = rec
                        if not fmt_id.startswith("direct_"):
                            use_name = name[: -len(".weight")] if name.endswith(".weight") else name
                            bindings_by_art[art][oid] = {
                                "name": name,
                                "object_id": oid,
                                "format": fmt_id,
                                "use": ma.infer_weight_use(use_name),
                                "activation_policy": "A16Only",
                                "leading_shape": list(eff_shape[:-2]),
                                "out_features": int(eff_shape[-2]),
                                "in_features": int(eff_shape[-1]),
                            }

                def _emit_task(
                    task: dict[str, Any],
                    arr: Any,
                    *,
                    in_guard_slot: bool = False,
                ) -> None:
                    nonlocal done_linear, hc_quantized_mivfp4_count
                    art = str(task["target_artifact"])
                    art_fd = payload_fds[art]
                    oid = task["object_id"]
                    name = task["name"]
                    eff_shape = task["eff_shape"]
                    fmt_id = task["format_id"]
                    target_layout = task["target_layout"]
                    padded_k = task["padded_k"]
                    do_rot = bool(task["do_rot"])
                    input_transform = str(task["input_transform"])
                    obj_begin = int(task["object_begin"])
                    obj_bytes = int(task["object_bytes"])
                    plane_layouts = task["plane_layouts"]
                    sse_val = 0.0
                    sig_sq_val = 0.0

                    if task["item_kind"] == "linear":
                        # The UI also checks for cancellation in this callback.
                        # Include PLE shards in the same counter as other matrices.
                        with emit_lock:
                            done_linear += 1
                            if progress_cb is not None and (
                                done_linear == 1 or done_linear == n_linear or done_linear % 2 == 0
                            ):
                                progress_cb(
                                    "quantizing",
                                    40.0 + 53.0 * done_linear / n_linear,
                                    f"Quantizing {name} ({done_linear}/{n_linear})",
                                    None,
                                )

                    if target_layout == ma._MIVFP4_COLOCATED_ALIAS_LAYOUT:
                        writers = ma._ObjectStreamWriter(
                            art_fd,
                            obj_begin,
                            obj_bytes,
                            plane_layouts,
                            max_buffer_bytes=stream_buf_bytes,
                        )
                        writers[ma._MIVFP4_COLOCATED_ALIAS_PLANE_KIND].write(
                            ma._MIVFP4_COLOCATED_ALIAS_ZEROS
                        )
                        plane_records, obj_sha = writers.finish(name)
                    elif target_layout == ma._MIVFP4_COLOCATED_LAYOUT:
                        arr_gate, arr_up = arr
                        assert arr_gate is not None and arr_up is not None and padded_k is not None
                        experts, raw_f, raw_k = (
                            int(arr_gate.shape[0]),
                            int(arr_gate.shape[1]),
                            int(arr_gate.shape[2]),
                        )
                        eff_f = int(eff_shape[1])
                        eff_k = int(eff_shape[2])
                        pad_rule = task["pad_rule"]
                        writers = ma._ObjectStreamWriter(
                            art_fd,
                            obj_begin,
                            obj_bytes,
                            plane_layouts,
                            max_buffer_bytes=stream_buf_bytes,
                        )

                        coloc_cl_cw: list[np.ndarray] | None = None
                        coloc_cl_ut: list[np.ndarray | None] | None = None
                        m_coloc_l = _LAYER_IDX_RE.search(name)
                        if (
                            use_expert_closed_loop
                            and m_coloc_l is not None
                            and not ma._is_mtp_object_name(name)
                        ):
                            coloc_l_idx = int(m_coloc_l.group(1))
                            h_ffn = expert_gram_map.get(f"layer.{coloc_l_idx}.h_ffn_in")
                            if h_ffn is not None:
                                h_for_coloc: np.ndarray = h_ffn
                                if do_rot:
                                    h_rot32 = _rotate_fwht64_gram(h_ffn.astype(np.float32), padded_k)
                                    assert h_rot32 is not None
                                    h_for_coloc = h_rot32.astype(np.float64)
                                coloc_cl_cw, coloc_cl_ut = compute_block_udl_g64(
                                    h_for_coloc,
                                    logical_k=raw_k if not do_rot else padded_k,
                                    damp_ratio=2.0,
                                )

                        def _quant_expert_chunk(sl: np.ndarray, ce: int) -> tuple[np.ndarray, np.ndarray, float, float]:
                            w_sl = np.zeros((ce * raw_f, padded_k), dtype=np.float32)
                            w_sl[:, :raw_k] = sl.reshape(ce * raw_f, raw_k)
                            if do_rot:
                                ma.fwht64_f32_inplace(w_sl)
                            if coloc_cl_cw is not None and coloc_cl_ut is not None:
                                sq_sl = ma._f64_sq_sum(w_sl)
                                c_sl, m_sl = ldlq_mivfp4_quantize_2d(
                                    w_sl,
                                    coloc_cl_cw,
                                    coloc_cl_ut,
                                    codebook="gauss",
                                    quantize_fn=quantize_plain_gauss,
                                )
                                recon_sl = ma.decode_mivfp4_arrays_f32(c_sl, m_sl, "gauss")
                                s_sl = ma._f64_sq_sum(recon_sl - w_sl)
                            else:
                                c_sl, m_sl, s_sl, sq_sl = quantize_plain_gauss(w_sl)
                            if pad_rule is not None and pad_rule[0] == "out":
                                c_pad = np.zeros((ce, eff_f, padded_k), dtype=np.uint8)
                                m_pad = np.zeros((ce, eff_f, padded_k // 64), dtype=np.uint32)
                                c_pad[:, :raw_f, :] = c_sl.reshape(ce, raw_f, padded_k)
                                m_pad[:, :raw_f, :] = m_sl.reshape(ce, raw_f, padded_k // 64)
                                c_sl = c_pad.reshape(-1, padded_k)
                                m_sl = m_pad.reshape(-1, padded_k // 64)
                            planes_sl = dict(
                                ma._pack_mivfp4_planes(
                                    c_sl,
                                    m_sl,
                                    (ce, eff_f, eff_k),
                                    padded_k,
                                    "mivfp4_expert_nax_lane_g64_v2",
                                )
                            )
                            return planes_sl["nax_codes"], planes_sl["nax_ms"], float(s_sl), float(sq_sl)

                        exp_step = 32
                        for e0 in range(0, experts, exp_step):
                            e1 = min(experts, e0 + exp_step)
                            ce = e1 - e0
                            g_c, g_m, g_sse, g_sig = _quant_expert_chunk(arr_gate[e0:e1], ce)
                            u_c, u_m, u_sse, u_sig = _quant_expert_chunk(arr_up[e0:e1], ce)
                            col_c = ma.interleave_mivfp4_expert_gate_up_codes(
                                g_c, u_c, num_experts=ce, expert_rows=eff_f, padded_k=padded_k
                            )
                            col_m = ma.interleave_mivfp4_expert_gate_up_ms(
                                g_m, u_m, num_experts=ce, expert_rows=eff_f, padded_k=padded_k
                            )
                            writers["nax_codes"].write(col_c)
                            writers["nax_ms"].write(col_m)
                            sse_val += g_sse + u_sse
                            sig_sq_val += g_sig + u_sig
                            del g_c, g_m, u_c, u_m, col_c, col_m
                        plane_records, obj_sha = writers.finish(name)
                    elif fmt_id in ma._ENGRAM_ROW_INTERLEAVED_FORMATS or fmt_id == "oq_affine_q4_g32_bf16_v1":
                        writers = ma._ObjectStreamWriter(
                            art_fd,
                            obj_begin,
                            obj_bytes,
                            plane_layouts,
                            max_buffer_bytes=stream_buf_bytes,
                        )
                        plane_records, obj_sha, sse_val, sig_sq_val = _emit_ple_shard_object(
                            source, task, writers
                        )
                    elif task["item_kind"] == "direct":
                        assert arr is not None
                        writers = ma._ObjectStreamWriter(
                            art_fd,
                            obj_begin,
                            obj_bytes,
                            plane_layouts,
                            max_buffer_bytes=stream_buf_bytes,
                        )
                        if fmt_id == "mivfp4_gauss_g64_s16_v1":
                            assert padded_k is not None
                            raw_rows, raw_k = int(arr.shape[0]), int(arr.shape[1])
                            codes_u8 = np.empty((raw_rows, padded_k), dtype=np.uint8)
                            ms_u32 = np.empty((raw_rows, padded_k // 64), dtype=np.uint32)
                            chunk_r = 16384
                            for r0 in range(0, raw_rows, chunk_r):
                                r1 = min(raw_rows, r0 + chunk_r)
                                if raw_k == padded_k:
                                    w_c = np.ascontiguousarray(arr[r0:r1], dtype=np.float32)
                                else:
                                    w_c = np.zeros((r1 - r0, padded_k), dtype=np.float32)
                                    w_c[:, :raw_k] = arr[r0:r1]
                                c_c, m_c, s_c, sq_c = quantize_plain_gauss(w_c)
                                codes_u8[r0:r1] = c_c
                                ms_u32[r0:r1] = m_c
                                sse_val += s_c
                                sig_sq_val += sq_c
                            for p_kind, arr_p in ma._pack_mivfp4_planes(
                                codes_u8, ms_u32, eff_shape, padded_k, target_layout
                            ):
                                writers[p_kind].write(arr_p)
                            del codes_u8, ms_u32
                        elif fmt_id == "oq_affine_q8_g64_bf16_v1":
                            # [MODEL:Muse-Glimmer-1.5-30B] Chunked rowsplit Q8 embedding emitter.
                            assert padded_k is not None
                            raw_rows, raw_k = int(arr.shape[0]), int(arr.shape[1])
                            codes_u8 = np.empty((raw_rows, padded_k), dtype=np.uint8)
                            sc_u16 = np.empty((raw_rows, padded_k // 64), dtype=np.uint16)
                            bi_u16 = np.empty((raw_rows, padded_k // 64), dtype=np.uint16)
                            chunk_r = 16384
                            for r0 in range(0, raw_rows, chunk_r):
                                r1 = min(raw_rows, r0 + chunk_r)
                                if raw_k == padded_k:
                                    w_c = np.ascontiguousarray(arr[r0:r1], dtype=np.float32)
                                else:
                                    w_c = np.zeros((r1 - r0, padded_k), dtype=np.float32)
                                    w_c[:, :raw_k] = arr[r0:r1]
                                c_c, s_c, b_c, e_c, sq_c = ma.quantize_oq_affine_f32(w_c, 8, 64)
                                codes_u8[r0:r1] = c_c
                                sc_u16[r0:r1] = s_c
                                bi_u16[r0:r1] = b_c
                                sse_val += float(e_c)
                                sig_sq_val += float(sq_c)
                            for p_kind, arr_p in ma._pack_rowsplit_affine_planes_from_codes(
                                codes_u8, 8, padded_k
                            ):
                                writers[p_kind].write(arr_p)
                            writers["scale"].write(sc_u16)
                            writers["bias"].write(bi_u16)
                            del codes_u8, sc_u16, bi_u16
                        elif fmt_id == "direct_i64_v1":
                            writers["data"].write(arr.astype("<i8", copy=False))
                        elif fmt_id == "direct_f32_v1":
                            writers["data"].write(np.ascontiguousarray(arr, dtype="<f4"))
                        else:
                            writers["data"].write(ma._float32_to_bf16_u16(arr))
                        plane_records, obj_sha = writers.finish(name)
                    else:
                        assert arr is not None
                        raw_shape = arr.shape
                        raw_rows = ma.product(raw_shape[:-1])
                        raw_k = int(raw_shape[-1])
                        assert padded_k is not None

                        w_work = np.zeros((raw_rows, padded_k), dtype=np.float32)
                        w_work[:, :raw_k] = arr.reshape(raw_rows, raw_k)

                        x_act = _acts_for_module(name) if (closed_loop and arr.ndim == 2) else None
                        x_rot: np.ndarray | None = None
                        if x_act is not None and x_act.shape[0] > 0:
                            x_rot = np.zeros((x_act.shape[0], padded_k), dtype=np.float32)
                            kc = min(raw_k, x_act.shape[1])
                            x_rot[:, :kc] = x_act[:, :kc]
                            if do_rot:
                                ma.fwht64_f32_inplace(x_rot)

                        if do_rot:
                            ma.fwht64_f32_inplace(w_work)

                        if fmt_id in ("oq_affine_q8_g64_bf16_v1", "oq_affine_q4_g64_bf16_v1"):
                            writers = ma._ObjectStreamWriter(
                                art_fd,
                                obj_begin,
                                obj_bytes,
                                plane_layouts,
                                max_buffer_bytes=stream_buf_bytes,
                            )
                            aff_bits = 8 if fmt_id == "oq_affine_q8_g64_bf16_v1" else 4
                            eff_rows = ma.product(eff_shape[:-1])
                            sse, sig_sq = _quantize_and_write_affine_2d(
                                writers,
                                w_work,
                                x_rot,
                                raw_arr_for_sig=arr,
                                eff_rows=eff_rows,
                                padded_k_aff=padded_k,
                                aff_bits=aff_bits,
                                aff_layout=target_layout,
                            )
                            plane_records, obj_sha = writers.finish(name)
                        else:
                            use_lin_2d = ma.infer_weight_use(name)
                            if (
                                closed_loop
                                and x_rot is not None
                                and arr.ndim == 2
                                and not (hc_mivfp4_fwht64 and use_lin_2d in _QWEN4_HC_TARGET_USES)
                            ):
                                if raw_rows > 32768:
                                    codes_u8 = np.empty((raw_rows, padded_k), dtype=np.uint8)
                                    ms_u32 = np.empty((raw_rows, padded_k // 64), dtype=np.uint32)
                                    sse = 0.0
                                    sig_sq = ma._f64_sq_sum(arr)
                                    chunk_r = 16384
                                    ranges = [
                                        (r0, min(raw_rows, r0 + chunk_r))
                                        for r0 in range(0, raw_rows, chunk_r)
                                    ]

                                    def _quant_row_chunk(bounds: tuple[int, int]) -> float:
                                        def _body() -> float:
                                            r0, r1 = bounds
                                            w_c = np.ascontiguousarray(w_work[r0:r1], dtype=np.float32)
                                            c_c, m_c, _, _ = gptq_mivfp4_quantize_2d(
                                                w_c, None, x_rot_f32=x_rot, codebook="gauss"
                                            )
                                            c_c, m_c, _, _ = macaq_simulated_a8_refine_2d(
                                                w_c, c_c, m_c, x_rot, codebook="gauss", passes=2
                                            )
                                            recon_c = ma.decode_mivfp4_arrays_f32(c_c, m_c, "gauss")
                                            err_c = ma._f64_sq_sum(recon_c - w_c)
                                            codes_u8[r0:r1] = c_c
                                            ms_u32[r0:r1] = m_c
                                            return err_c

                                        if not in_guard_slot:
                                            with guard.slot():
                                                return _body()
                                        return _body()

                                    chunk_workers = (
                                        min(layer_workers, len(ranges))
                                        if not in_guard_slot
                                        else min(max(1, guard.effective_workers), len(ranges))
                                    )
                                    if chunk_workers > 1 and len(ranges) > 1:
                                        with ThreadPoolExecutor(
                                            max_workers=chunk_workers,
                                            initializer=ma._hs.make_worker_initializer(
                                                host_plan.worker_qos, blas_threading="single_threaded"
                                            ),
                                        ) as chunk_pool:
                                            sse = float(sum(chunk_pool.map(_quant_row_chunk, ranges)))
                                    else:
                                        sse = float(sum(_quant_row_chunk(b) for b in ranges))
                                else:
                                    codes_u8, ms_u32, sse, sig_sq = gptq_mivfp4_quantize_2d(
                                        w_work, None, x_rot_f32=x_rot, codebook="gauss"
                                    )
                                    codes_u8, ms_u32, _, _ = macaq_simulated_a8_refine_2d(
                                        w_work, codes_u8, ms_u32, x_rot, codebook="gauss", passes=2
                                    )
                                    recon_f = ma.decode_mivfp4_arrays_f32(codes_u8, ms_u32, "gauss")
                                    sse = ma._f64_sq_sum(recon_f - w_work)
                                    sig_sq = ma._f64_sq_sum(arr)
                            elif (
                                use_expert_closed_loop
                                and arr.ndim == 3
                                and fmt_id == "mivfp4_gauss_g64_s16_v1"
                                and not ma._is_mtp_object_name(name)
                                and not name.endswith(".down_proj")
                            ):
                                m_exp_l = _LAYER_IDX_RE.search(name)
                                exp_l_idx = int(m_exp_l.group(1)) if m_exp_l is not None else -1
                                h_exp = expert_gram_map.get(f"layer.{exp_l_idx}.h_ffn_in")
                                if h_exp is not None:
                                    e_cnt = int(raw_shape[0])
                                    f_per_e = int(raw_shape[1])
                                    codes_u8 = np.empty((raw_rows, padded_k), dtype=np.uint8)
                                    ms_u32 = np.empty((raw_rows, padded_k // 64), dtype=np.uint32)
                                    sig_sq = ma._f64_sq_sum(arr)
                                    if do_rot:
                                        h_r32 = _rotate_fwht64_gram(h_exp.astype(np.float32), padded_k)
                                        assert h_r32 is not None
                                        cw_sh, ut_sh = compute_block_udl_g64(
                                            h_r32, logical_k=padded_k, damp_ratio=2.0
                                        )
                                    else:
                                        cw_sh, ut_sh = compute_block_udl_g64(
                                            h_exp, logical_k=raw_k, damp_ratio=2.0
                                        )
                                    sse = 0.0
                                    exp_step = 32
                                    for e0 in range(0, e_cnt, exp_step):
                                        e1 = min(e_cnt, e0 + exp_step)
                                        r0, r1 = e0 * f_per_e, e1 * f_per_e
                                        w_c = np.ascontiguousarray(w_work[r0:r1], dtype=np.float32)
                                        c_c, m_c = ldlq_mivfp4_quantize_2d(
                                            w_c,
                                            cw_sh,
                                            ut_sh,
                                            codebook="gauss",
                                            quantize_fn=quantize_plain_gauss,
                                        )
                                        recon_c = ma.decode_mivfp4_arrays_f32(c_c, m_c, "gauss")
                                        sse += ma._f64_sq_sum(recon_c - w_c)
                                        codes_u8[r0:r1] = c_c
                                        ms_u32[r0:r1] = m_c
                                else:
                                    codes_u8, ms_u32, sse, sig_sq = quantize_plain_gauss(w_work)
                            else:
                                codes_u8, ms_u32, sse, sig_sq = quantize_plain_gauss(w_work)

                            use_lin = ma.infer_weight_use(name)
                            is_hc_mivfp4 = (
                                hc_mivfp4_fwht64
                                and arr.ndim == 2
                                and use_lin in _QWEN4_HC_TARGET_USES
                            )
                            hc_fell_back = False
                            if is_hc_mivfp4 and hc_snr_fallback_db > 0.0:
                                eff_sqnr_db = _compute_hc_effective_sqnr_db(
                                    name, use_lin, codes_u8, ms_u32, w_work, raw_k, x_rot
                                )
                                if eff_sqnr_db < float(hc_snr_fallback_db):
                                    hc_fell_back = True
                                    del codes_u8, ms_u32
                                    (
                                        fmt_id,
                                        target_layout,
                                        padded_k,
                                        input_transform,
                                        obj_begin,
                                        obj_bytes,
                                        plane_records,
                                        obj_sha,
                                        sse,
                                        sig_sq,
                                    ) = _write_hc_q8_fallback_object(
                                        task,
                                        arr,
                                        x_act,
                                        use_lin,
                                        eff_sqnr_db,
                                        coupled_pair_of=None,
                                    )

                            if not hc_fell_back:
                                if is_hc_mivfp4:
                                    with emit_lock:
                                        hc_quantized_mivfp4_count += 1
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

                                writers = ma._ObjectStreamWriter(
                                    art_fd,
                                    obj_begin,
                                    obj_bytes,
                                    plane_layouts,
                                    max_buffer_bytes=stream_buf_bytes,
                                )
                                for p_kind, arr_p in ma._pack_mivfp4_planes(
                                    codes_u8, ms_u32, eff_shape, padded_k, target_layout
                                ):
                                    writers[p_kind].write(arr_p)
                                plane_records, obj_sha = writers.finish(name)

                        sse_val = sse
                        sig_sq_val = sig_sq

                    _record_emitted_object(
                        task,
                        fmt_id=fmt_id,
                        target_layout=target_layout,
                        padded_k=padded_k,
                        input_transform=input_transform,
                        obj_begin=obj_begin,
                        obj_bytes=obj_bytes,
                        plane_records=plane_records,
                        obj_sha=obj_sha,
                        sse_val=sse_val,
                        sig_sq_val=sig_sq_val,
                    )

                def _emit_hc_mivfp4_pair(
                    pair_tasks: list[dict[str, Any]],
                    pair_arrs: list[np.ndarray],
                    *,
                    in_guard_slot: bool = False,
                ) -> None:
                    """Coupled (down, up) Qwen4 HC pair quantization & fallback unit.

                    Quantizes both matrices in memory first and evaluates effective
                    SQNR before writing either to disk (zero races, zero wasted
                    MIVFP4 rewrites). If either matrix falls below hc_snr_fallback_db,
                    BOTH fall back together to oq_affine_q8_g64_bf16_v1 (none) so
                    every HC module stays 100% homogeneous for runtime pure_miv_fwht
                    and q8_t512 fast kernels across Qwen4-35B-A3B (<2048, 256>) and
                    Qwen3.8-Flash-Next (<2560, 320>).
                    """
                    nonlocal done_linear, hc_quantized_mivfp4_count
                    candidates: list[dict[str, Any]] = []
                    for task, arr in zip(pair_tasks, pair_arrs):
                        name = str(task["name"])
                        with emit_lock:
                            done_linear += 1
                            if progress_cb is not None and (
                                done_linear == 1 or done_linear == n_linear or done_linear % 2 == 0
                            ):
                                progress_cb(
                                    "quantizing",
                                    40.0 + 53.0 * done_linear / n_linear,
                                    f"Quantizing {name} ({done_linear}/{n_linear})",
                                    None,
                                )
                        raw_shape = arr.shape
                        raw_rows = ma.product(raw_shape[:-1])
                        raw_k = int(raw_shape[-1])
                        padded_k_c = int(task["padded_k"])
                        do_rot_c = bool(task["do_rot"])
                        w_work = np.zeros((raw_rows, padded_k_c), dtype=np.float32)
                        w_work[:, :raw_k] = arr.reshape(raw_rows, raw_k)
                        x_act = _acts_for_module(name) if (closed_loop and arr.ndim == 2) else None
                        x_rot: np.ndarray | None = None
                        if x_act is not None and x_act.shape[0] > 0:
                            x_rot = np.zeros((x_act.shape[0], padded_k_c), dtype=np.float32)
                            kc = min(raw_k, x_act.shape[1])
                            x_rot[:, :kc] = x_act[:, :kc]
                            if do_rot_c:
                                ma.fwht64_f32_inplace(x_rot)
                        if do_rot_c:
                            ma.fwht64_f32_inplace(w_work)
                        # Rank-limited (~128-sample) GPTQ+MACaQ on skewed HC projections overfits
                        # calibration activations at the expense of weight-space SQNR (~16.6 dB vs
                        # 21.5+ dB), triggering false Q8 fallbacks that disable Stage 6 MIVFP4 HC
                        # fast kernels. Use FWHT-64 + Gauss weight fit while still auditing effective
                        # SQNR against calibration activations via _compute_hc_effective_sqnr_db.
                        codes_u8, ms_u32, sse, sig_sq = quantize_plain_gauss(w_work)
                        use_lin = ma.infer_weight_use(name)
                        eff_sqnr_db: float | None = None
                        if hc_snr_fallback_db > 0.0:
                            eff_sqnr_db = _compute_hc_effective_sqnr_db(
                                name, use_lin, codes_u8, ms_u32, w_work, raw_k, x_rot
                            )
                        candidates.append(
                            {
                                "task": task,
                                "arr": arr,
                                "x_act": x_act,
                                "use_lin": use_lin,
                                "codes_u8": codes_u8,
                                "ms_u32": ms_u32,
                                "sse": float(sse),
                                "sig_sq": float(sig_sq),
                                "eff_sqnr_db": eff_sqnr_db,
                            }
                        )

                    triggers = [
                        c
                        for c in candidates
                        if c["eff_sqnr_db"] is not None
                        and float(c["eff_sqnr_db"]) < float(hc_snr_fallback_db)
                    ]
                    if triggers:
                        primary_trigger = str(
                            min(triggers, key=lambda c: float(c["eff_sqnr_db"]))["task"]["name"]
                        )
                        for c in candidates:
                            c["codes_u8"] = None
                            c["ms_u32"] = None
                            sqnr_v = float(c["eff_sqnr_db"])
                            is_direct_trigger = sqnr_v < float(hc_snr_fallback_db)
                            (
                                fmt_id,
                                target_layout,
                                padded_k_fb,
                                input_transform,
                                obj_begin,
                                obj_bytes,
                                plane_records,
                                obj_sha,
                                sse_fb,
                                sig_sq_fb,
                            ) = _write_hc_q8_fallback_object(
                                c["task"],
                                c["arr"],
                                c["x_act"],
                                c["use_lin"],
                                sqnr_v,
                                coupled_pair_of=None if is_direct_trigger else primary_trigger,
                            )
                            _record_emitted_object(
                                c["task"],
                                fmt_id=fmt_id,
                                target_layout=target_layout,
                                padded_k=padded_k_fb,
                                input_transform=input_transform,
                                obj_begin=obj_begin,
                                obj_bytes=obj_bytes,
                                plane_records=plane_records,
                                obj_sha=obj_sha,
                                sse_val=sse_fb,
                                sig_sq_val=sig_sq_fb,
                            )
                    else:
                        for c in candidates:
                            task = c["task"]
                            name = str(task["name"])
                            with emit_lock:
                                hc_quantized_mivfp4_count += 1
                            writers = ma._ObjectStreamWriter(
                                payload_fds[str(task["target_artifact"])],
                                int(task["object_begin"]),
                                int(task["object_bytes"]),
                                task["plane_layouts"],
                                max_buffer_bytes=stream_buf_bytes,
                            )
                            for p_kind, arr_p in ma._pack_mivfp4_planes(
                                c["codes_u8"],
                                c["ms_u32"],
                                task["eff_shape"],
                                int(task["padded_k"]),
                                str(task["target_layout"]),
                            ):
                                writers[p_kind].write(arr_p)
                            plane_records, obj_sha = writers.finish(name)
                            _record_emitted_object(
                                task,
                                fmt_id=str(task["format_id"]),
                                target_layout=str(task["target_layout"]),
                                padded_k=task["padded_k"],
                                input_transform=str(task["input_transform"]),
                                obj_begin=int(task["object_begin"]),
                                obj_bytes=int(task["object_bytes"]),
                                plane_records=plane_records,
                                obj_sha=obj_sha,
                                sse_val=float(c["sse"]),
                                sig_sq_val=float(c["sig_sq"]),
                            )

                def _emit_guarded(task: dict[str, Any], arr: Any) -> None:
                    with guard.slot():
                        _emit_task(task, arr, in_guard_slot=True)

                def _emit_hc_pair_guarded(
                    pair_tasks: list[dict[str, Any]], pair_arrs: list[np.ndarray]
                ) -> None:
                    with guard.slot():
                        _emit_hc_mivfp4_pair(pair_tasks, pair_arrs, in_guard_slot=True)

                def _hc_pair_key_for_task(task: dict[str, Any]) -> str | None:
                    if (
                        not hc_mivfp4_fwht64
                        or task["item_kind"] != "linear"
                        or task["format_id"] != "mivfp4_gauss_g64_s16_v1"
                        or len(task["eff_shape"]) != 2
                    ):
                        return None
                    return _hc_module_prefix(str(task["name"]))

                # Partition planned tasks into streaming execution groups
                tasks_by_group: dict[str, list[dict[str, Any]]] = {}
                for task in planned_tasks:
                    tasks_by_group.setdefault(task["group_key"], []).append(task)

                ordered_groups = ["global"] + [f"layer.{i}" for i in range(num_layers)] + ["mtp"]
                extra_groups = sorted(k for k in tasks_by_group if k not in ordered_groups)
                ordered_groups.extend(extra_groups)

                # Background layer prefetcher for Pass 2 (auto-paused under host memory/CPU/thermal pressure)
                layer_indices = [i for i in range(num_layers) if tasks_by_group.get(f"layer.{i}")]
                layer_pos_by_idx = {l_i: pos for pos, l_i in enumerate(layer_indices)}
                prefetch_depth = int(host_plan.prefetch_depth) if len(layer_indices) > 1 else 0
                prefetch_pool = (
                    ThreadPoolExecutor(
                        max_workers=1,
                        initializer=ma._hs.make_worker_initializer(
                            host_plan.worker_qos, blas_threading="multi_threaded"
                        ),
                    )
                    if prefetch_depth > 0
                    else None
                )
                prefetched_layers: dict[int, Any] = {}
                next_pf_pos = 0

                def _top_up_prefetch(cur_pos: int) -> None:
                    nonlocal next_pf_pos
                    if prefetch_pool is None or guard.prefetch_paused:
                        return
                    if next_pf_pos <= cur_pos:
                        next_pf_pos = cur_pos + 1
                    while (
                        not guard.prefetch_paused
                        and len(prefetched_layers) < prefetch_depth
                        and next_pf_pos < len(layer_indices)
                    ):
                        nxt_l = layer_indices[next_pf_pos]
                        next_pf_pos += 1
                        if resume and (resume_groups_dir / f"layer.{nxt_l}.done.json").is_file():
                            continue
                        if nxt_l not in prefetched_layers:
                            prefetched_layers[nxt_l] = prefetch_pool.submit(
                                _prepare_layer_tensors, nxt_l, include_3d_experts=True
                            )

                max_layer_linear_items = max(
                    (
                        sum(
                            1
                            for t in tasks_by_group.get(f"layer.{i}", ())
                            if t["item_kind"] != "direct"
                        )
                        for i in layer_indices
                    ),
                    default=0,
                )
                layer_pool_workers = min(layer_workers, max(1, max_layer_linear_items))
                layer_pool = (
                    ThreadPoolExecutor(
                        max_workers=layer_pool_workers,
                        initializer=ma._hs.make_worker_initializer(
                            host_plan.worker_qos, blas_threading="single_threaded"
                        ),
                    )
                    if layer_pool_workers > 1
                    else None
                )
                completed_groups: list[str] = []
                resumed_groups: list[str] = []
                stopped_early = False

                def _release_layer_acts(l_idx_r: int) -> None:
                    lp_r = f"{prefix}layers.{l_idx_r}."
                    with act_map_lock:
                        act_map.pop(f"layer.{l_idx_r}.in_unit", None)
                        act_map.pop(f"layer.{l_idx_r}.post_unit", None)
                        act_map.pop(lp_r + "self_attn.o_proj", None)
                        act_map.pop(lp_r + "self_attn.q_b_proj", None)
                        act_map.pop(lp_r + "self_attn.kv_b_proj", None)
                        act_map.pop(lp_r + "linear_attn.out_proj", None)
                        act_map.pop(lp_r + "mlp.down_proj", None)
                        act_map.pop(lp_r + "mlp.shared_expert.down_proj", None)
                        act_map.pop(lp_r + "mlp.shared_experts.down_proj", None)
                        for sfx_g in ("h_ffn_in", "x_ffn_sample", "h_down_in", "x_down_sample"):
                            expert_gram_map.pop(f"layer.{l_idx_r}.{sfx_g}", None)
                        for hc_blk in ("attn_hyper_connection", "mlp_hyper_connection"):
                            act_map.pop(lp_r + f"{hc_blk}.input_mix_weight_down", None)
                            act_map.pop(lp_r + f"{hc_blk}.input_mix_weight_up", None)
                            act_map.pop(lp_r + f"{hc_blk}.block_inject_weight", None)

                def _try_resume_group(g_key_r: str, g_tasks_r: list[dict[str, Any]]) -> bool:
                    nonlocal fwht64_count, hc_quantized_mivfp4_count, done_linear
                    done_p = resume_groups_dir / f"{g_key_r}.done.json"
                    if not done_p.is_file():
                        return False
                    try:
                        dm = json.loads(done_p.read_text(encoding="utf-8"))
                    except Exception:
                        return False
                    if dm.get("plan_signature") != plan_signature:
                        return False
                    expected_keys = {
                        (str(t["target_artifact"]), int(t["object_id"])) for t in g_tasks_r
                    }
                    saved_recs_by_art = dm.get("records", {})
                    actual_keys = {
                        (str(art_s), int(oid_s))
                        for art_s, oid_map in saved_recs_by_art.items()
                        for oid_s in oid_map.keys()
                    }
                    if expected_keys != actual_keys:
                        return False
                    file_sizes = {
                        art_s: int(os.fstat(payload_fds[art_s]).st_size)
                        for art_s in saved_recs_by_art.keys()
                        if art_s in payload_fds
                    }
                    for art_s, oid_map in saved_recs_by_art.items():
                        if art_s not in payload_fds:
                            return False
                        fd_s = payload_fds[art_s]
                        f_sz = file_sizes[art_s]
                        for rec_s in oid_map.values():
                            if not _verify_payload_record_sha256(fd_s, f_sz, rec_s):
                                return False
                    scales_p = resume_groups_dir / f"{g_key_r}.scales.npz"
                    loaded_awq: dict[str, np.ndarray] = {}
                    loaded_gdn: dict[str, np.ndarray] = {}
                    if dm.get("has_scales_npz"):
                        if not scales_p.is_file():
                            return False
                        try:
                            with np.load(scales_p, allow_pickle=False) as snpz:
                                for ak, ok in dm.get("awq_keys", {}).items():
                                    loaded_awq[str(ok)] = np.array(snpz[ak], dtype=np.float32, copy=True)
                                for ak, ok in dm.get("gdn_keys", {}).items():
                                    loaded_gdn[str(ok)] = np.array(snpz[ak], dtype=np.float32, copy=True)
                        except Exception:
                            return False
                    # All SHA-256 checks passed: apply resumed group state.
                    for art_s, oid_map in saved_recs_by_art.items():
                        for oid_s, rec_s in oid_map.items():
                            oid_i = int(oid_s)
                            records_by_art[art_s][oid_i] = rec_s
                            b_map = dm.get("bindings", {}).get(art_s, {})
                            if oid_s in b_map:
                                bindings_by_art[art_s][oid_i] = b_map[oid_s]
                            fb_map = dm.get("fallback_src_offsets", {}).get(art_s, {})
                            if oid_s in fb_map:
                                fb_off = int(fb_map[oid_s])
                                fallback_src_offsets_by_art[art_s][oid_i] = fb_off
                                spill_cursors_by_art[art_s] = max(
                                    spill_cursors_by_art[art_s],
                                    fb_off + int(rec_s["object_bytes"]),
                                )
                    for art_s, delta_v in dm.get("sse_by_art", {}).items():
                        total_sse_by_art[art_s] += float(delta_v)
                    for art_s, delta_v in dm.get("sig_sq_by_art", {}).items():
                        total_sig_sq_by_art[art_s] += float(delta_v)
                    fwht64_count += int(dm.get("fwht64_delta", 0))
                    hc_quantized_mivfp4_count += int(dm.get("hc_quantized_mivfp4_delta", 0))
                    done_linear += int(dm.get("done_linear_delta", 0))
                    hc_snr_fallbacks.extend(dm.get("hc_snr_fallbacks", []))
                    q8_modules.update(str(m) for m in dm.get("q8_modules_added", ()))
                    if g_key_r.startswith("layer."):
                        l_idx_r = int(g_key_r.split(".", 1)[1])
                        layer_awq_scales.update(loaded_awq)
                        layer_gdn_scales.update(loaded_gdn)
                        awq_applied_layers.add(l_idx_r)
                        _release_layer_acts(l_idx_r)
                    return True

                try:
                    for g_key in ordered_groups:
                        g_tasks = tasks_by_group.get(g_key)
                        if not g_tasks:
                            continue

                        if resume and _try_resume_group(g_key, g_tasks):
                            resumed_groups.append(g_key)
                            completed_groups.append(g_key)
                            if (
                                stop_after_layer is not None
                                and g_key.startswith("layer.")
                                and int(g_key.split(".", 1)[1]) >= int(stop_after_layer)
                            ):
                                stopped_early = True
                                break
                            continue

                        if use_resume_staging:
                            sse_before = {k: float(v) for k, v in total_sse_by_art.items()}
                            sig_sq_before = {k: float(v) for k, v in total_sig_sq_by_art.items()}
                            fwht64_before = int(fwht64_count)
                            hc_quant_before = int(hc_quantized_mivfp4_count)
                            done_linear_before = int(done_linear)
                            hc_fb_len_before = len(hc_snr_fallbacks)
                            q8_before = set(q8_modules)

                        if g_key == "ple_shards":
                            eff_ple = min(ple_workers, len(g_tasks))
                            if eff_ple > 1:
                                with ThreadPoolExecutor(
                                    max_workers=eff_ple,
                                    initializer=ma._hs.make_worker_initializer(
                                        host_plan.worker_qos, blas_threading="single_threaded"
                                    ),
                                ) as ple_pool:
                                    futs = [ple_pool.submit(_emit_guarded, task, None) for task in g_tasks]
                                    for fut in futs:
                                        fut.result()
                            else:
                                for task in g_tasks:
                                    _emit_guarded(task, None)
                        elif g_key.startswith("layer."):
                            l_idx = int(g_key.split(".", 1)[1])
                            cur_pos = layer_pos_by_idx.get(l_idx, -1)
                            pf_fut = prefetched_layers.pop(l_idx, None)
                            if pf_fut is not None:
                                layer_lin, layer_dir = pf_fut.result()
                            else:
                                layer_lin, layer_dir = _prepare_layer_tensors(l_idx, include_3d_experts=True)
                            if cur_pos >= 0:
                                _top_up_prefetch(cur_pos)
                            # Group same-prefix Qwen4 HC (down, up) MIVFP4 tasks into
                            # single coupled work units (zero races, zero rewrite waste).
                            hc_by_prefix: dict[tuple[str, str], list[dict[str, Any]]] = {}
                            for task in g_tasks:
                                hp = _hc_pair_key_for_task(task)
                                if hp is not None:
                                    hc_by_prefix.setdefault((str(task["target_artifact"]), hp), []).append(task)
                            coupled_hc_ids = {
                                (str(t["target_artifact"]), int(t["object_id"]))
                                for grp in hc_by_prefix.values()
                                if len(grp) >= 2
                                for t in grp
                            }
                            emitted_hc_prefixes: set[tuple[str, str]] = set()
                            work_units: list[tuple[int, bool, Any, Any]] = []
                            for task in g_tasks:
                                name = task["name"]
                                art_oid = (str(task["target_artifact"]), int(task["object_id"]))
                                if art_oid in coupled_hc_ids:
                                    hp = _hc_pair_key_for_task(task)
                                    assert hp is not None
                                    hk = (str(task["target_artifact"]), hp)
                                    if hk not in emitted_hc_prefixes:
                                        emitted_hc_prefixes.add(hk)
                                        grp = hc_by_prefix[hk]
                                        grp_arrs = [layer_lin.pop(t["name"]) for t in grp]
                                        work_units.append(
                                            (
                                                sum(int(t["object_bytes"]) for t in grp),
                                                True,
                                                grp,
                                                grp_arrs,
                                            )
                                        )
                                elif task["item_kind"] == "direct":
                                    if task["format_id"] == "direct_i64_v1":
                                        arr = _int64_metadata(source, name)
                                    elif direct_specs[name].get("unit_scale"):
                                        arr = np.ones(1, np.float32)
                                    else:
                                        arr = (
                                            layer_dir.get(name)
                                            if name in layer_dir
                                            else _load_tensor_f32(source, name)
                                        )
                                    _emit_guarded(task, arr)
                                    del arr
                                elif task.get("colocated_with") is not None:
                                    _emit_guarded(task, None)
                                elif task.get("colocated_up_name") is not None:
                                    up_name = str(task["colocated_up_name"])
                                    work_units.append(
                                        (
                                            int(task["object_bytes"]),
                                            False,
                                            task,
                                            (layer_lin.pop(name), layer_lin.pop(up_name)),
                                        )
                                    )
                                else:
                                    work_units.append(
                                        (int(task["object_bytes"]), False, task, layer_lin.pop(name))
                                    )
                            # Launch largest objects (3D MoE experts) first to saturate multi-slot Metal GPU
                            work_units.sort(key=lambda item: item[0], reverse=True)
                            if layer_pool is not None and len(work_units) > 1:
                                futs = [
                                    layer_pool.submit(
                                        _emit_hc_pair_guarded if is_hc_pair else _emit_guarded,
                                        t_i,
                                        a_i,
                                    )
                                    for _, is_hc_pair, t_i, a_i in work_units
                                ]
                                for f_i in futs:
                                    f_i.result()
                            else:
                                for _, is_hc_pair, t_i, a_i in work_units:
                                    if is_hc_pair:
                                        _emit_hc_pair_guarded(t_i, a_i)
                                    else:
                                        _emit_guarded(t_i, a_i)
                            del work_units, layer_lin, layer_dir
                            # Release completed layer activations immediately
                            _release_layer_acts(l_idx)
                            gc.collect()

                        elif g_key == "mtp":
                            mtp_lin: dict[str, np.ndarray] = {}
                            mtp_dir: dict[str, np.ndarray] = {}
                            for task in g_tasks:
                                name = task["name"]
                                if task["item_kind"] == "direct":
                                    mtp_dir[name] = _load_tensor_f32(source, name)
                                else:
                                    mtp_lin[name] = _load_linear_raw_f32(name)

                            # P2 SpinQuant + MTP Exactness:
                            # Keep ALL MTP weights (pre_fc_norm_embedding, pre_fc_norm_hidden,
                            # fc, layers.0.*, mtp.norm) 100% unrotated in their exact original
                            # per-channel coordinates (NO scalar collapse of mtp.norm.weight!).
                            # At runtime, MtpForward uses the shared SpinQuantR1Cache
                            # (`emb_unrot_w`, `norm.final`, `head_rot_w`) to cross the rotated
                            # target backbone boundary with 100% algebraic exactness for both
                            # k=0 (cond_mode=0/1) and k=1..3 (cond_mode=2 chaining).

                            mtp_hc_by_prefix: dict[tuple[str, str], list[dict[str, Any]]] = {}
                            for task in g_tasks:
                                hp = _hc_pair_key_for_task(task)
                                if hp is not None:
                                    mtp_hc_by_prefix.setdefault((str(task["target_artifact"]), hp), []).append(task)
                            mtp_coupled_hc_ids = {
                                (str(t["target_artifact"]), int(t["object_id"]))
                                for grp in mtp_hc_by_prefix.values()
                                if len(grp) >= 2
                                for t in grp
                            }
                            mtp_emitted_hc: set[tuple[str, str]] = set()
                            for task in g_tasks:
                                name = task["name"]
                                art_oid = (str(task["target_artifact"]), int(task["object_id"]))
                                if art_oid in mtp_coupled_hc_ids:
                                    hp = _hc_pair_key_for_task(task)
                                    assert hp is not None
                                    hk = (str(task["target_artifact"]), hp)
                                    if hk not in mtp_emitted_hc:
                                        mtp_emitted_hc.add(hk)
                                        grp = mtp_hc_by_prefix[hk]
                                        grp_arrs = [mtp_lin.pop(t["name"]) for t in grp]
                                        _emit_hc_pair_guarded(grp, grp_arrs)
                                        del grp_arrs
                                elif task["item_kind"] == "direct":
                                    arr = mtp_dir.pop(name)
                                    _emit_guarded(task, arr)
                                    del arr
                                elif task.get("colocated_with") is not None:
                                    _emit_guarded(task, None)
                                elif task.get("colocated_up_name") is not None:
                                    up_name = str(task["colocated_up_name"])
                                    pair_arr = (mtp_lin.pop(name), mtp_lin.pop(up_name))
                                    _emit_guarded(task, pair_arr)
                                    del pair_arr
                                else:
                                    arr = mtp_lin.pop(name)
                                    _emit_guarded(task, arr)
                                    del arr
                            del mtp_lin, mtp_dir
                            gc.collect()

                        else:
                            # "global" (embed_tokens, lm_head, hyper_connection_mixer, model.norm.weight, etc.)
                            # Couple final hyper_connection_mixer (down, up) as one pair while keeping
                            # large global tensors (embed_tokens, lm_head) strictly one at a time.
                            glob_hc_by_prefix: dict[tuple[str, str], list[dict[str, Any]]] = {}
                            for task in g_tasks:
                                hp = _hc_pair_key_for_task(task)
                                if hp is not None:
                                    glob_hc_by_prefix.setdefault((str(task["target_artifact"]), hp), []).append(task)
                            glob_coupled_hc_ids = {
                                (str(t["target_artifact"]), int(t["object_id"]))
                                for grp in glob_hc_by_prefix.values()
                                if len(grp) >= 2
                                for t in grp
                            }
                            glob_emitted_hc: set[tuple[str, str]] = set()
                            for task in g_tasks:
                                name = task["name"]
                                art_oid = (str(task["target_artifact"]), int(task["object_id"]))
                                if art_oid in glob_coupled_hc_ids:
                                    hp = _hc_pair_key_for_task(task)
                                    assert hp is not None
                                    hk = (str(task["target_artifact"]), hp)
                                    if hk not in glob_emitted_hc:
                                        glob_emitted_hc.add(hk)
                                        grp = glob_hc_by_prefix[hk]
                                        grp_arrs = [_load_linear_raw_f32(t["name"]) for t in grp]
                                        _emit_hc_mivfp4_pair(grp, grp_arrs, in_guard_slot=False)
                                        del grp_arrs
                                    continue
                                if task["item_kind"] == "direct":
                                    if r1_f32 is not None and name == (prefix + "norm.weight"):
                                        arr = np.full(h, unit_norm_stored, dtype=np.float32)
                                    elif direct_specs[name].get("is_embed"):
                                        arr = _load_tensor_f32(
                                            source,
                                            name,
                                            scale_inv_name=name[: -len(".weight")] + ".weight_scale_inv",
                                            scale_name=name[: -len(".weight")] + ".weight_scale",
                                        )
                                        if r1_f32 is not None and not ma._is_mtp_object_name(name) and arr.shape[-1] == h:
                                            arr = np.ascontiguousarray(arr @ r1_f32, dtype=np.float32)
                                    else:
                                        arr = _load_tensor_f32(source, name)
                                else:
                                    arr = _load_linear_raw_f32(name)
                                    if r1_f32 is not None and name in ("lm_head", prefix + "lm_head"):
                                        if final_gamma is not None:
                                            arr = arr * final_gamma[None, :]
                                        arr = np.ascontiguousarray(arr @ r1_f32, dtype=np.float32)
                                _emit_task(task, arr, in_guard_slot=False)
                                del arr
                            gc.collect()

                        if use_resume_staging:
                            for art_s in {str(t["target_artifact"]) for t in g_tasks}:
                                os.fsync(payload_fds[art_s])
                            grp_records: dict[str, dict[str, Any]] = {}
                            grp_bindings: dict[str, dict[str, Any]] = {}
                            grp_fallbacks: dict[str, dict[str, int]] = {}
                            for t_i in g_tasks:
                                art_s = str(t_i["target_artifact"])
                                oid_i = int(t_i["object_id"])
                                oid_s = str(oid_i)
                                grp_records.setdefault(art_s, {})[oid_s] = records_by_art[art_s][oid_i]
                                if oid_i in bindings_by_art[art_s]:
                                    grp_bindings.setdefault(art_s, {})[oid_s] = bindings_by_art[art_s][oid_i]
                                if oid_i in fallback_src_offsets_by_art[art_s]:
                                    grp_fallbacks.setdefault(art_s, {})[oid_s] = int(
                                        fallback_src_offsets_by_art[art_s][oid_i]
                                    )
                            awq_keys_g: dict[str, str] = {}
                            gdn_keys_g: dict[str, str] = {}
                            has_scales_npz = False
                            if g_key.startswith("layer."):
                                l_idx_done = int(g_key.split(".", 1)[1])
                                lp_done = f"{prefix}layers.{l_idx_done}."
                                sc_arrays: dict[str, np.ndarray] = {}
                                for sc_i, (k_aw, arr_aw) in enumerate(
                                    sorted(
                                        (k, v)
                                        for k, v in layer_awq_scales.items()
                                        if k.startswith(lp_done)
                                    )
                                ):
                                    ak = f"awq_{sc_i}"
                                    sc_arrays[ak] = np.ascontiguousarray(arr_aw, dtype=np.float32)
                                    awq_keys_g[ak] = str(k_aw)
                                for sc_i, (k_gd, arr_gd) in enumerate(
                                    sorted(
                                        (k, v)
                                        for k, v in layer_gdn_scales.items()
                                        if k.startswith(lp_done)
                                    )
                                ):
                                    ak = f"gdn_{sc_i}"
                                    sc_arrays[ak] = np.ascontiguousarray(arr_gd, dtype=np.float32)
                                    gdn_keys_g[ak] = str(k_gd)
                                if sc_arrays:
                                    _atomic_savez(resume_groups_dir / f"{g_key}.scales.npz", sc_arrays)
                                    has_scales_npz = True
                            _atomic_write_json(
                                resume_groups_dir / f"{g_key}.done.json",
                                {
                                    "plan_signature": plan_signature,
                                    "group_key": g_key,
                                    "records": grp_records,
                                    "bindings": grp_bindings,
                                    "fallback_src_offsets": grp_fallbacks,
                                    "sse_by_art": {
                                        k: float(total_sse_by_art[k]) - sse_before[k]
                                        for k in total_sse_by_art
                                    },
                                    "sig_sq_by_art": {
                                        k: float(total_sig_sq_by_art[k]) - sig_sq_before[k]
                                        for k in total_sig_sq_by_art
                                    },
                                    "fwht64_delta": int(fwht64_count) - fwht64_before,
                                    "hc_quantized_mivfp4_delta": int(hc_quantized_mivfp4_count)
                                    - hc_quant_before,
                                    "done_linear_delta": int(done_linear) - done_linear_before,
                                    "hc_snr_fallbacks": list(hc_snr_fallbacks[hc_fb_len_before:]),
                                    "q8_modules_added": sorted(q8_modules - q8_before),
                                    "has_scales_npz": has_scales_npz,
                                    "awq_keys": awq_keys_g,
                                    "gdn_keys": gdn_keys_g,
                                },
                            )
                        completed_groups.append(g_key)
                        peak_rss_bytes = max(
                            peak_rss_bytes, _check_rss_guardrail(rss_limit_gib, f"after_{g_key}")
                        )
                        if (
                            stop_after_layer is not None
                            and g_key.startswith("layer.")
                            and int(g_key.split(".", 1)[1]) >= int(stop_after_layer)
                        ):
                            stopped_early = True
                            break
                finally:
                    if layer_pool is not None:
                        layer_pool.shutdown(wait=True)
                    if prefetch_pool is not None:
                        prefetch_pool.shutdown(wait=True, cancel_futures=True)
                    prefetched_layers.clear()

                resource_telemetry = guard.telemetry_dict()

            if stopped_early:
                for fd_a in list(payload_fds.values()):
                    os.fsync(fd_a)
                    os.close(fd_a)
                payload_fds.clear()
                return {
                    "schema": "omlx-m5-mivfp4-quantization-report-v1",
                    "status": "stopped_after_layer",
                    "stop_after_layer": int(stop_after_layer),
                    "resume_dir": str(resume_dir),
                    "plan_signature": plan_signature,
                    "completed_groups": list(completed_groups),
                    "resumed_groups": list(resumed_groups),
                    "peak_rss_bytes": int(peak_rss_bytes),
                    "peak_rss_gib": round(peak_rss_bytes / float(1 << 30), 4),
                    "elapsed_seconds": round(time.monotonic() - t0, 4),
                    "resource_telemetry": resource_telemetry,
                }

            # Persist rotation / AWQ basis alongside model.miv
            basis_info = _write_rotation_basis_safetensors(
                art_out.parent / "miv_rotation_basis.safetensors",
                h=h,
                num_layers=num_layers,
                norm_off=norm_off,
                r1_f32=r1_f32,
                r2_by_layer=r2_by_layer,
                in_gammas=in_gammas,
                post_gammas=post_gammas,
                final_gamma=final_gamma,
                layer_awq_scales=layer_awq_scales,
                layer_gdn_scales=layer_gdn_scales,
                coupled_pad_map=coupled_pad_map,
                linear_specs=linear_specs,
            )
            basis_file_name: str | None = None
            basis_sha256: str | None = None
            if basis_info is not None:
                basis_path, basis_sha256 = basis_info
                basis_file_name = basis_path.name

            if progress_cb is not None:
                progress_cb("saving", 95.0, "Finalizing .miv v2.1 container(s)...", None)

            magic, schema_id, converter_name = ma._branding_for_write(ma.VERSION_V2)
            base_model_meta = _build_base_model_meta(
                source,
                source_plan,
                source_repo=source_repo,
                tier=tier,
                direct_specs=direct_specs,
                linear_specs=linear_specs,
                active_set=active_set,
            )

            artifact_results: dict[str, dict[str, Any]] = {}
            all_emitted_records: list[dict[str, Any]] = []
            for art in ("model", "mtp", "engram"):
                if art not in payload_bytes_by_art:
                    continue
                rec_map = records_by_art[art]
                bind_map = bindings_by_art[art]
                n_art = oids_by_art[art]
                art_records = [rec_map[i] for i in range(n_art)]
                art_bindings = [bind_map[i] for i in range(n_art) if i in bind_map]
                all_emitted_records.extend(art_records)
                if hc_mivfp4_fwht64:
                    _validate_qwen4_hc_fast_kernel_contract(
                        art_records, nax_pretile=nax_pretile
                    )

                art_payload_bytes = payload_bytes_by_art[art]
                art_fb = fallback_src_offsets_by_art[art]
                art_src_offsets: dict[int, int] | None = None
                if art_fb:
                    art_src_offsets = {}
                    dst_cursor = 0
                    for rec in art_records:
                        rid = int(rec["id"])
                        src_off = art_fb.get(rid, int(rec["object_offset"]))
                        art_src_offsets[rid] = src_off
                        dst_cursor = ma.align_up(dst_cursor, ma.OBJECT_ALIGNMENT)
                        delta = dst_cursor - int(rec["object_offset"])
                        rec["object_offset"] = dst_cursor
                        for pl in rec["planes"]:
                            pl["offset"] = int(pl["offset"]) + delta
                        dst_cursor += int(rec["object_bytes"])
                    art_payload_bytes = dst_cursor

                fd_a = payload_fds.pop(art)
                os.fsync(fd_a)
                os.close(fd_a)

                flags, format_features = ma._compute_v2_flags_and_features(
                    art_records, fwht64_o_proj=fwht64_o_proj
                )
                format_features["mivfp4_tier"] = tier
                format_features["mtp_output_mode"] = mtp_output_mode
                format_features["ple_output_mode"] = ple_output_mode
                if art == "model":
                    format_features["spinquant_r1"] = bool(r1_f32 is not None)
                    if r1_f32 is not None and "mtp" in tasks_by_group:
                        format_features["spinquant_mtp_unrotated"] = True
                    format_features["spinquant_r2_layers"] = len(r2_by_layer)
                    format_features["w4a8_macaq_closed_loop"] = bool(closed_loop)
                    format_features["expert_closed_loop"] = bool(use_expert_closed_loop)
                    format_features["awq_smoothing"] = bool(
                        closed_loop and (len(layer_awq_scales) > 0 or len(layer_gdn_scales) > 0)
                    )
                    if coupled_pad_map:
                        format_features["coupled_ffn_padded_modules"] = len(coupled_pad_map)
                    if hc_mivfp4_fwht64 and hc_quantized_mivfp4_count > 0:
                        format_features["qwen4_hc_quant"] = hc_quant_mode
                    if basis_file_name is not None and basis_sha256 is not None:
                        format_features["rotation_basis_file"] = basis_file_name
                        format_features["rotation_basis_sha256"] = basis_sha256
                else:
                    format_features["companion_role"] = art
                    if art == "mtp":
                        format_features["w4a8_macaq_closed_loop"] = bool(closed_loop)

                art_model_meta = dict(base_model_meta)
                if art != "model":
                    art_model_meta["companion_role"] = art

                art_manifest: dict[str, Any] = {
                    "schema": schema_id,
                    "container_version": ma.VERSION_V2,
                    "model": art_model_meta,
                    "converter": {
                        "name": converter_name,
                        "version": ma.VERSION_V2,
                        "endianness": "little",
                    },
                    "format_registry": ma._format_registry_for_objects(art_records),
                    "format_features": format_features,
                    "objects": art_records,
                    "views": [],
                    "bindings": art_bindings,
                    "payload_bytes": art_payload_bytes,
                }
                art_path = artifact_out_paths[art]
                a_sha, m_crc, m_sha = ma._write_artifact_container(
                    art_path,
                    art_manifest,
                    payload_names[art],
                    artifact_version=ma.VERSION_V2,
                    flags=flags,
                    magic=magic,
                    object_src_offsets=art_src_offsets,
                )
                artifact_results[art] = {
                    "path": art_path,
                    "bytes": art_path.stat().st_size,
                    "sha256": a_sha,
                    "manifest_crc32": f"{m_crc:08x}",
                    "manifest_sha256": m_sha,
                    "records": art_records,
                }

            model_res = artifact_results["model"]
            object_records = model_res["records"]
            art_sha = model_res["sha256"]
            manifest_crc_str = model_res["manifest_crc32"]
            manifest_sha = model_res["manifest_sha256"]

            # Count the logical shapes that went into model.miv (when engram.miv is split out,
            # model.miv bpw excludes external SSD shards; when embedded, includes everything).
            quantized = [obj for obj in object_records if not obj["format"].startswith("direct_")]
            quant_bytes = sum(obj["object_bytes"] for obj in quantized)
            logical_weights = sum(ma.product(obj["shape"]) for obj in quantized)
            eff_bpw = 8.0 * quant_bytes / logical_weights if logical_weights else 0.0
            total_sse = sum(total_sse_by_art.values())
            total_sig_sq = sum(total_sig_sq_by_art.values())
            sqnr_db = (
                10.0 * math.log10(total_sig_sq / total_sse)
                if total_sse > 0.0 and total_sig_sq > 0.0
                else float("inf")
            )

            dflash_report: dict[str, Any] | None = None
            if dflash2_dir is not None:
                df_out = (
                    Path(dflash2_output).expanduser().resolve()
                    if dflash2_output is not None
                    else (
                        (out_target.parent / f"{out_target.name}-dflash2" / "model.miv")
                        if emit_model_dir
                        else art_out.with_name(art_out.stem + "-dflash2.miv")
                    )
                )
                df_out.parent.mkdir(parents=True, exist_ok=True)
                dflash_report = rotate_companion_dflash2_checkpoint(
                    dflash2_dir,
                    df_out,
                    r1_f32,
                    source_repo=f"{source_repo}-dflash2",
                    rotate_embed_tokens=dflash2_rotate_embed,
                    dflash2_quant=dflash2_quant,
                    nax_pretile=nax_pretile,
                    jobs=jobs,
                    resource_profile=resource_profile,
                    memory_budget_gib=memory_budget_gib,
                )

            if emit_model_dir:
                _populate_miv_model_directory(
                    src_dir,
                    out_target,
                    tier_label=tier,
                    effective_bpw=eff_bpw,
                    untie_embeddings=bool(
                        r1_f32 is not None and bool(text_cfg.get("tie_word_embeddings"))
                    ),
                    mtp_artifact="mtp.miv" if "mtp" in artifact_results else None,
                    engram_artifact="engram.miv" if "engram" in artifact_results else None,
                )

            report: dict[str, Any] = {
                "schema": "omlx-m5-mivfp4-quantization-report-v1",
                "artifact": str(art_out),
                "output_path": str(out_target),
                "tier": tier,
                "closed_loop": bool(closed_loop),
                "expert_closed_loop": bool(use_expert_closed_loop),
                "mtp_output_mode": mtp_output_mode,
                "ple_output_mode": ple_output_mode,
                "streaming_mode": "two_pass_layerwise",
                "artifact_bytes": model_res["bytes"],
                "artifact_sha256": art_sha,
                "manifest_crc32": manifest_crc_str,
                "manifest_sha256": manifest_sha,
                "effective_bpw": round(eff_bpw, 4),
                "quantized_logical_weights": logical_weights,
                "quantized_storage_bytes": quant_bytes,
                "aggregate_sqnr_db": None if math.isinf(sqnr_db) else round(sqnr_db, 3),
                "q8_promoted_modules": sorted(q8_modules),
                "pretiled_objects": pretiled_count,
                "fwht64_rotated_objects": fwht64_count,
                "colocated_moe_pairs": len(coloc_gate_to_up),
                "hc_snr_fallbacks": sorted(hc_snr_fallbacks, key=lambda e: str(e["name"])),
                "format_counts": dict(sorted(Counter(str(r["format"]) for r in all_emitted_records).items())),
                "layout_counts": dict(sorted(Counter(str(r["layout"]) for r in all_emitted_records).items())),
                "spinquant": spinquant_stats,
                "rotation_basis_file": basis_file_name,
                "rotation_basis_sha256": basis_sha256,
                "companion_dflash2": dflash_report,
                "elapsed_seconds": round(time.monotonic() - t0, 4),
                "hardware_profile": host_plan.to_dict(),
                "resource_telemetry": resource_telemetry,
                "peak_rss_bytes": int(peak_rss_bytes),
                "peak_rss_gib": round(peak_rss_bytes / float(1 << 30), 4),
            }
            if resume:
                report["resumed_groups"] = sorted(resumed_groups)
            if "mtp" in artifact_results:
                report["mtp_artifact"] = str(artifact_results["mtp"]["path"])
                report["mtp_artifact_bytes"] = artifact_results["mtp"]["bytes"]
                report["mtp_artifact_sha256"] = artifact_results["mtp"]["sha256"]
            if "engram" in artifact_results:
                report["engram_artifact"] = str(artifact_results["engram"]["path"])
                report["engram_artifact_bytes"] = artifact_results["engram"]["bytes"]
                report["engram_artifact_sha256"] = artifact_results["engram"]["sha256"]
            if metal_fitter is not None:
                report["metal_gaussian_fit"] = {
                    "slots": int(metal_fitter.slot_count),
                    "fitted_weights": metal_fitter.fitted_weights,
                    "reference_checked_groups": metal_fitter.checked_groups,
                    "reference_fallbacks": metal_fitter.reference_fallbacks,
                }
            ma._conversion_report_path(art_out).write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            if use_resume_staging:
                shutil.rmtree(resume_dir, ignore_errors=True)
            if progress_cb is not None:
                progress_cb("saving", 100.0, "Completed MIVFP4 quantization", None)
            return report
        finally:
            for fd_rem in payload_fds.values():
                try:
                    os.close(fd_rem)
                except OSError:
                    pass
            if not use_resume_staging:
                for p_name in payload_names.values():
                    if os.path.exists(p_name):
                        os.unlink(p_name)
    finally:
        if metal_fitter is not None:
            metal_fitter.close()
        if cal_source is not None:
            cal_source.close()
        source.close()


def _populate_miv_model_directory(
    src_dir: Path,
    out_dir: Path,
    *,
    tier_label: str,
    effective_bpw: float,
    untie_embeddings: bool = False,
    mtp_artifact: str | None = None,
    engram_artifact: str | None = None,
) -> None:
    """Populate `config.json`, tokenizer assets, and `model_pack.json` so MIV.app & oMLX auto-discover `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    if untie_embeddings:
        cfg["tie_word_embeddings"] = False
        if isinstance(cfg.get("text_config"), dict):
            cfg["text_config"]["tie_word_embeddings"] = False
    cfg.pop("quantization_config", None)
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"].pop("quantization_config", None)
    cfg["quantization"] = {
        "bits": 4,
        "group_size": 64,
        "mode": tier_label,
        "effective_bpw": round(effective_bpw, 2),
    }
    (out_dir / "config.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    compat_dir = src_dir / "tokenizer-compat"
    for fname in _TOKENIZER_SIDE_FILES:
        s_file = src_dir / fname
        if not s_file.is_file() and compat_dir.is_dir():
            s_file = compat_dir / fname
        if s_file.is_file():
            shutil.copy2(s_file, out_dir / fname)
    pack_meta = {
        "schema": "ninfer-metal-model-pack-v1",
        "provider_id": "io.ninfer.metal",
        "engine_id": "m5rt",
        "artifact": "model.miv",
        "quant_format": tier_label,
        "effective_bpw": round(effective_bpw, 2),
    }
    if mtp_artifact is not None:
        pack_meta["mtp_artifact"] = mtp_artifact
    if engram_artifact is not None:
        pack_meta["engram_artifact"] = engram_artifact
    (out_dir / "model_pack.json").write_text(
        json.dumps(pack_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MIVFP4 / MIVFP4e streaming 5-stage SpinQuant + AWQ + FWHT-64 + GPTQ + Simulated-A8 MACaQ encoder"
    )
    p.add_argument("--source", type=Path, required=True, help="Source model directory (BF16/FP16/FP8/NVFP4/MXFP4)")
    p.add_argument(
        "--output",
        "--output-dir",
        dest="output",
        type=Path,
        default=None,
        help="Output .miv file or model directory (required unless --dry-run is set)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Zero-weight (<50 ms) header-only preflight: validate Pass 0/1/2 slot bindings & object layouts and print JSON plan",
    )
    p.add_argument("--source-repo", default="local/mivfp4")
    p.add_argument("--tier", choices=("mivfp4e", "mivfp4", "transcode"), default="mivfp4e")
    p.add_argument("--closed-loop", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--expert-closed-loop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply activation-aware H + block-64 LDLQ + Simulated-A8 scale refit to 3D routed MoE experts (default: True)",
    )
    p.add_argument("--target-bpw", type=float, default=4.52)
    p.add_argument(
        "--preserve-mtp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Preserve ModelComponent::mtp weights (default: auto-preserve when present in checkpoint)",
    )
    p.add_argument(
        "--mtp-output-mode",
        choices=("separate", "embedded", "none"),
        default="separate",
        help="Where to emit ModelComponent::mtp tensors: separate mtp.miv, embedded in model.miv, or none (default: separate)",
    )
    p.add_argument(
        "--ple-output-mode",
        choices=("separate", "embedded"),
        default="separate",
        help="Where to emit Qwen4 PLE shard table: separate engram.miv or embedded in model.miv (default: separate)",
    )
    p.add_argument(
        "--ple-layout",
        choices=("auto", "row_interleaved", "split3"),
        default="auto",
        help="PLE table container layout: row_interleaved (1-IOPS single-plane, default for model dirs) or split3 (legacy 3-plane)",
    )
    p.add_argument(
        "--ple-format",
        choices=("q4", "q6", "fp8"),
        default="q4",
        help="PLE shard storage format: q4 (oq_affine_q4_g32_bf16_row_v1), q6, or fp8 (default: q4)",
    )
    p.add_argument(
        "--engram-only",
        action="store_true",
        help="Skip 180B trunk calibration/quantization and stream-export companion engram artifact from raw checkpoint",
    )
    p.add_argument(
        "--engram-output",
        type=Path,
        default=None,
        help="Output .miv path (or directory) for --engram-only (defaults to --output / --output-dir)",
    )
    p.add_argument(
        "--strip-non-text",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Strip non-text (vision/projector/audio) weights instead of preserving them as ModelComponent::vision (default: False)",
    )
    p.add_argument("--sensitivity-model", type=Path, default=None)
    p.add_argument("--dflash2-dir", type=Path, default=None)
    p.add_argument("--dflash2-output", type=Path, default=None)
    p.add_argument("--dflash2-rotate-embed", action="store_true")
    p.add_argument(
        "--dflash2-quant",
        choices=ma._DFLASH2_QUANT_CHOICES,
        default="bf16",
        help="DFlash2 quantization tier: bf16, q8, or mivfp4 (default: bf16)",
    )
    p.add_argument(
        "--rotation-basis",
        type=Path,
        default=None,
        help="optional SpinQuant miv_rotation_basis.safetensors (or target model dir) for standalone DFlash2 conversion",
    )
    p.add_argument(
        "--target-model-dir",
        "--target-model",
        dest="target_model_dir",
        type=Path,
        default=None,
        help="optional target model directory for standalone DFlash2 compatibility validation and automatic SpinQuant R_1 basis resolution",
    )
    p.add_argument(
        "--fwht64",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Offline FWHT-64 pre-rotation (default: True for BF16/FP8 quantization, False for MXFP4/NVFP4 transcode)",
    )
    p.add_argument("--fwht64-o-proj", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fwht64-gdn-out", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--quantize-qwen4-hc",
        choices=QWEN4_HC_QUANT_MODES,
        default="auto",
        help="Qwen4 hyper-connection down/up quantization mode: auto (default: mivfp4_fwht64 for qwen4_exp), q8, or mivfp4_fwht64 (keeps block_inject_weight in Q8)",
    )
    p.add_argument(
        "--keep-mtp-hc-q8",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep mtp.* hyper-connection down/up matrices in Q8 while quantizing trunk HC (default: True)",
    )
    p.add_argument(
        "--hc-snr-fallback-db",
        type=float,
        default=18.0,
        help="Per-matrix SQNR threshold in dB below which Qwen4 HC MIVFP4+FWHT-64 falls back to Q8 (default: 18.0)",
    )
    p.add_argument(
        "--colocate-moe-gate-up",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Single-pass co-location of routed MoE (gate_proj, up_proj) into mivfp4_expert_gate_up_colocated_g64_v1 (default: auto True for qwen4_exp with --nax-pretile)",
    )
    p.add_argument("--nax-pretile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--calibration-samples", type=int, default=12)
    p.add_argument("--calibration-seq-len", type=int, default=96)
    p.add_argument("--spinquant-steps", type=int, default=18)
    p.add_argument(
        "--metal-encoder-dir",
        type=Path,
        default=None,
        help="Optional directory built by encoder/metal/build.sh for the weight-only Gaussian fit",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Parallel worker count override (default: auto-sized from host hardware profile)",
    )
    p.add_argument(
        "--resource-profile",
        choices=ma._hs.RESOURCE_PROFILES,
        default="auto",
        help="Host resource utilization tier: auto | eco | balanced | max (default: auto)",
    )
    p.add_argument(
        "--memory-budget-gib",
        type=float,
        default=None,
        help="Optional memory budget override in GiB for adaptive windowing, prefetch, and concurrency",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted encode from .mivfp4_resume staged checkpoints",
    )
    p.add_argument(
        "--stop-after-layer",
        type=int,
        default=None,
        help="Stop cleanly after committing layer index N into .mivfp4_resume (testing/checkpoint hook)",
    )
    p.add_argument(
        "--rss-limit-gib",
        type=float,
        default=None,
        help="Optional hard peak RSS guardrail in GiB (raises MemoryError if exceeded)",
    )
    p.add_argument("--force-requant-mivfp4", action="store_true", help=argparse.SUPPRESS)
    return p


def main() -> None:
    parser = _build_cli_parser()
    args = parser.parse_args()
    jobs_arg = int(args.jobs) if args.jobs is not None else None
    eff_cli_mtp_mode = "none" if args.preserve_mtp is False else str(args.mtp_output_mode)

    def _stderr_progress(stage: str, pct: float, message: str, _extra: dict[str, Any] | None) -> None:
        print(f"[{pct:5.1f}%] [{stage}] {message}", file=sys.stderr, flush=True)

    if args.engram_only:
        if args.dry_run:
            eff_lay, eff_fmt, fmt_id, lay_id = _resolve_ple_storage_spec(
                str(args.ple_layout), str(args.ple_format), emit_model_dir=True
            )
            src_dir = Path(args.source).expanduser().resolve()
            src_check = ma.SafeTensorSource(src_dir, None)
            try:
                _canonicalize_qwen4_source(src_check)
                sp = ma.resolve_source_plan(
                    src_check.config,
                    src_check.tensors,
                    strip_non_text=bool(args.strip_non_text),
                    preserve_mtp=(False if eff_cli_mtp_mode == "none" else args.preserve_mtp),
                ).require_valid()
                shard_count = sum(
                    1 for m in sp.linear_modules.values() if m.get("use") == "qwen4_ple_ngram"
                )
            finally:
                src_check.close()
            print(
                json.dumps(
                    {
                        "schema": "miv-engram-dry-run-v1",
                        "source_dir": str(src_dir),
                        "engram_only": True,
                        "ple_layout": eff_lay,
                        "ple_format": eff_fmt,
                        "ple_format_id": fmt_id,
                        "ple_layout_id": lay_id,
                        "shard_count": shard_count,
                        "valid": shard_count > 0,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return
        engram_target = args.engram_output if args.engram_output is not None else args.output
        if engram_target is None:
            parser.error("--engram-only requires --engram-output PATH or --output PATH")
        rep = export_engram_artifact(
            args.source,
            engram_target,
            args.source_repo,
            tier=args.tier,
            mtp_output_mode=eff_cli_mtp_mode,
            ple_layout=str(args.ple_layout),
            ple_format=str(args.ple_format),
            preserve_mtp=args.preserve_mtp,
            strip_non_text=bool(args.strip_non_text),
            fwht64_o_proj=bool(args.fwht64_o_proj),
            jobs=jobs_arg,
            resource_profile=str(args.resource_profile),
            memory_budget_gib=args.memory_budget_gib,
            progress_cb=_stderr_progress,
            rss_limit_gib=args.rss_limit_gib,
        )
        print(json.dumps(rep, indent=2, sort_keys=True))
        return

    if args.dry_run:
        plan = plan_mivfp4_encode(
            args.source,
            tier=args.tier,
            closed_loop=bool(args.closed_loop),
            expert_closed_loop=bool(args.expert_closed_loop),
            mtp_output_mode=eff_cli_mtp_mode,
            ple_output_mode=str(args.ple_output_mode),
            ple_layout=str(args.ple_layout),
            ple_format=str(args.ple_format),
            target_bpw=float(args.target_bpw),
            preserve_mtp=args.preserve_mtp,
            strip_non_text=bool(args.strip_non_text),
            sensitivity_model_path=args.sensitivity_model,
            dflash2_dir=args.dflash2_dir,
            dflash2_quant=str(args.dflash2_quant),
            fwht64=args.fwht64,
            fwht64_o_proj=bool(args.fwht64_o_proj),
            fwht64_gdn_out=bool(args.fwht64_gdn_out),
            quantize_qwen4_hc=str(args.quantize_qwen4_hc),
            keep_mtp_hc_q8=bool(args.keep_mtp_hc_q8),
            hc_snr_fallback_db=float(args.hc_snr_fallback_db),
            colocate_moe_gate_up=args.colocate_moe_gate_up,
            nax_pretile=bool(args.nax_pretile),
            force_requant_mivfp4=bool(args.force_requant_mivfp4),
            metal_encoder_dir=args.metal_encoder_dir,
            jobs=jobs_arg,
            resource_profile=str(args.resource_profile),
            memory_budget_gib=args.memory_budget_gib,
        )
        print(json.dumps(plan, indent=2, sort_keys=True))
        return
    if args.output is None:
        parser.error("--output / --output-dir is required unless --dry-run is specified")

    rep = quantize_to_mivfp4(
        args.source,
        args.output,
        args.source_repo,
        tier=args.tier,
        closed_loop=bool(args.closed_loop),
        expert_closed_loop=bool(args.expert_closed_loop),
        mtp_output_mode=eff_cli_mtp_mode,
        ple_output_mode=str(args.ple_output_mode),
        ple_layout=str(args.ple_layout),
        ple_format=str(args.ple_format),
        target_bpw=float(args.target_bpw),
        preserve_mtp=args.preserve_mtp,
        strip_non_text=bool(args.strip_non_text),
        sensitivity_model_path=args.sensitivity_model,
        dflash2_dir=args.dflash2_dir,
        dflash2_output=args.dflash2_output,
        dflash2_rotate_embed=bool(args.dflash2_rotate_embed),
        dflash2_quant=str(args.dflash2_quant),
        rotation_basis=args.rotation_basis,
        target_model_dir=args.target_model_dir,
        fwht64=args.fwht64,
        fwht64_o_proj=bool(args.fwht64_o_proj),
        fwht64_gdn_out=bool(args.fwht64_gdn_out),
        quantize_qwen4_hc=str(args.quantize_qwen4_hc),
        keep_mtp_hc_q8=bool(args.keep_mtp_hc_q8),
        hc_snr_fallback_db=float(args.hc_snr_fallback_db),
        colocate_moe_gate_up=args.colocate_moe_gate_up,
        nax_pretile=bool(args.nax_pretile),
        calibration_samples=int(args.calibration_samples),
        calibration_seq_len=int(args.calibration_seq_len),
        spinquant_steps=int(args.spinquant_steps),
        force_requant_mivfp4=bool(args.force_requant_mivfp4),
        metal_encoder_dir=args.metal_encoder_dir,
        jobs=jobs_arg,
        resource_profile=str(args.resource_profile),
        memory_budget_gib=args.memory_budget_gib,
        resume=bool(args.resume),
        stop_after_layer=args.stop_after_layer,
        rss_limit_gib=args.rss_limit_gib,
        progress_cb=_stderr_progress,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
