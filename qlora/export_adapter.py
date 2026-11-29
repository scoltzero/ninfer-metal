"""Dual LoRA adapter exporter for `.miv` (`mivfp4` / `mivfp4e`) QLoRA models.

Export Path (a) — Native Hot-Swap (`export_native_miv_adapter`):
  Saves trained `(lora_a, lora_b)` directly in the `.miv` rotated coordinate space with
  `miv_rotation_basis_sha256` stamped into `adapter_config.json`, enabling zero-transform
  instant hot-swap in `miv/` C++ runtime.

Export Path (b) — Unrotated Standard HF PEFT (`export_unrotated_standard_adapter`):
  Applies exact inverse SpinQuant R_1/R_2, absorbed RMSNorm gamma, AWQ smoothing, and Pad64
  transforms from `miv_rotation_basis.safetensors` so the exported adapter drops cleanly onto
  the original unrotated BF16/FP16 HuggingFace / MLX base model.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from .miv_loader import MivArtifactReader, RotationBasis
from .mivfp4_qlora import Mivfp4CausalLM

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    return ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype("<u2")


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray], *, dtype: str = "BF16") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    off = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        if dtype == "BF16":
            raw = _f32_to_bf16_u16(arr).tobytes(order="C")
        elif dtype == "F32":
            raw = arr.astype("<f4").tobytes(order="C")
        else:
            raise ValueError(f"Unsupported safetensors export dtype: {dtype}")
        header[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [off, off + len(raw)],
        }
        chunks.append(raw)
        off += len(raw)
    hdr_b = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    hdr_b += b" " * (-len(hdr_b) % 8)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_b)))
        fh.write(hdr_b)
        for ch in chunks:
            fh.write(ch)


def _peft_module_key(module_name: str) -> str:
    clean = module_name[:-7] if module_name.endswith(".weight") else module_name
    return f"base_model.model.{clean}"


def _extract_trained_factors_f32(model: Mivfp4CausalLM) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return `{module_name: (A_rk_f32, B_nr_f32)}` for every trained LoRA projection."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mod in model.qlora_linear_modules():
        if mod.rank <= 0:
            continue
        a_np = np.array(mod.lora_a.astype(mx.float32), dtype=np.float32)
        b_np = np.array(mod.lora_b.astype(mx.float32), dtype=np.float32)
        out[mod.module_name] = (a_np, b_np)
    return out


def invert_rotated_lora_to_standard(
    factors: dict[str, tuple[np.ndarray, np.ndarray]],
    basis: RotationBasis,
    text_config: dict[str, Any],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Invert SpinQuant R_1/R_2 + absorbed RMSNorm gamma + AWQ + Pad64 on `(A', B')`.

    Exact mathematical inverse of `align_lora_adapter_to_artifact` in `miv/src/lora.cpp`.
    """
    r1 = basis.tensors.get("spinquant.r1")
    r1_f64 = r1.astype(np.float64) if r1 is not None else None
    q_heads = int(text_config.get("num_attention_heads") or 1)
    kv_heads = int(text_config.get("num_key_value_heads") or q_heads)
    h = int(text_config.get("hidden_size") or (r1.shape[0] if r1 is not None else 0))
    head_dim = int(text_config.get("head_dim") or (h // max(1, q_heads)))

    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mod_name, (a_in, b_in) in factors.items():
        a = a_in.astype(np.float64, copy=True)  # [r, K]
        b = b_in.astype(np.float64, copy=True)  # [N, r]
        clean = mod_name[:-7] if mod_name.endswith(".weight") else mod_name
        leaf = clean.split(".")[-1]
        m = _LAYER_IDX_RE.search(clean)
        layer_idx = int(m.group(1)) if m is not None else -1

        # 1) Un-pad Pad64 coupled rows/cols if recorded in basis metadata
        raw_shape = basis.pad64_raw_shapes.get(clean)
        if raw_shape is not None and len(raw_shape) == 2:
            raw_n, raw_k = int(raw_shape[0]), int(raw_shape[1])
            b = b[:raw_n, :]
            a = a[:, :raw_k]

        # 2) Inverse coordinate transforms
        if leaf == "lm_head":
            if r1_f64 is not None:
                a = a @ r1_f64.T
            g_fin = basis.tensors.get("norm.final")
            if g_fin is not None:
                a = a / g_fin.astype(np.float64)[None, :]
        elif layer_idx >= 0 and leaf in (
            "q_proj",
            "k_proj",
            "v_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "q_a_proj",
            "kv_a_proj_with_mqa",
        ):
            if r1_f64 is not None:
                a = a @ r1_f64.T
            g_in = basis.tensors.get(f"norm.layer.{layer_idx}.input_layernorm")
            if g_in is not None:
                a = a / g_in.astype(np.float64)[None, :]
            if leaf == "v_proj":
                r2 = basis.tensors.get(f"spinquant.r2.layer.{layer_idx}")
                if r2 is not None and b.shape[0] == kv_heads * head_dim:
                    r2_f64 = r2.astype(np.float64)
                    # Forward was B' = blkdiag(R2^T) @ B -> Inverse is B = blkdiag(R2) @ B'
                    b_heads = b.reshape(kv_heads, head_dim, -1)
                    b = np.einsum("ij,hjr->hir", r2_f64, b_heads).reshape(b.shape)
        elif layer_idx >= 0 and leaf == "o_proj":
            r2 = basis.tensors.get(f"spinquant.r2.layer.{layer_idx}")
            if r2 is not None and a.shape[1] == q_heads * head_dim:
                r2_f64 = r2.astype(np.float64)
                # Forward was A' = A @ blkdiag(R2) -> Inverse is A = A' @ blkdiag(R2^T)
                a_heads = a.reshape(a.shape[0], q_heads, head_dim)
                a = np.einsum("rhi,ji->rhj", a_heads, r2_f64).reshape(a.shape)
            if r1_f64 is not None:
                # Forward was B' = R1^T @ B -> Inverse is B = R1 @ B'
                b = r1_f64 @ b
        elif layer_idx >= 0 and leaf == "out_proj" and ".linear_attn." in clean:
            s_gdn = basis.tensors.get(f"awq.layer.{layer_idx}.gdn_out")
            if s_gdn is not None and a.shape[1] % len(s_gdn) == 0:
                tiled = np.tile(s_gdn.astype(np.float64), a.shape[1] // len(s_gdn))
                a = a / tiled[None, :]
            if r1_f64 is not None:
                b = r1_f64 @ b
        elif layer_idx >= 0 and leaf in ("gate_proj", "up_proj", "shared_expert_gate"):
            if r1_f64 is not None:
                a = a @ r1_f64.T
            g_post = basis.tensors.get(f"norm.layer.{layer_idx}.post_attention_layernorm")
            if g_post is not None:
                a = a / g_post.astype(np.float64)[None, :]
            if leaf == "up_proj":
                is_shared = (".shared_expert." in clean) or (".shared_experts." in clean)
                awq_k = f"awq.layer.{layer_idx}." + (
                    "moe_shared_mlp_down" if is_shared else "mlp_down"
                )
                s_awq = basis.tensors.get(awq_k)
                if s_awq is not None:
                    lim = min(b.shape[0], len(s_awq))
                    # Forward was B' = diag(1/s) @ B -> Inverse is B = diag(s) @ B'
                    b[:lim, :] *= s_awq[:lim].astype(np.float64)[:, None]
        elif layer_idx >= 0 and leaf == "down_proj":
            is_shared = (".shared_expert." in clean) or (".shared_experts." in clean)
            awq_k = f"awq.layer.{layer_idx}." + (
                "moe_shared_mlp_down" if is_shared else "mlp_down"
            )
            s_awq = basis.tensors.get(awq_k)
            if s_awq is not None:
                lim = min(a.shape[1], len(s_awq))
                # Forward was A' = A @ diag(s) -> Inverse is A = A' @ diag(1/s)
                a[:, :lim] /= s_awq[:lim].astype(np.float64)[None, :]
            if r1_f64 is not None:
                b = r1_f64 @ b

        result[mod_name] = (a.astype(np.float32), b.astype(np.float32))
    return result


def export_native_miv_adapter(
    model: Mivfp4CausalLM,
    reader: MivArtifactReader,
    output_dir: Path | str,
    *,
    dtype: str = "BF16",
) -> Path:
    """Export native rotated QLoRA adapter stamped with `miv_rotation_basis_sha256`."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    factors = _extract_trained_factors_f32(model)
    tensors: dict[str, np.ndarray] = {}
    target_leaves: set[str] = set()
    for mod_name, (a_rk, b_nr) in factors.items():
        pfx = _peft_module_key(mod_name)
        tensors[f"{pfx}.lora_A.weight"] = a_rk
        tensors[f"{pfx}.lora_B.weight"] = b_nr
        clean = mod_name[:-7] if mod_name.endswith(".weight") else mod_name
        target_leaves.add(clean.split(".")[-1])

    _write_safetensors(out / "adapter_model.safetensors", tensors, dtype=dtype)
    cfg: dict[str, Any] = {
        "peft_type": "LORA",
        "r": int(model.rank),
        "lora_alpha": float(model.alpha),
        "target_modules": sorted(target_leaves),
        "bias": "none",
    }
    if reader.rotation_basis_sha256:
        cfg["miv_rotation_basis_sha256"] = reader.rotation_basis_sha256
    (out / "adapter_config.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return out


def export_unrotated_standard_adapter(
    model: Mivfp4CausalLM,
    reader: MivArtifactReader,
    output_dir: Path | str,
    *,
    dtype: str = "BF16",
) -> Path:
    """Export inverse-rotated standard HF PEFT LoRA compatible with unrotated BF16 base models."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    factors = _extract_trained_factors_f32(model)
    basis = reader.load_basis()
    if basis is not None:
        factors = invert_rotated_lora_to_standard(factors, basis, reader.text_config)

    tensors: dict[str, np.ndarray] = {}
    target_leaves: set[str] = set()
    for mod_name, (a_rk, b_nr) in factors.items():
        pfx = _peft_module_key(mod_name)
        tensors[f"{pfx}.lora_A.weight"] = a_rk
        tensors[f"{pfx}.lora_B.weight"] = b_nr
        clean = mod_name[:-7] if mod_name.endswith(".weight") else mod_name
        target_leaves.add(clean.split(".")[-1])

    _write_safetensors(out / "adapter_model.safetensors", tensors, dtype=dtype)
    cfg: dict[str, Any] = {
        "peft_type": "LORA",
        "r": int(model.rank),
        "lora_alpha": float(model.alpha),
        "target_modules": sorted(target_leaves),
        "bias": "none",
    }
    (out / "adapter_config.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return out
