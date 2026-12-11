#!/usr/bin/env python3
"""Phase 0 zero-weight checkpoint probe, one-shot transcode planner & M5 Ultra roofline calculator.

Reuses repository canonical implementations:
  - tools/snapshot_checkpoint_headers.py (zero-weight local & HTTP Range header snapshots)
  - packer/m5_artifact.py (resolve_source_plan, read_artifact, classify_component_name)
  - encoder/m5_mivfp4_quantize.py (classify_mivfp4_headers, plan_mivfp4_encode)
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any

def _find_repo_root(start: Path) -> Path:
    for parent in (start, *start.parents):
        if (parent / "miv").is_dir() and (parent / "packer").is_dir():
            return parent
    return start.parents[3]


REPO_ROOT = _find_repo_root(Path(__file__).resolve())

# Reuse the repo's bundled miv-python runtime when the caller's python3 lacks numpy.
try:
    import numpy as _np  # noqa: F401
except ModuleNotFoundError:
    _py_root = REPO_ROOT / "build" / "miv-python"
    _py_bin = _py_root / "cpython-3.11" / "bin" / "python3"
    _py_site = _py_root / "framework-mlx-base" / "lib" / "python3.11" / "site-packages"
    if not os.environ.get("_M5U_REEXEC") and _py_bin.is_file() and _py_site.is_dir():
        _env = os.environ.copy()
        _env["_M5U_REEXEC"] = "1"
        _env["PYTHONHOME"] = str(_py_root / "cpython-3.11")
        _env["PYTHONPATH"] = f"{_py_site}:{_env.get('PYTHONPATH', '')}".rstrip(":")
        os.execve(str(_py_bin), [str(_py_bin), *sys.argv], _env)
    raise

# Keep packer/ and encoder/ strictly ahead of tools/ so canonical modules win over stale copies.
for _p in (REPO_ROOT / "tools", REPO_ROOT / "encoder", REPO_ROOT / "packer"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m5_artifact as ma  # noqa: E402
import m5_mivfp4_quantize as mq  # noqa: E402
import snapshot_checkpoint_headers as sch  # noqa: E402

M5U_BW_GBS = 1100.0
M5U_GPU_CORES = 80
M5U_UMA_GIB = 256.0
DEFAULT_DEPTHS = (2048, 16384, 32768, 52000, 131072, 270000)

# Mirrors miv/src/model_config.cpp supported model/layer families.
SUPPORTED_MODEL_TYPES = frozenset(
    {
        "qwen2",
        "qwen2_moe",
        "qwen3",
        "qwen3_moe",
        "qwen3_next",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4",
        "qwen4_text",
        "qwen4_moe",
        "qwen4_moe_text",
        "deepseek_v2",
        "deepseek_v3",
        "glm4_moe",
        "glm_moe_dsa",
        "dflash2",
    }
)
SUPPORTED_LAYER_TYPES = frozenset({"full_attention", "linear_attention", "mla_attention"})


def _text_cfg(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    tc = raw_cfg.get("text_config")
    return tc if isinstance(tc, dict) else raw_cfg


def _get_field(raw_cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    tc = _text_cfg(raw_cfg)
    for k in keys:
        if k in tc and tc[k] is not None:
            return tc[k]
        if k in raw_cfg and raw_cfg[k] is not None:
            return raw_cfg[k]
    return default


def _fetch_remote_ssh_headers(ssh_host: str, remote_dir: str, python_bin: str) -> dict[str, Any]:
    """Read ONLY config.json + safetensors JSON headers or .miv manifest over SSH (0 weight bytes)."""
    remote_code = r"""
import json, struct, sys
from pathlib import Path

root = Path(sys.argv[1]).expanduser()
if root.is_file() and root.suffix.lower() in (".miv", ".omlxm5"):
    miv_path, mdir = root, root.parent
else:
    mdir = root
    mivs = sorted(p for p in mdir.glob("*.miv") if p.name.lower() != "mtp.miv") if mdir.is_dir() else []
    st_files = sorted(mdir.glob("*.safetensors")) if mdir.is_dir() else []
    miv_path = mivs[0] if (mivs and not st_files) else None

cfg_path = mdir / "config.json"
config = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
if miv_path is not None:
    with miv_path.open("rb") as f:
        hdr = f.read(64)
        magic, ver, hbytes, m_off, m_bytes, p_off, p_bytes, obj_cnt, m_crc, h_crc, flags = struct.unpack("<8sIIIQQQI3I", hdr)
        f.seek(m_off)
        manifest = json.loads(f.read(m_bytes).decode("utf-8"))
    print(json.dumps({"kind": "miv", "path": str(miv_path), "config": config, "manifest": manifest, "file_bytes": miv_path.stat().st_size}))
    raise SystemExit(0)

idx_path = mdir / "model.safetensors.index.json"
if idx_path.is_file():
    wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(set(wm.values()))
else:
    wm = {}
    shards = sorted(p.name for p in mdir.glob("*.safetensors") if not p.name.startswith("adapter_model"))
tensors = {}
for sname in shards:
    with (mdir / sname).open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    for k, v in hdr.items():
        if k != "__metadata__" and isinstance(v, dict):
            tensors[k] = [str(v["dtype"]), [int(d) for d in v["shape"]]]
print(json.dumps({"kind": "snapshot", "repo_id": mdir.name, "shard_count": len(shards), "tensor_count": len(tensors), "config": config, "tensors": tensors}))
"""
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        ssh_host,
        f"{shlex.quote(python_bin)} -c {shlex.quote(remote_code)} {shlex.quote(remote_dir)}",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(res.stdout)


def _inspect_miv_manifest(
    miv_path: Path | str, manifest: dict[str, Any], raw_cfg: dict[str, Any], file_bytes: int
) -> dict[str, Any]:
    objs = manifest.get("objects", [])
    fmt_hist: Counter[str] = Counter()
    lay_hist: Counter[str] = Counter()
    comp_hist: Counter[str] = Counter()
    hc_q8 = hc_mivfp4 = colocated = moe_uncolocated = 0
    for obj in objs:
        name = str(obj.get("name", ""))
        fmt = str(obj.get("format", ""))
        lay = str(obj.get("layout", ""))
        fmt_hist[fmt] += 1
        lay_hist[lay] += 1
        comp_hist[ma.classify_component_name(name)] += 1
        if "input_mix_weight_down" in name or "input_mix_weight_up" in name:
            if fmt.startswith("oq_affine_q8"):
                hc_q8 += 1
            elif fmt.startswith("mivfp4"):
                hc_mivfp4 += 1
        if lay == "mivfp4_expert_gate_up_colocated_g64_v1":
            colocated += 1
        elif lay in ("mivfp4_expert_nax_lane_g64_v2", "mivfp4_expert_rowsplit_g64_v1") and name.endswith(
            "gate_proj"
        ):
            moe_uncolocated += 1

    needs_p3_repack = bool(moe_uncolocated > 0)
    return {
        "source_kind": "miv",
        "miv_path": str(miv_path),
        "container_version": manifest.get("container_version"),
        "file_bytes": file_bytes,
        "payload_bytes": manifest.get("payload_bytes", file_bytes),
        "object_count": len(objs),
        "component_object_counts": dict(sorted(comp_hist.items())),
        "format_histogram": dict(sorted(fmt_hist.items())),
        "layout_histogram": dict(sorted(lay_hist.items())),
        "colocated_moe_pairs": colocated,
        "uncolocated_moe_gates": moe_uncolocated,
        "hc_q8_count": hc_q8,
        "hc_mivfp4_count": hc_mivfp4,
        "needs_streaming_repack": needs_p3_repack,
        "recommended_route": "streaming_repack_p3" if needs_p3_repack else "already_optimal_miv",
        "has_config": bool(raw_cfg),
    }


def _classify_runtime_compat(
    raw_cfg: dict[str, Any],
    src_plan: ma.SourcePlan | None,
    source_kind: str,
) -> dict[str, Any]:
    if not raw_cfg:
        return {
            "runtime_class": "Class M",
            "reasons": ["Missing config.json; supply full model config to finalize runtime class."],
            "requires_reference_first": False,
        }
    model_type = str(raw_cfg.get("model_type") or "").lower()
    text_type = str(_text_cfg(raw_cfg).get("model_type") or model_type).lower()
    hc_count = int(_get_field(raw_cfg, "hc_count", default=1) or 1)
    _q4_types = ("qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text")
    is_qwen4 = model_type in _q4_types or text_type in _q4_types or hc_count > 1
    kv_lora = int(_get_field(raw_cfg, "kv_lora_rank", default=0) or 0)
    is_mla = kv_lora > 0
    num_experts = int(
        _get_field(raw_cfg, "num_experts", "n_routed_experts", "num_local_experts", default=0) or 0
    )
    top_k = int(_get_field(raw_cfg, "num_experts_per_tok", "num_experts_per_token", default=0) or 0)
    layer_types = _get_field(raw_cfg, "layer_types", default=None)

    class_n_reasons: list[str] = []
    class_m_reasons: list[str] = []

    if source_kind != "dflash2":
        known_type = (model_type in SUPPORTED_MODEL_TYPES) or (text_type in SUPPORTED_MODEL_TYPES) or is_qwen4 or is_mla
        if not known_type and (model_type or text_type):
            class_n_reasons.append(f"Unregistered model_type='{model_type or text_type}' in miv/src/model_config.cpp")

    if isinstance(layer_types, list):
        allowed = set(SUPPORTED_LAYER_TYPES)
        if is_qwen4:
            allowed.add("qwen_sparse_attention")
        unknown_lt = sorted({str(t) for t in layer_types if str(t) not in allowed})
        if unknown_lt:
            class_n_reasons.append(f"Unsupported layer_types: {unknown_lt}")

    max_experts = 512 if is_qwen4 else 256
    max_topk = 16 if is_qwen4 else 8
    if num_experts > max_experts:
        class_m_reasons.append(f"num_experts={num_experts} exceeds current model_config.cpp cap ({max_experts})")
    if top_k > max_topk:
        class_m_reasons.append(f"num_experts_per_tok={top_k} exceeds current model_config.cpp cap ({max_topk})")
    if is_qwen4:
        gate = str(_get_field(raw_cfg, "output_gate_type", default="sigmoid"))
        if gate not in ("sigmoid", "silu"):
            class_m_reasons.append(f"Unsupported qwen4 GDN output_gate_type='{gate}'")
    if src_plan is not None and not src_plan.valid:
        class_m_reasons.append(f"SourcePlan mismatch: {src_plan.format_diagnostic_error()}")

    if class_n_reasons:
        rcls = "Class N"
        reasons = class_n_reasons + class_m_reasons
    elif class_m_reasons:
        rcls = "Class M"
        reasons = class_m_reasons
    else:
        rcls = "Class S"
        reasons = ["Native geometry & tensor contracts match miv/src/model_config.cpp and packer/encoder."]

    return {
        "runtime_class": rcls,
        "model_type": model_type or text_type or "unknown",
        "is_qwen4_exp": is_qwen4,
        "is_mla": is_mla,
        "reasons": reasons,
        "requires_reference_first": rcls == "Class N",
    }


def _estimate_roofline(
    raw_cfg: dict[str, Any],
    dry_run: dict[str, Any] | None,
    miv_info: dict[str, Any] | None,
    target_bpw: float,
    kv_format: str = "affine4_g128",
) -> dict[str, Any]:
    if not raw_cfg:
        return {"available": False, "reason": "No config.json available for roofline math."}

    h = int(_get_field(raw_cfg, "hidden_size", default=0) or 0)
    n_layers = int(_get_field(raw_cfg, "num_hidden_layers", default=0) or 0)
    vocab = int(_get_field(raw_cfg, "vocab_size", default=0) or 0)
    n_heads = int(_get_field(raw_cfg, "num_attention_heads", default=1) or 1)
    n_kv = int(_get_field(raw_cfg, "num_key_value_heads", default=n_heads) or n_heads)
    kv_lora = int(_get_field(raw_cfg, "kv_lora_rank", default=0) or 0)
    q_lora = int(_get_field(raw_cfg, "q_lora_rank", default=0) or 0)
    qk_nope = int(_get_field(raw_cfg, "qk_nope_head_dim", default=0) or 0)
    qk_rope = int(_get_field(raw_cfg, "qk_rope_head_dim", default=0) or 0)
    v_dim = int(_get_field(raw_cfg, "v_head_dim", default=0) or 0)
    is_mla = kv_lora > 0
    head_dim = int(
        _get_field(raw_cfg, "head_dim", default=(qk_nope + qk_rope if is_mla else (h // max(n_heads, 1)))) or 128
    )

    layer_types = _get_field(raw_cfg, "layer_types", default=None)
    if isinstance(layer_types, list) and len(layer_types) == n_layers:
        n_gdn = sum(1 for t in layer_types if t == "linear_attention")
        n_full = n_layers - n_gdn
    else:
        n_gdn = 0
        n_full = n_layers

    lin_kh = int(_get_field(raw_cfg, "linear_num_key_heads", default=0) or 0)
    lin_vh = int(_get_field(raw_cfg, "linear_num_value_heads", default=0) or 0)
    lin_kd = int(_get_field(raw_cfg, "linear_key_head_dim", default=0) or 0)
    lin_vd = int(_get_field(raw_cfg, "linear_value_head_dim", default=0) or 0)
    lin_conv = int(_get_field(raw_cfg, "linear_conv_kernel_dim", default=4) or 4)

    n_exp = int(_get_field(raw_cfg, "num_experts", "n_routed_experts", "num_local_experts", default=0) or 0)
    top_k = int(_get_field(raw_cfg, "num_experts_per_tok", "num_experts_per_token", default=0) or 0)
    first_dense = int(_get_field(raw_cfg, "first_k_dense_replace", default=0) or 0)
    dense_inter = int(_get_field(raw_cfg, "intermediate_size", default=0) or 0)
    moe_inter = int(_get_field(raw_cfg, "moe_intermediate_size", default=dense_inter) or dense_inter)
    shared_inter = int(_get_field(raw_cfg, "shared_expert_intermediate_size", default=0) or 0)
    if shared_inter == 0:
        shared_inter = int(_get_field(raw_cfg, "n_shared_experts", default=0) or 0) * moe_inter
    hc_count = int(_get_field(raw_cfg, "hc_count", default=1) or 1)
    hc_lowrank = int(_get_field(raw_cfg, "hc_lowrank", default=0) or 0)
    tie_embed = bool(_get_field(raw_cfg, "tie_word_embeddings", default=False))
    max_ctx = int(_get_field(raw_cfg, "max_position_embeddings", default=32768) or 32768)

    idx_nh = int(_get_field(raw_cfg, "indexer_n_heads", default=0) or 0)
    idx_kvh = int(_get_field(raw_cfg, "indexer_kv_heads", default=0) or 0)
    idx_hd = int(_get_field(raw_cfg, "indexer_head_dim", default=0) or 0)
    idx_budget = int(_get_field(raw_cfg, "indexer_budget", default=0) or 0)
    idx_ratio = int(_get_field(raw_cfg, "indexer_compress_ratio", default=4) or 4)
    ple_layers = _get_field(raw_cfg, "ple_layer_ids", default=None)
    ple_dim = int(_get_field(raw_cfg, "ple_embed_dim", default=0) or 0)
    n_ple = len(ple_layers) if isinstance(ple_layers, list) else (1 if ple_dim > 0 else 0)

    # Attention / GDN params per layer (active == total for attention/GDN)
    if is_mla:
        attn_p = (
            (h * q_lora + q_lora * n_heads * (qk_nope + qk_rope) if q_lora > 0 else h * n_heads * (qk_nope + qk_rope))
            + h * (kv_lora + qk_rope)
            + kv_lora * n_heads * (qk_nope + v_dim)
            + n_heads * v_dim * h
        )
    else:
        q_out = n_heads * head_dim * (2 if _get_field(raw_cfg, "has_attn_output_gate", default=False) else 1)
        attn_p = h * (q_out + 2 * n_kv * head_dim) + (n_heads * head_dim) * h

    qsa_idx_p = n_full * h * ((idx_nh + max(idx_kvh, 0)) * idx_hd) if (idx_nh > 0 and idx_hd > 0) else 0
    ple_p = n_ple * 2 * h * ple_dim if (n_ple > 0 and ple_dim > 0) else 0

    gdn_k = lin_kh * lin_kd
    gdn_v = lin_vh * lin_vd
    gdn_p = h * (2 * gdn_k + 2 * gdn_v) + gdn_v * h if n_gdn > 0 else 0
    hc_p = (2 * hc_count * h * hc_lowrank + hc_count * hc_count * h) if hc_count > 1 and hc_lowrank > 0 else 0

    n_moe_layers = max(0, n_layers - first_dense) if n_exp > 0 else 0
    n_dense_layers = n_layers - n_moe_layers
    dense_ffn_p = 3 * h * dense_inter
    shared_ffn_p = 3 * h * shared_inter
    expert_ffn_p = 3 * h * moe_inter

    total_params = (
        (vocab * h * (1 if tie_embed else 2))
        + n_full * attn_p
        + qsa_idx_p
        + ple_p
        + n_gdn * gdn_p
        + n_layers * hc_p
        + n_dense_layers * dense_ffn_p
        + n_moe_layers * (shared_ffn_p + n_exp * expert_ffn_p)
    )
    active_params = (
        (vocab * h)  # lm_head read per token (embed lookup is O(h))
        + n_full * attn_p
        + qsa_idx_p
        + ple_p
        + n_gdn * gdn_p
        + n_layers * hc_p
        + n_dense_layers * dense_ffn_p
        + n_moe_layers * (shared_ffn_p + top_k * expert_ffn_p)
    )

    # Estimate resident total artifact size & active weight bytes read per T=1 token
    if dry_run and isinstance(dry_run.get("pass2_artifact"), dict) and "base_payload_bytes" in dry_run["pass2_artifact"]:
        est_artifact_bytes = int(dry_run["pass2_artifact"]["base_payload_bytes"])
        eff_bpw = round((est_artifact_bytes * 8.0) / max(total_params, 1), 3)
    elif miv_info and miv_info.get("payload_bytes"):
        est_artifact_bytes = int(miv_info["payload_bytes"])
        eff_bpw = round((est_artifact_bytes * 8.0) / max(total_params, 1), 3)
    else:
        eff_bpw = float(target_bpw)
        est_artifact_bytes = int(total_params * (eff_bpw / 8.0))

    # Active weights scale by eff_bpw (bounded to realistic [4.2, 8.5] bpw if PLE/vision inflated total_bytes)
    active_bpw = min(max(eff_bpw, 4.2), 6.0) if (eff_bpw > 6.5 and n_exp > 0) else eff_bpw
    active_weight_bytes = int(active_params * (active_bpw / 8.0))

    is_dense_bandwidth = (n_exp == 0) and (active_weight_bytes >= 4 * (1024**3))
    bw_pct = [85, 95] if is_dense_bandwidth else [70, 85]

    # Recurrent state bytes per layer (read + write = 2x for GDN)
    gdn_state_f32_bytes = n_gdn * (lin_vh * lin_kd * lin_vd * 4 + (2 * gdn_k + gdn_v) * lin_conv * 2)
    gdn_state_f16_bytes = n_gdn * (lin_vh * lin_kd * lin_vd * 2 + (2 * gdn_k + gdn_v) * lin_conv * 2)
    kv_bytes_per_elem = {"affine4_g128": 0.5625, "int8": 1.0, "bf16": 2.0}.get(kv_format, 0.5625)
    kv_bytes_per_tok = (
        n_full * (kv_lora + qk_rope) * kv_bytes_per_elem
        if is_mla
        else n_full * 2 * n_kv * head_dim * kv_bytes_per_elem
    )

    depths_table: list[dict[str, Any]] = []
    for d in DEFAULT_DEPTHS:
        eff_d = min(d, max_ctx)
        kv_bytes = int(round(eff_d * kv_bytes_per_tok))
        if idx_budget > 0 and n_full > 0:
            active_kv_bytes = int(round(min(eff_d, idx_budget) * kv_bytes_per_tok))
            pooled_idx_bytes = n_full * (eff_d // max(idx_ratio, 1)) * max(idx_kvh, 1) * max(idx_hd, 128) * 2
            active_attn_bytes = active_kv_bytes + pooled_idx_bytes
        else:
            active_attn_bytes = kv_bytes
        # T=1 total traffic: active weights + active KV/index read + GDN state read+write (FP32 default)
        t1_bytes = active_weight_bytes + active_attn_bytes + 2 * gdn_state_f32_bytes
        t1_ms_100 = (t1_bytes / (M5U_BW_GBS * 1e9)) * 1000.0
        t1_tps_100 = 1000.0 / max(t1_ms_100, 1e-6)
        uma_est_gib = (est_artifact_bytes + kv_bytes + gdn_state_f32_bytes) / (1024.0**3) + 6.0
        target_range = [round(t1_tps_100 * (bw_pct[0] / 100.0), 1), round(t1_tps_100 * (bw_pct[1] / 100.0), 1)]
        depths_table.append(
            {
                "requested_depth": d,
                "effective_depth": eff_d,
                "clamped": d > max_ctx,
                "kv_format": kv_format,
                "kv_gib": round(kv_bytes / (1024.0**3), 3),
                "t1_active_mb": round(t1_bytes / (1024.0**2), 1),
                "ar_roofline_ms": round(t1_ms_100, 3),
                "ar_roofline_tps": round(t1_tps_100, 1),
                "ar_target_bw_pct": bw_pct,
                "ar_target_tps_range": target_range,
                "ar_target_75_85_tps": target_range,
                "uma_est_gib": round(uma_est_gib, 2),
            }
        )

    base_2k = depths_table[0]
    ar_mid = base_2k["ar_roofline_tps"] * ((bw_pct[0] + bw_pct[1]) / 200.0)
    spec_range = [round(ar_mid * 2.4, 1), round(ar_mid * 4.5, 1)]
    spec_t4_est = round(ar_mid * 3.2, 1)
    max_uma_270k = depths_table[-1]["uma_est_gib"]
    ple_offload_rec = "mmap" if (max_uma_270k > 195.0 or est_artifact_bytes > 175 * (1024**3)) else "resident"
    actkv_rec = "actkv_lite" if (depths_table[-1]["kv_gib"] > 28.0 or max_uma_270k > 205.0) else "off"

    # Small-model barrier-bound detection (Law 2 & Law 3)
    narrow_model_alert = (active_weight_bytes < 4.0 * (1024**3)) or (h <= 2560 and n_exp == 0)

    return {
        "available": True,
        "hardware": {"chip": "Apple M5 Ultra", "bw_gbs": M5U_BW_GBS, "gpu_cores": M5U_GPU_CORES, "uma_gib": M5U_UMA_GIB},
        "geometry": {
            "hidden_size": h,
            "num_layers": n_layers,
            "full_attn_layers": n_full,
            "gdn_layers": n_gdn,
            "num_experts": n_exp,
            "top_k": top_k,
            "is_mla": is_mla,
            "hc_count": hc_count,
            "max_position_embeddings": max_ctx,
            "kv_format": kv_format,
            "qsa_indexer_budget": idx_budget,
        },
        "total_params_b": round(total_params / 1e9, 3),
        "active_params_b": round(active_params / 1e9, 3),
        "effective_bpw": eff_bpw,
        "est_artifact_gib": round(est_artifact_bytes / (1024.0**3), 2),
        "active_weight_gib": round(active_weight_bytes / (1024.0**3), 3),
        "gdn_state_f32_mb": round(gdn_state_f32_bytes / (1024.0**2), 1),
        "gdn_state_f16_mb": round(gdn_state_f16_bytes / (1024.0**2), 1),
        "kv_bytes_per_tok": round(kv_bytes_per_tok, 2),
        "ar_target_bw_pct": bw_pct,
        "spec_indicative_tps_range": spec_range,
        "spec_t4_indicative_tps": spec_t4_est,
        "narrow_model_barrier_risk": narrow_model_alert,
        "recommended_switches": {
            "ple_residency": ple_offload_rec,
            "kv_accel_mode_270k": actkv_rec,
            "rolling_prefix_cache": "on",
            "prefill_linear_mode": "w4a8",
        },
        "depths": depths_table,
    }


def _build_transcode_commands(
    source_label: str,
    model_slug: str,
    source_kind: str,
    dry_run: dict[str, Any] | None,
    miv_info: dict[str, Any] | None,
    remote_out_root: str,
    raw_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir = f"{remote_out_root.rstrip('/')}/{model_slug}-MIVFP4e"
    cmds: dict[str, Any] = {"target_out_dir": out_dir, "primary": "", "variants": []}
    if source_kind == "miv":
        if miv_info and miv_info.get("needs_streaming_repack"):
            cmds["primary"] = (
                f"python3 tools/repack_qwen4_p3.py "
                f"--src {shlex.quote(source_label)} --bf16-dir <BF16_SOURCE_DIR> --out {shlex.quote(out_dir + '-p3')}"
            )
        else:
            cmds["primary"] = f"# Artifact already in optimal colocated/pre-tiled layout; verify only:\nomlx_m5_inspect_artifact {shlex.quote(source_label)} --verify-payload"
    elif source_kind in ("mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8"):
        cmds["primary"] = (
            f"python3 encoder/m5_mivfp4_quantize.py {shlex.quote(source_label)} "
            f"--output {shlex.quote(out_dir)} --tier transcode --nax-pretile --colocate-moe-gate-up"
        )
    elif source_kind == "oq_affine":
        miv_out_dir = f"{remote_out_root.rstrip('/')}/{model_slug}-miv"
        cmds["target_out_dir"] = miv_out_dir
        cmds["primary"] = (
            f"python3 packer/m5_artifact.py convert {shlex.quote(source_label)} "
            f"{shlex.quote(miv_out_dir)} --nax-pretile"
        )
    elif source_kind == "dflash2":
        hidden_size = int(_get_field(raw_cfg or {}, "hidden_size", default=0) or 0)
        if hidden_size >= 4096:
            cmds["target_out_dir"] = out_dir + "-dflash2-mivfp4"
            cmds["primary"] = (
                f"python3 encoder/m5_mivfp4_quantize.py {shlex.quote(source_label)} "
                f"--output {shlex.quote(out_dir + '-dflash2-mivfp4')} --dflash2-quant mivfp4"
            )
            cmds["variants"].append(
                {
                    "name": "dflash2_q8_dual_track",
                    "cmd": (
                        f"python3 encoder/m5_mivfp4_quantize.py {shlex.quote(source_label)} "
                        f"--output {shlex.quote(out_dir + '-dflash2-q8')} --dflash2-quant q8"
                    ),
                }
            )
        else:
            cmds["target_out_dir"] = out_dir + "-dflash2-q8"
            cmds["primary"] = (
                f"python3 encoder/m5_mivfp4_quantize.py {shlex.quote(source_label)} "
                f"--output {shlex.quote(out_dir + '-dflash2-q8')} --dflash2-quant q8"
            )
            cmds["variants"].append(
                {
                    "name": "dflash2_bf16_reference",
                    "cmd": (
                        f"python3 encoder/m5_mivfp4_quantize.py {shlex.quote(source_label)} "
                        f"--output {shlex.quote(out_dir + '-dflash2-bf16')} --dflash2-quant bf16"
                    ),
                }
            )
    else:
        route = (dry_run or {}).get("route", "mivfp4e")
        cmds["primary"] = (
            f"python3 encoder/m5_mivfp4_quantize.py {shlex.quote(source_label)} "
            f"--output {shlex.quote(out_dir)} --tier {route} --closed-loop --nax-pretile "
            f"--colocate-moe-gate-up --fwht64 --keep-mtp-hc-q8 --hc-snr-fallback-db 18.0"
        )
        comp = ((dry_run or {}).get("pass2_artifact") or {}).get("component_object_counts") or {}
        if comp.get("vision", 0) > 0:
            cmds["variants"].append(
                {
                    "name": "text_only_variant",
                    "cmd": cmds["primary"].replace(out_dir, out_dir + "-textonly") + " --strip-non-text",
                }
            )
    return cmds


def _soft_recommendation_lines(compat: dict[str, Any], roofline: dict[str, Any]) -> list[str]:
    rcls = compat["runtime_class"]
    singularity_note = (
        "Class N 新原语：强制 Tier 0 先写最小参考实现并过 HF 对拍"
        if rcls == "Class N"
        else ("窄矩阵/轻激活模型：重点压 80 核尾波与 8.5us barrier" if roofline.get("narrow_model_barrier_risk") else "大带宽模型：优先 NAX 预切瓦、MoE 共置与 Verify 权重复用")
    )
    return [
        "[Singularity / Root-Cause Lead] Highest reasoning tier — Phase 0/4/5, Class N bring-up & >4-file / >5k-line core edits",
        "[Narrow Kernel Specialist]      High-throughput coding tier (isolated worktree, <=3–4 non-overlapping files)",
        "[Docs & Skill Maintenance]      Medium reasoning tier — README, changelogs, benchmark tables & skill updates",
        f"[Architecture Class]            {rcls} ({compat.get('model_type', 'unknown')}) — {singularity_note}",
        "[Execution Mode]                Advisory Only — proceed directly into Stage 1",
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--snapshot", type=Path, help="Zero-weight JSON snapshot (e.g. miv/tests/fixtures/checkpoint_snapshots/*.json)")
    src.add_argument("--model-dir", type=Path, help="Local model directory (safetensors or .miv)")
    src.add_argument("--miv", type=Path, help="Existing local .miv artifact")
    src.add_argument("--hf-repo", help="Remote HF / ModelScope repo ID (zero-weight HTTP Range headers)")
    src.add_argument("--remote-dir", help="Remote model directory or .miv path on --ssh-host")
    src.add_argument("--config-only", type=Path, help="Standalone config.json (no tensor headers)")

    ap.add_argument("--ssh-host", default=os.environ.get("M5_TARGET_HOST", ""), help="Optional SSH host for --remote-dir (default: $M5_TARGET_HOST)")
    ap.add_argument("--remote-python", default="/usr/bin/python3")
    ap.add_argument("--endpoint", default="https://huggingface.co")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--token", default="")
    ap.add_argument("--tier", choices=("mivfp4e", "mivfp4", "transcode"), default="mivfp4e")
    ap.add_argument("--target-bpw", type=float, default=4.52)
    ap.add_argument("--kv-format", choices=("affine4_g128", "int8", "bf16"), default="affine4_g128")
    ap.add_argument("--strip-non-text", action="store_true")
    ap.add_argument("--preserve-mtp", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--out-root", "--remote-out-root", dest="remote_out_root", default=os.environ.get("M5_MODELS_DIR", "./models"))
    ap.add_argument("--state-out", type=Path, default=None, help="Write perf_state.json here")
    ap.add_argument("--json-out", type=Path, default=None, help="Write full diagnostic JSON here")
    args = ap.parse_args()

    t0 = time.perf_counter()
    raw_cfg: dict[str, Any] = {}
    raw_tensors: dict[str, Any] | None = None
    miv_info: dict[str, Any] | None = None
    source_label = ""
    model_slug = "target-model"

    if args.snapshot:
        doc = json.loads(args.snapshot.read_text(encoding="utf-8"))
        raw_cfg = doc.get("config", {})
        raw_tensors = doc.get("tensors", {})
        source_label = str(args.snapshot)
        model_slug = str(doc.get("repo_id") or args.snapshot.stem).replace("/", "__")
    elif args.miv:
        manifest, _ = ma.read_artifact(args.miv, verify_payload=False)
        cfg_cand = args.miv.parent / "config.json"
        raw_cfg = json.loads(cfg_cand.read_text(encoding="utf-8")) if cfg_cand.is_file() else {}
        miv_info = _inspect_miv_manifest(args.miv, manifest, raw_cfg, args.miv.stat().st_size)
        source_label = str(args.miv)
        model_slug = args.miv.parent.name if args.miv.stem == "model" else args.miv.stem
    elif args.model_dir:
        mdir = args.model_dir.expanduser().resolve()
        source_label = str(mdir)
        model_slug = mdir.name
        mivs = sorted(p for p in mdir.glob("*.miv") if p.name.lower() != "mtp.miv")
        sts = list(mdir.glob("*.safetensors"))
        if mivs and not sts:
            manifest, _ = ma.read_artifact(mivs[0], verify_payload=False)
            cfg_cand = mdir / "config.json"
            raw_cfg = json.loads(cfg_cand.read_text(encoding="utf-8")) if cfg_cand.is_file() else {}
            miv_info = _inspect_miv_manifest(mivs[0], manifest, raw_cfg, mivs[0].stat().st_size)
        else:
            doc = sch.snapshot_local_directory(mdir)
            raw_cfg = doc["config"]
            raw_tensors = doc["tensors"]
    elif args.hf_repo:
        doc = sch.snapshot_remote_repo(
            args.hf_repo, revision=args.revision, endpoint=args.endpoint, token=args.token
        )
        raw_cfg = doc["config"]
        raw_tensors = doc["tensors"]
        source_label = args.hf_repo
        model_slug = args.hf_repo.replace("/", "__")
    elif args.remote_dir:
        doc = _fetch_remote_ssh_headers(args.ssh_host, args.remote_dir, args.remote_python)
        source_label = f"{args.ssh_host}:{args.remote_dir}"
        model_slug = Path(args.remote_dir.rstrip("/")).name
        if doc["kind"] == "miv":
            raw_cfg = doc.get("config", {})
            miv_info = _inspect_miv_manifest(doc["path"], doc["manifest"], raw_cfg, int(doc["file_bytes"]))
        else:
            raw_cfg = doc.get("config", {})
            raw_tensors = doc.get("tensors", {})
    elif args.config_only:
        raw_cfg = json.loads(args.config_only.read_text(encoding="utf-8"))
        source_label = str(args.config_only)
        model_slug = args.config_only.parent.name or args.config_only.stem

    src_plan: ma.SourcePlan | None = None
    dry_run: dict[str, Any] | None = None
    dry_run_error: str | None = None
    source_kind = "miv" if miv_info else "config_only"

    if raw_tensors is not None:
        src_plan = ma.resolve_source_plan(
            raw_cfg,
            raw_tensors,
            strip_non_text=args.strip_non_text,
            preserve_mtp=args.preserve_mtp,
        )
        cls = mq.classify_mivfp4_headers(raw_cfg, src_plan.canonical_tensors)
        source_kind = cls.kind
        if src_plan.valid and cls.kind != "oq_affine":
            try:
                eff_tier = "transcode" if cls.kind in ("mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8") else args.tier
                h_cfg = int(_get_field(raw_cfg, "hidden_size", default=0) or 0)
                eff_df_quant = "mivfp4" if h_cfg >= 4096 else "q8"
                dry_run = mq.plan_mivfp4_encode(
                    src_plan.canonical_tensors,
                    config=raw_cfg,
                    tier=eff_tier,
                    closed_loop=True,
                    target_bpw=args.target_bpw,
                    strip_non_text=args.strip_non_text,
                    preserve_mtp=args.preserve_mtp,
                    dflash2_quant=eff_df_quant,
                    source_plan=src_plan,
                    force_requant_mivfp4=False,
                )
            except Exception as exc:
                dry_run_error = str(exc)
        elif not src_plan.valid:
            dry_run_error = src_plan.format_diagnostic_error()

    compat = _classify_runtime_compat(raw_cfg, src_plan, source_kind)
    roofline = _estimate_roofline(raw_cfg, dry_run, miv_info, args.target_bpw, kv_format=args.kv_format)
    cmd_input = "<SOURCE_MODEL_DIR>" if args.snapshot or args.config_only else source_label
    commands = _build_transcode_commands(
        cmd_input, model_slug, source_kind, dry_run, miv_info, args.remote_out_root, raw_cfg=raw_cfg
    )
    recs = _soft_recommendation_lines(compat, roofline)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    report = {
        "schema": "m5ultra-squeeze-phase0-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_ms": elapsed_ms,
        "model_slug": model_slug,
        "source": source_label,
        "source_kind": source_kind,
        "encoder_blueprint": {
            "source_plan": src_plan.summary_dict() if src_plan is not None else None,
            "dry_run": dry_run,
            "dry_run_error": dry_run_error,
            "miv_inspect": miv_info,
            "commands": commands,
        },
        "runtime_compat": compat,
        "roofline": roofline,
        "soft_recommendation": recs,
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.state_out:
        state = {
            "schema": "m5ultra-squeeze-state-v1",
            "model_slug": model_slug,
            "source": source_label,
            "runtime_class": compat["runtime_class"],
            "created_at_utc": report["generated_at_utc"],
            "roofline": roofline,
            "encoder_blueprint": {
                "source_kind": source_kind,
                "valid": bool((src_plan and src_plan.valid) or miv_info),
                "target_out_dir": commands["target_out_dir"],
                "primary_cmd": commands["primary"],
            },
            "stages": [],
            "ab_ledger": [],
        }
        args.state_out.parent.mkdir(parents=True, exist_ok=True)
        args.state_out.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Concise terminal summary
    print(f"=== Phase 0 Zero-Weight Probe: {model_slug} ({elapsed_ms} ms) ===")
    print(f"Source: {source_label} | kind={source_kind} | Runtime={compat['runtime_class']} ({compat.get('model_type')})")
    if src_plan is not None:
        s = src_plan.summary_dict()
        print(
            f"SourcePlan: valid={s['valid']} layers={s['num_layers']} linear={s['linear_module_count']} "
            f"moe_groups={s['moe_expert_group_count']} components={s['component_tensor_counts']} ({s['elapsed_ms']} ms)"
        )
    if dry_run and "pass2_artifact" in dry_run:
        p2 = dry_run["pass2_artifact"]
        print(
            f"DryRun: route={dry_run['route']} objs={p2['object_count']} pretiled={p2.get('pretiled_objects', 0)} "
            f"fwht64={p2.get('fwht64_objects', 0)} colocated_moe={p2.get('colocated_moe_pairs', 0)} "
            f"est_size={p2.get('base_payload_bytes', 0) / (1024**3):.2f} GiB ({dry_run['elapsed_ms']} ms)"
        )
    elif dry_run_error:
        print(f"DryRun Warning: {dry_run_error}")
    elif miv_info:
        print(
            f"MIV Inspect: v{miv_info['container_version']} objs={miv_info['object_count']} "
            f"colocated_moe={miv_info['colocated_moe_pairs']} uncolocated={miv_info['uncolocated_moe_gates']} "
            f"route={miv_info['recommended_route']}"
        )
    if roofline.get("available"):
        d2k = roofline["depths"][0]
        d270k = roofline["depths"][-1]
        bw_lo, bw_hi = roofline["ar_target_bw_pct"]
        t_lo, t_hi = d2k["ar_target_tps_range"]
        print(
            f"Roofline (M5U 1100 GB/s): total={roofline['total_params_b']}B active={roofline['active_params_b']}B "
            f"bpw={roofline['effective_bpw']} | 2K AR floor={d2k['ar_roofline_ms']}ms ({d2k['ar_roofline_tps']} tok/s, "
            f"{bw_lo}-{bw_hi}%={t_lo}-{t_hi}) | "
            f"{d270k['effective_depth']} tok {args.kv_format} KV={d270k['kv_gib']}GiB UMA~{d270k['uma_est_gib']}GiB "
            f"switches={roofline['recommended_switches']}"
        )
    print("One-Shot Command:", commands["primary"])
    print("\n--- 5-Line Dynamic Model Soft Recommendation (Advisory Only) ---")
    for line in recs:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
