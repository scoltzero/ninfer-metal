#!/usr/bin/env python3
"""Dual-Layer Real Checkpoint Header Snapshot Contract Suite (Layer A + Layer B).

Layer A (<2s, zero weight bytes):
  Validates `resolve_source_plan`, `inspect_source_checkpoint`, and `plan_mivfp4_encode` (`--dry-run`)
  across real HuggingFace / MLX / NVIDIA / ModelScope checkpoint header snapshots:
    - 0 missing required slots, 0 unclassified/silently-dropped tensors
    - exact `vision`, `mtp`, `ple_ngram`, `speculative`, and `text` counts
    - deterministic <50 ms Pass 0 failure with layer candidate diagnostics on malformed/unsupported models

Layer B (auto-downscaled real-morphology end-to-end execution):
  Downscales real JSON snapshots while preserving 100% authentic tensor naming (bare MoE experts without
  `.weight`, `shard_N` Engram shards, unstacked `experts.{e}.*`, 5D Conv3D vision weights, ViT `.bias`,
  non-64-aligned ViT linears, NVFP4 `weight_packed`, FP8 `weight_scale_inv`, top-level & nested MTP),
  runs full packer / closed-loop MIVFP4e encoder + `--dry-run` CLI + `verify_payload=True` + C++
  `omlx_m5_inspect_materialization` (`--components text,mtp` vs `--components vision`).
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
for _cand in (_REPO_ROOT / "encoder", _REPO_ROOT / "packer"):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import m5_artifact as ma  # noqa: E402
import m5_mivfp4_quantize as mq  # noqa: E402

SNAP_DIR = _HERE / "fixtures" / "checkpoint_snapshots"


def _load_snapshot(name: str) -> dict[str, Any]:
    path = SNAP_DIR / name
    assert path.is_file(), f"Missing snapshot fixture: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _find_inspect_materialization() -> Path | None:
    env_bin = os.environ.get("MIV_INSPECT_MATERIALIZATION_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for bdir in (_REPO_ROOT / "build", _REPO_ROOT / "build-m5"):
        cand = bdir / "miv" / "omlx_m5_inspect_materialization"
        if cand.is_file():
            return cand
    return None


# ---------------------------------------------------------------------------
# Layer A: Full-Size Zero-Weight Header Contracts (< 2s)
# ---------------------------------------------------------------------------

SUPPORTED_SNAPSHOT_EXPECTATIONS: dict[str, dict[str, Any]] = {
    "qwen3_8_27b_bf16.json": {
        "cls": "full_precision",
        "repack_eligible": True,
        "dry_run_route": "mivfp4e",
        "vision_objs": 333,
        "mtp_objs": 15,
        "ple_objs": 0,
        "total_objs": 1199,
    },
    "qwen3_8_27b_oq4e_mtp.json": {
        "cls": "oq_affine",
        "repack_eligible": True,
        "dry_run_route": None,
        "vision_tensors": 333,
        "mtp_tensors": 29,
    },
    "qwen3_6_35b_a3b_bf16.json": {
        "cls": "full_precision",
        "repack_eligible": False,
        "repack_blocker": "unsupported_unquantized_moe_experts",
        "dry_run_route": "mivfp4e",
        "vision_objs": 333,
        "mtp_objs": 20,
        "ple_objs": 0,
        "total_objs": 1086,
    },
    "qwen3_6_35b_a3b_oq4e_mtp.json": {
        "cls": "oq_affine",
        "repack_eligible": True,
        "dry_run_route": None,
        "vision_tensors": 333,
        "mtp_tensors": 42,
    },
    "qwen3_8_flash_next_bf16.json": {
        "cls": "full_precision",
        "repack_eligible": False,
        "repack_blocker": "unsupported_unquantized_moe_experts",
        "dry_run_route": "mivfp4e",
        "vision_objs": 333,
        "mtp_objs": 32,
        "ple_objs": 128,
        "total_objs": 1708,
    },
    "qwen3_8_flash_next_oq4e_mtp.json": {
        "cls": "oq_affine",
        "repack_eligible": True,
        "dry_run_route": None,
        "vision_tensors": 333,
        "mtp_tensors": 76,
        "ple_tensors": 384,
    },
    "qwen3_8_27b_dflash2.json": {
        "cls": "dflash2",
        "repack_eligible": True,
        "dry_run_route": "dflash2_bf16",
        "vision_objs": 0,
        "mtp_objs": 0,
        "total_objs": 81,
    },
    "nvidia_qwen3_8_27b_nvfp4.json": {
        "cls": "nvfp4_fp8",
        "repack_eligible": True,
        "dry_run_route": "transcode",
        "vision_objs": 333,
        "mtp_objs": 15,
        "total_objs": 1199,
    },
    "qwen3_8b_mlx_mxfp4.json": {
        "cls": "mxfp4",
        "repack_eligible": True,
        "dry_run_route": "transcode",
        "vision_objs": 0,
        "mtp_objs": 0,
        "total_objs": 399,
    },
    "qwen3_30b_a3b_fp8_unstacked.json": {
        "cls": "fp8",
        "repack_eligible": False,
        "repack_blocker": "unsupported_quant_fp8",
        "dry_run_route": "mivfp4e",
        "vision_objs": 0,
        "mtp_objs": 0,
        "total_objs": 579,
    },
    "deepseek_v2_lite_mla_bf16.json": {
        "cls": "full_precision",
        "repack_eligible": False,
        "repack_blocker": "unsupported_unquantized_moe_experts",
        "dry_run_route": "mivfp4e",
        "vision_objs": 0,
        "mtp_objs": 0,
        "total_objs": 377,
    },
}


def test_layer_a_all_real_checkpoint_snapshots_zero_io_contracts() -> None:
    t0 = time.perf_counter()
    snap_files = {p.name for p in SNAP_DIR.glob("*.json")}
    expected_all = set(SUPPORTED_SNAPSHOT_EXPECTATIONS) | {"deepseek_v4_flash_0731_oq4e_mtp.json"}
    assert expected_all.issubset(snap_files), f"Missing snapshots: {expected_all - snap_files}"

    for fname, exp in sorted(SUPPORTED_SNAPSHOT_EXPECTATIONS.items()):
        doc = _load_snapshot(fname)
        cfg = doc["config"]
        hdrs = doc["tensors"]

        splan = ma.resolve_source_plan(cfg, hdrs)
        assert splan.valid is True, f"{fname}: {splan.format_diagnostic_error()}"
        assert splan.missing_required_slots == []
        assert splan.unclassified_tensors == []

        cls = mq.classify_mivfp4_headers(cfg, splan.canonical_tensors)
        assert cls.kind == exp["cls"], f"{fname}: expected cls={exp['cls']}, got {cls.kind}"

        # Zero silent drops: every canonical tensor is accounted for in linear/direct/ignored
        accounted: set[str] = set(splan.ignored_tensors)
        for v in (*splan.direct_tensors.values(), *splan.linear_modules.values()):
            accounted.update(v["source_tensors"])
        assert accounted == set(splan.canonical_tensors), (
            f"{fname}: unaccounted tensors: {sorted(set(splan.canonical_tensors) - accounted)[:10]}"
        )

        # Capability & repack planner contract
        allow_pad64 = exp.get("dry_run_route") == "transcode"
        cap = ma._evaluate_two_layer_capability_and_plan(
            cfg, splan.canonical_tensors, allow_canonical_pad64=allow_pad64, source_plan=splan
        )
        assert cap["eligible"] is exp["repack_eligible"], f"{fname}: cap={cap['blocker_code']} {cap['reason']}"
        if not exp["repack_eligible"]:
            assert cap["blocker_code"] == exp["repack_blocker"]

        if "vision_tensors" in exp:
            assert splan.component_tensor_counts.get("vision", 0) == exp["vision_tensors"]
        if "mtp_tensors" in exp:
            assert splan.component_tensor_counts.get("mtp", 0) == exp["mtp_tensors"]
        if "ple_tensors" in exp:
            assert splan.component_tensor_counts.get("ple_ngram", 0) == exp["ple_tensors"]

        if exp["dry_run_route"] is not None:
            dplan = mq.plan_mivfp4_encode(hdrs, config=cfg, source_plan=splan)
            assert dplan["valid"] is True
            assert dplan["route"] == exp["dry_run_route"]
            p2 = dplan["pass2_artifact"]
            assert p2["object_count"] == exp["total_objs"], f"{fname}: got {p2['object_count']} != {exp['total_objs']}"
            comps = p2["component_object_counts"]
            assert comps.get("vision", 0) == exp["vision_objs"]
            assert comps.get("mtp", 0) == exp["mtp_objs"]
            if "ple_objs" in exp:
                assert comps.get("ple_ngram", 0) == exp["ple_objs"]
        else:
            # oQ4e guardrail must reject secondary 4-bit re-quantization in dry-run too
            try:
                mq.plan_mivfp4_encode(hdrs, config=cfg)
                raise AssertionError(f"{fname}: expected oq_requant_forbidden")
            except ValueError as exc:
                assert "oq_requant_forbidden" in str(exc)

    # Unsupported experimental DeepSeek-V4-Flash-0731 (`attn.wkv` / `wo_a` / `tid2eid`) must fail Pass 0 cleanly
    ds4 = _load_snapshot("deepseek_v4_flash_0731_oq4e_mtp.json")
    t_ds = time.perf_counter()
    ds4_plan = ma.resolve_source_plan(ds4["config"], ds4["tensors"])
    assert (time.perf_counter() - t_ds) < 0.25
    assert ds4_plan.valid is False
    diag = ds4_plan.format_diagnostic_error()
    assert "layer 0" in diag and "model.layers.0.attn.wkv.weight" in diag
    assert any("tid2eid" in u for u in ds4_plan.unclassified_tensors)

    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Layer A snapshot contract suite took {elapsed:.2f}s (> 2.0s budget)"


def test_layer_a_pass0_missing_slot_and_unclassified_diagnostics_under_50ms() -> None:
    doc = _load_snapshot("qwen3_6_35b_a3b_bf16.json")
    cfg = doc["config"]

    # 1) Missing fused bare MoE expert tensor at layer 0 -> immediate <50 ms SourcePlanError with layer 0 candidates
    broken_missing = dict(doc["tensors"])
    del broken_missing["model.language_model.layers.0.mlp.experts.gate_up_proj"]
    t0 = time.perf_counter()
    try:
        mq.plan_mivfp4_encode(broken_missing, config=cfg)
        raise AssertionError("Expected SourcePlanError for missing gate_up_proj")
    except ma.SourcePlanError as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_ms < 50.0, f"Preflight error took {dt_ms:.1f} ms"
        msg = str(exc)
        assert "layer 0" in msg
        assert "moe.expert_gate" in msg
        assert any(
            "mlp.experts.down_proj" in c["name"]
            for c in exc.missing_required_slots[0]["candidates"]
        )

    # 2) Unclassified rogue tensor -> immediate <50 ms SourcePlanError (never silently dropped)
    broken_extra = dict(doc["tensors"])
    broken_extra["model.language_model.layers.0.mystery_block.qweight"] = ["I32", [512, 256]]
    t1 = time.perf_counter()
    try:
        mq.plan_mivfp4_encode(broken_extra, config=cfg)
        raise AssertionError("Expected SourcePlanError for unclassified tensor")
    except ma.SourcePlanError as exc:
        dt_ms = (time.perf_counter() - t1) * 1000.0
        assert dt_ms < 50.0
        assert "mystery_block.qweight" in str(exc)


# ---------------------------------------------------------------------------
# Layer B: Morphology-Preserving Auto-Downscaler & End-to-End Execution
# ---------------------------------------------------------------------------

_TEXT_LAYER_RE = re.compile(r"^(?P<pfx>(?:model\.language_model\.|language_model\.model\.|model\.)?layers)\.(?P<idx>\d+)\.(?P<rest>.+)$")
_VIS_BLOCK_RE = re.compile(r"^(?P<pfx>.*?(?:visual\.blocks|vision_tower\..*?layers))\.(?P<idx>\d+)\.(?P<rest>.+)$")
_UNSTACKED_EID_RE = re.compile(r"^(?P<pre>.+\.mlp\.experts)\.(?P<eid>\d+)\.(?P<post>.+)$")
_PLE_SHARD_RE = re.compile(r"^(?P<pre>.+\.ple_embedding\.ngram_embedding\.(?:shard_|shards\.))(?P<sid>\d+)\.(?P<post>.+)$")


def _bf16_bytes(arr: np.ndarray) -> bytes:
    return ma._float32_to_bf16_u16(np.asarray(arr, dtype=np.float32)).tobytes(order="C")


def materialize_mini_checkpoint_from_snapshot(
    snapshot_name: str,
    out_dir: Path,
    *,
    seed: int = 42,
) -> Path:
    """Auto-downscale a real snapshot JSON into a runnable mini safetensors checkpoint preserving 100% real naming."""
    rng = np.random.default_rng(seed)
    doc = _load_snapshot(snapshot_name)
    cfg = copy.deepcopy(doc["config"])
    raw_tensors: dict[str, list[Any]] = doc["tensors"]

    has_nested = isinstance(cfg.get("text_config"), dict)
    tcfg = cfg["text_config"] if has_nested else cfg

    orig_n_layers = int(tcfg.get("num_hidden_layers", 1))
    orig_ltypes = tcfg.get("layer_types")
    orig_ple_ids = list(tcfg.get("ple_layer_ids") or ())
    first_k_dense = int(tcfg.get("first_k_dense_replace") or 0)

    # Pick minimal representative layer set (<= 2 layers covering hybrid attention/MLP/PLE morphologies)
    picked_layers: list[int] = [0]
    if isinstance(orig_ltypes, list) and len(orig_ltypes) > 1:
        for idx, lt in enumerate(orig_ltypes):
            if idx != 0 and lt != orig_ltypes[0]:
                picked_layers.append(idx)
                break
    elif first_k_dense > 0 and first_k_dense < orig_n_layers:
        picked_layers.append(first_k_dense)
    if orig_ple_ids:
        first_ple0 = int(orig_ple_ids[0]) - 1
        if first_ple0 not in picked_layers and 0 <= first_ple0 < orig_n_layers:
            picked_layers.append(first_ple0)
    picked_layers = sorted(set(picked_layers))[:3]
    layer_remap = {old_i: new_i for new_i, old_i in enumerate(picked_layers)}

    # Build exact structural dimension substitution map from original config
    orig_h = int(tcfg.get("hidden_size", 64))
    orig_vocab = int(tcfg.get("vocab_size", 128))
    orig_q_heads = int(tcfg.get("num_attention_heads", 2))
    orig_kv_heads = int(tcfg.get("num_key_value_heads", orig_q_heads))
    orig_head_dim = int(tcfg.get("head_dim") or (orig_h // max(orig_q_heads, 1)))
    orig_inter = int(tcfg.get("intermediate_size") or 0)
    orig_moe_inter = int(tcfg.get("moe_intermediate_size") or 0)
    orig_sh_inter = int(tcfg.get("shared_expert_intermediate_size") or 0)
    orig_num_e = int(
        tcfg.get("num_experts") or tcfg.get("n_routed_experts") or tcfg.get("num_local_experts") or 0
    )

    new_h = 64
    new_vocab = 128
    new_q_heads = 2
    new_kv_heads = 1 if orig_kv_heads < orig_q_heads else 2
    new_head_dim = 32
    new_inter = 64
    new_moe_inter = 64
    new_sh_inter = 64
    new_num_e = 4 if orig_num_e > 0 else 0

    tcfg["hidden_size"] = new_h
    tcfg["vocab_size"] = new_vocab
    tcfg["num_hidden_layers"] = len(picked_layers)
    tcfg["num_attention_heads"] = new_q_heads
    tcfg["num_key_value_heads"] = new_kv_heads
    if "head_dim" in tcfg:
        tcfg["head_dim"] = new_head_dim
    if orig_inter > 0:
        tcfg["intermediate_size"] = new_inter
    if orig_moe_inter > 0:
        tcfg["moe_intermediate_size"] = new_moe_inter
    if orig_sh_inter > 0:
        tcfg["shared_expert_intermediate_size"] = new_sh_inter
    for ek in ("num_experts", "n_routed_experts", "num_local_experts"):
        if ek in tcfg and orig_num_e > 0:
            tcfg[ek] = new_num_e
    for tk in ("num_experts_per_tok", "top_k"):
        if tk in tcfg:
            tcfg[tk] = min(2, new_num_e)
    if "n_group" in tcfg and int(tcfg["n_group"]) > 1:
        tcfg["n_group"] = 2
        tcfg["topk_group"] = 1
    if first_k_dense > 0:
        tcfg["first_k_dense_replace"] = sum(1 for old_i in picked_layers if old_i < first_k_dense)
    if isinstance(orig_ltypes, list):
        tcfg["layer_types"] = [orig_ltypes[old_i] for old_i in picked_layers]

    # MLA dimensions
    orig_kv_lora = int(tcfg.get("kv_lora_rank") or 0)
    orig_q_lora = int(tcfg.get("q_lora_rank") or 0)
    orig_qk_nope = int(tcfg.get("qk_nope_head_dim") or 0)
    orig_qk_rope = int(tcfg.get("qk_rope_head_dim") or 0)
    orig_v_hd = int(tcfg.get("v_head_dim") or 0)
    if orig_kv_lora > 0:
        tcfg["kv_lora_rank"] = 64
        tcfg["qk_nope_head_dim"] = 16
        tcfg["qk_rope_head_dim"] = 16
        tcfg["v_head_dim"] = 16
        if orig_q_lora > 0:
            tcfg["q_lora_rank"] = 64

    # GDN dimensions
    orig_lk_h = int(tcfg.get("linear_num_key_heads") or 0)
    orig_lv_h = int(tcfg.get("linear_num_value_heads") or 0)
    orig_lk_d = int(tcfg.get("linear_key_head_dim") or 0)
    orig_lv_d = int(tcfg.get("linear_value_head_dim") or 0)
    if orig_lk_h > 0:
        tcfg["linear_num_key_heads"] = 2
        tcfg["linear_num_value_heads"] = 4
        tcfg["linear_key_head_dim"] = 32
        tcfg["linear_value_head_dim"] = 32

    # Qwen4 HC / QSA / PLE dimensions
    hc = int(tcfg.get("hc_count") or 1)
    orig_hc_lr = int(tcfg.get("hc_lowrank") or 0)
    orig_idx_nh = int(tcfg.get("indexer_n_heads") or 0)
    orig_idx_hd = int(tcfg.get("indexer_head_dim") or 0)
    orig_ple_dim = int(tcfg.get("ple_embed_dim") or 0)
    orig_ple_parts = int(tcfg.get("split_ngram_parts") or 1)
    new_ple_parts = min(orig_ple_parts, 2)
    if hc > 1:
        tcfg["hc_lowrank"] = 64
    if orig_idx_nh > 0:
        tcfg["indexer_n_heads"] = 2
        tcfg["indexer_head_dim"] = 32
        tcfg["indexer_budget"] = 8
        tcfg["indexer_compress_ratio"] = 2
    if orig_ple_ids:
        tcfg["ple_layer_ids"] = [
            layer_remap[int(pid) - 1] + 1 for pid in orig_ple_ids if (int(pid) - 1) in layer_remap
        ]
        tcfg["ngram_size"] = 3
        tcfg["heads_per_ngram"] = 2
        tcfg["ple_embed_dim"] = 128  # 4 heads * 32 cols/head (divisible by 32)
        tcfg["split_ngram_parts"] = new_ple_parts
        tcfg["eos_token_id"] = 2

    # Vision config scaling (preserve non-64-aligned ViT intermediate_size = 80!)
    vcfg = cfg.get("vision_config")
    orig_vh = int(vcfg.get("hidden_size", 0)) if isinstance(vcfg, dict) else 0
    orig_vinter = int(vcfg.get("intermediate_size", 0)) if isinstance(vcfg, dict) else 0
    if isinstance(vcfg, dict):
        if orig_vh > 0:
            vcfg["hidden_size"] = 64
        if orig_vinter > 0:
            vcfg["intermediate_size"] = 80
        if "depth" in vcfg:
            vcfg["depth"] = 1

    # Sync top-level keys if duplicated
    for k_sync in ("vocab_size", "hidden_size", "eos_token_id"):
        if k_sync in cfg and has_nested and k_sync in tcfg:
            cfg[k_sync] = tcfg[k_sync]

    # Exact dimension map for general fallback axes
    dim_map: dict[int, int] = {
        orig_vocab: new_vocab,
        orig_h: new_h,
        orig_q_heads * orig_head_dim: new_q_heads * new_head_dim,
        2 * orig_q_heads * orig_head_dim: 2 * new_q_heads * new_head_dim,
        orig_kv_heads * orig_head_dim: new_kv_heads * new_head_dim,
        orig_head_dim: new_head_dim,
    }
    if orig_inter > 0:
        dim_map[orig_inter] = new_inter
    if orig_moe_inter > 0:
        dim_map[orig_moe_inter] = new_moe_inter
        dim_map[2 * orig_moe_inter] = 2 * new_moe_inter
    if orig_sh_inter > 0:
        dim_map[orig_sh_inter] = new_sh_inter
    if orig_num_e > 0:
        dim_map[orig_num_e] = new_num_e
    if orig_lk_h > 0:
        dim_map[2 * orig_lk_h * orig_lk_d + orig_lv_h * orig_lv_d] = 2 * 2 * 32 + 4 * 32
        dim_map[orig_lv_h * orig_lv_d] = 4 * 32
        dim_map[orig_lv_h] = 4
        dim_map[orig_lv_d] = 32
    if hc > 1:
        dim_map[hc * orig_h] = hc * new_h
        dim_map[orig_hc_lr] = 64
    if orig_idx_nh > 0:
        dim_map[(orig_idx_nh + 1) * orig_idx_hd] = (2 + 1) * 32
        dim_map[orig_idx_hd] = 32
    if orig_ple_dim > 0:
        dim_map[orig_ple_dim] = 128
    if orig_kv_lora > 0:
        dim_map[orig_kv_lora + orig_qk_rope] = 64 + 16
        dim_map[orig_kv_lora] = 64
        dim_map[orig_q_heads * (orig_qk_nope + orig_v_hd)] = new_q_heads * 32
        dim_map[orig_q_heads * (orig_qk_nope + orig_qk_rope)] = new_q_heads * 32
        dim_map[orig_q_heads * orig_v_hd] = new_q_heads * 16
        if orig_q_lora > 0:
            dim_map[orig_q_lora] = 64
    if orig_vh > 0:
        dim_map[orig_vh] = 64
        dim_map[3 * orig_vh] = 192
        dim_map[4 * orig_vh] = 256
    if orig_vinter > 0:
        dim_map[orig_vinter] = 80

    # Step 1: Filter & rename raw tensor names while keeping 100% authentic suffixes/prefixes
    filtered_raw: dict[str, tuple[str, list[int]]] = {}
    for raw_name, (dt, shp) in raw_tensors.items():
        m_vis = _VIS_BLOCK_RE.match(raw_name)
        if m_vis is not None and int(m_vis.group("idx")) > 0:
            continue
        m_un = _UNSTACKED_EID_RE.match(raw_name)
        if m_un is not None and int(m_un.group("eid")) >= new_num_e:
            continue
        m_ple_s = _PLE_SHARD_RE.match(raw_name)
        if m_ple_s is not None and int(m_ple_s.group("sid")) >= new_ple_parts:
            continue
        m_tl = _TEXT_LAYER_RE.match(raw_name)
        if m_tl is not None and not ma._is_mtp_object_name(raw_name) and not ma._is_non_text_tensor_name(raw_name):
            old_idx = int(m_tl.group("idx"))
            if old_idx not in layer_remap:
                continue
            new_name = f"{m_tl.group('pfx')}.{layer_remap[old_idx]}.{m_tl.group('rest')}"
        else:
            new_name = raw_name
        filtered_raw[new_name] = (str(dt), [int(d) for d in shp])

    # Normalize any explicit module overrides in config["quantization"] to remapped layer indices
    for q_holder in (cfg, tcfg):
        qtab = q_holder.get("quantization")
        if isinstance(qtab, dict):
            for k_q in list(qtab.keys()):
                if isinstance(qtab[k_q], dict) and ".layers." in k_q:
                    qtab.pop(k_q, None)

    def _map_dim(d: int, *, is_vision: bool = False) -> int:
        if d in dim_map:
            return dim_map[d]
        if is_vision:
            return min(d, 80) if d > 64 else d
        return 64 if d >= 128 else d

    def _logical_shape_for_mod(mod_name: str, orig_logical: list[int]) -> list[int]:
        is_vis = ma._is_non_text_tensor_name(mod_name)
        if is_vis:
            return [_map_dim(d, is_vision=True) for d in orig_logical]
        use = ma.infer_weight_use(mod_name)
        q_dim = new_q_heads * new_head_dim
        kv_dim = new_kv_heads * new_head_dim
        if use in ("embedding", "lm_head"):
            return [new_vocab, new_h]
        if use == "qwen4_ple_ngram":
            return [64, 32]
        if use == "qwen4_ple_proj":
            return [new_h if mod_name.endswith(".value_proj") else hc * new_h, 128]
        if use == "qwen4_qsa_indexer":
            return [(2 + 1) * 32, new_h]
        if use == "qwen4_hc_down":
            return [64, hc * new_h]
        if use == "qwen4_hc_up":
            return [hc * new_h, 64]
        if use == "qwen4_hc_inject":
            return [hc, hc * new_h]
        if mod_name.endswith(".mlp.experts.gate_up_proj"):
            return [new_num_e, 2 * new_moe_inter, new_h] if len(orig_logical) == 3 else [2 * new_moe_inter, new_h]
        if mod_name.endswith(".mlp.experts.down_proj"):
            return [new_num_e, new_h, new_moe_inter] if len(orig_logical) == 3 else [new_h, new_moe_inter]
        if use in ("moe_expert_gate", "moe_expert_up"):
            return [new_num_e, new_moe_inter, new_h] if len(orig_logical) == 3 else [new_moe_inter, new_h]
        if use == "moe_expert_down":
            return [new_num_e, new_h, new_moe_inter] if len(orig_logical) == 3 else [new_h, new_moe_inter]
        if use == "moe_router":
            return [new_num_e, new_h]
        if use == "moe_shared_gate":
            return [1, new_h]
        if use in ("moe_shared_expert_gate", "moe_shared_expert_up"):
            return [new_sh_inter, new_h]
        if use == "moe_shared_expert_down":
            return [new_h, new_sh_inter]
        if use in ("mlp_gate", "mlp_up"):
            return [new_inter, new_h]
        if use == "mlp_down":
            return [new_h, new_inter]
        if use == "attention_q":
            if orig_kv_lora > 0:
                return [new_q_heads * 32, new_h]
            is_gated = orig_logical[0] == 2 * orig_q_heads * orig_head_dim
            return [2 * q_dim if is_gated else q_dim, new_h]
        if use in ("attention_k", "attention_v"):
            return [kv_dim, new_h]
        if use == "attention_o":
            return [new_h, (new_q_heads * 16) if orig_kv_lora > 0 else q_dim]
        if use == "mla_q_a":
            return [64, new_h]
        if use == "mla_q_b":
            return [new_q_heads * 32, 64]
        if use == "mla_kv_a":
            return [64 + 16, new_h]
        if use == "mla_kv_b":
            return [new_q_heads * 32, 64]
        if use == "gdn_qkv":
            return [2 * 2 * 32 + 4 * 32, new_h]
        if use == "gdn_z":
            return [4 * 32, new_h]
        if use in ("gdn_a", "gdn_b"):
            return [4, new_h]
        if use == "gdn_out":
            return [new_h, 4 * 32]
        if mod_name.endswith(".fc") and ma._is_mtp_object_name(mod_name):
            return [new_h, 2 * new_h] if orig_logical[-1] == 2 * orig_h else [new_h, new_h]
        return [_map_dim(d, is_vision=is_vis) for d in orig_logical]

    # Step 2: Emit tensors with exact companion scale/bias/packed consistency
    emitted: dict[str, tuple[str, list[int], bytes]] = {}
    handled: set[str] = set()

    # Group quantized modules first (`.weight_packed` or `.weight` with `.scales`/`.biases`/`.weight_scale_inv`)
    for name in sorted(filtered_raw):
        if name in handled:
            continue
        dt, shp = filtered_raw[name]
        if name.endswith(".weight_packed"):
            mod = name[: -len(".weight_packed")]
            sc_n = mod + ".weight_scale"
            sc_dt, sc_shp = filtered_raw[sc_n]
            orig_log = [*shp[:-1], shp[-1] * 2]
            log_shp = _logical_shape_for_mod(mod, orig_log)
            k = log_shp[-1]
            rows = ma.product(log_shp[:-1])
            is_nv = sc_dt in ma._FP8_DTYPES or (sc_shp[-1] * 16 == shp[-1] * 2)
            gs = 16 if is_nv else 32
            pk_shp = [*log_shp[:-1], k // 2]
            s_out_shp = [*log_shp[:-1], k // gs]
            emitted[name] = (dt, pk_shp, rng.integers(0, 256, size=rows * (k // 2), dtype=np.uint8).tobytes())
            sc_bytes = (
                np.full(rows * (k // gs), 0x38, dtype=np.uint8).tobytes()
                if sc_dt in ma._FP8_DTYPES
                else np.full(rows * (k // gs), 125, dtype=np.uint8).tobytes()
            )
            emitted[sc_n] = (sc_dt, s_out_shp, sc_bytes)
            handled.update([name, sc_n])
            for extra in (".weight_shape", ".weight_scale_2", ".weight_global_scale", *ma._IGNORED_RUNTIME_SCALE_SUFFIXES):
                if (mod + extra) in filtered_raw:
                    edt, eshp = filtered_raw[mod + extra]
                    handled.add(mod + extra)
                    if extra == ".weight_shape":
                        emitted[mod + extra] = (edt, [len(log_shp)], np.asarray(log_shp, dtype="<i8" if edt == "I64" else "<i4").tobytes())
                    else:
                        emitted[mod + extra] = ("F32", [1], np.array([1.0], dtype="<f4").tobytes())
            continue

        if name.endswith(".weight") and not ma._is_non_text_tensor_name(name) and len(shp) >= 2 and ".conv1d." not in name:
            mod = name[: -len(".weight")]
            sc_n = (mod + ".scales") if (mod + ".scales") in filtered_raw else ((mod + ".weight_scale") if (mod + ".weight_scale") in filtered_raw else "")
            bi_n = mod + ".biases"
            sinv_n = mod + ".weight_scale_inv"
            if sc_n and bi_n in filtered_raw:
                # oQ affine (or Q4/G32 PLE)
                sc_dt, sc_shp = filtered_raw[sc_n]
                bi_dt, _ = filtered_raw[bi_n]
                use = ma.infer_weight_use(ma._canonicalize_qwen4_tensor_name(name).removesuffix(".weight"))
                if use == "qwen4_ple_ngram":
                    bits, gs = 4, 32
                    orig_k = sc_shp[-1] * 32
                else:
                    total_b = shp[-1] * 32
                    orig_gs = 64 if (total_b // sc_shp[-1]) % 64 == 0 and (total_b // (sc_shp[-1] * 64)) in (3, 4, 5, 6, 8) else 128
                    if (total_b // sc_shp[-1]) % 128 == 0 and orig_gs == 64:
                        # Check config default group_size
                        qdef = int((tcfg.get("quantization") or cfg.get("quantization") or {}).get("group_size") or 64)
                        if qdef == 128 and (total_b // (sc_shp[-1] * 128)) in (3, 4, 5, 6, 8):
                            orig_gs = 128
                    bits = max(3, min(8, total_b // (sc_shp[-1] * orig_gs)))
                    gs = 64  # use 64 in downscaled 64-wide mini model so k=64 is divisible by gs!
                    orig_k = sc_shp[-1] * orig_gs
                log_shp = _logical_shape_for_mod(mod, [*sc_shp[:-1], orig_k])
                if log_shp[-1] < gs:
                    log_shp[-1] = gs
                k = log_shp[-1]
                rows = ma.product(log_shp[:-1])
                w_f32 = rng.normal(0.0, 0.05, size=(rows, k)).astype(np.float32)
                codes, sc_u16, bi_u16, _, _ = ma.quantize_oq_affine_f32(w_f32, bits, gs)
                packed_u32 = ma._pack_mlx_affine_u32(codes, bits)
                emitted[name] = ("U32", [*log_shp[:-1], packed_u32.shape[-1]], packed_u32.tobytes(order="C"))
                s_shp = [*log_shp[:-1], k // gs]
                emitted[sc_n] = ("BF16", s_shp, sc_u16.tobytes(order="C"))
                emitted[bi_n] = ("BF16", s_shp, bi_u16.tobytes(order="C"))
                handled.update([name, sc_n, bi_n])
                # Record per-module quantization override if gs/bits differ from global table
                qtab = cfg.setdefault("quantization", {"bits": 4, "group_size": 64, "mode": "affine"})
                if isinstance(qtab, dict) and use != "qwen4_ple_ngram":
                    qtab[mod] = {"bits": bits, "group_size": gs, "mode": "affine"}
                continue
            if sc_n and dt in ("U8", "I8", "U32"):
                sc_dt, sc_shp = filtered_raw[sc_n]
                elem_mul = 8 if dt == "U32" else 2
                orig_k = shp[-1] * elem_mul
                is_nv = sc_dt in ma._FP8_DTYPES or (sc_shp[-1] * 16 == orig_k)
                gs = 16 if is_nv else 32
                log_shp = _logical_shape_for_mod(mod, [*shp[:-1], orig_k])
                k = log_shp[-1]
                rows = ma.product(log_shp[:-1])
                w_shp = [*log_shp[:-1], k // elem_mul]
                s_shp = [*log_shp[:-1], k // gs]
                raw_w = rng.integers(0, 256, size=rows * (k // 2), dtype=np.uint8).tobytes()
                emitted[name] = (dt, w_shp, raw_w)
                sc_b = np.full(rows * (k // gs), 0x38 if is_nv else 125, dtype=np.uint8).tobytes()
                emitted[sc_n] = (sc_dt, s_shp, sc_b)
                handled.update([name, sc_n])
                for extra in (".weight_scale_2", ".weight_global_scale", *ma._IGNORED_RUNTIME_SCALE_SUFFIXES):
                    if (mod + extra) in filtered_raw:
                        handled.add(mod + extra)
                        emitted[mod + extra] = ("F32", [1], np.array([1.0], dtype="<f4").tobytes())
                continue
            if dt in ma._FP8_DTYPES:
                log_shp = _logical_shape_for_mod(mod, shp)
                n_el = ma.product(log_shp)
                emitted[name] = (dt, log_shp, np.full(n_el, 0x30, dtype=np.uint8).tobytes())
                handled.add(name)
                for s_cand in (sinv_n, sc_n):
                    if s_cand and s_cand in filtered_raw:
                        _, orig_sshp = filtered_raw[s_cand]
                        if len(orig_sshp) == len(log_shp):
                            s_shp = [max(1, math.ceil(d / 128)) for d in log_shp]
                        elif len(orig_sshp) == 1 and orig_sshp[0] > 1:
                            s_shp = [log_shp[0]]
                        else:
                            s_shp = [1]
                        emitted[s_cand] = ("F32", s_shp, np.full(ma.product(s_shp), 0.02, dtype="<f4").tobytes())
                        handled.add(s_cand)
                for extra in ma._IGNORED_RUNTIME_SCALE_SUFFIXES:
                    if (mod + extra) in filtered_raw:
                        handled.add(mod + extra)
                        emitted[mod + extra] = ("F32", [1], np.array([1.0], dtype="<f4").tobytes())
                continue

    # Remaining tensors (including bare `.mlp.experts.gate_up_proj`, norms, vision 5D/bias, PLE I64)
    for name in sorted(filtered_raw):
        if name in handled:
            continue
        dt, shp = filtered_raw[name]
        is_vis = ma._is_non_text_tensor_name(name)
        cname = ma._canonicalize_qwen4_tensor_name(name)
        if name.endswith(ma._IGNORED_RUNTIME_SCALE_SUFFIXES):
            emitted[name] = ("F32", [1], np.array([1.0], dtype="<f4").tobytes())
            continue
        if dt == "I64" and cname.endswith(".layer_multipliers"):
            arr_i64 = np.array([3, 5, 7], dtype="<i8")
            emitted[name] = ("I64", [3], arr_i64.tobytes())
            continue
        if dt == "I64" and cname.endswith(".ngram_heads_offsets"):
            arr_i64 = np.array([0, 32, 64, 96], dtype="<i8")
            emitted[name] = ("I64", [4], arr_i64.tobytes())
            continue
        if dt == "I64" and cname.endswith(".ngram_heads_vocab_sizes"):
            arr_i64 = np.array([32, 32, 32, 32], dtype="<i8")
            emitted[name] = ("I64", [4], arr_i64.tobytes())
            continue
        if cname.endswith(".ple_embedding.ngram_embedding.weight_scale"):
            emitted[name] = ("BF16", [1], _bf16_bytes(np.array([1.0], dtype=np.float32)))
            continue
        if len(shp) == 5 and is_vis:
            new_shp = [16, min(shp[1], 3), min(shp[2], 2), min(shp[3], 4), min(shp[4], 4)]
        elif not is_vis and cname.endswith(".weight") and len(shp) >= 2 and ".conv1d." not in cname:
            new_shp = _logical_shape_for_mod(cname[: -len(".weight")], shp)
        elif ".conv1d.weight" in cname and not is_vis:
            if ".ple." in cname:
                taps = int(tcfg.get("ple_conv_kernel_size", shp[-1]))
                new_shp = [hc * new_h, 1, taps] if len(shp) == 3 else [hc * new_h, taps]
            else:
                kern = int(tcfg.get("linear_conv_kernel_dim", shp[-1]))
                c_dim = 2 * 2 * 32 + 4 * 32
                new_shp = [c_dim, 1, kern] if len(shp) == 3 else [c_dim, kern]
        elif len(shp) == 1 and not is_vis:
            if cname.endswith((".self_attn.q_norm.weight", ".self_attn.k_norm.weight")):
                new_shp = [new_head_dim]
            elif cname.endswith(".self_attn.q_a_layernorm.weight"):
                new_shp = [64]
            elif cname.endswith(".self_attn.kv_a_layernorm.weight"):
                new_shp = [64]
            elif cname.endswith((".indexer.q_layernorm.weight", ".indexer.k_layernorm.weight")):
                new_shp = [32]
            elif cname.endswith((".hc_norm.weight", ".ple.norm_key.weight", ".ple.norm_query.weight", ".ple.norm_conv.weight")):
                new_shp = [hc * new_h]
            elif cname.endswith(".linear_attn.norm.weight"):
                new_shp = [32]
            elif cname.endswith((".linear_attn.A_log", ".linear_attn.dt_bias")):
                new_shp = [4]
            elif cname.endswith((".e_score_correction_bias", ".mlp.gate.bias", ".mlp.gate.bias_vl")):
                new_shp = [new_num_e]
            else:
                new_shp = [new_h]
        else:
            new_shp = [_map_dim(d, is_vision=is_vis) for d in shp]

        vals = rng.normal(0.0, 0.04, size=new_shp).astype(np.float32)
        if name.endswith(("norm.weight", "layernorm.weight")):
            vals = np.full(new_shp, 0.1, dtype=np.float32)
        if dt == "F32":
            raw_b = vals.astype("<f4").tobytes()
        elif dt == "F16":
            raw_b = vals.astype("<f2").tobytes()
        else:
            dt = "BF16"
            raw_b = _bf16_bytes(vals)
        emitted[name] = (dt, new_shp, raw_b)

    out_dir.mkdir(parents=True, exist_ok=True)
    if has_nested and isinstance(cfg.get("quantization"), dict):
        tcfg.pop("quantization", None)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if doc.get("revision"):
        (out_dir / "REVISION").write_text(str(doc["revision"]) + "\n", encoding="utf-8")
    for sc_file in doc.get("sidecar_files", ()):
        if sc_file in ("preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json"):
            (out_dir / sc_file).write_text('{"size": 224}\n', encoding="utf-8")

    # Write single valid .safetensors shard with exact raw tensor names
    st_hdr: dict[str, Any] = {}
    off = 0
    ordered = sorted(emitted.keys())
    for k_t in ordered:
        dt_t, shp_t, raw_b = emitted[k_t]
        st_hdr[k_t] = {"dtype": dt_t, "shape": shp_t, "data_offsets": [off, off + len(raw_b)]}
        off += len(raw_b)
    hdr_bytes = json.dumps(st_hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    hdr_bytes += b" " * (-len(hdr_bytes) % 8)
    with (out_dir / "model.safetensors").open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for k_t in ordered:
            fh.write(emitted[k_t][2])
    return out_dir


def _assert_cpp_materialization(
    miv_path: Path, *, expect_vision: bool, expect_mtp: bool
) -> None:
    insp_bin = _find_inspect_materialization()
    if insp_bin is None:
        return
    tm_comps = "text,mtp" if expect_mtp else "text"
    tm_doc = json.loads(
        subprocess.check_output(
            [str(insp_bin), str(miv_path), "--components", tm_comps, "--materialize", "--verify-resident"],
            text=True,
        )
    )
    assert tm_doc["materialized"] is True
    assert tm_doc["view_checks"]["resident_bytes_verified"] is True
    tm_objs = int(tm_doc["plan"]["selected_object_count"])
    assert tm_objs > 0

    if expect_vision:
        vis_doc = json.loads(
            subprocess.check_output(
                [str(insp_bin), str(miv_path), "--components", "vision", "--materialize", "--verify-resident"],
                text=True,
            )
        )
        vis_objs = int(vis_doc["plan"]["selected_object_count"])
        assert vis_objs > 0, f"{miv_path}: expected >0 vision objects in C++ materialization"
        assert vis_doc["view_checks"]["resident_bytes_verified"] is True
    else:
        proc = subprocess.run(
            [str(insp_bin), str(miv_path), "--components", "vision"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
        assert "materialization selection contains no artifact objects" in proc.stderr


def test_layer_b_downscaled_real_oq4e_snapshots_pack_and_materialize(tmp_path: Path) -> None:
    for snap_name in (
        "qwen3_8_27b_oq4e_mtp.json",
        "qwen3_6_35b_a3b_oq4e_mtp.json",
        "qwen3_8_flash_next_oq4e_mtp.json",
    ):
        mini_dir = materialize_mini_checkpoint_from_snapshot(snap_name, tmp_path / snap_name.removesuffix(".json"))
        out_miv = tmp_path / f"{snap_name}.miv"
        src = ma.SafeTensorSource(mini_dir)
        try:
            rep = ma.write_artifact(
                src, out_miv, f"snapshot/{snap_name}", "oq_affine", artifact_version=2, nax_pretile=True, fwht64=False, jobs=2
            )
        finally:
            src.close()
        assert rep["skipped_tensors"] == []
        _, manifest = ma.read_artifact(out_miv, verify_payload=True)
        assert manifest["model"]["skipped_non_text_count"] == 0
        _assert_cpp_materialization(out_miv, expect_vision=True, expect_mtp=True)


def test_layer_b_downscaled_real_bf16_nvfp4_fp8_snapshots_dry_run_and_encode(tmp_path: Path) -> None:
    cases = [
        ("qwen3_6_35b_a3b_bf16.json", True, True, "mivfp4e"),
        ("qwen3_8_27b_bf16.json", True, True, "mivfp4e"),
        ("qwen3_8_flash_next_bf16.json", True, True, "mivfp4e"),
        ("nvidia_qwen3_8_27b_nvfp4.json", True, True, "transcode"),
        ("qwen3_30b_a3b_fp8_unstacked.json", False, False, "mivfp4e"),
    ]
    for snap_name, has_vis, has_mtp, expected_route in cases:
        stem = snap_name.removesuffix(".json")
        mini_dir = materialize_mini_checkpoint_from_snapshot(snap_name, tmp_path / f"src_{stem}")

        # Verify CLI --dry-run executes in subprocess and matches actual encode object count
        dry_raw = subprocess.check_output(
            [
                sys.executable,
                str(_REPO_ROOT / "encoder" / "m5_mivfp4_quantize.py"),
                "--source",
                str(mini_dir),
                "--dry-run",
            ],
            text=True,
        )
        dry_doc = json.loads(dry_raw)
        assert dry_doc["valid"] is True
        assert dry_doc["route"] == expected_route

        out_dir = tmp_path / f"out_{stem}"
        rep = mq.quantize_to_mivfp4(
            mini_dir,
            out_dir,
            f"snapshot/{stem}",
            tier="mivfp4e",
            closed_loop=True,
            calibration_samples=3,
            calibration_seq_len=12,
            spinquant_steps=4,
            jobs=2,
        )
        miv_file = out_dir / "model.miv"
        _, manifest = ma.read_artifact(miv_file, verify_payload=True)
        ple_meta_suffixes = (
            ".ple.ple_embedding.layer_multipliers",
            ".ple.ple_embedding.ngram_heads_offsets",
            ".ple.ple_embedding.ngram_heads_vocab_sizes",
            ".ple.ple_embedding.ngram_embedding.weight_scale",
        )
        model_obj_names = {str(o["name"]) for o in manifest["objects"]}
        unique_emitted_objs = set(model_obj_names)
        mtp_mode = dry_doc.get("features", {}).get("mtp_output_mode")
        mtp_file = out_dir / "mtp.miv"
        engram_file = out_dir / "engram.miv"
        if has_mtp and mtp_mode == "separate":
            assert mtp_file.is_file(), f"{snap_name}: expected separate mtp.miv"
            _, mtp_manifest = ma.read_artifact(mtp_file, verify_payload=True)
            expected_mtp_objs = dry_doc["pass2_artifact"]["component_object_counts"]["mtp"]
            assert len(mtp_manifest["objects"]) == expected_mtp_objs, (
                f"{snap_name}: mtp.miv expected {expected_mtp_objs} objects, "
                f"got {len(mtp_manifest['objects'])}"
            )
            unique_emitted_objs.update(str(o["name"]) for o in mtp_manifest["objects"])
            insp_bin = _find_inspect_materialization()
            if insp_bin is not None:
                mtp_doc = json.loads(
                    subprocess.check_output(
                        [str(insp_bin), str(mtp_file), "--components", "mtp", "--materialize", "--verify-resident"],
                        text=True,
                    )
                )
                assert mtp_doc["materialized"] is True
                assert mtp_doc["view_checks"]["resident_bytes_verified"] is True
        if engram_file.is_file():
            _, engram_manifest = ma.read_artifact(engram_file, verify_payload=True)
            engram_obj_names = {str(o["name"]) for o in engram_manifest["objects"]}
            overlap = engram_obj_names & model_obj_names
            assert all(n.endswith(ple_meta_suffixes) for n in overlap), (
                f"{snap_name}: unexpected model/engram object overlap: {sorted(overlap)}"
            )
            unique_emitted_objs.update(engram_obj_names)
        total_emitted_objs = len(unique_emitted_objs)
        assert total_emitted_objs == dry_doc["pass2_artifact"]["object_count"], (
            f"{snap_name}: dry-run predicted {dry_doc['pass2_artifact']['object_count']} objects, "
            f"actual encode emitted {total_emitted_objs}"
        )
        assert manifest["model"]["skipped_non_text_count"] == 0
        if has_vis:
            assert (out_dir / "video_preprocessor_config.json").is_file()
        _assert_cpp_materialization(
            miv_file, expect_vision=has_vis, expect_mtp=(has_mtp and mtp_mode != "separate")
        )
        assert rep["artifact_bytes"] > 0


def test_snapshot_tool_local_and_http_range_zero_weight_bytes(tmp_path: Path) -> None:
    import http.server
    import threading

    tools_dir = _REPO_ROOT / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import snapshot_checkpoint_headers as sch

    mini_dir = materialize_mini_checkpoint_from_snapshot("qwen3_6_35b_a3b_bf16.json", tmp_path / "mini_src")
    local_snap = sch.snapshot_local_directory(mini_dir, repo_id="Qwen/Qwen3.6-35B-A3B")
    assert local_snap["tensor_count"] > 0
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" in local_snap["tensors"]

    # Serve mini_dir behind an HTTP Range-capable server that asserts 0 weight bytes are read
    serve_root = tmp_path / "hub" / "Qwen" / "Qwen3.6-35B-A3B" / "resolve" / "main"
    serve_root.mkdir(parents=True, exist_ok=True)
    for f in mini_dir.iterdir():
        if f.is_file():
            (serve_root / f.name).write_bytes(f.read_bytes())

    st_file = serve_root / "model.safetensors"
    with st_file.open("rb") as fh:
        (hdr_len,) = struct.unpack("<Q", fh.read(8))
    weight_start = 8 + hdr_len
    weight_reads: list[tuple[int, int]] = []

    class _RangeHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            rel = self.path.lstrip("/")
            fpath = tmp_path / "hub" / rel
            if not fpath.is_file():
                self.send_error(404)
                return
            data = fpath.read_bytes()
            rng_hdr = self.headers.get("Range", "")
            if rng_hdr.startswith("bytes="):
                lo_s, hi_s = rng_hdr[len("bytes=") :].split("-", 1)
                lo, hi = int(lo_s), min(int(hi_s), len(data) - 1)
                if fpath.name.endswith(".safetensors") and hi >= weight_start:
                    weight_reads.append((lo, hi))
                chunk = data[lo : hi + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            if fpath.name.endswith(".safetensors"):
                weight_reads.append((0, len(data) - 1))
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    try:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    except PermissionError:
        return  # Sandboxed environments disallowing loopback bind still verified local snapshot above
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        rem_snap = sch.snapshot_remote_repo(
            "Qwen/Qwen3.6-35B-A3B",
            revision="main",
            endpoint=f"http://127.0.0.1:{port}",
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert weight_reads == [], f"Expected 0 safetensors weight bytes read over HTTP Range, got {weight_reads}"
    assert rem_snap["tensors"] == local_snap["tensors"]


if __name__ == "__main__":
    if len(sys.argv) >= 2 and Path(sys.argv[1]).is_file():
        os.environ["MIV_INSPECT_MATERIALIZATION_BIN"] = str(Path(sys.argv[1]).resolve())
    test_layer_a_all_real_checkpoint_snapshots_zero_io_contracts()
    test_layer_a_pass0_missing_slot_and_unclassified_diagnostics_under_50ms()
    with tempfile.TemporaryDirectory(prefix="miv_snap_contracts_") as td:
        td_path = Path(td)
        test_snapshot_tool_local_and_http_range_zero_weight_bytes(td_path / "snap_tool")
        test_layer_b_downscaled_real_oq4e_snapshots_pack_and_materialize(td_path / "oq4e")
        test_layer_b_downscaled_real_bf16_nvfp4_fp8_snapshots_dry_run_and_encode(td_path / "enc")
    print("ALL DUAL-LAYER SNAPSHOT CONTRACT TESTS PASSED")
