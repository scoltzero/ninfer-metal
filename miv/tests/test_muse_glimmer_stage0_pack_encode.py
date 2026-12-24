#!/usr/bin/env python3
"""Stage 0 unit tests for Muse-Glimmer-1.5-30B + DFlash2 packing & MIVFP4e encoding."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / "packer", _ROOT / "encoder"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m5_artifact as ma  # noqa: E402
import m5_mivfp4_quantize as mq  # noqa: E402


def _bf16_u16(arr: np.ndarray) -> np.ndarray:
    return ma._float32_to_bf16_u16(np.asarray(arr, dtype=np.float32))


def _bf16_bytes(arr: np.ndarray) -> bytes:
    return _bf16_u16(arr).tobytes(order="C")


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {}
    off = 0
    for name in sorted(tensors):
        dt, shp, raw = tensors[name]
        header[name] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hdr_b = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    hdr_b += b" " * (-len(hdr_b) % 8)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_b)))
        fh.write(hdr_b)
        for name in sorted(tensors):
            fh.write(tensors[name][2])


def _read_miv_manifest(path: Path) -> tuple[dict, bytes]:
    _, manifest = ma.read_artifact(path, verify_payload=False)
    return manifest, path.read_bytes()


def _make_muse_glimmer_checkpoint(
    out_dir: Path,
    *,
    num_layers: int = 4,
    h: int = 128,
    inter: int = 256,
    q_heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 32,
    vocab: int = 512,
    seed: int = 20261224,
) -> tuple[Path, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    q_dim = q_heads * head_dim
    kv_dim = kv_heads * head_dim
    layer_types = ["sliding_attention"] * (num_layers - 1) + ["full_attention"]
    layer_rope_theta = [500000.0] * (num_layers - 1) + [0]

    cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "dtype": "bfloat16",
        "image_token_id": vocab - 2,
        "video_token_id": vocab - 3,
        "model_type": "muse_glimmer",
        "out_hidden_size": 64,
        "projector_hidden_act": "gelu",
        "projector_hidden_size": 64,
        "text_config": {
            "attention_bias": False,
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "final_logit_softcapping": 20.0,
            "head_dim": head_dim,
            "hidden_activation": "silu",
            "hidden_size": h,
            "intermediate_size": inter,
            "layer_rope_theta": layer_rope_theta,
            "layer_types": layer_types,
            "max_position_embeddings": 4096,
            "model_type": "muse_glimmer_text",
            "num_attention_heads": q_heads,
            "num_hidden_layers": num_layers,
            "num_key_value_heads": kv_heads,
            "output_multiplier": 0.19611613513818404,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 2048,
            "tie_word_embeddings": False,
            "vocab_size": vocab,
        },
        "vision_config": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "model_type": "muse_glimmer_vision",
        },
    }
    raw_arrays: dict[str, np.ndarray] = {}

    def _add(name: str, shape: list[int], scale: float = 0.08, *, mean: float = 0.0) -> None:
        arr = rng.normal(mean, scale, size=shape).astype(np.float32)
        if shape[0] >= 16 and len(shape) == 2:
            # Inject mild channel variation so Pre-Norm AWQ chooses non-trivial scales != 1.0
            ch_scale = np.linspace(0.4, 2.5, shape[1], dtype=np.float32)
            arr = arr * ch_scale[None, :]
        raw_arrays[name] = arr

    _add("model.language_model.embed_tokens.weight", [vocab, h], scale=0.05)
    _add("lm_head.weight", [vocab, h], scale=0.05)
    # Standard RMSNorm (+0.0) final norm centered near 1.0
    raw_arrays["model.language_model.norm.weight"] = rng.uniform(0.85, 1.15, size=[h]).astype(np.float32)

    for l_idx in range(num_layers):
        lp = f"model.language_model.layers.{l_idx}."
        # CenteredRMSNorm (+1.0) weights centered near 0.0
        for ns in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ):
            raw_arrays[lp + ns] = rng.normal(0.0, 0.08, size=[h]).astype(np.float32)
        _add(lp + "self_attn.q_proj.weight", [q_dim, h])
        _add(lp + "self_attn.k_proj.weight", [kv_dim, h])
        _add(lp + "self_attn.v_proj.weight", [kv_dim, h])
        _add(lp + "self_attn.gate_proj.weight", [q_dim, h])
        _add(lp + "self_attn.o_proj.weight", [h, q_dim])
        _add(lp + "mlp.gate_proj.weight", [inter, h])
        _add(lp + "mlp.up_proj.weight", [inter, h])
        _add(lp + "mlp.down_proj.weight", [h, inter])

    # Vision tower + adapter + projection (must classify as vision, never text linear)
    _add("model.vision_tower.layers.0.attn.q_proj.weight", [64, 64])
    raw_arrays["model.vision_tower.layers.0.attn.q_proj.bias"] = rng.normal(0.0, 0.02, size=[64]).astype(np.float32)
    _add("model.vision_adapter.fc1.weight", [64, 64])
    _add("model.vision_adapter.fc2.weight", [64, 64])
    _add("model.vision_projection.weight", [h, 64])

    tensors = {k: ("BF16", list(v.shape), _bf16_bytes(v)) for k, v in raw_arrays.items()}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _write_safetensors(out_dir / "model.safetensors", tensors)
    return out_dir, raw_arrays


def _make_muse_dflash2_checkpoint(
    out_dir: Path,
    *,
    num_layers: int = 2,
    h: int = 128,
    inter: int = 256,
    q_heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 32,
    taps: tuple[int, ...] = (0, 2),
    vocab: int = 512,
    seed: int = 20261225,
) -> Path:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    q = q_heads * head_dim
    kv = kv_heads * head_dim
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "is_causal": False,
        "dtype": "bfloat16",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "max_position_embeddings": 4096,
        "sliding_window": 2048,
        "rms_norm_eps": 1e-5,
        "layer_types": ["sliding_attention"] * num_layers,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "dflash_config": {
            "block_size": 16,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": vocab - 1,
            "selector_rank": 32,
            "selector_top_k": 16,
            "target_layer_ids": list(taps),
        },
        "num_target_layers": 4,
    }
    raw: dict[str, tuple[str, list[int], bytes]] = {}

    def _add(name: str, shape: list[int], scale: float = 0.06, ones: bool = False) -> None:
        arr = (
            rng.uniform(0.85, 1.15, size=shape).astype(np.float32)
            if ones
            else rng.normal(0.0, scale, size=shape).astype(np.float32)
        )
        raw[name] = ("BF16", shape, _bf16_bytes(arr))

    _add("fc.weight", [h, len(taps) * h])
    _add("hidden_norm.weight", [h], ones=True)
    _add("norm.weight", [h], ones=True)
    _add("candidate_selector.hidden_projection.weight", [32, h])
    _add("candidate_selector.predecessor_codebook", [vocab, 32])
    _add("candidate_selector.successor_codebook", [vocab, 32])
    for l_idx in range(num_layers):
        lp = f"layers.{l_idx}."
        _add(lp + "input_layernorm.weight", [h], ones=True)
        _add(lp + "post_attention_layernorm.weight", [h], ones=True)
        _add(lp + "self_attn.q_norm.weight", [head_dim], ones=True)
        _add(lp + "self_attn.k_norm.weight", [head_dim], ones=True)
        _add(lp + "self_attn.q_proj.weight", [q, h])
        _add(lp + "self_attn.k_proj.weight", [kv, h])
        _add(lp + "self_attn.v_proj.weight", [kv, h])
        _add(lp + "self_attn.o_proj.weight", [h, q])
        _add(lp + "mlp.gate_proj.weight", [inter, h])
        _add(lp + "mlp.up_proj.weight", [inter, h])
        _add(lp + "mlp.down_proj.weight", [h, inter])
        _add(lp + "attention_conv.base_kernel", [2, 2, h])
        _add(lp + "attention_conv.kernel_projection.weight", [32, h])
        _add(lp + "mlp_conv.base_kernel", [2, 2, h])
        _add(lp + "mlp_conv.kernel_projection.weight", [32, h])

    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _write_safetensors(out_dir / "model.safetensors", raw)
    return out_dir


def _extract_direct_bf16_f32(miv_path: Path, obj: dict) -> np.ndarray:
    pl = obj["planes"][0]
    with miv_path.open("rb") as fh:
        hdr = fh.read(ma.HEADER_BYTES)
        payload_offset = int(ma.HEADER_STRUCT.unpack(hdr)[5])
        fh.seek(payload_offset + int(pl["offset"]))
        data = fh.read(int(pl["bytes"]))
    return _bf16_to_f32(np.frombuffer(data, dtype="<u2")).reshape(obj["shape"])


def test_muse_glimmer_dry_run_and_vision_classification(tmp_path: Path) -> None:
    src_dir, _ = _make_muse_glimmer_checkpoint(tmp_path / "muse_bf16")
    plan_mm = mq.plan_mivfp4_encode(src_dir, tier="mivfp4e", closed_loop=True, fwht64=True)
    assert plan_mm["valid"] is True
    assert plan_mm["source_plan"]["missing_required_slots"] == []
    assert plan_mm["source_plan"]["unclassified_tensors"] == []
    assert plan_mm["source_plan"]["component_tensor_counts"]["vision"] == 5
    assert plan_mm["pass1_calibration"]["enabled"] is True
    assert plan_mm["pass2_artifact"]["format_histogram"]["oq_affine_q8_g64_bf16_v1"] == 9  # 1 embed + 4*(k+v)
    assert plan_mm["pass2_artifact"]["fwht64_objects"] == 32  # 4 layers * 8 projections

    # Strip non-text removes vision_tower, vision_adapter, and vision_projection
    plan_txt = mq.plan_mivfp4_encode(
        src_dir, tier="mivfp4e", closed_loop=True, fwht64=True, strip_non_text=True
    )
    assert plan_txt["valid"] is True
    assert plan_txt["source_plan"]["skipped_non_text_count"] == 5
    assert plan_txt["pass2_artifact"]["component_object_counts"].get("vision", 0) == 0


def test_muse_glimmer_encode_invariants_and_resume(tmp_path: Path) -> None:
    src_dir, raw_arrays = _make_muse_glimmer_checkpoint(tmp_path / "muse_bf16")
    out_dir = tmp_path / "muse_mivfp4e"
    rep = mq.quantize_to_mivfp4(
        src_dir,
        out_dir,
        "local/muse-test",
        tier="mivfp4e",
        closed_loop=True,
        fwht64=True,
        nax_pretile=True,
        target_bpw=4.60,
        calibration_samples=2,
        calibration_seq_len=16,
    )
    assert rep["spinquant"]["enabled"] is False
    assert rep["spinquant"]["spinquant_r1_skipped_reason"] == "muse_glimmer_sandwich_norm"
    assert rep["fwht64_rotated_objects"] == 32

    art_path = out_dir / "model.miv"
    _, manifest = ma.read_artifact(art_path, verify_payload=True)
    objs = {o["name"]: o for o in manifest["objects"]}

    # Embed is Q8 rowsplit, unrotated
    emb = objs["model.language_model.embed_tokens.weight"]
    assert emb["format"] == "oq_affine_q8_g64_bf16_v1"
    assert emb["layout"] == "oq_rowsplit_k128_v1"
    assert emb.get("input_transform", "none") == "none"

    # lm_head is Q4 NAX lane v2, unrotated
    lm_head = objs["lm_head"]
    assert lm_head["format"] == "oq_affine_q4_g64_bf16_v1"
    assert lm_head["layout"] == "oq_nax_lane_g64_v2"
    assert lm_head.get("input_transform", "none") == "none"

    # k_proj & v_proj forced Q8 with FWHT-64
    for l_idx in range(4):
        for kv_s in ("k_proj", "v_proj"):
            obj = objs[f"model.language_model.layers.{l_idx}.self_attn.{kv_s}"]
            assert obj["format"] == "oq_affine_q8_g64_bf16_v1"
            assert obj["layout"] == "oq_nax_lane_g64_v2"
            assert obj["input_transform"] == "fwht64"
        for p_s in (
            "self_attn.q_proj",
            "self_attn.gate_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ):
            obj = objs[f"model.language_model.layers.{l_idx}.{p_s}"]
            assert obj["input_transform"] == "fwht64"

    # fwht64_targets lists all rotated projection roles
    targets = set(manifest["format_features"]["fwht64_targets"])
    for expected in (
        "attention_q",
        "attention_k",
        "attention_v",
        "attention_gate",
        "attention_o",
        "mlp_gate",
        "mlp_up",
        "mlp_down",
    ):
        assert expected in targets

    # Vision adapter & projection preserved as direct_bf16_v1
    for vn in (
        "model.vision_tower.layers.0.attn.q_proj.weight",
        "model.vision_adapter.fc1.weight",
        "model.vision_adapter.fc2.weight",
        "model.vision_projection.weight",
    ):
        assert objs[vn]["format"] == "direct_bf16_v1"

    # final_norm untouched (exact raw BF16 equality)
    fn_out = _extract_direct_bf16_f32(art_path, objs["model.language_model.norm.weight"])
    fn_ref = _bf16_to_f32(_bf16_u16(raw_arrays["model.language_model.norm.weight"]))
    assert np.allclose(fn_out, fn_ref, atol=0.0, rtol=0.0)

    # Pre-Norm AWQ algebraic invariance on layer 0 input_layernorm <-> k_proj (in Q8)
    basis_path = out_dir / "miv_rotation_basis.safetensors"
    assert basis_path.is_file()
    basis_raw = basis_path.read_bytes()
    b_hlen = struct.unpack_from("<Q", basis_raw, 0)[0]
    b_hdr = json.loads(basis_raw[8 : 8 + b_hlen].decode("utf-8"))
    b_base = 8 + b_hlen
    assert "awq.layer.0.input_layernorm" in b_hdr
    assert "awq.layer.0.pre_feedforward_layernorm" in b_hdr
    b0, b1 = b_hdr["awq.layer.0.input_layernorm"]["data_offsets"]
    s_in = np.frombuffer(basis_raw[b_base + b0 : b_base + b1], dtype="<f4").copy()
    in_norm_new = _extract_direct_bf16_f32(
        art_path, objs["model.language_model.layers.0.input_layernorm.weight"]
    )
    gamma_old = raw_arrays["model.language_model.layers.0.input_layernorm.weight"] + 1.0
    gamma_new = in_norm_new + 1.0
    assert np.allclose(gamma_new * s_in, gamma_old, rtol=2e-2, atol=2e-2)

    # Stop-after-layer + resume yields identical artifact_sha256
    res_dir = tmp_path / "muse_resumed"
    st = mq.quantize_to_mivfp4(
        src_dir,
        res_dir,
        "local/muse-test",
        tier="mivfp4e",
        closed_loop=True,
        fwht64=True,
        nax_pretile=True,
        target_bpw=4.60,
        calibration_samples=2,
        calibration_seq_len=16,
        stop_after_layer=1,
    )
    assert st["status"] == "stopped_after_layer"
    rep_res = mq.quantize_to_mivfp4(
        src_dir,
        res_dir,
        "local/muse-test",
        tier="mivfp4e",
        closed_loop=True,
        fwht64=True,
        nax_pretile=True,
        target_bpw=4.60,
        calibration_samples=2,
        calibration_seq_len=16,
        resume=True,
    )
    assert rep_res["artifact_sha256"] == rep["artifact_sha256"]

    # Companion DFlash2 (bf16 / q8 / mivfp4) compatibility against Muse target model dir
    df_src = _make_muse_dflash2_checkpoint(tmp_path / "muse_df_src")
    for dq in ("bf16", "q8", "mivfp4"):
        df_out = tmp_path / f"muse_df_{dq}"
        df_rep = mq.quantize_to_mivfp4(
            df_src,
            df_out,
            f"local/muse-df-{dq}",
            dflash2_quant=dq,
            nax_pretile=True,
            target_model_dir=out_dir,
        )
        assert (df_out / "model.miv").is_file()
        _, df_manifest = ma.read_artifact(df_out / "model.miv", verify_payload=True)
        assert df_manifest["model"]["source_profile"] == f"dflash2_{dq}"
        assert df_manifest["model"].get("spinquant_r1_applied", False) is False
        assert df_rep["artifact_bytes"] > 0
