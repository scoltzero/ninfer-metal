#!/usr/bin/env python3
"""Unit tests for universal DFlash2 quantization (BF16 / Q8 / MIVFP4 + optional SpinQuant R_1)."""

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


def _bf16_bytes(arr: np.ndarray) -> bytes:
    return ma._float32_to_bf16_u16(np.asarray(arr, dtype=np.float32)).tobytes(order="C")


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


def _make_dflash2_checkpoint(
    out_dir: Path,
    *,
    num_layers: int = 2,
    h: int = 128,
    inter: int = 256,
    q_heads: int = 2,
    kv_heads: int = 1,
    head_dim: int = 64,
    taps: int = 3,
    vocab: int = 64,
    seed: int = 20261130,
) -> tuple[Path, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    q = q_heads * head_dim
    kv = kv_heads * head_dim
    conv_group = 16
    sel_rank = 32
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
        "sliding_window": 256,
        "rms_norm_eps": 1e-6,
        "layer_types": ["sliding_attention"] * num_layers,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": conv_group,
            "conv_kernel_size": 2,
            "mask_token_id": vocab - 1,
            "selector_rank": sel_rank,
            "selector_top_k": 16,
            "target_layer_ids": list(range(taps)),
        },
        "num_target_layers": taps + 2,
    }
    raw_arrays: dict[str, np.ndarray] = {}

    def _add(name: str, shape: list[int], scale: float = 0.08, ones: bool = False) -> None:
        arr = (
            rng.uniform(0.8, 1.2, size=shape).astype(np.float32)
            if ones
            else rng.normal(0.0, scale, size=shape).astype(np.float32)
        )
        raw_arrays[name] = arr

    _add("fc.weight", [h, taps * h])
    _add("hidden_norm.weight", [h], ones=True)
    _add("norm.weight", [h], ones=True)
    _add("candidate_selector.hidden_projection.weight", [sel_rank, h])
    _add("candidate_selector.predecessor_codebook", [vocab, sel_rank])
    _add("candidate_selector.successor_codebook", [vocab, sel_rank])

    for l_i in range(num_layers):
        p = f"layers.{l_i}."
        _add(p + "input_layernorm.weight", [h], ones=True)
        _add(p + "post_attention_layernorm.weight", [h], ones=True)
        _add(p + "self_attn.q_proj.weight", [q, h])
        _add(p + "self_attn.k_proj.weight", [kv, h])
        _add(p + "self_attn.v_proj.weight", [kv, h])
        _add(p + "self_attn.q_norm.weight", [head_dim], ones=True)
        _add(p + "self_attn.k_norm.weight", [head_dim], ones=True)
        _add(p + "self_attn.o_proj.weight", [h, q])
        _add(p + "mlp.gate_proj.weight", [inter, h])
        _add(p + "mlp.up_proj.weight", [inter, h])
        _add(p + "mlp.down_proj.weight", [h, inter])
        # Inject channel scale skew to exercise AWQ coupled smoothing
        raw_arrays[p + "mlp.up_proj.weight"][[1, 17], :] *= 4.0
        raw_arrays[p + "mlp.down_proj.weight"][:, [1, 17]] /= 4.0
        _add(p + "attention_conv.base_kernel", [2, 2, h])
        _add(p + "attention_conv.kernel_projection.weight", [4 * h // conv_group, h])
        _add(p + "mlp_conv.base_kernel", [2, 2, h])
        _add(p + "mlp_conv.kernel_projection.weight", [4 * h // conv_group, h])

    st_tensors = {k: ("BF16", list(v.shape), _bf16_bytes(v)) for k, v in raw_arrays.items()}
    _write_safetensors(out_dir / "model.safetensors", st_tensors)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "REVISION").write_text("test-rev-dflash2\n", encoding="utf-8")
    return out_dir, raw_arrays


def _make_orthogonal_r1(h: int, seed: int = 77) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q_mat, _ = np.linalg.qr(rng.normal(size=(h, h)).astype(np.float64))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    return np.ascontiguousarray(q_mat, dtype=np.float32)


def test_dflash2_q8_and_mivfp4_with_r1_and_standalone(tmp_path: Path) -> None:
    h = 128
    ckpt, raw_arrays = _make_dflash2_checkpoint(tmp_path / "df_src", num_layers=2, h=h, inter=256)
    r1 = _make_orthogonal_r1(h)

    basis_path = tmp_path / "miv_rotation_basis.safetensors"
    _write_safetensors(
        basis_path,
        {"spinquant.r1": ("F32", [h, h], r1.astype("<f4").tobytes(order="C"))},
    )
    loaded_r1 = ma.load_r1_from_rotation_basis(basis_path)
    np.testing.assert_allclose(loaded_r1, r1, rtol=0.0, atol=0.0)

    # Classifier & Estimator
    cls = mq.classify_mivfp4_source(ckpt)
    assert cls.kind == "dflash2"
    est_bf16 = mq.estimate_mivfp4_job(ckpt, dflash2_quant="bf16")
    est_q8 = mq.estimate_mivfp4_job(ckpt, dflash2_quant="q8")
    est_miv = mq.estimate_mivfp4_job(ckpt, dflash2_quant="mivfp4")
    assert est_bf16["output_size_bytes"] > est_q8["output_size_bytes"] > est_miv["output_size_bytes"]
    assert est_q8["effective_bpw"] == pytest.approx(8.5, abs=0.15)
    assert est_miv["effective_bpw"] == pytest.approx(4.5, abs=0.15)

    # 1) Q8 + R1 via encoder helper
    q8_dir = tmp_path / "df_q8_r1"
    rep_q8 = mq.quantize_to_mivfp4(
        ckpt,
        q8_dir,
        "test/df-q8",
        dflash2_quant="q8",
        rotation_basis=basis_path,
        jobs=2,
    )
    q8_art = q8_dir / "model.miv"
    assert q8_art.is_file()
    assert (q8_dir / "model_pack.json").is_file()
    assert rep_q8["dflash2_quant"] == "q8"
    assert rep_q8["spinquant_r1_applied"] is True
    assert rep_q8["fwht64_objects"] == 0
    assert rep_q8["aggregate_sqnr_db"] > 45.0

    _, man_q8 = ma.read_artifact(q8_art, verify_payload=True)
    assert man_q8["model"]["source_profile"] == "dflash2_q8"
    objs_q8 = {o["name"]: o for o in man_q8["objects"]}
    assert objs_q8["dflash2.fc.weight"]["format"] == "oq_affine_q8_g64_bf16_v1"
    assert objs_q8["dflash2.fc.weight"]["layout"] == "oq_nax_lane_g64_v2"
    for l_i in range(2):
        for suf in (
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ):
            o = objs_q8[f"dflash2.layers.{l_i}.{suf}"]
            assert o["format"] == "oq_affine_q8_g64_bf16_v1"
            assert o["layout"] == "oq_nax_lane_g64_v2"
            assert o.get("input_transform", "none") == "none"
        for small in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "attention_conv.base_kernel",
            "attention_conv.kernel_projection.weight",
            "mlp_conv.base_kernel",
            "mlp_conv.kernel_projection.weight",
        ):
            assert objs_q8[f"dflash2.layers.{l_i}.{small}"]["format"] == "direct_bf16_v1"
    for gsmall in (
        "dflash2.hidden_norm.weight",
        "dflash2.norm.weight",
        "dflash2.candidate_selector.hidden_projection.weight",
        "dflash2.candidate_selector.predecessor_codebook",
        "dflash2.candidate_selector.successor_codebook",
    ):
        assert objs_q8[gsmall]["format"] == "direct_bf16_v1"

    # Verify R_1 absorption on decoded Q8 fc.weight: (x R_1) @ fc_q8^T ≈ x @ fc_orig^T
    fc_dec_rows = np.stack(
        [ma.decode_artifact_row(q8_art, man_q8, "dflash2.fc.weight", r, 0, 3 * h) for r in range(h)],
        axis=0,
    ).astype(np.float32)
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 0.5, size=(4, 3 * h)).astype(np.float32)
    x_rot = (x.reshape(4, 3, h) @ r1).reshape(4, 3 * h)
    ref_out = x @ raw_arrays["fc.weight"].T
    got_out = x_rot @ fc_dec_rows.T
    rel_l2 = float(np.linalg.norm(got_out - ref_out) / np.linalg.norm(ref_out))
    assert rel_l2 < 0.01

    # 2) MIVFP4 + AWQ + FWHT-64 + R1
    miv_dir = tmp_path / "df_mivfp4_r1"
    rep_miv = mq.quantize_to_mivfp4(
        ckpt,
        miv_dir,
        "test/df-mivfp4",
        dflash2_quant="mivfp4",
        rotation_basis=basis_path,
        jobs=2,
    )
    miv_art = miv_dir / "model.miv"
    assert miv_art.is_file()
    assert rep_miv["dflash2_quant"] == "mivfp4"
    assert rep_miv["spinquant_r1_applied"] is True
    assert rep_miv["awq_smoothed_layers"] == 2
    assert rep_miv["fwht64_objects"] == 4  # 2 layers * (o_proj + down_proj)
    assert rep_miv["artifact_bytes"] < rep_q8["artifact_bytes"]

    _, man_miv = ma.read_artifact(miv_art, verify_payload=True)
    assert man_miv["model"]["source_profile"] == "dflash2_mivfp4"
    objs_miv = {o["name"]: o for o in man_miv["objects"]}
    assert objs_miv["dflash2.fc.weight"]["format"] == "mivfp4_gauss_g64_s16_v1"
    assert objs_miv["dflash2.fc.weight"]["layout"] == "mivfp4_nax_lane_g64_v2"
    assert objs_miv["dflash2.layers.0.self_attn.o_proj.weight"]["input_transform"] == "fwht64"
    assert objs_miv["dflash2.layers.0.mlp.down_proj.weight"]["input_transform"] == "fwht64"
    assert objs_miv["dflash2.layers.0.mlp.up_proj.weight"].get("input_transform", "none") == "none"

    # Verify AWQ smoothing identity + FWHT-64 unrotation on MLP layer 0
    gate_w = np.stack(
        [ma.decode_artifact_row(miv_art, man_miv, "dflash2.layers.0.mlp.gate_proj.weight", r, 0, h) for r in range(256)],
        axis=0,
    ).astype(np.float32)
    up_w = np.stack(
        [ma.decode_artifact_row(miv_art, man_miv, "dflash2.layers.0.mlp.up_proj.weight", r, 0, h) for r in range(256)],
        axis=0,
    ).astype(np.float32)
    down_w = np.stack(
        [ma.decode_artifact_row(miv_art, man_miv, "dflash2.layers.0.mlp.down_proj.weight", r, 0, 256) for r in range(h)],
        axis=0,
    ).astype(np.float32)
    x_mlp = rng.normal(0.0, 0.5, size=(4, h)).astype(np.float32)

    def _swiglu_mlp(xm: np.ndarray, g: np.ndarray, u: np.ndarray, d: np.ndarray) -> np.ndarray:
        gp = xm @ g.T
        sig = 1.0 / (1.0 + np.exp(-gp))
        return ((gp * sig) * (xm @ u.T)) @ d.T

    ref_mlp = _swiglu_mlp(
        x_mlp,
        raw_arrays["layers.0.mlp.gate_proj.weight"],
        raw_arrays["layers.0.mlp.up_proj.weight"],
        raw_arrays["layers.0.mlp.down_proj.weight"],
    )
    got_mlp = _swiglu_mlp(x_mlp, gate_w, up_w, down_w)
    mlp_rel = float(np.linalg.norm(got_mlp - ref_mlp) / np.linalg.norm(ref_mlp))
    assert mlp_rel < 0.20
    # Verify FWHT-64 unrotation on o_proj matches original within 4-bit quantization noise
    o_w = np.stack(
        [ma.decode_artifact_row(miv_art, man_miv, "dflash2.layers.0.self_attn.o_proj.weight", r, 0, h) for r in range(h)],
        axis=0,
    ).astype(np.float32)
    o_rel = float(
        np.linalg.norm(o_w - raw_arrays["layers.0.self_attn.o_proj.weight"])
        / np.linalg.norm(raw_arrays["layers.0.self_attn.o_proj.weight"])
    )
    assert o_rel < 0.15

    # 3) Standalone Q8 (no R_1, for oQ4e/MXFP4 target) via packer write_artifact directly
    standalone_art = tmp_path / "df_standalone_q8.miv"
    src = ma.SafeTensorSource(ckpt, None)
    try:
        rep_sa = ma.write_artifact(
            src,
            standalone_art,
            "test/df-standalone-q8",
            "auto",
            artifact_version=ma.VERSION_V2,
            nax_pretile=True,
            dflash2_quant="q8",
        )
    finally:
        src.close()
    assert rep_sa["spinquant_r1_applied"] is False
    assert rep_sa["dflash2_quant"] == "q8"
    _, man_sa = ma.read_artifact(standalone_art, verify_payload=True)
    fc_sa = np.stack(
        [ma.decode_artifact_row(standalone_art, man_sa, "dflash2.fc.weight", r, 0, 3 * h) for r in range(h)],
        axis=0,
    ).astype(np.float32)
    sa_rel = float(np.linalg.norm(fc_sa - raw_arrays["fc.weight"]) / np.linalg.norm(raw_arrays["fc.weight"]))
    assert sa_rel < 0.01


def test_dflash2_8_layer_inspection_and_q8_packing(tmp_path: Path) -> None:
    ckpt, _ = _make_dflash2_checkpoint(tmp_path / "df_8l", num_layers=8, h=128, inter=256)
    insp = ma.inspect_source_checkpoint(ckpt)
    assert insp["eligible"] is True
    assert insp["topology"] == "dflash2_draft"
    out_art = tmp_path / "df_8l_q8.miv"
    src = ma.SafeTensorSource(ckpt, None)
    try:
        rep = ma.write_dflash2_artifact(src, out_art, "test/df-8l", dflash2_quant="q8", nax_pretile=True, jobs=2)
    finally:
        src.close()
    assert rep["dflash2_quant"] == "q8"
    assert rep["formats"]["oq_affine_q8_g64_bf16_v1"] == 1 + 8 * 7
    _, man = ma.read_artifact(out_art, verify_payload=True)
    assert len(man["objects"]) == rep["object_count"]


def test_dflash2_qwen4_target_model_dir_awq_only_basis(tmp_path: Path) -> None:
    """Verify `--target-model-dir` with Qwen3.8-Flash-Next style AWQ-only rotation basis & wide Q > H."""
    h = 128
    ckpt, _ = _make_dflash2_checkpoint(tmp_path / "df_qwen4", num_layers=2, h=h, inter=256)
    # Widen Q heads so num_attention_heads * head_dim (16 * 16 = 256) > hidden_size (128),
    # matching Qwen3.8-Flash-Next-DFlash2 (32 * 128 = 4096 > 2560).
    cfg = json.loads((ckpt / "config.json").read_text())
    cfg["num_attention_heads"] = 8
    cfg["num_key_value_heads"] = 2
    cfg["head_dim"] = 32  # 8 * 32 = 256 > h=128
    cfg["num_target_layers"] = 48
    cfg["dflash_config"]["target_layer_ids"] = [5, 15, 45]
    (ckpt / "config.json").write_text(json.dumps(cfg, indent=2))
    # Regenerate safetensors with q_proj [256, 128], o_proj [128, 256], q/k_norm [32], k/v_proj [64, 128].
    rng = np.random.default_rng(99)
    st_entries: dict[str, tuple[str, list[int], bytes]] = {}
    with open(ckpt / "model.safetensors", "rb") as fh:
        hdr_len = int.from_bytes(fh.read(8), "little")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        body = fh.read()
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        o0, o1 = meta["data_offsets"]
        st_entries[name] = (meta["dtype"], list(meta["shape"]), body[o0:o1])
    for l_i in range(2):
        pfx = f"layers.{l_i}.self_attn."
        for k_sub, shp in (
            ("q_proj.weight", [256, h]),
            ("k_proj.weight", [64, h]),
            ("v_proj.weight", [64, h]),
            ("o_proj.weight", [h, 256]),
            ("q_norm.weight", [32]),
            ("k_norm.weight", [32]),
        ):
            arr = rng.normal(0.0, 0.05, size=shp).astype(np.float32)
            u16 = (arr.view(np.uint32) >> 16).astype(np.uint16)
            st_entries[pfx + k_sub] = ("BF16", shp, u16.tobytes())
    _write_safetensors(ckpt / "model.safetensors", st_entries)

    tgt_dir = tmp_path / "Qwen3.8-Flash-Next-MIVFP4e-P3"
    tgt_dir.mkdir(parents=True)
    (tgt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "text_config": {
                    "hidden_size": h,
                    "vocab_size": cfg["vocab_size"],
                    "num_hidden_layers": 48,
                    "hc_count": 4,
                },
            }
        )
    )
    # AWQ-only miv_rotation_basis.safetensors (NO spinquant.r1!)
    _write_safetensors(
        tgt_dir / "miv_rotation_basis.safetensors",
        {"awq.layer.0.moe_shared_mlp_down": ("F32", [64], np.ones(64, dtype="<f4").tobytes())},
    )

    insp = ma.inspect_source_checkpoint(ckpt, target_model_dir=tgt_dir)
    assert insp["eligible"] is True
    assert insp["graph_gate"]["target_compatible"] is True

    tgt_cfg, r1_opt = ma.resolve_dflash2_target_model(tgt_dir)
    assert tgt_cfg is not None
    assert r1_opt is None

    for dq in ("q8", "mivfp4"):
        out_dir = tmp_path / f"df_out_{dq}"
        src = ma.SafeTensorSource(ckpt, None)
        try:
            rep = ma.write_dflash2_artifact(
                src,
                out_dir,
                "incoai/Qwen3.8-Flash-Next-DFlash2",
                dflash2_quant=dq,
                r1_f32=r1_opt,
                target_config=tgt_cfg,
                nax_pretile=True,
                jobs=2,
            )
        finally:
            src.close()
        assert rep["spinquant_r1_applied"] is False
        assert (out_dir / "model.miv").is_file()
        assert (out_dir / "config.json").is_file()
        assert (out_dir / "model_pack.json").is_file()
        summary, _ = ma.read_artifact(out_dir, verify_payload=True)
        assert summary["payload_verified"] is True


def test_dflash2_preserves_is_causal_and_recommends_bf16_for_qwen4_35b_a3b(tmp_path: Path) -> None:
    ckpt, _ = _make_dflash2_checkpoint(tmp_path / "df_causal", num_layers=2, h=128, inter=256)
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    cfg["is_causal"] = True
    (ckpt / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    out_dir = tmp_path / "df_causal_bf16_out"
    src = ma.SafeTensorSource(ckpt, None)
    try:
        ma.write_dflash2_artifact(
            src,
            out_dir,
            "Qwen/Qwen4-35B-A3B-DFlash2",
            dflash2_quant="bf16",
            nax_pretile=True,
            jobs=2,
        )
    finally:
        src.close()
    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["is_causal"] is True

    # Legacy checkpoints with is_causal=False must also preserve False (no regression).
    legacy_ckpt, _ = _make_dflash2_checkpoint(tmp_path / "df_noncausal", num_layers=2, h=128, inter=256)
    lcfg = json.loads((legacy_ckpt / "config.json").read_text(encoding="utf-8"))
    lcfg["is_causal"] = False
    (legacy_ckpt / "config.json").write_text(json.dumps(lcfg, indent=2), encoding="utf-8")
    lout = tmp_path / "df_noncausal_out"
    lsrc = ma.SafeTensorSource(legacy_ckpt, None)
    try:
        ma.write_dflash2_artifact(
            lsrc,
            lout,
            "Qwen/Qwen3.8-27B-DFlash2",
            dflash2_quant="bf16",
            nax_pretile=True,
            jobs=2,
        )
    finally:
        lsrc.close()
    assert json.loads((lout / "config.json").read_text(encoding="utf-8"))["is_causal"] is False

    # Invalid non-boolean is_causal must fail fast in both classifier and packer.
    bad_ckpt, _ = _make_dflash2_checkpoint(tmp_path / "df_bad_causal", num_layers=2, h=128, inter=256)
    bad_cfg = json.loads((bad_ckpt / "config.json").read_text(encoding="utf-8"))
    bad_cfg["is_causal"] = "true"
    (bad_ckpt / "config.json").write_text(json.dumps(bad_cfg, indent=2), encoding="utf-8")
    bad_cls = mq.classify_mivfp4_source(bad_ckpt)
    assert bad_cls.kind == "unsupported"
    bad_src = ma.SafeTensorSource(bad_ckpt, None)
    try:
        with pytest.raises(ValueError):
            ma.write_dflash2_artifact(
                bad_src,
                tmp_path / "df_bad_out",
                "bad/dflash2",
                dflash2_quant="bf16",
                jobs=2,
            )
    finally:
        bad_src.close()

    # Qwen4-35B-A3B DFlash2 geometry (h=2048, inter=6144, L=5, 5 taps) recommends native BF16.
    q4_cfg = dict(cfg)
    q4_cfg.update({"hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 5})
    q4_cfg["dflash_config"] = dict(cfg["dflash_config"], target_layer_ids=[19, 23, 27, 31, 35])
    q4_cls = mq.classify_mivfp4_headers(q4_cfg, {})
    assert q4_cls.kind == "dflash2"
    assert q4_cls.recommended_tier == "bf16"


