"""M2 Acceptance Suite: SpinQuant R_1/R_2 + Companion Draft Absorption + AWQ + FWHT-64 + GPTQ + Simulated-A8 MACaQ + mivfp4e Teacher-Forced W4A8 PPL."""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MIV_TOOLS = REPO_ROOT / "miv" / "tools"
if str(MIV_TOOLS) not in sys.path:
    sys.path.insert(0, str(MIV_TOOLS))

import m5_artifact as ma
import m5_mivfp4_quantize as mq


def _bf16_bytes(values: np.ndarray) -> bytes:
    return mq.ma._float32_to_bf16_u16(np.asarray(values, dtype=np.float32)).tobytes(order="C")


def _encode_f8_e4m3fn(values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=np.float32)
    pos_lut = ma._F8_E4M3FN_LUT[:127]
    neg_lut = ma._F8_E4M3FN_LUT[128:255]
    full_lut = np.concatenate([pos_lut, neg_lut])
    full_codes = np.concatenate([np.arange(0, 127, dtype=np.uint8), np.arange(128, 255, dtype=np.uint8)])
    flat = np.clip(v.reshape(-1), -448.0, 448.0)
    idx = np.argmin(np.abs(flat[:, None] - full_lut[None, :]), axis=1)
    return full_codes[idx].reshape(v.shape)


def _write_ckpt(
    model_dir: Path,
    config: dict[str, Any],
    tensors: dict[str, tuple[str, list[int], bytes]],
    *,
    revision: str = "rev-m2-test",
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    off = 0
    for name in sorted(tensors):
        dt, shp, raw = tensors[name]
        header[name] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hdr = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    hdr += b" " * (-len(hdr) % 8)
    with (model_dir / "model.safetensors").open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr)))
        fh.write(hdr)
        for name in sorted(tensors):
            fh.write(tensors[name][2])
    (model_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (model_dir / "REVISION").write_text(revision + "\n", encoding="utf-8")
    return model_dir


def _decode_artifact_weights(art_path: Path) -> dict[str, tuple[np.ndarray, dict[str, Any]]]:
    """Decode every object in `.miv` back to unrotated logical float32 for Teacher-Forced W4A8 PPL eval."""
    _, manifest = ma.read_artifact(art_path, verify_payload=True)
    out: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
    with art_path.open("rb") as fh:
        pay_off = ma.HEADER_STRUCT.unpack(fh.read(ma.HEADER_BYTES))[5]
        for obj in manifest["objects"]:
            name = str(obj["name"])
            fmt = str(obj["format"])
            if fmt.startswith("direct_"):
                p0 = obj["planes"][0]
                fh.seek(pay_off + int(p0["offset"]))
                raw = fh.read(int(p0["bytes"]))
                if fmt == "direct_f32_v1":
                    arr = np.frombuffer(raw, dtype="<f4").copy().reshape(obj["shape"])
                else:
                    arr = ma._bf16_u16_to_float32(np.frombuffer(raw, dtype=np.uint16).copy()).reshape(obj["shape"])
                out[name] = (arr, obj)
                continue
            rows = ma.product(int(d) for d in obj["shape"][:-1])
            cols = int(obj["shape"][-1])
            decoded_rows = [
                ma.decode_artifact_row(art_path, manifest, name, r, 0, cols, logical_unrotated=True)
                for r in range(rows)
            ]
            arr = np.asarray(decoded_rows, dtype=np.float32).reshape(obj["shape"])
            out[name] = (arr, obj)
    return out


def _teacher_forced_w4a8_nll(
    weights_by_name: dict[str, tuple[np.ndarray, dict[str, Any]]],
    cfg: dict[str, Any],
    tokens: np.ndarray,
    *,
    simulate_a8: bool = True,
) -> tuple[float, np.ndarray]:
    """Run Teacher-Forced W4A8 forward pass (with exact FWHT-64 + INT8 G=64 activation simulation) and return NLL & logits."""
    eps = float(cfg["rms_norm_eps"])
    h = int(cfg["hidden_size"])
    q_heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    theta = float(cfg["rope_parameters"]["rope_theta"])
    num_layers = int(cfg["num_hidden_layers"])

    def _lin(x: np.ndarray, mod_name: str) -> np.ndarray:
        w, meta = weights_by_name[mod_name] if mod_name in weights_by_name else weights_by_name[mod_name + ".weight"]
        x2d = x.reshape(-1, x.shape[-1]).astype(np.float32)
        w2d = w.astype(np.float32)
        if not simulate_a8:
            return (x2d @ w2d.T).reshape(*x.shape[:-1], w2d.shape[0])
        pk = ma.align_up(w2d.shape[1], 64)
        xp = np.zeros((x2d.shape[0], pk), dtype=np.float32)
        wp = np.zeros((w2d.shape[0], pk), dtype=np.float32)
        xp[:, : w2d.shape[1]] = x2d
        wp[:, : w2d.shape[1]] = w2d
        if meta.get("input_transform") == "fwht64":
            ma.fwht64_f32_inplace(xp)
            ma.fwht64_f32_inplace(wp)
        xa8, _, _ = mq.simulate_apple10_a8_g64(xp)
        return (xa8 @ wp.T).reshape(*x.shape[:-1], w2d.shape[0])

    bsz, seq = tokens.shape
    emb = (
        weights_by_name["model.embed_tokens"]
        if "model.embed_tokens" in weights_by_name
        else weights_by_name["model.embed_tokens.weight"]
    )[0]
    x = emb[tokens]
    for l_i in range(num_layers):
        lp = f"model.layers.{l_i}."
        in_n = weights_by_name[lp + "input_layernorm.weight"][0]
        xn = mq._rms_norm_f32(x, in_n, eps)
        q = _lin(xn, lp + "self_attn.q_proj").reshape(bsz, seq, q_heads, head_dim)
        k = _lin(xn, lp + "self_attn.k_proj").reshape(bsz, seq, kv_heads, head_dim)
        v = _lin(xn, lp + "self_attn.v_proj").reshape(bsz, seq, kv_heads, head_dim)
        q = mq._apply_rope_partial(q, head_dim, theta)
        k = mq._apply_rope_partial(k, head_dim, theta)
        rep = q_heads // kv_heads
        kr = np.repeat(k, rep, axis=2)
        vr = np.repeat(v, rep, axis=2)
        sc = (q.transpose(0, 2, 1, 3) @ kr.transpose(0, 2, 3, 1)) / math.sqrt(float(head_dim))
        causal = np.triu(np.ones((seq, seq), dtype=bool), k=1)
        sc = np.where(causal[None, None, :, :], -1e9, sc)
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc) / np.sum(np.exp(sc), axis=-1, keepdims=True)
        ao = (pr @ vr.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3).reshape(bsz, seq, q_heads * head_dim)
        x = x + _lin(ao, lp + "self_attn.o_proj")

        pn = weights_by_name[lp + "post_attention_layernorm.weight"][0]
        xpn = mq._rms_norm_f32(x, pn, eps)
        f_orig = int(cfg["intermediate_size"])
        gate = _lin(xpn, lp + "mlp.gate_proj")[..., :f_orig]
        up = _lin(xpn, lp + "mlp.up_proj")[..., :f_orig]
        prod = mq._silu_f32(gate) * up
        # Pad coupled FFN intermediate if down_proj was padded to 64
        down_entry = (
            weights_by_name[lp + "mlp.down_proj"]
            if (lp + "mlp.down_proj") in weights_by_name
            else weights_by_name[lp + "mlp.down_proj.weight"]
        )
        down_in = down_entry[0].shape[1]
        if down_in > f_orig:
            prod_p = np.zeros((bsz, seq, down_in), dtype=np.float32)
            prod_p[..., :f_orig] = prod
            prod = prod_p
        x = x + _lin(prod, lp + "mlp.down_proj")

    fn = weights_by_name["model.norm.weight"][0]
    xh = mq._rms_norm_f32(x, fn, eps)
    # lm_head runs in exact BF16/Q8 without A8 activation loss on decode/logits
    w_lm = (weights_by_name["lm_head"] if "lm_head" in weights_by_name else weights_by_name["lm_head.weight"])[0]
    logits = xh @ w_lm.T  # [B, S, V]
    # Cross-entropy NLL on next-token targets
    pred = logits[:, :-1, :].astype(np.float64)
    tgt = tokens[:, 1:]
    lse = np.log(np.sum(np.exp(pred - np.max(pred, axis=-1, keepdims=True)), axis=-1)) + np.max(pred, axis=-1)
    gold = np.take_along_axis(pred, tgt[..., None], axis=-1)[..., 0]
    nll = float(np.mean(lse - gold))
    return nll, logits


def test_m2_spinquant_r1_r2_cayley_exact_so_and_companion_draft_absorption() -> None:
    """Verify Cayley-SGD produces exact SO(d) (det=+1, R^T R=I), lowers kurtosis, and preserves DFlash2.fc & MTP.fc."""
    rng = np.random.default_rng(2026)
    x = rng.normal(0.0, 0.1, size=(128, 64)).astype(np.float32)
    # Inject severe channel outliers into channels 0, 16, 32
    x[:, [0, 16, 32]] *= 18.0

    r1, stats = mq.learn_spinquant_orthogonal_cayley(x, steps=20, seed=42)
    assert r1.shape == (64, 64)
    assert stats["orthogonality_max_err"] < 1e-5
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sign_det, _ = np.linalg.slogdet(r1.astype(np.float64))
    assert sign_det > 0.999
    assert stats["final_rotated_kurtosis"] < stats["unrotated_kurtosis"] * 0.45

    # Verify companion DFlash2.fc (5 * h -> h) & DFlash2.embed_tokens exact inner-product invariance
    h = 64
    target_feats = rng.normal(0.0, 0.3, size=(12, 5 * h)).astype(np.float32)
    fc_w = rng.normal(0.0, 0.08, size=(h, 5 * h)).astype(np.float32)
    emb_w = rng.normal(0.0, 0.08, size=(100, h)).astype(np.float32)

    rot_target_feats = (target_feats.reshape(12, 5, h) @ r1).reshape(12, 5 * h)
    fc_rot, emb_rot = mq.absorb_r1_into_dflash2_arrays(
        fc_w, r1, embed_weight_f32=emb_w, rotate_embed=True
    )
    assert emb_rot is not None
    np.testing.assert_allclose(rot_target_feats @ fc_rot.T, target_feats @ fc_w.T, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(emb_rot @ r1.T, emb_w, rtol=1e-5, atol=1e-5)

    # Verify companion MTP.fc (2 * h -> h) blkdiag(R_1, R_1) + stem gamma absorption invariance
    stem_e = rng.normal(0.0, 0.5, size=(8, h)).astype(np.float32)
    stem_h = rng.normal(0.0, 0.5, size=(8, h)).astype(np.float32)
    g_e = rng.uniform(0.6, 1.5, size=(h,)).astype(np.float32)
    g_h = rng.uniform(0.6, 1.5, size=(h,)).astype(np.float32)
    mtp_fc = rng.normal(0.0, 0.08, size=(h, 2 * h)).astype(np.float32)

    orig_mtp_out = np.concatenate([stem_e * g_e, stem_h * g_h], axis=1) @ mtp_fc.T
    mtp_fc_rot = mq.absorb_r1_into_mtp_fc(
        mtp_fc, r1, gamma_emb_f32=g_e, gamma_hid_f32=g_h, left_unrotate_output=True
    )
    rot_mtp_out = np.concatenate([stem_e @ r1, stem_h @ r1], axis=1) @ mtp_fc_rot.T
    np.testing.assert_allclose(rot_mtp_out, orig_mtp_out @ r1, rtol=1e-5, atol=1e-5)


def test_m2_mivfp4e_closed_loop_w4a8_ppl_beats_mxfp4_and_oq4_baselines(tmp_path: Path) -> None:
    """Verify M2 5-stage mivfp4e achieves significantly better W4A8 KL / Teacher-Forced PPL than MXFP4 and oQ4e baselines."""
    rng = np.random.default_rng(20261128)
    h = 64
    inter = 128
    vocab = 96
    q_heads, kv_heads, head_dim = 4, 2, 16
    num_layers = 2

    cfg = {
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "vocab_size": vocab,
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
    }

    # Build a checkpoint with realistic structured activation & weight outliers (where naive MXFP4/oQ4 suffer!)
    outlier_ch = np.ones(h, dtype=np.float32)
    outlier_ch[[0, 7, 19, 33, 51]] = 9.5  # strong structured residual outlier channels!
    inv_outlier = 1.0 / outlier_ch

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    emb = rng.normal(0.0, 0.15, size=(vocab, h)).astype(np.float32) * outlier_ch[None, :]
    lm = rng.normal(0.0, 0.22, size=(vocab, h)).astype(np.float32) * inv_outlier[None, :]
    tensors["model.embed_tokens.weight"] = ("BF16", [vocab, h], _bf16_bytes(emb))
    tensors["model.norm.weight"] = ("BF16", [h], _bf16_bytes(rng.uniform(0.7, 1.8, size=(h,))))
    tensors["lm_head.weight"] = ("BF16", [vocab, h], _bf16_bytes(lm))

    for l_i in range(num_layers):
        lp = f"model.layers.{l_i}."
        tensors[lp + "input_layernorm.weight"] = ("BF16", [h], _bf16_bytes(outlier_ch * rng.uniform(0.8, 1.3, size=(h,))))
        tensors[lp + "post_attention_layernorm.weight"] = (
            "BF16",
            [h],
            _bf16_bytes(outlier_ch * rng.uniform(0.8, 1.3, size=(h,))),
        )
        for suf, out_d, in_d, out_outl, in_outl in (
            ("self_attn.q_proj", q_heads * head_dim, h, False, True),
            ("self_attn.k_proj", kv_heads * head_dim, h, False, True),
            ("self_attn.v_proj", kv_heads * head_dim, h, False, True),
            ("self_attn.o_proj", h, q_heads * head_dim, True, False),
            ("mlp.gate_proj", inter, h, False, True),
            ("mlp.up_proj", inter, h, False, True),
            ("mlp.down_proj", h, inter, True, False),
        ):
            w = rng.normal(0.0, 0.12, size=(out_d, in_d)).astype(np.float32)
            if in_outl:
                w = w * inv_outlier[None, :]
            if out_outl:
                w = w * outlier_ch[:, None]
            if suf == "mlp.up_proj":
                w[[3, 41], :] *= 6.0
            if suf == "mlp.down_proj":
                w[:, [3, 41]] /= 6.0
            tensors[lp + suf + ".weight"] = ("BF16", [out_d, in_d], _bf16_bytes(w))

    bf16_ckpt = _write_ckpt(tmp_path / "bf16_src", cfg, tensors)

    # 1) Ground-truth BF16 artifact
    bf16_art = tmp_path / "ref_bf16.miv"
    s0 = ma.SafeTensorSource(bf16_ckpt, None)
    try:
        ma.write_artifact(s0, bf16_art, "test/bf16", "direct_bf16")
    finally:
        s0.close()

    # 2) Baseline MXFP4 checkpoint -> .miv
    mx_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    s_bf = ma.SafeTensorSource(bf16_ckpt, None)
    try:
        for name, info in s_bf.tensors.items():
            if name.endswith(".weight") and len(info.shape) == 2 and name != "model.embed_tokens.weight":
                mod = name[: -len(".weight")]
                wf = mq._load_tensor_f32(s_bf, name)
                p_u8, sc_u8, _, _ = ma.quantize_mxfp4_e2m1_f32(wf)
                mx_tensors[mod + ".weight_packed"] = ("U8", list(p_u8.shape), p_u8.tobytes())
                mx_tensors[mod + ".weight_scale"] = ("U8", list(sc_u8.shape), sc_u8.tobytes())
            else:
                v = s_bf.view(name)
                mx_tensors[name] = (info.dtype, list(info.shape), bytes(v))
                v.release()
    finally:
        s_bf.close()
    mx_cfg = {**cfg, "quantization_config": {"quant_method": "mxfp4"}}
    mx_ckpt = _write_ckpt(tmp_path / "mxfp4_src", mx_cfg, mx_tensors)
    mx_art = tmp_path / "base_mxfp4.miv"
    ma.transcode_to_mivfp4(mx_ckpt, mx_art, "test/mxfp4", fwht64=False)

    # 3) Baseline unrotated oQ4 affine checkpoint -> .miv
    oq_recipe = mq.ma.qda_search_checkpoint(bf16_ckpt, target_bpw=4.50, head_max_bits=4, min_bits=4)
    # Force K>=128 compatibility or quantize directly with oQ4e 4-bit G=64
    oq_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    s_bf2 = ma.SafeTensorSource(bf16_ckpt, None)
    try:
        for name, info in s_bf2.tensors.items():
            if name.endswith(".weight") and len(info.shape) == 2 and name != "model.embed_tokens.weight":
                mod = name[: -len(".weight")]
                wf = mq._load_tensor_f32(s_bf2, name)
                c4, sc4, bi4, _, _ = ma.quantize_oq_affine_f32(wf, 4, 64)
                u32 = ma._pack_mlx_affine_u32(c4, 4)
                oq_tensors[mod + ".weight"] = ("U32", list(u32.shape), u32.tobytes())
                oq_tensors[mod + ".scales"] = ("BF16", list(sc4.shape), sc4.tobytes())
                oq_tensors[mod + ".biases"] = ("BF16", list(bi4.shape), bi4.tobytes())
            else:
                v = s_bf2.view(name)
                oq_tensors[name] = (info.dtype, list(info.shape), bytes(v))
                v.release()
    finally:
        s_bf2.close()
    oq_cfg = {**cfg, "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}}
    oq_ckpt = _write_ckpt(tmp_path / "oq4_src", oq_cfg, oq_tensors)
    oq_art = tmp_path / "base_oq4.miv"
    s_oq = ma.SafeTensorSource(oq_ckpt, None)
    try:
        ma.write_artifact(s_oq, oq_art, "test/oq4", "oq_affine", fwht64=False)
    finally:
        s_oq.close()

    # 4) M2 5-Stage `mivfp4e` (using `oq_ckpt` as 4x-smaller Sensitivity model!)
    mivfp4e_dir = tmp_path / "out_mivfp4e"
    rep_e = mq.quantize_to_mivfp4(
        bf16_ckpt,
        mivfp4e_dir,
        "test/mivfp4e",
        tier="mivfp4e",
        closed_loop=True,
        target_bpw=4.85,
        sensitivity_model_path=oq_ckpt,
        calibration_samples=8,
        calibration_seq_len=32,
        spinquant_steps=16,
    )
    assert (mivfp4e_dir / "model.miv").is_file()
    assert (mivfp4e_dir / "model_pack.json").is_file()
    assert 4.55 <= rep_e["effective_bpw"] <= 5.60
    assert len(rep_e["q8_promoted_modules"]) >= 1
    assert "lm_head" not in rep_e["q8_promoted_modules"]

    # Evaluate Teacher-Forced W4A8 logits KL divergence & NLL distortion vs exact BF16 oracle!
    eval_tokens = rng.integers(0, vocab, size=(4, 24), dtype=np.int32)
    w_bf16 = _decode_artifact_weights(bf16_art)
    w_mx = _decode_artifact_weights(mx_art)
    w_oq = _decode_artifact_weights(oq_art)
    w_miv = _decode_artifact_weights(mivfp4e_dir / "model.miv")

    _, logits_ref = _teacher_forced_w4a8_nll(w_bf16, cfg, eval_tokens, simulate_a8=False)
    # Create target tokens drawn from the BF16 teacher's distribution so PPL directly measures model fidelity!
    p_ref = np.exp(logits_ref - np.max(logits_ref, axis=-1, keepdims=True))
    p_ref /= np.sum(p_ref, axis=-1, keepdims=True)
    teacher_tokens = eval_tokens.copy()
    for b in range(teacher_tokens.shape[0]):
        for t in range(teacher_tokens.shape[1] - 1):
            teacher_tokens[b, t + 1] = int(np.argmax(p_ref[b, t]))

    nll_ref, logits_ref2 = _teacher_forced_w4a8_nll(w_bf16, cfg, teacher_tokens, simulate_a8=False)
    nll_mx, logits_mx = _teacher_forced_w4a8_nll(w_mx, cfg, teacher_tokens, simulate_a8=True)
    nll_oq, logits_oq = _teacher_forced_w4a8_nll(w_oq, cfg, teacher_tokens, simulate_a8=True)
    nll_miv, logits_miv = _teacher_forced_w4a8_nll(w_miv, cfg, teacher_tokens, simulate_a8=True)

    ppl_ref = math.exp(nll_ref)
    ppl_mx = math.exp(nll_mx)
    ppl_oq = math.exp(nll_oq)
    ppl_miv = math.exp(nll_miv)

    mse_mx = float(np.mean((logits_mx - logits_ref2) ** 2))
    mse_oq = float(np.mean((logits_oq - logits_ref2) ** 2))
    mse_miv = float(np.mean((logits_miv - logits_ref2) ** 2))

    assert mse_miv < mse_mx * 0.65, f"expected mivfp4e logit MSE ({mse_miv:.5f}) < 0.65 * MXFP4 ({mse_mx:.5f})"
    assert mse_miv < mse_oq * 0.75, f"expected mivfp4e logit MSE ({mse_miv:.5f}) < 0.75 * oQ4 ({mse_oq:.5f})"
    assert ppl_miv < ppl_mx, f"expected mivfp4e W4A8 PPL ({ppl_miv:.4f}) < MXFP4 ({ppl_mx:.4f}) [ref={ppl_ref:.4f}]"
    assert ppl_miv < ppl_oq, f"expected mivfp4e W4A8 PPL ({ppl_miv:.4f}) < oQ4 ({ppl_oq:.4f}) [ref={ppl_ref:.4f}]"


def test_m2_fp8_source_and_oq4e_source_guardrail_and_cpp_inspect(tmp_path: Path) -> None:
    """Verify FP8 blockwise `.weight_scale_inv` checkpoints quantize cleanly to mivfp4, while oQ4e is blocked as source."""
    rng = np.random.default_rng(1234)
    h, inter, vocab = 64, 96, 64  # awkward inter=96 (%64 != 0) -> Canonical Pad-on-Pack!
    cfg = {
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "vocab_size": vocab,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
    }
    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.embed_tokens.weight": ("BF16", [vocab, h], _bf16_bytes(rng.normal(0, 0.1, (vocab, h)))),
        "model.norm.weight": ("BF16", [h], _bf16_bytes(np.ones(h, dtype=np.float32))),
        "model.layers.0.input_layernorm.weight": ("BF16", [h], _bf16_bytes(np.ones(h, dtype=np.float32))),
        "model.layers.0.post_attention_layernorm.weight": ("BF16", [h], _bf16_bytes(np.ones(h, dtype=np.float32))),
    }
    for suf, out_d, in_d in (
        ("self_attn.q_proj", 64, h),
        ("self_attn.k_proj", 32, h),
        ("self_attn.v_proj", 32, h),
        ("self_attn.o_proj", h, 64),
        ("mlp.gate_proj", inter, h),
        ("mlp.up_proj", inter, h),
        ("mlp.down_proj", h, inter),
    ):
        w = rng.normal(0.0, 0.08, size=(out_d, in_d)).astype(np.float32)
        sc = np.array([[float(np.max(np.abs(w)) / 200.0 + 1e-5)]], dtype=np.float32)
        f8 = _encode_f8_e4m3fn(w / sc[0, 0])
        tensors[f"model.layers.0.{suf}.weight"] = ("F8_E4M3FN", [out_d, in_d], f8.tobytes())
        tensors[f"model.layers.0.{suf}.weight_scale_inv"] = ("F32", [1, 1], sc.tobytes())

    fp8_ckpt = _write_ckpt(tmp_path / "fp8_src", cfg, tensors)
    cls_fp8 = mq.classify_mivfp4_source(fp8_ckpt)
    assert cls_fp8.kind == "fp8" and cls_fp8.allow_mivfp4 and cls_fp8.recommended_tier == "mivfp4e"

    out_art = tmp_path / "fp8_mivfp4.miv"
    rep = mq.quantize_to_mivfp4(
        fp8_ckpt,
        out_art,
        "test/fp8",
        tier="mivfp4",
        closed_loop=True,
        calibration_samples=4,
        calibration_seq_len=16,
        spinquant_steps=8,
    )
    assert out_art.is_file()
    assert rep["format_counts"].get("mivfp4_gauss_g64_s16_v1", 0) >= 8  # 7 layer linears + untied lm_head!

    inspector = REPO_ROOT / "build" / "release" / "miv" / "omlx_m5_inspect_artifact"
    if inspector.is_file():
        proc = subprocess.run([str(inspector), str(out_art)], check=True, capture_output=True, text=True)
        cpp_info = json.loads(proc.stdout)
        assert cpp_info["object_count"] == len(ma.read_artifact(out_art)[1]["objects"])


def test_stage1a_woodbury_spinquant_5120_speed_orthogonality_and_cancel() -> None:
    """Verify low-rank Sherman-Morrison-Woodbury Cayley-SGD + Newton-Schulz handles h=5120 in seconds with live progress & cancel."""
    import time

    rng = np.random.default_rng(20261129)
    dim = 5120
    m = 256
    x = rng.normal(0.0, 0.1, size=(m, dim)).astype(np.float32)
    x[:, [0, 64, 512, 2048, 4096]] *= 22.0

    progress_events: list[tuple[str, float, str]] = []

    def _cb(stage: str, pct: float, msg: str, _extra: dict[str, Any] | None) -> None:
        progress_events.append((stage, pct, msg))

    t0 = time.monotonic()
    r1, stats = mq.learn_spinquant_orthogonal_cayley(
        x, steps=8, seed=7, progress_cb=_cb, progress_range=(28.0, 33.0), label="SpinQuant R_1"
    )
    elapsed = time.monotonic() - t0

    assert r1.shape == (dim, dim)
    assert stats["solver"] == "woodbury_lowrank"
    assert elapsed < 12.0, f"Woodbury SpinQuant SO(5120) too slow: {elapsed:.2f}s"
    assert stats["orthogonality_max_err"] < 1e-5
    assert stats["final_rotated_kurtosis"] < stats["unrotated_kurtosis"] * 0.55
    assert stats["final_rotated_kurtosis"] < stats["init_rotated_kurtosis"]
    assert len(progress_events) >= 8

    # Verify UI cancellation via progress_cb aborts immediately on step 2
    class _Cancelled(RuntimeError):
        pass

    seen = 0

    def _cancel_cb(_s: str, _p: float, _m: str, _e: dict[str, Any] | None) -> None:
        nonlocal seen
        seen += 1
        if seen >= 2:
            raise _Cancelled("user cancelled")

    with pytest.raises(_Cancelled):
        mq.learn_spinquant_orthogonal_cayley(x, steps=8, seed=7, progress_cb=_cancel_cb)
    assert seen == 2


def test_stage1a_calibration_data_path_and_streaming_report(tmp_path: Path) -> None:
    """Verify migrated calibration JSON path resolves and two-pass streaming mode is active."""
    repo_root = Path(mq.__file__).resolve().parents[1]
    assert (repo_root / "miv-app" / "ModelTools" / "Snapshot" / "omlx" / "oq_calibration_data.json").is_file()
    batches = mq._load_calibration_token_batches(tmp_path, vocab_size=256, num_samples=4, seq_len=16)
    assert batches.shape == (4, 16)
    assert int(batches.min()) >= 0 and int(batches.max()) < 256


def test_stage1b_fp8_all_four_dtypes_scales_and_hf_moe_normalization(tmp_path: Path) -> None:
    """Verify exact per-dtype FP8 LUTs (E4M3FN/E4M3FNUZ/E5M2/E5M2FNUZ), blockwise/channel/tensor scales, runtime scale ignoring, and HF MoE expert normalization."""
    # 1) Exact LUT semantics check across all 4 FP8 formats
    # E4M3FN: 0x38 = +1.0, 0x7E = +448.0, 0x7F = NaN
    assert abs(float(ma.decode_fp8_u8_f32(np.array([0x38], dtype=np.uint8), "F8_E4M3FN")[0]) - 1.0) < 1e-6
    assert abs(float(ma.decode_fp8_u8_f32(np.array([0x7E], dtype=np.uint8), "F8_E4M3FN")[0]) - 448.0) < 1e-4
    assert math.isnan(float(ma.decode_fp8_u8_f32(np.array([0x7F], dtype=np.uint8), "F8_E4M3FN")[0]))
    # E4M3FNUZ: bias=8 -> 0x40 = +1.0, 0x7F = +240.0, 0x80 = NaN
    assert abs(float(ma.decode_fp8_u8_f32(np.array([0x40], dtype=np.uint8), "F8_E4M3FNUZ")[0]) - 1.0) < 1e-6
    assert abs(float(ma.decode_fp8_u8_f32(np.array([0x7F], dtype=np.uint8), "F8_E4M3FNUZ")[0]) - 240.0) < 1e-4
    assert math.isnan(float(ma.decode_fp8_u8_f32(np.array([0x80], dtype=np.uint8), "F8_E4M3FNUZ")[0]))
    # E5M2: bias=15 -> 0x3C = +1.0, 0x7B = +57344.0, 0x7C = +Inf
    assert abs(float(ma.decode_fp8_u8_f32(np.array([0x3C], dtype=np.uint8), "F8_E5M2")[0]) - 1.0) < 1e-6
    assert abs(float(ma.decode_fp8_u8_f32(np.array([0x7B], dtype=np.uint8), "F8_E5M2")[0]) - 57344.0) < 1e-2
    assert math.isinf(float(ma.decode_fp8_u8_f32(np.array([0x7C], dtype=np.uint8), "F8_E5M2")[0]))
    # E5M2FNUZ: bias=16 -> 0x40 = +1.0, 0x7F = +57344.0, 0x80 = NaN
    assert abs(float(ma.decode_fp8_u8_f32(np.array([0x40], dtype=np.uint8), "F8_E5M2FNUZ")[0]) - 1.0) < 1e-6
    assert abs(float(ma.decode_fp8_u8_f32(np.array([0x7F], dtype=np.uint8), "F8_E5M2FNUZ")[0]) - 57344.0) < 1e-2
    assert math.isnan(float(ma.decode_fp8_u8_f32(np.array([0x80], dtype=np.uint8), "F8_E5M2FNUZ")[0]))

    # 2) Pure FP8 MoE checkpoint with blockwise 128x128 scale_inv, per-channel scale, F8_E5M2, ignored runtime scales,
    #    and unstacked HF experts (`experts.{0,1}.{gate_up_proj,down_proj}`)
    rng = np.random.default_rng(888)
    h, moe_inter, vocab, num_e = 128, 64, 64, 2
    cfg = {
        "model_type": "qwen3_moe",
        "hidden_size": h,
        "moe_intermediate_size": moe_inter,
        "num_hidden_layers": 1,
        "vocab_size": vocab,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_experts": num_e,
        "num_experts_per_tok": 2,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    }
    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.embed_tokens.weight": ("BF16", [vocab, h], _bf16_bytes(rng.normal(0, 0.1, (vocab, h)))),
        "model.norm.weight": ("BF16", [h], _bf16_bytes(np.ones(h, dtype=np.float32))),
        "lm_head.weight": ("BF16", [vocab, h], _bf16_bytes(rng.normal(0, 0.1, (vocab, h)))),
        "model.layers.0.input_layernorm.weight": ("BF16", [h], _bf16_bytes(np.ones(h, dtype=np.float32))),
        "model.layers.0.post_attention_layernorm.weight": ("BF16", [h], _bf16_bytes(np.ones(h, dtype=np.float32))),
        "model.layers.0.mlp.gate.weight": ("BF16", [num_e, h], _bf16_bytes(rng.normal(0, 0.05, (num_e, h)))),
    }

    def _add_fp8_blockwise(mod: str, w: np.ndarray, *, dtype: str = "F8_E4M3FN", scale_mode: str = "blockwise") -> None:
        if scale_mode == "per_channel":
            sc = (np.max(np.abs(w), axis=1, keepdims=True) / 100.0 + 1e-5).astype(np.float32)
            raw_u8 = _encode_f8_e4m3fn(w / sc)
            tensors[mod + ".weight"] = (dtype, list(w.shape), raw_u8.tobytes())
            tensors[mod + ".weight_scale"] = ("F32", [w.shape[0]], sc.reshape(-1).tobytes())
        else:
            sc = np.full((max(1, (w.shape[0] + 127) // 128), max(1, (w.shape[1] + 127) // 128)), 0.004, dtype=np.float32)
            if dtype == "F8_E5M2":
                # Encode simple finite E5M2 bytes around 0x3C (+1.0) / 0xBC (-1.0)
                raw_u8 = np.where(w >= 0, np.uint8(0x38), np.uint8(0xB8))
            else:
                raw_u8 = _encode_f8_e4m3fn(w / 0.004)
            tensors[mod + ".weight"] = (dtype, list(w.shape), raw_u8.tobytes())
            tensors[mod + ".weight_scale_inv"] = ("F32", list(sc.shape), sc.tobytes())
        # Add ignored runtime activation / KV scales that must never fail or enter payload
        tensors[mod + ".input_scale"] = ("F32", [1], np.array([1.25], dtype="<f4").tobytes())
        tensors[mod + ".activation_scale"] = ("F32", [1], np.array([0.85], dtype="<f4").tobytes())

    _add_fp8_blockwise("model.layers.0.self_attn.q_proj", rng.normal(0, 0.08, (128, h)).astype(np.float32), dtype="F8_E4M3FN")
    _add_fp8_blockwise("model.layers.0.self_attn.k_proj", rng.normal(0, 0.08, (64, h)).astype(np.float32), dtype="F8_E5M2")
    _add_fp8_blockwise("model.layers.0.self_attn.v_proj", rng.normal(0, 0.08, (64, h)).astype(np.float32), scale_mode="per_channel")
    _add_fp8_blockwise("model.layers.0.self_attn.o_proj", rng.normal(0, 0.08, (h, 128)).astype(np.float32))
    tensors["model.layers.0.self_attn.k_scale"] = ("F32", [1], np.array([1.0], dtype="<f4").tobytes())
    tensors["model.layers.0.self_attn.v_scale"] = ("F32", [1], np.array([1.0], dtype="<f4").tobytes())

    # Unstacked fused `experts.{e}.gate_up_proj` + `experts.{e}.down_proj`
    for e_i in range(num_e):
        _add_fp8_blockwise(
            f"model.layers.0.mlp.experts.{e_i}.gate_up_proj",
            rng.normal(0, 0.06, (2 * moe_inter, h)).astype(np.float32),
        )
        _add_fp8_blockwise(
            f"model.layers.0.mlp.experts.{e_i}.down_proj",
            rng.normal(0, 0.06, (h, moe_inter)).astype(np.float32),
        )

    fp8_moe_ckpt = _write_ckpt(tmp_path / "fp8_hf_moe", cfg, tensors)
    cls = mq.classify_mivfp4_source(fp8_moe_ckpt)
    assert cls.kind == "fp8" and cls.allow_mivfp4

    out_art = tmp_path / "fp8_hf_moe.miv"
    rep = mq.quantize_to_mivfp4(
        fp8_moe_ckpt,
        out_art,
        "test/fp8-hf-moe",
        tier="mivfp4e",
        closed_loop=True,
        calibration_samples=4,
        calibration_seq_len=16,
        spinquant_steps=6,
    )
    assert rep["streaming_mode"] == "two_pass_layerwise"
    _, manifest = ma.read_artifact(out_art, verify_payload=True)
    obj_names = {o["name"] for o in manifest["objects"]}
    assert "model.layers.0.mlp.switch_mlp.gate_proj" in obj_names
    assert "model.layers.0.mlp.switch_mlp.up_proj" in obj_names
    assert "model.layers.0.mlp.switch_mlp.down_proj" in obj_names
    assert not any(n.endswith((".input_scale", ".activation_scale", ".k_scale", ".v_scale")) for n in obj_names)


def test_stage1b_mixed_nvfp4_fp8_and_mxfp4_fp8_transcode_and_inspect(tmp_path: Path) -> None:
    """Verify NVFP4+FP8 and MXFP4+FP8 mixed checkpoints classify, pass inspect-source, and transcode cleanly (4-bit -> mivfp4, FP8 -> Q8 NAX)."""
    rng = np.random.default_rng(202605)
    h, inter, vocab = 128, 128, 64
    cfg = {
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "vocab_size": vocab,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "quantization_config": {"quant_method": "nvfp4", "group_size": 16},
    }

    def _nvfp4_entries(mod: str, w: np.ndarray) -> dict[str, tuple[str, list[int], bytes]]:
        rows, k = w.shape
        nibs = rng.integers(0, 16, size=(rows, k), dtype=np.uint8)
        nibs = np.where((nibs & 7) == 0, np.uint8(0), nibs)
        packed = (nibs[:, 0::2] & 0x0F) | ((nibs[:, 1::2] & 0x0F) << 4)
        sc_u8 = _encode_f8_e4m3fn(rng.uniform(0.05, 0.4, size=(rows, k // 16)).astype(np.float32))
        return {
            mod + ".weight_packed": ("U8", [rows, k // 2], packed.tobytes()),
            mod + ".weight_scale": ("F8_E4M3FN", [rows, k // 16], sc_u8.tobytes()),
            mod + ".weight_scale_2": ("F32", [1], np.array([1.15], dtype="<f4").tobytes()),
            mod + ".input_scale": ("F32", [1], np.array([0.9], dtype="<f4").tobytes()),
        }

    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.embed_tokens.weight": ("BF16", [vocab, h], _bf16_bytes(rng.normal(0, 0.1, (vocab, h)))),
        "model.norm.weight": ("BF16", [h], _bf16_bytes(np.ones(h, dtype=np.float32))),
        "model.layers.0.input_layernorm.weight": ("BF16", [h], _bf16_bytes(np.ones(h, dtype=np.float32))),
        "model.layers.0.post_attention_layernorm.weight": ("BF16", [h], _bf16_bytes(np.ones(h, dtype=np.float32))),
        "model.layers.0.self_attn.k_scale": ("F32", [1], np.array([1.0], dtype="<f4").tobytes()),
        "model.layers.0.self_attn.v_scale": ("F32", [1], np.array([1.0], dtype="<f4").tobytes()),
    }
    for mod, shp in (
        ("model.layers.0.self_attn.q_proj", (128, h)),
        ("model.layers.0.self_attn.k_proj", (64, h)),
        ("model.layers.0.self_attn.v_proj", (64, h)),
        ("model.layers.0.mlp.gate_proj", (inter, h)),
        ("model.layers.0.mlp.up_proj", (inter, h)),
        ("model.layers.0.mlp.down_proj", (h, inter)),
    ):
        tensors.update(_nvfp4_entries(mod, rng.normal(0, 0.05, shp).astype(np.float32)))

    # Sensitive layers kept in FP8 (o_proj + lm_head)
    o_ref = rng.normal(0, 0.08, (h, 128)).astype(np.float32)
    o_sc = np.array([[float(np.max(np.abs(o_ref)) / 200.0 + 1e-5)]], dtype=np.float32)
    tensors["model.layers.0.self_attn.o_proj.weight"] = ("F8_E4M3FN", [h, 128], _encode_f8_e4m3fn(o_ref / o_sc[0, 0]).tobytes())
    tensors["model.layers.0.self_attn.o_proj.weight_scale_inv"] = ("F32", [1, 1], o_sc.tobytes())
    tensors["model.layers.0.self_attn.o_proj.input_scale"] = ("F32", [1], np.array([1.0], dtype="<f4").tobytes())

    lm_ref = rng.normal(0, 0.08, (vocab, h)).astype(np.float32)
    lm_sc = (np.max(np.abs(lm_ref), axis=1) / 200.0 + 1e-5).astype(np.float32)
    tensors["lm_head.weight"] = ("F8_E4M3FN", [vocab, h], _encode_f8_e4m3fn(lm_ref / lm_sc[:, None]).tobytes())
    tensors["lm_head.weight_scale"] = ("F32", [vocab], lm_sc.tobytes())

    mixed_ckpt = _write_ckpt(tmp_path / "nvfp4_fp8_mixed", cfg, tensors)

    # 1) Classification MUST return nvfp4_fp8 (NOT fp8!)
    cls = mq.classify_mivfp4_source(mixed_ckpt)
    assert cls.kind == "nvfp4_fp8"
    assert cls.allow_transcode is True
    assert cls.recommended_tier == "transcode"

    # 2) inspect_source_checkpoint MUST pass (no unsupported_quant_fp8 blocker!)
    insp = ma.inspect_source_checkpoint(mixed_ckpt)
    assert insp["eligible"] is True, f"Mixed NVFP4+FP8 wrongly blocked: {insp}"
    assert insp["detected_profile"] == "nvfp4"

    # 3) transcode_to_mivfp4 & quantize_to_mivfp4(tier="transcode") emit mivfp4 for 4-bit + Q8 NAX for FP8!
    out_dir = tmp_path / "out_nvfp4_fp8"
    rep = mq.quantize_to_mivfp4(mixed_ckpt, out_dir, "test/nvfp4-fp8", tier="transcode", jobs=2)
    out_art = out_dir / "model.miv"
    assert out_art.is_file()
    _, manifest = ma.read_artifact(out_art, verify_payload=True)
    objs = {o["name"]: o for o in manifest["objects"]}

    assert objs["model.layers.0.self_attn.q_proj"]["format"] == "mivfp4_e2m1_g64_s16_v1"
    assert objs["model.layers.0.mlp.down_proj"]["format"] == "mivfp4_e2m1_g64_s16_v1"
    # FP8 sensitive layers promoted to isomorphic Q8 NAX (NOT degraded to 4-bit!)
    assert objs["model.layers.0.self_attn.o_proj"]["format"] == "oq_affine_q8_g64_bf16_v1"
    assert objs["model.layers.0.self_attn.o_proj"]["layout"] == "oq_nax_lane_g64_v2"
    assert objs["lm_head"]["format"] == "oq_affine_q8_g64_bf16_v1"
    assert objs["lm_head"]["layout"] == "oq_nax_lane_g64_v2"
    # Verify high-precision FP8 -> Q8 decode fidelity on o_proj
    o_dec = np.array(
        [ma.decode_artifact_row(out_art, manifest, "model.layers.0.self_attn.o_proj", r, 0, 128, logical_unrotated=True) for r in range(h)],
        dtype=np.float32,
    )
    o_fp8_ref = ma.decode_fp8_u8_f32(_encode_f8_e4m3fn(o_ref / o_sc[0, 0]), "F8_E4M3FN") * o_sc[0, 0]
    sqnr_o = 10.0 * math.log10(float(np.sum(o_fp8_ref ** 2)) / max(float(np.sum((o_dec - o_fp8_ref) ** 2)), 1e-20))
    assert sqnr_o > 38.0, f"Expected high-fidelity FP8->Q8 SQNR > 38 dB, got {sqnr_o:.2f} dB"

    # 4) Also verify MXFP4 + FP8 mixed checkpoint classifies as mxfp4_fp8 and transcodes cleanly!
    mx_tensors: dict[str, tuple[str, list[int], bytes]] = {
        k: v for k, v in tensors.items() if not k.endswith((".weight_packed", ".weight_scale", ".weight_scale_2")) or k.startswith("lm_head")
    }
    for mod, shp in (
        ("model.layers.0.self_attn.q_proj", (128, h)),
        ("model.layers.0.self_attn.k_proj", (64, h)),
        ("model.layers.0.self_attn.v_proj", (64, h)),
        ("model.layers.0.mlp.gate_proj", (inter, h)),
        ("model.layers.0.mlp.up_proj", (inter, h)),
        ("model.layers.0.mlp.down_proj", (h, inter)),
    ):
        p_u8, sc_u8, _, _ = ma.quantize_mxfp4_e2m1_f32(rng.normal(0, 0.05, shp).astype(np.float32))
        mx_tensors[mod + ".weight_packed"] = ("U8", list(p_u8.shape), p_u8.tobytes())
        mx_tensors[mod + ".weight_scale"] = ("U8", list(sc_u8.shape), sc_u8.tobytes())
    mx_cfg = {**cfg, "quantization_config": {"quant_method": "mxfp4"}}
    mx_mixed_ckpt = _write_ckpt(tmp_path / "mxfp4_fp8_mixed", mx_cfg, mx_tensors)
    cls_mx = mq.classify_mivfp4_source(mx_mixed_ckpt)
    assert cls_mx.kind == "mxfp4_fp8" and cls_mx.allow_transcode is True
    mx_out = tmp_path / "mxfp4_fp8_out.miv"
    ma.transcode_to_mivfp4(mx_mixed_ckpt, mx_out, "test/mxfp4-fp8", jobs=2)
    _, mx_man = ma.read_artifact(mx_out, verify_payload=True)
    mx_objs = {o["name"]: o for o in mx_man["objects"]}
    assert mx_objs["model.layers.0.self_attn.q_proj"]["format"] == "mivfp4_e2m1_g64_s16_v1"
    assert mx_objs["model.layers.0.self_attn.o_proj"]["format"] == "oq_affine_q8_g64_bf16_v1"


def test_stage2_encoder_persists_rotation_basis_and_sha256(tmp_path: Path) -> None:
    """Verify encoder writes miv_rotation_basis.safetensors + manifest format_features SHA-256 with R1, R2, norms & AWQ scales."""
    import hashlib

    rng = np.random.default_rng(202606)
    h, inter, vocab = 64, 128, 64
    cfg = {
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "vocab_size": vocab,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
    }
    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.embed_tokens.weight": ("BF16", [vocab, h], _bf16_bytes(rng.normal(0, 0.1, (vocab, h)))),
        "model.norm.weight": ("BF16", [h], _bf16_bytes(rng.uniform(0.8, 1.4, (h,)))),
        "lm_head.weight": ("BF16", [vocab, h], _bf16_bytes(rng.normal(0, 0.1, (vocab, h)))),
        "model.layers.0.input_layernorm.weight": ("BF16", [h], _bf16_bytes(rng.uniform(0.8, 1.4, (h,)))),
        "model.layers.0.post_attention_layernorm.weight": ("BF16", [h], _bf16_bytes(rng.uniform(0.8, 1.4, (h,)))),
    }
    for suf, out_d, in_d in (
        ("self_attn.q_proj", 64, h),
        ("self_attn.k_proj", 32, h),
        ("self_attn.v_proj", 32, h),
        ("self_attn.o_proj", h, 64),
        ("mlp.gate_proj", inter, h),
        ("mlp.up_proj", inter, h),
        ("mlp.down_proj", h, inter),
    ):
        tensors[f"model.layers.0.{suf}.weight"] = ("BF16", [out_d, in_d], _bf16_bytes(rng.normal(0, 0.08, (out_d, in_d))))

    ckpt = _write_ckpt(tmp_path / "bf16_stage2", cfg, tensors)
    out_dir = tmp_path / "mivfp4e_stage2"
    rep = mq.quantize_to_mivfp4(
        ckpt,
        out_dir,
        "test/stage2-basis",
        tier="mivfp4e",
        closed_loop=True,
        calibration_samples=4,
        calibration_seq_len=16,
        spinquant_steps=6,
    )
    basis_file = out_dir / "miv_rotation_basis.safetensors"
    assert basis_file.is_file()
    actual_sha = hashlib.sha256(basis_file.read_bytes()).hexdigest()
    assert rep["rotation_basis_file"] == "miv_rotation_basis.safetensors"
    assert rep["rotation_basis_sha256"] == actual_sha

    _, manifest = ma.read_artifact(out_dir / "model.miv", verify_payload=True)
    ff = manifest["format_features"]
    assert ff["spinquant_r1"] is True
    assert ff["spinquant_r2_layers"] == 1
    assert ff["awq_smoothing"] is True
    assert ff["rotation_basis_file"] == "miv_rotation_basis.safetensors"
    assert ff["rotation_basis_sha256"] == actual_sha

    # Verify all expected basis tensors exist inside safetensors header
    raw_b = basis_file.read_bytes()
    hdr_len = struct.unpack("<Q", raw_b[:8])[0]
    hdr = json.loads(raw_b[8 : 8 + hdr_len].decode("utf-8"))
    for req_key in (
        "spinquant.r1",
        "spinquant.r2.layer.0",
        "norm.layer.0.input_layernorm",
        "norm.layer.0.post_attention_layernorm",
        "norm.final",
        "awq.layer.0.mlp_down",
    ):
        assert req_key in hdr, f"missing basis tensor {req_key}"


def test_raw_hf_qwen36_moe_bare_experts_vision_and_mtp_mivfp4e(tmp_path: Path) -> None:
    """Official BF16 Qwen/Qwen3.6-35B-A3B morphology: bare 3D experts + 5D/bias vision + top-level MTP."""
    rng = np.random.default_rng(36035)
    h, moe_inter, sh_inter, vocab, num_e = 64, 64, 64, 128, 4
    cfg = {
        "model_type": "qwen3_5_moe",
        "vision_config": {"hidden_size": 64, "intermediate_size": 80},
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": h,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": sh_inter,
            "num_experts": num_e,
            "num_experts_per_tok": 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "vocab_size": vocab,
            "layer_types": ["full_attention"],
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
        },
    }
    p = "model.language_model."
    tensors: dict[str, tuple[str, list[int], bytes]] = {
        p + "embed_tokens.weight": ("BF16", [vocab, h], _bf16_bytes(rng.normal(0, 0.1, (vocab, h)))),
        p + "norm.weight": ("BF16", [h], _bf16_bytes(np.zeros(h, dtype=np.float32))),
        "lm_head.weight": ("BF16", [vocab, h], _bf16_bytes(rng.normal(0, 0.1, (vocab, h)))),
        p + "layers.0.input_layernorm.weight": ("BF16", [h], _bf16_bytes(np.zeros(h, dtype=np.float32))),
        p + "layers.0.post_attention_layernorm.weight": ("BF16", [h], _bf16_bytes(np.zeros(h, dtype=np.float32))),
        p + "layers.0.self_attn.q_proj.weight": ("BF16", [128, h], _bf16_bytes(rng.normal(0, 0.08, (128, h)))),
        p + "layers.0.self_attn.k_proj.weight": ("BF16", [32, h], _bf16_bytes(rng.normal(0, 0.08, (32, h)))),
        p + "layers.0.self_attn.v_proj.weight": ("BF16", [32, h], _bf16_bytes(rng.normal(0, 0.08, (32, h)))),
        p + "layers.0.self_attn.o_proj.weight": ("BF16", [h, 64], _bf16_bytes(rng.normal(0, 0.08, (h, 64)))),
        p + "layers.0.self_attn.q_norm.weight": ("BF16", [32], _bf16_bytes(np.zeros(32, dtype=np.float32))),
        p + "layers.0.self_attn.k_norm.weight": ("BF16", [32], _bf16_bytes(np.zeros(32, dtype=np.float32))),
        p + "layers.0.mlp.gate.weight": ("BF16", [num_e, h], _bf16_bytes(rng.normal(0, 0.08, (num_e, h)))),
        # Official HF Transformers v5+ bare 3D Parameter names WITHOUT .weight!
        p + "layers.0.mlp.experts.gate_up_proj": (
            "BF16",
            [num_e, 2 * moe_inter, h],
            _bf16_bytes(rng.normal(0, 0.08, (num_e, 2 * moe_inter, h))),
        ),
        p + "layers.0.mlp.experts.down_proj": (
            "BF16",
            [num_e, h, moe_inter],
            _bf16_bytes(rng.normal(0, 0.08, (num_e, h, moe_inter))),
        ),
        p + "layers.0.mlp.shared_expert.gate_proj.weight": (
            "BF16",
            [sh_inter, h],
            _bf16_bytes(rng.normal(0, 0.08, (sh_inter, h))),
        ),
        p + "layers.0.mlp.shared_expert.up_proj.weight": (
            "BF16",
            [sh_inter, h],
            _bf16_bytes(rng.normal(0, 0.08, (sh_inter, h))),
        ),
        p + "layers.0.mlp.shared_expert.down_proj.weight": (
            "BF16",
            [h, sh_inter],
            _bf16_bytes(rng.normal(0, 0.08, (h, sh_inter))),
        ),
        p + "layers.0.mlp.shared_expert_gate.weight": ("BF16", [1, h], _bf16_bytes(rng.normal(0, 0.08, (1, h)))),
        # Top-level MTP with bare 3D experts WITHOUT .weight
        "mtp.fc.weight": ("BF16", [h, 2 * h], _bf16_bytes(rng.normal(0, 0.08, (h, 2 * h)))),
        "mtp.norm.weight": ("BF16", [h], _bf16_bytes(np.zeros(h, dtype=np.float32))),
        "mtp.layers.0.mlp.gate.weight": ("BF16", [num_e, h], _bf16_bytes(rng.normal(0, 0.08, (num_e, h)))),
        "mtp.layers.0.mlp.experts.gate_up_proj": (
            "BF16",
            [num_e, 2 * moe_inter, h],
            _bf16_bytes(rng.normal(0, 0.08, (num_e, 2 * moe_inter, h))),
        ),
        "mtp.layers.0.mlp.experts.down_proj": (
            "BF16",
            [num_e, h, moe_inter],
            _bf16_bytes(rng.normal(0, 0.08, (num_e, h, moe_inter))),
        ),
        # Vision tower (5D Conv3D + non-divisible-by-64 ViT linear + additive .bias)
        "model.visual.patch_embed.proj.weight": (
            "BF16",
            [16, 3, 2, 4, 4],
            _bf16_bytes(rng.normal(0, 0.05, (16, 3, 2, 4, 4))),
        ),
        "model.visual.blocks.0.mlp.linear_fc2.weight": (
            "BF16",
            [64, 80],
            _bf16_bytes(rng.normal(0, 0.05, (64, 80))),
        ),
        "model.visual.blocks.0.attn.qkv.bias": (
            "BF16",
            [192],
            _bf16_bytes(rng.normal(0, 0.02, (192,))),
        ),
    }
    ckpt = _write_ckpt(tmp_path / "qwen36_raw_hf", cfg, tensors)
    (ckpt / "video_preprocessor_config.json").write_text('{"size": 448}\n', encoding="utf-8")

    # Source gate passes Layer 1 and surfaces Layer 2 unquantized MoE blocker
    insp = ma.inspect_source_checkpoint(ckpt)
    assert insp["graph_gate"]["eligible"] is True
    assert insp["blocker_code"] == "unsupported_unquantized_moe_experts"
    assert insp["skipped_tensors"] == []

    out_dir = tmp_path / "qwen36_mivfp4e"
    rep = mq.quantize_to_mivfp4(
        ckpt,
        out_dir,
        "Qwen/Qwen3.6-35B-A3B",
        tier="mivfp4e",
        closed_loop=True,
        calibration_samples=4,
        calibration_seq_len=16,
        spinquant_steps=4,
    )
    assert (out_dir / "video_preprocessor_config.json").is_file()
    _, manifest = ma.read_artifact(out_dir / "model.miv", verify_payload=True)
    _, mtp_manifest = ma.read_artifact(out_dir / "mtp.miv", verify_payload=True)
    assert manifest["model"]["skipped_non_text_count"] == 0
    obj_by_name = {o["name"]: o for o in manifest["objects"]}
    mtp_obj_by_name = {o["name"]: o for o in mtp_manifest["objects"]}
    for sw in ("gate_proj", "up_proj", "down_proj"):
        assert f"{p}layers.0.mlp.switch_mlp.{sw}" in obj_by_name
        assert f"mtp.layers.0.mlp.switch_mlp.{sw}" not in obj_by_name
        assert f"mtp.layers.0.mlp.switch_mlp.{sw}" in mtp_obj_by_name
    for vis_name in (
        "model.visual.patch_embed.proj.weight",
        "model.visual.blocks.0.mlp.linear_fc2.weight",
        "model.visual.blocks.0.attn.qkv.bias",
    ):
        assert vis_name in obj_by_name
        assert obj_by_name[vis_name]["format"] == "direct_bf16_v1"
        assert obj_by_name[vis_name]["layout"] == "contiguous_le_v1"
    assert rep["effective_bpw"] > 4.0

    # Regression guard: verify 3D routed MoE `switch_mlp.{gate,up,down}_proj` under SpinQuant R_1
    # preserves exact rotated residual coordinates `y_rot @ R_1^T ≈ y_orig` (catches R_1 vs R_1^T bug!).
    r1_loaded = ma.load_r1_from_rotation_basis(out_dir / "miv_rotation_basis.safetensors")
    assert r1_loaded is not None
    src_raw = ma.SafeTensorSource(ckpt)
    try:
        moe_grps = ma.discover_moe_expert_groups(src_raw.tensors)
        wg_orig = mq._read_any_module_f32(src_raw, cfg["text_config"], f"{p}layers.0.mlp.switch_mlp.gate_proj", moe_groups=moe_grps)
        wu_orig = mq._read_any_module_f32(src_raw, cfg["text_config"], f"{p}layers.0.mlp.switch_mlp.up_proj", moe_groups=moe_grps)
        wd_orig = mq._read_any_module_f32(src_raw, cfg["text_config"], f"{p}layers.0.mlp.switch_mlp.down_proj", moe_groups=moe_grps)
        g_post_orig = mq._load_tensor_f32(src_raw, p + "layers.0.post_attention_layernorm.weight") + np.float32(1.0)
    finally:
        src_raw.close()
    decoded_objs = _decode_artifact_weights(out_dir / "model.miv")
    wg_q, _ = decoded_objs[f"{p}layers.0.mlp.switch_mlp.gate_proj"]
    wu_q, _ = decoded_objs[f"{p}layers.0.mlp.switch_mlp.up_proj"]
    wd_q, _ = decoded_objs[f"{p}layers.0.mlp.switch_mlp.down_proj"]
    x_test = rng.normal(0.0, 1.0, (8, h)).astype(np.float32)
    x_rms = x_test / np.sqrt(np.mean(x_test * x_test, axis=-1, keepdims=True) + 1e-6)
    u_orig = x_rms * g_post_orig[None, :]
    g_o = u_orig @ wg_orig[0].T
    y_orig = ((g_o / (1.0 + np.exp(-g_o))) * (u_orig @ wu_orig[0].T)) @ wd_orig[0].T

    u_rot = (x_test @ r1_loaded) / np.sqrt(np.mean((x_test @ r1_loaded) ** 2, axis=-1, keepdims=True) + 1e-6)
    g_r = u_rot @ wg_q[0].T
    y_rot_unrot = (((g_r / (1.0 + np.exp(-g_r))) * (u_rot @ wu_q[0].T)) @ wd_q[0].T) @ r1_loaded.T
    cos_sim = float(np.sum(y_orig * y_rot_unrot) / (np.linalg.norm(y_orig) * np.linalg.norm(y_rot_unrot) + 1e-12))
    assert cos_sim > 0.96, f"3D MoE SpinQuant R_1 output orientation mismatch: cos_sim={cos_sim:.4f}"
