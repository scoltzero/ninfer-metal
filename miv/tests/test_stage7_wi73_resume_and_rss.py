"""Stage 7 WI7.3: Atomic layered --resume, plan_signature validation, corruption recovery, and RSS guardrails."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "encoder"), str(ROOT / "packer"), str(Path(__file__).resolve().parent)]
import m5_artifact as ma  # noqa: E402
import m5_mivfp4_quantize as mq  # noqa: E402
from test_qwen4_exp import _write_ckpt, fixture as qwen4_fixture  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _qwen4_opts(**extra) -> dict:
    base = dict(
        closed_loop=True,
        expert_closed_loop=True,
        preserve_mtp=True,
        mtp_output_mode="separate",
        ple_output_mode="separate",
        calibration_samples=1,
        calibration_seq_len=12,
        jobs=1,
        fwht64=False,
        nax_pretile=False,
    )
    base.update(extra)
    return base


def _make_spinquant_two_layer_ckpt(src_dir: Path) -> Path:
    rng = np.random.default_rng(20261215)
    h, inter, qh, kvh, hd, vocab, nl = 128, 256, 4, 2, 32, 64, 2
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_attention_heads": qh,
        "num_key_value_heads": kvh,
        "head_dim": hd,
        "num_hidden_layers": nl,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "layer_types": ["full_attention", "full_attention"],
    }
    weights: dict[str, tuple[str, list[int], bytes]] = {}

    def _add(name: str, shape: list[int], ones: bool = False) -> None:
        arr = (
            rng.uniform(0.9, 1.1, size=shape).astype(np.float32)
            if ones
            else rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        )
        weights[name] = ("BF16", shape, ma._float32_to_bf16_u16(arr).tobytes())

    _add("model.embed_tokens.weight", [vocab, h])
    _add("model.norm.weight", [h], ones=True)
    _add("lm_head.weight", [vocab, h])
    for li in range(nl):
        p = f"model.layers.{li}."
        _add(p + "input_layernorm.weight", [h], ones=True)
        _add(p + "post_attention_layernorm.weight", [h], ones=True)
        _add(p + "self_attn.q_proj.weight", [qh * hd, h])
        _add(p + "self_attn.k_proj.weight", [kvh * hd, h])
        _add(p + "self_attn.v_proj.weight", [kvh * hd, h])
        _add(p + "self_attn.q_norm.weight", [hd], ones=True)
        _add(p + "self_attn.k_norm.weight", [hd], ones=True)
        _add(p + "self_attn.o_proj.weight", [h, qh * hd])
        _add(p + "mlp.gate_proj.weight", [inter, h])
        _add(p + "mlp.up_proj.weight", [inter, h])
        _add(p + "mlp.down_proj.weight", [h, inter])
    _write_ckpt(src_dir, cfg, weights)
    return src_dir


def test_wi73_three_file_atomic_resume_bit_identical(tmp_path: Path):
    src = qwen4_fixture(tmp_path / "source")

    fresh_dir = tmp_path / "fresh"
    rep_fresh = mq.quantize_to_mivfp4(src, fresh_dir, **_qwen4_opts())
    assert rep_fresh["peak_rss_bytes"] > 0
    assert rep_fresh["peak_rss_gib"] > 0.0

    resume_out = tmp_path / "resumed"
    rep_stop = mq.quantize_to_mivfp4(
        src,
        resume_out,
        **_qwen4_opts(stop_after_layer=0),
    )
    assert rep_stop["status"] == "stopped_after_layer"
    assert rep_stop["stop_after_layer"] == 0
    assert rep_stop["completed_groups"] == ["global", "layer.0"]
    assert (resume_out / ".mivfp4_resume" / "plan.json").is_file()
    assert (resume_out / ".mivfp4_resume" / "calib_state.npz").is_file()
    assert (resume_out / ".mivfp4_resume" / "groups" / "global.done.json").is_file()
    assert (resume_out / ".mivfp4_resume" / "groups" / "layer.0.done.json").is_file()
    assert not (resume_out / "model.miv").exists()

    rep_resumed = mq.quantize_to_mivfp4(
        src,
        resume_out,
        **_qwen4_opts(resume=True),
    )
    assert set(rep_resumed["resumed_groups"]) == {"global", "layer.0"}
    assert not (resume_out / ".mivfp4_resume").exists()

    for fname in ("model.miv", "mtp.miv", "engram.miv", "miv_rotation_basis.safetensors"):
        assert _sha256(resume_out / fname) == _sha256(fresh_dir / fname), f"SHA-256 mismatch for {fname}"


def test_wi73_spinquant_single_file_and_awq_scale_resume(tmp_path: Path):
    src = _make_spinquant_two_layer_ckpt(tmp_path / "sq_src")

    fresh_art = tmp_path / "fresh" / "single.miv"
    mq.quantize_to_mivfp4(
        src,
        fresh_art,
        closed_loop=True,
        calibration_samples=2,
        calibration_seq_len=16,
        spinquant_steps=4,
        jobs=1,
        fwht64=True,
        nax_pretile=True,
    )

    res_art = tmp_path / "res" / "single.miv"
    rep_stop = mq.quantize_to_mivfp4(
        src,
        res_art,
        closed_loop=True,
        calibration_samples=2,
        calibration_seq_len=16,
        spinquant_steps=4,
        jobs=1,
        fwht64=True,
        nax_pretile=True,
        stop_after_layer=0,
    )
    assert rep_stop["status"] == "stopped_after_layer"
    assert (tmp_path / "res" / ".single.mivfp4_resume" / "groups" / "layer.0.scales.npz").is_file()

    rep_done = mq.quantize_to_mivfp4(
        src,
        res_art,
        closed_loop=True,
        calibration_samples=2,
        calibration_seq_len=16,
        spinquant_steps=4,
        jobs=1,
        fwht64=True,
        nax_pretile=True,
        resume=True,
    )
    assert "layer.0" in rep_done["resumed_groups"]
    assert not (tmp_path / "res" / ".single.mivfp4_resume").exists()
    assert _sha256(res_art) == _sha256(fresh_art)
    assert _sha256(tmp_path / "res" / "miv_rotation_basis.safetensors") == _sha256(
        tmp_path / "fresh" / "miv_rotation_basis.safetensors"
    )


def test_wi73_plan_signature_mismatch_corruption_recovery_and_rss_guardrail(tmp_path: Path):
    src = qwen4_fixture(tmp_path / "source")
    fresh_dir = tmp_path / "fresh"
    mq.quantize_to_mivfp4(src, fresh_dir, **_qwen4_opts())

    out_dir = tmp_path / "guarded"
    rep_stop = mq.quantize_to_mivfp4(src, out_dir, **_qwen4_opts(stop_after_layer=0))
    assert rep_stop["status"] == "stopped_after_layer"

    # 1. Changing configuration must raise ValueError instead of silently corrupting resume.
    with pytest.raises(ValueError, match="Cannot --resume"):
        mq.quantize_to_mivfp4(src, out_dir, **_qwen4_opts(resume=True, ple_output_mode="embedded"))
    with pytest.raises(ValueError, match="Cannot --resume"):
        mq.quantize_to_mivfp4(src, out_dir, **_qwen4_opts(resume=True, expert_closed_loop=False))

    # 2. Hard RSS guardrail raises MemoryError and preserves .mivfp4_resume on disk.
    with pytest.raises(MemoryError, match="RSS limit exceeded"):
        mq.quantize_to_mivfp4(src, out_dir, **_qwen4_opts(resume=True, rss_limit_gib=0.0001))
    assert (out_dir / ".mivfp4_resume").is_dir()

    # 3. Flip 1 byte in layer.0 payload slice -> layer.0 fails SHA-256 verification and re-encodes,
    #    while `global` stays resumed and final artifacts remain bit-identical to fresh run.
    layer0_done = json.loads((out_dir / ".mivfp4_resume" / "groups" / "layer.0.done.json").read_text(encoding="utf-8"))
    first_rec = next(iter(layer0_done["records"]["model"].values()))
    flip_off = int(first_rec["planes"][0]["offset"])
    payload_p = out_dir / ".mivfp4_resume" / "payload_model.bin"
    with payload_p.open("r+b") as fh:
        fh.seek(flip_off)
        b = fh.read(1)
        fh.seek(flip_off)
        fh.write(bytes([b[0] ^ 0xFF]))

    rep_recover = mq.quantize_to_mivfp4(src, out_dir, **_qwen4_opts(resume=True))
    assert rep_recover["resumed_groups"] == ["global"]
    for fname in ("model.miv", "mtp.miv", "engram.miv", "miv_rotation_basis.safetensors"):
        assert _sha256(out_dir / fname) == _sha256(fresh_dir / fname)
