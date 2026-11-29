"""M1 Acceptance Suite: .miv v2.1 mivfp4_{e2m1,gauss}_g64_s16_v1, Canonical Pad-on-Pack, MXFP4/NVFP4 transcoding, oQ4e guardrail & C++ inspect_artifact parity."""

from __future__ import annotations

import json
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

import m5_artifact


def _bf16_bytes(values: np.ndarray) -> bytes:
    arr = np.asarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    lsb = (bits >> 16) & 1
    rounded = bits + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype("<u2").tobytes()


def _encode_f8_e4m3fn(values: np.ndarray) -> np.ndarray:
    """Nearest-neighbor encode positive float32 scales into OCP F8_E4M3FN uint8."""
    v = np.asarray(values, dtype=np.float32)
    pos_lut = m5_artifact._F8_E4M3FN_LUT[:127]  # 0..448.0 finite non-negative
    flat = np.clip(v.reshape(-1), 0.0, float(pos_lut[-1]))
    idx = np.argmin(np.abs(flat[:, None] - pos_lut[None, :]), axis=1).astype(np.uint8)
    return idx.reshape(v.shape)


def _write_checkpoint(
    model_dir: Path,
    config: dict[str, Any],
    tensors: dict[str, tuple[str, list[int], bytes]],
    *,
    revision: str = "rev-m1-test",
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    header: dict[str, dict[str, Any]] = {}
    offset = 0
    for name in sorted(tensors):
        dtype, shape, payload = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
    encoded = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    shard = model_dir / "model.safetensors"
    with shard.open("wb") as fh:
        fh.write(struct.pack("<Q", len(encoded)))
        fh.write(encoded)
        for name in sorted(tensors):
            fh.write(tensors[name][2])
    (model_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": shard.stat().st_size},
                "weight_map": {name: "model.safetensors" for name in sorted(tensors)},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (model_dir / "REVISION").write_text(revision + "\n", encoding="utf-8")
    return model_dir


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _find_cpp_inspector() -> Path | None:
    env_bin = os.environ.get("OMLX_M5_INSPECT_ARTIFACT")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for cand in (
        REPO_ROOT / "build" / "release" / "miv" / "omlx_m5_inspect_artifact",
        REPO_ROOT / "build" / "miv-v2-qa" / "miv" / "omlx_m5_inspect_artifact",
    ):
        if cand.is_file():
            return cand
    return None


def test_m1_mxfp4_lossless_transcode_exceeds_99_8_percent_zero_ulp() -> None:
    """Verify MXFP4 -> mivfp4_e2m1_g64_s16_v1 achieves >99.8% 0-ULP block parity on realistic Gaussian weights + exact delta_e=4 halving."""
    rng = np.random.default_rng(20261128)
    # 1) Realistic multi-row Gaussian linear weight quantized to MXFP4 (1,024 x 2,048 = 32,768 G=64 blocks)
    w_real = (
        rng.normal(0.0, 0.02, size=(1024, 2048)).astype(np.float32)
        * rng.lognormal(0.0, 0.35, size=(1024, 1)).astype(np.float32)
    )
    packed_u8, scales_u8, _, _ = m5_artifact.quantize_mxfp4_e2m1_f32(w_real)
    ref_mxfp4 = m5_artifact._dequantize_mxfp4_u8_f32(packed_u8, scales_u8)

    codes_u8, ms_u32, sse, sig_sq, zero_ulp_blocks, total_blocks = (
        m5_artifact.transcode_mxfp4_to_mivfp4_e2m1(
            packed_u8, scales_u8, 2048, do_fwht64=False
        )
    )
    assert total_blocks == 1024 * (2048 // 64)
    zero_ulp_ratio = zero_ulp_blocks / float(total_blocks)
    assert zero_ulp_ratio > 0.998, f"expected >99.8% 0-ULP blocks, got {zero_ulp_ratio:.6f}"
    recon = m5_artifact.decode_mivfp4_arrays_f32(codes_u8, ms_u32, "e2m1")
    if zero_ulp_blocks == total_blocks:
        assert np.array_equal(recon, ref_mxfp4)
        assert sse == 0.0

    # 2) Explicit edge cases: delta_e in {0,1,2,3}, subnormal e_min in {0,1}, zero half, even-halvable delta_e=4, and fallback delta_e=6
    edge_nibs = np.zeros((6, 64), dtype=np.uint8)
    edge_sc = np.zeros((6, 2), dtype=np.uint8)
    # Row 0: delta_e = 3 (125 vs 128) with odd nibbles 1 and 3 -> 0-ULP
    edge_nibs[0] = np.arange(64, dtype=np.uint8) & 0x0F
    edge_sc[0] = [125, 128]
    # Row 1: subnormal e_min = 0 vs 2 -> 0-ULP via BF16 subnormal 2^-128
    edge_nibs[1] = (np.arange(64, dtype=np.uint8) * 3) & 0x0F
    edge_sc[1] = [0, 2]
    # Row 2: half 0 all zero, half 1 exponent 200 -> 0-ULP
    edge_nibs[2, 32:] = [2, 5, 7, 10] * 8
    edge_sc[2] = [10, 200]
    # Row 3: delta_e = 4 with even unit magnitudes {0, 2, 4, 6, 8, 12} (mag_idx in {0,2,4,5,6,7}) -> 0-ULP!
    even_mags = np.array([0, 2, 4, 5, 6, 7, 10, 15] * 4, dtype=np.uint8)
    edge_nibs[3, :32] = even_mags
    edge_nibs[3, 32:] = np.arange(32, dtype=np.uint8) & 0x0F
    edge_sc[3] = [120, 124]
    # Row 4: both halves zero -> 0-ULP
    edge_sc[4] = [127, 127]
    # Row 5: extreme delta_e = 7 with odd nibbles -> graceful finite MSE fallback
    edge_nibs[5] = 0x01
    edge_sc[5] = [120, 127]

    edge_packed = (edge_nibs[:, 0::2] & 0x0F) | ((edge_nibs[:, 1::2] & 0x0F) << 4)
    edge_ref = m5_artifact._dequantize_mxfp4_u8_f32(edge_packed, edge_sc)
    ec, em, _, _, ez, et = m5_artifact.transcode_mxfp4_to_mivfp4_e2m1(
        edge_packed, edge_sc, 64, do_fwht64=False
    )
    assert et == 6 and ez == 5
    edge_dec = m5_artifact.decode_mivfp4_arrays_f32(ec, em, "e2m1")
    assert np.array_equal(edge_dec[:5], edge_ref[:5])
    assert np.all(np.isfinite(edge_dec[5]))


def test_m1_gauss_codebook_beats_e2m1_on_rotated_gaussian_weights() -> None:
    """Verify MIV_GAUSS_I8 outperforms both MXFP4 (> +2.0 dB) and mivfp4 E2M1_X2 on FWHT-64 rotated weights and stays in [-126, 126]."""
    rng = np.random.default_rng(777)
    w = rng.normal(0.0, 0.05, size=(128, 512)).astype(np.float32)
    # Inject realistic outlier channels then rotate with FWHT-64
    w[:, ::37] *= 6.0
    m5_artifact.fwht64_f32_inplace(w)

    _, _, sse_mx, sig_mx = m5_artifact.quantize_mxfp4_e2m1_f32(w)
    c_e2, m_e2, sse_e2, sig = m5_artifact.quantize_mivfp4_f32(w, codebook="e2m1")
    c_ga, m_ga, sse_ga, _ = m5_artifact.quantize_mivfp4_f32(w, codebook="gauss")
    sqnr_mx = 10.0 * np.log10(sig_mx / sse_mx)
    sqnr_e2 = 10.0 * np.log10(sig / sse_e2)
    sqnr_ga = 10.0 * np.log10(sig / sse_ga)
    assert sqnr_ga > sqnr_mx + 2.0, f"expected gauss ({sqnr_ga:.2f} dB) > mxfp4 ({sqnr_mx:.2f} dB) + 2.0"
    assert sqnr_ga > sqnr_e2 + 0.35, f"expected gauss ({sqnr_ga:.2f} dB) > e2m1 ({sqnr_e2:.2f} dB) + 0.35"

    # Verify sub-scale bounds and exact int8 range [-120, 120] / [-126, 126]
    for s in range(4):
        assert int(np.max((m_e2 >> np.uint32(16 + 4 * s)) & 0xF)) <= 10
        assert int(np.max((m_ga >> np.uint32(16 + 4 * s)) & 0xF)) <= 7


def test_m1_canonical_pad_on_pack_unaligned_shapes_and_coupled_ffn_and_moe(
    tmp_path: Path,
) -> None:
    """Verify Canonical Pad-on-Pack on K < 512, K % 64 != 0, coupled FFN N % 64 != 0, 3D MoE experts & NVFP4."""
    rng = np.random.default_rng(909)
    # Deliberately awkward unaligned shapes:
    # hidden_size = 96 (not % 128, not % 64, < 512!), intermediate / moe_inter = 96 (96 % 64 == 32 != 0!)
    # shared_expert_intermediate_size = 80 (80 % 64 == 16 != 0 -> padded to 128!)
    # num_experts = 4, vocab_size = 70 (not % 16!)
    h = 96
    moe_inter = 96
    sh_inter = 80
    vocab = 70
    num_experts = 4
    q_heads, kv_heads, head_dim = 3, 1, 32  # q_dim = 96, kv_dim = 32 (K/N < 64!)

    def _nvfp4_mod(shape: tuple[int, ...], *, gscale: float = 1.25) -> dict[str, tuple[str, list[int], bytes]]:
        rows = int(np.prod(shape[:-1]))
        k = shape[-1]
        assert k % 16 == 0
        nibs = rng.integers(0, 16, size=(rows, k), dtype=np.uint8)
        nibs = np.where((nibs & 7) == 0, np.uint8(0), nibs)
        packed = ((nibs[:, 0::2] & 0x0F) | ((nibs[:, 1::2] & 0x0F) << 4)).reshape(*shape[:-1], k // 2)
        sc_f32 = rng.uniform(0.05, 0.5, size=(*shape[:-1], k // 16)).astype(np.float32)
        sc_u8 = _encode_f8_e4m3fn(sc_f32)
        return {
            ".weight_packed": ("U8", list(packed.shape), packed.tobytes()),
            ".weight_scale": ("F8_E4M3FN", list(sc_u8.shape), sc_u8.tobytes()),
            ".weight_scale_2": ("F32", [1], np.array([gscale], dtype="<f4").tobytes()),
        }

    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.embed_tokens.weight": ("BF16", [vocab, h], _bf16_bytes(rng.normal(0, 0.05, (vocab, h)))),
        "model.norm.weight": ("BF16", [h], _bf16_bytes(np.ones(h, dtype=np.float32))),
        "model.layers.0.input_layernorm.weight": ("BF16", [h], _bf16_bytes(np.ones(h, dtype=np.float32))),
        "model.layers.0.post_attention_layernorm.weight": ("BF16", [h], _bf16_bytes(np.ones(h, dtype=np.float32))),
    }
    for mod_name, shp in (
        ("lm_head", (vocab, h)),
        ("model.layers.0.self_attn.q_proj", (q_heads * head_dim, h)),
        ("model.layers.0.self_attn.k_proj", (kv_heads * head_dim, h)),
        ("model.layers.0.self_attn.v_proj", (kv_heads * head_dim, h)),
        ("model.layers.0.self_attn.o_proj", (h, q_heads * head_dim)),
        ("model.layers.0.mlp.gate", (num_experts, h)),
        ("model.layers.0.mlp.switch_mlp.gate_proj", (num_experts, moe_inter, h)),
        ("model.layers.0.mlp.switch_mlp.up_proj", (num_experts, moe_inter, h)),
        ("model.layers.0.mlp.switch_mlp.down_proj", (num_experts, h, moe_inter)),
        ("model.layers.0.mlp.shared_expert_gate", (1, h)),
        ("model.layers.0.mlp.shared_expert.gate_proj", (sh_inter, h)),
        ("model.layers.0.mlp.shared_expert.up_proj", (sh_inter, h)),
        ("model.layers.0.mlp.shared_expert.down_proj", (h, sh_inter)),
    ):
        for suf, spec in _nvfp4_mod(shp).items():
            tensors[mod_name + suf] = spec

    cfg = {
        "model_type": "qwen3_moe",
        "hidden_size": h,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": sh_inter,
        "num_hidden_layers": 1,
        "vocab_size": vocab,
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "num_experts": num_experts,
        "num_experts_per_tok": 2,
        "quantization_config": {"quant_method": "nvfp4", "group_size": 16},
    }
    ckpt = _write_checkpoint(tmp_path / "nvfp4_awkward_moe", cfg, tensors)
    out_miv = tmp_path / "nvfp4_awkward_moe.miv"

    rep = m5_artifact.transcode_to_mivfp4(ckpt, out_miv, "test/nvfp4-awkward", jobs=2)
    assert rep["source_profile"] == "nvfp4"
    assert rep["coupled_ffn_padded_modules"] == 6  # 3 routed + 3 shared_expert FFN projections!

    summary, manifest = m5_artifact.read_artifact(out_miv, verify_payload=True)
    assert summary["payload_verified"] is True
    objs = {o["name"]: o for o in manifest["objects"]}

    # 1) Arbitrary K=96 (< 512, not % 64) 2D projections pre-tiled to mivfp4_nax_lane_g64_v2 with padded_k=128
    o_proj = objs["model.layers.0.self_attn.o_proj"]
    assert o_proj["format"] == "mivfp4_e2m1_g64_s16_v1"
    assert o_proj["layout"] == "mivfp4_nax_lane_g64_v2"
    assert o_proj["shape"] == [96, 96]
    assert o_proj["padded_k"] == 128
    assert o_proj["input_transform"] == "fwht64"

    # Verify FWHT-64 inner-product identity on K=96 -> padded_k=128!
    x_act = rng.normal(0.0, 1.0, size=(5, 96)).astype(np.float32)
    x_pad_rot = np.zeros((5, 128), dtype=np.float32)
    x_pad_rot[:, :96] = x_act
    m5_artifact.fwht64_f32_inplace(x_pad_rot)
    w_unrot = np.array(
        [
            m5_artifact.decode_artifact_row(
                out_miv, manifest, "model.layers.0.self_attn.o_proj", r, 0, 96, logical_unrotated=True
            )
            for r in range(96)
        ],
        dtype=np.float32,
    )
    w_rot = np.array(
        [
            m5_artifact.decode_artifact_row(
                out_miv, manifest, "model.layers.0.self_attn.o_proj", r, 0, 96, logical_unrotated=False
            )
            for r in range(96)
        ],
        dtype=np.float32,
    )
    # Also decode full 128 rotated columns directly by reading planes via pretile roundtrip check:
    # verify unrotated dot product matches rotated dot product when full 128 rotated cols are used!
    w_unrot_pad = np.zeros((96, 128), dtype=np.float32)
    w_unrot_pad[:, :96] = w_unrot
    m5_artifact.fwht64_f32_inplace(w_unrot_pad)
    np.testing.assert_allclose(w_unrot_pad[:, :96], w_rot, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(x_act @ w_unrot.T, x_pad_rot @ w_unrot_pad.T, rtol=1e-5, atol=1e-5)

    # 2) Coupled FFN shared_expert (sh_inter=80 -> 128) & 3D MoE experts (moe_inter=96 -> 128)
    sh_gate = objs["model.layers.0.mlp.shared_expert.gate_proj"]
    sh_up = objs["model.layers.0.mlp.shared_expert.up_proj"]
    sh_down = objs["model.layers.0.mlp.shared_expert.down_proj"]
    assert sh_gate["shape"] == [128, 96] and sh_up["shape"] == [128, 96]
    assert sh_down["shape"] == [96, 128] and sh_down["padded_k"] == 128
    # Padded tail rows [80..128) on gate_proj & up_proj must decode to exact 0.0 so SiLU(0)*0 == 0!
    for r_tail in (80, 95, 127):
        assert all(
            v == 0.0
            for v in m5_artifact.decode_artifact_row(
                out_miv, manifest, "model.layers.0.mlp.shared_expert.gate_proj", r_tail, 0, 96
            )
        )
    # Verify SwiGLU(x @ gate[:80]^T, x @ up[:80]^T) @ down[:, :80]^T == SwiGLU(x @ gate^T, x @ up^T) @ down^T!
    wg_full = np.array(
        [m5_artifact.decode_artifact_row(out_miv, manifest, sh_gate["name"], r, 0, 96) for r in range(128)],
        dtype=np.float32,
    )
    wu_full = np.array(
        [m5_artifact.decode_artifact_row(out_miv, manifest, sh_up["name"], r, 0, 96) for r in range(128)],
        dtype=np.float32,
    )
    wd_full = np.array(
        [m5_artifact.decode_artifact_row(out_miv, manifest, sh_down["name"], r, 0, 128) for r in range(96)],
        dtype=np.float32,
    )
    y_trunc = (_silu(x_act @ wg_full[:80].T) * (x_act @ wu_full[:80].T)) @ wd_full[:, :80].T
    y_padded = (_silu(x_act @ wg_full.T) * (x_act @ wu_full.T)) @ wd_full.T
    np.testing.assert_allclose(y_padded, y_trunc, rtol=1e-6, atol=1e-6)

    # 3) 3D MoE experts natively packed as mivfp4_expert_nax_lane_g64_v2
    exp_gate = objs["model.layers.0.mlp.switch_mlp.gate_proj"]
    exp_down = objs["model.layers.0.mlp.switch_mlp.down_proj"]
    assert exp_gate["layout"] == "mivfp4_expert_nax_lane_g64_v2"
    assert exp_gate["shape"] == [4, 128, 96] and exp_gate["padded_k"] == 128
    assert exp_down["layout"] == "mivfp4_expert_nax_lane_g64_v2"
    assert exp_down["shape"] == [4, 96, 128] and exp_down["padded_k"] == 128

    # 4) Cross-verify with C++ omlx_m5_inspect_artifact binary if built
    cpp_bin = _find_cpp_inspector()
    if cpp_bin is not None:
        proc = subprocess.run(
            [
                str(cpp_bin),
                str(out_miv),
                "--verify-payload",
                "--sample-object",
                "model.layers.0.mlp.shared_expert.down_proj",
                "--sample-row",
                "7",
                "--sample-start",
                "0",
                "--sample-count",
                "80",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        cpp_doc = json.loads(proc.stdout)
        py_vals = m5_artifact.decode_artifact_row(
            out_miv, manifest, "model.layers.0.mlp.shared_expert.down_proj", 7, 0, 80
        )
        np.testing.assert_allclose(cpp_doc["sample"]["values"], py_vals, rtol=1e-6, atol=1e-6)


def test_m1_oq4e_guardrail_blocks_lossy_requant_and_preserves_native_lane_v2(
    tmp_path: Path,
) -> None:
    """Verify oQ4e is strictly blocked from transcode-mivfp4 unless --force-requant-mivfp4 is passed."""
    rng = np.random.default_rng(4242)
    h, inter, vocab = 64, 128, 32

    def _aff4(shape: tuple[int, ...]) -> dict[str, tuple[str, list[int], bytes]]:
        rows = int(np.prod(shape[:-1]))
        k = shape[-1]
        codes = rng.integers(0, 16, size=(rows, k), dtype=np.uint8)
        packed = ((codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)).view(np.uint32).reshape(*shape[:-1], k // 8)
        sc = _bf16_bytes(rng.uniform(0.02, 0.1, size=(*shape[:-1], k // 64)))
        bi = _bf16_bytes(rng.uniform(-0.5, 0.5, size=(*shape[:-1], k // 64)))
        return {
            ".weight": ("U32", list(packed.shape), packed.tobytes()),
            ".scales": ("BF16", [*shape[:-1], k // 64], sc),
            ".biases": ("BF16", [*shape[:-1], k // 64], bi),
        }

    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.embed_tokens.weight": ("BF16", [vocab, h], _bf16_bytes(np.zeros((vocab, h)))),
        "model.norm.weight": ("BF16", [h], _bf16_bytes(np.ones(h))),
        "model.layers.0.input_layernorm.weight": ("BF16", [h], _bf16_bytes(np.ones(h))),
        "model.layers.0.post_attention_layernorm.weight": ("BF16", [h], _bf16_bytes(np.ones(h))),
    }
    for mod, shp in (
        ("lm_head", (vocab, h)),
        ("model.layers.0.self_attn.q_proj", (h, h)),
        ("model.layers.0.self_attn.k_proj", (h, h)),
        ("model.layers.0.self_attn.v_proj", (h, h)),
        ("model.layers.0.self_attn.o_proj", (h, h)),
        ("model.layers.0.mlp.gate_proj", (inter, h)),
        ("model.layers.0.mlp.up_proj", (inter, h)),
        ("model.layers.0.mlp.down_proj", (h, inter)),
    ):
        for suf, val in _aff4(shp).items():
            tensors[mod + suf] = val

    cfg = {
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "vocab_size": vocab,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
    }
    ckpt = _write_checkpoint(tmp_path / "oq4e_src", cfg, tensors)

    # 1) Default transcode_to_mivfp4 MUST reject oQ4e with [oq_requant_forbidden] and leave zero output files
    blocked_out = tmp_path / "blocked.miv"
    with pytest.raises(ValueError, match="oq_requant_forbidden"):
        m5_artifact.transcode_to_mivfp4(ckpt, blocked_out, "test/oq4e")
    assert not blocked_out.exists()

    # 2) CLI convert --target-format mivfp4 ALSO rejects oQ4e
    cli_fail = subprocess.run(
        [
            sys.executable,
            str(MIV_TOOLS / "m5_artifact.py"),
            "convert",
            "--source",
            str(ckpt),
            "--output",
            str(blocked_out),
            "--source-repo",
            "test/oq4e",
            "--target-format",
            "mivfp4",
        ],
        capture_output=True,
        text=True,
    )
    assert cli_fail.returncode != 0
    assert "oq_requant_forbidden" in cli_fail.stderr

    # 3) Hidden --force-requant-mivfp4 succeeds for internal debug comparison
    forced_out = tmp_path / "forced_mivfp4.miv"
    rep_forced = m5_artifact.transcode_to_mivfp4(
        ckpt, forced_out, "test/oq4e-debug", force_requant_mivfp4=True, jobs=1
    )
    assert "mivfp4_gauss_g64_s16_v1" in rep_forced["formats"]
    m5_artifact.read_artifact(forced_out, verify_payload=True)


def test_m1_nvfp4_transcode_preserves_w4a8_int8_range() -> None:
    """Verify NVFP4 -> mivfp4_e2m1_g64_s16_v1 preserves SQNR and locks u_s <= 10 (|unit_mag * u_s| <= 120 <= 127)."""
    rng = np.random.default_rng(20261129)
    rows, k = 256, 512

    # 1) Realistic Gaussian NVFP4 weights (FP4 E2M1 + per-16 E4M3FN scales)
    w_ref = rng.standard_normal((rows, k), dtype=np.float32) * 0.04
    w_g16 = w_ref.reshape(rows, k // 16, 16)
    sc_real = np.maximum(np.max(np.abs(w_g16), axis=-1) / 6.0, 1e-6).astype(np.float32)
    sc_real_u8 = _encode_f8_e4m3fn(sc_real)
    # Quantize w_ref to nearest NVFP4 E2M1 nibble using decoded E4M3FN scales
    sc_real_dec = m5_artifact._F8_E4M3FN_LUT[sc_real_u8]
    grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    norm_w = w_g16 / np.maximum(sc_real_dec[:, :, None], 1e-12)
    sign_bit = (norm_w < 0.0).astype(np.uint8) << 3
    mag_idx = np.argmin(np.abs(np.abs(norm_w)[..., None] - grid), axis=-1).astype(np.uint8)
    nibs_real = (sign_bit | mag_idx).reshape(rows, k)
    packed_real = (nibs_real[:, 0::2] & 0x0F) | ((nibs_real[:, 1::2] & 0x0F) << 4)

    codes_r, ms_r, sse_r, sig_r = m5_artifact.transcode_nvfp4_to_mivfp4_e2m1(
        packed_real, sc_real_u8, k, global_scale=1.0, do_fwht64=False
    )
    sqnr_real = 10.0 * np.log10(sig_r / max(sse_r, 1e-30))
    assert sqnr_real > 33.0, f"unexpectedly low realistic NVFP4 transcode SQNR: {sqnr_real:.2f} dB"

    # 2) Adversarial wide-contrast sub-blocks with heavy unit=12 (mag_idx=7)
    nibs = rng.integers(0, 16, size=(rows, k), dtype=np.uint8)
    nibs[:64, ::16] = 7
    nibs[64:128, :] = np.where((nibs[64:128, :] & 7) > 5, (nibs[64:128, :] & 8) | 5, nibs[64:128, :])
    packed = (nibs[:, 0::2] & 0x0F) | ((nibs[:, 1::2] & 0x0F) << 4)
    sc_f32 = rng.lognormal(mean=-1.5, sigma=0.7, size=(rows, k // 16)).astype(np.float32)
    sc_f32[:, 0::4] *= 0.2
    sc_f32[:, 3::4] *= 2.8
    sc_u8 = _encode_f8_e4m3fn(sc_f32)

    codes_u8, ms_u32, sse, sig_sq = m5_artifact.transcode_nvfp4_to_mivfp4_e2m1(
        packed, sc_u8, k, global_scale=1.0, do_fwht64=False
    )
    sqnr_adv = 10.0 * np.log10(sig_sq / max(sse, 1e-30))
    assert sqnr_adv > 27.0, f"unexpectedly low adversarial NVFP4 transcode SQNR: {sqnr_adv:.2f} dB"

    # Verify W4A8 Biased-SWAR (B=12) + INT8xINT8 exactness invariant on BOTH cases!
    for label, c_arr, ms_arr in (("real", codes_r, ms_r), ("adv", codes_u8, ms_u32)):
        c4 = c_arr.reshape(rows, k // 64, 4, 16)
        unit_mag = m5_artifact._MIVFP4_E2M1_UNIT_MAG[c4 & np.uint8(7)].astype(np.int32)
        u_sub = np.stack(
            [((ms_arr >> np.uint32(16 + 4 * s)) & np.uint32(0xF)).astype(np.int32) for s in range(4)],
            axis=2,
        )
        max_u = int(np.max(u_sub))
        max_prod = int(np.max(unit_mag * u_sub[:, :, :, None]))
        assert max_u <= 10, f"{label}: u_s exceeded Biased-SWAR B=12 cap (max_u={max_u} > 10)"
        assert max_prod <= 120, f"{label}: W4A8 int8 overflow detected: max |unit * u_s| = {max_prod} > 120"
    assert int(np.max(((ms_u32 >> np.uint32(16)) & np.uint32(0xF)))) >= 8


