"""Stage 4 Acceptance Suite: MIVT2.5e Offline Encoder & Metal GPU Tile Viterbi Engine (WI4.1-WI4.5)."""

from __future__ import annotations

import hashlib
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
PACKER_DIR = REPO_ROOT / "packer"
ENCODER_DIR = REPO_ROOT / "encoder"
for _p in (PACKER_DIR, ENCODER_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m5_artifact as ma  # noqa: E402
import m5_host_scheduler as hs  # noqa: E402
import m5_mivt_metal as mt  # noqa: E402
import m5_mivt_quantize as mq  # noqa: E402


def _bf16_bytes(values: np.ndarray) -> bytes:
    arr = np.asarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype("<u2").tobytes()


def _find_trellis_dir() -> Path:
    d = mt.discover_metal_trellis_dir()
    if d is None:
        pytest.skip("Metal MIVT trellis encoder library not built")
    return d


def _find_cpp_inspector() -> Path | None:
    env_bin = os.environ.get("OMLX_M5_INSPECT_ARTIFACT")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for cand in (
        REPO_ROOT / "build" / "stage2" / "miv" / "omlx_m5_inspect_artifact",
        REPO_ROOT / "build" / "stage1" / "miv" / "omlx_m5_inspect_artifact",
        REPO_ROOT / "build" / "release" / "miv" / "omlx_m5_inspect_artifact",
    ):
        if cand.is_file():
            return cand
    return None


def _find_stage3_verifier() -> tuple[Path, Path] | None:
    exe = os.environ.get("OMLX_M5_DSV41_STAGE3_TESTS")
    metal_dir = os.environ.get("OMLX_M5_METAL_DIR")
    if exe and metal_dir and Path(exe).is_file() and Path(metal_dir).is_dir():
        return Path(exe), Path(metal_dir)
    cand_e = REPO_ROOT / "build" / "stage2" / "miv" / "omlx_m5_dsv41_stage3_tests"
    cand_m = REPO_ROOT / "build" / "stage2" / "miv" / "metallib"
    if cand_e.is_file() and cand_m.is_dir():
        return cand_e, cand_m
    return None


def _encode_mxfp4_pair(w_f32: np.ndarray) -> tuple[tuple[str, list[int], bytes], tuple[str, list[int], bytes], np.ndarray]:
    """Encode realistic random float32 weights into valid official MXFP4 I8 + F8_E8M0 pairs."""
    packed_u8, scales_u8, _, _ = ma.quantize_mxfp4_e2m1_f32(w_f32)
    ref_f32 = ma._dequantize_mxfp4_u8_f32(packed_u8, scales_u8)
    r, k = w_f32.shape
    return (
        ("I8", [r, k // 2], packed_u8.view(np.int8).tobytes()),
        ("F8_E8M0", [r, k // 32], scales_u8.tobytes()),
        ref_f32,
    )


def _encode_fp8_block32_pair(w_f32: np.ndarray) -> tuple[tuple[str, list[int], bytes], tuple[str, list[int], bytes], np.ndarray]:
    """Encode float32 [R, C] (R%32==0, C%32==0) into official F8_E4M3 + F8_E8M0 [R//32, C//32]."""
    r, c = w_f32.shape
    blk = w_f32.reshape(r // 32, 32, c // 32, 32)
    amax = np.max(np.abs(blk), axis=(1, 3))
    exp_s = np.clip(np.ceil(np.log2(np.maximum(amax / 448.0, 2.0 ** -126))).astype(np.int32) + 127, 1, 246).astype(np.uint8)
    sc_f32 = ma._E8M0_LUT[exp_s]
    scaled = blk / sc_f32[:, None, :, None]
    # Nearest E4M3FN lookup over 254 finite code points
    all_codes = np.arange(256, dtype=np.uint8)
    finite_mask = (all_codes & np.uint8(0x7F)) != np.uint8(0x7F)
    fin_codes = all_codes[finite_mask]
    fin_vals = ma._F8_E4M3FN_LUT[fin_codes]
    flat_s = scaled.reshape(-1, 1)
    idx = np.argmin(np.abs(flat_s - fin_vals[None, :]), axis=1)
    w_u8 = fin_codes[idx].reshape(r, c).astype(np.uint8)
    ref_f32 = mq._decode_fp8_block32_f32(w_u8, exp_s)
    return (
        ("F8_E4M3", [r, c], w_u8.tobytes()),
        ("F8_E8M0", [r // 32, c // 32], exp_s.tobytes()),
        ref_f32,
    )


def _write_safetensors_checkpoint(
    model_dir: Path,
    config: dict[str, Any],
    tensors: dict[str, tuple[str, list[int], bytes]],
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
    shard = model_dir / "model-00001-of-00001.safetensors"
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
                "weight_map": {name: shard.name for name in sorted(tensors)},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (model_dir / "REVISION").write_text("rev-dsv41-stage4\n", encoding="utf-8")
    return model_dir


def test_stage4_metal_trellis_1000_tiles_0ulp_and_oracle_parity() -> None:
    """Verify >1,000 tiles on Metal GPU match decode_syav_tile_u8 0-ULP, exact CPU Viterbi oracle, and SQNR gates."""
    trellis_dir = _find_trellis_dir()
    rng = np.random.default_rng(20261215)
    min_sqnr = {
        "mivt_syav_t2_v1": 9.0,
        "mivt_syav_t2p5_v1": 11.5,
        "mivt_syav_t3_v1": 14.0,
    }
    tiles_per_fmt = 336  # 336 * 3 = 1,008 tiles > 1,000 gate

    with mt.MetalTrellisEncoder(trellis_dir) as enc:
        for fmt, gate_db in min_sqnr.items():
            w = rng.normal(0.0, 0.03, size=(tiles_per_fmt, 16, 16)).astype(np.float32)
            rs = np.sqrt(np.mean(w * w, axis=2)).astype(np.float16).astype(np.float32)
            # Zero-rscale padded row canary on leading tiles
            w[0, 14:, :] = 0.0
            rs[0, 14:] = 0.0
            colw = rng.uniform(0.4, 2.5, size=(16,)).astype(np.float32)

            g_words, g_recon, g_sse, g_sig = enc.search_tiles(w, rs, fmt, colw, return_recon=True)
            assert g_recon is not None

            # 0-ULP decode_syav_tile_u8 bit-exact check across all 336 tiles (incl. cyclic wraparound)
            unit = float(ma._MIVT_FORMATS[fmt][2])
            ref_u8 = ma.decode_syav_tile_u8(g_words, fmt).astype(np.float32)
            ref_recon = (rs[:, :, None] * np.float32(unit) * (ref_u8 - ma._MIVT_SYAV_CENTRE)).astype(np.float32)
            assert np.array_equal(g_recon.view(np.uint32), ref_recon.view(np.uint32)), f"0-ULP mismatch on {fmt}"

            # SQNR gate check
            sqnr_db = 10.0 * np.log10(g_sig / max(g_sse, 1e-18))
            assert sqnr_db >= gate_db, f"{fmt} SQNR {sqnr_db:.2f} dB < {gate_db:.2f} dB"

            # Exact CPU 2-pass cyclic Viterbi oracle parity check on 16 tiles
            c_words, _, c_sse, _ = mt.viterbi_search_tiles_cpu(w[:16], rs[:16], fmt, colw)
            assert np.array_equal(g_words[:16], c_words), f"GPU vs CPU cyclic Viterbi words mismatch on {fmt}"
            assert np.isfinite(c_sse)


def test_stage4_wi41_streaming_fp4_fp8_0ulp_decode(tmp_path: Path) -> None:
    """Verify StreamingDeepSeekV41Source decodes mixed FP4/FP8/BF16/F32 with 0-ULP parity and streams Engram."""
    rng = np.random.default_rng(1214)
    w_exp, s_exp, exp_ref = _encode_mxfp4_pair(rng.normal(0.0, 0.04, size=(64, 128)).astype(np.float32))
    w_fp8, s_fp8, fp8_ref = _encode_fp8_block32_pair(rng.normal(0.0, 0.04, size=(64, 128)).astype(np.float32))
    eng_w = rng.integers(0, 200, size=(96, 64), dtype=np.uint8)
    eng_w[(eng_w & np.uint8(0x7F)) == np.uint8(0x7F)] ^= np.uint8(1)
    eng_s = rng.integers(122, 130, size=(96, 2), dtype=np.uint8)

    cfg = {
        "model_type": "deepseek_v41",
        "text_config": {
            "num_hidden_layers": 3,
            "n_routed_experts": 1,
            "engram_layer_ids": [1],
        },
    }
    tensors = {
        "layers.0.ffn.experts.0.w1.weight": w_exp,
        "layers.0.ffn.experts.0.w1.scale": s_exp,
        "layers.0.attn.wq_a.weight": w_fp8,
        "layers.0.attn.wq_a.scale": s_fp8,
        "layers.1.engram.embed.weight": ("F8_E4M3", [96, 64], eng_w.tobytes()),
        "layers.1.engram.embed.scale": ("F8_E8M0", [96, 2], eng_s.tobytes()),
        "norm.weight": ("BF16", [128], _bf16_bytes(rng.normal(1.0, 0.05, size=(128,)).astype(np.float32))),
    }
    ckpt = _write_safetensors_checkpoint(tmp_path / "wi41_ckpt", cfg, tensors)

    with mq.StreamingDeepSeekV41Source(ckpt, rss_limit_gib=40.0) as src:
        dec_exp = src.decode_tensor_f32("layers.0.ffn.experts.0.w1.weight")
        assert np.array_equal(dec_exp.view(np.uint32), exp_ref.view(np.uint32))

        dec_fp8 = src.decode_module_f32("layers.0.attn.wq_a")
        assert np.array_equal(dec_fp8.view(np.uint32), fp8_ref.view(np.uint32))

        groups = list(src.iter_layer_groups(2))
        assert groups == [[0, 1], [2]]

        streamed = b"".join(src.stream_engram_chunks(1, format_mode="fp8", chunk_rows=32))
        expected = ma.pack_engram_fp8_row_interleaved(eng_w, eng_s).tobytes()
        assert streamed == expected


def test_stage4_wi42_ldlq_hessian_and_sim_a8_refit_and_shared_isign() -> None:
    """Verify Block-LDLQ reduces Hessian loss H=X^T X vs unweighted, Sim-A8 rscale refit works, & w1/w3 share isign."""
    trellis_dir = _find_trellis_dir()
    rng = np.random.default_rng(777)

    # Construct ill-conditioned activations X [256, 256] where first 64 cols carry high variance
    raw_x = rng.normal(0.0, 1.0, size=(256, 256)).astype(np.float32)
    col_scale = np.concatenate([np.full(64, 8.0), np.full(192, 0.25)]).astype(np.float32)
    # Introduce strong cross-block correlation between early and late columns
    x_sample = raw_x * col_scale[None, :]
    x_sample[:, 64:128] += 0.65 * x_sample[:, :64]
    h_in = (x_sample.astype(np.float64).T @ x_sample.astype(np.float64)) / float(x_sample.shape[0])

    w3d = rng.normal(0.0, 0.03, size=(2, 64, 256)).astype(np.float32)
    _, shared_f32 = mq.generate_mivt_signs("layer.0.w1_w3.isign", 256)
    shared_bits, _ = mq.generate_mivt_signs("layer.0.w1_w3.isign", 256)

    with mt.MetalTrellisEncoder(trellis_dir) as enc:
        planes_unw, _ = mq.quantize_mivt_weights(
            w3d,
            "mivt_syav_t2p5_v1",
            256,
            enc,
            h_in=None,
            x_sample=None,
            shared_isign=(shared_bits, shared_f32),
            seed_prefix="unw",
        )
        planes_ldlq, m_ldlq = mq.quantize_mivt_weights(
            w3d,
            "mivt_syav_t2p5_v1",
            256,
            enc,
            h_in=h_in,
            x_sample=x_sample,
            shared_isign=(shared_bits, shared_f32),
            seed_prefix="unw",
        )

    def _reconstruct_3d(planes: list[tuple[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        pmap = dict(planes)
        words = pmap["tq_words"].reshape(2, 4, 4, 5, 4, 4).transpose(0, 1, 2, 4, 3, 5).reshape(2, 4, 16, 20)
        rsc = pmap["tq_rscale"].astype(np.float32)
        isign = np.where(np.unpackbits(pmap["tq_isign"], axis=1, bitorder="little") != 0, -1.0, 1.0).astype(np.float32)
        osign = np.where(np.unpackbits(pmap["tq_osign"], axis=1, bitorder="little") != 0, -1.0, 1.0).astype(np.float32)
        u8 = ma.decode_syav_tile_u8(words, "mivt_syav_t2p5_v1").astype(np.float32)
        unit = np.float32(ma._MIVT_FORMATS["mivt_syav_t2p5_v1"][2])
        # Decode [E, nt, kt, 16, 16] -> [E, 64, 256]
        rot = (
            rsc[:, :, None]
            * unit
            * (u8.transpose(0, 1, 3, 2, 4).reshape(2, 64, 256) - np.float32(ma._MIVT_SYAV_CENTRE))
        )
        return mq.unrotate_mivt_f32(rot, isign, osign, 256, (64, 256)), pmap["tq_isign"]

    q_unw, isign_unw = _reconstruct_3d(planes_unw)
    q_ldlq, isign_ldlq = _reconstruct_3d(planes_ldlq)
    assert np.array_equal(isign_unw[0], isign_unw[1])
    assert np.array_equal(isign_ldlq[0], isign_ldlq[1])

    loss_unw = float(np.sum(((q_unw - w3d).astype(np.float64) @ h_in) * (q_unw - w3d).astype(np.float64)))
    loss_ldlq = float(np.sum(((q_ldlq - w3d).astype(np.float64) @ h_in) * (q_ldlq - w3d).astype(np.float64)))
    assert loss_ldlq < 0.5 * loss_unw, f"Expected Block-LDLQ Hessian loss {loss_ldlq:.6e} << unweighted {loss_unw:.6e}"
    assert m_ldlq["hessian_sqnr_db"] >= 16.0

    # Verify Simulated-A8 activation-space output error shrinks substantially under Block-LDLQ + A8 refit
    x_a8 = mq._simulate_apple10_a8_group(x_sample, 64)
    y_ref = x_sample @ w3d[0].T
    err_y_unw = float(np.mean((x_a8 @ q_unw[0].T - y_ref) ** 2))
    err_y_ldlq = float(np.mean((x_a8 @ q_ldlq[0].T - y_ref) ** 2))
    assert err_y_ldlq < 0.5 * err_y_unw


def test_stage4_wi43_full_763b_bit_budget_planner() -> None:
    """Verify exact 1214 geometry, 4-tier non-expert policy, paired (w1, w3) lock, and <=205/210 GB tiers."""
    full_cfg = {
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "hidden_size": 5120,
            "num_hidden_layers": 40,
            "moe_intermediate_size": 2304,
            "vocab_size": 129280,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "hc_mult": 4,
            "n_routed_experts": 384,
            "compress_ratios": [2] * 20 + [1] * 20,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384006168, 384016682],
            "engram_max_ngram_size": 4,
            "engram_n_heads": 8,
            "engram_head_dim": 256,
            "num_nextn_predict_layers": 3,
            "mtp_n_routed_experts": 128,
        },
        "vision_config": {"hidden_size": 1024},
    }

    plan_a = mq.plan_mivt_bit_budget(full_cfg, tier="A")
    plan_b = mq.plan_mivt_bit_budget(full_cfg, tier="B")
    plan_c = mq.plan_mivt_bit_budget(full_cfg, tier="C")
    plan_woa_fp4 = mq.plan_mivt_bit_budget(full_cfg, tier="A", wo_a_format="mivfp4")

    assert plan_a.rot_block == mq.DEFAULT_ROT_BLOCK == 64
    assert plan_a.wo_a_format == "q8"
    assert plan_a.mivt_layout == "mivt_expert_tile16_q4_v1"

    # 1. Exact 1214 geometry & 4-tier non-expert precision
    by_name_a = {e.name: e for e in plan_a.entries}
    assert by_name_a["layers.0.attn.wo_a"].shape == (8192, 4096)
    assert by_name_a["layers.0.attn.wo_b"].shape == (5120, 8192)
    assert by_name_a["layers.1.engram.wkv"].shape == (25600, 6144)
    assert by_name_a["layers.1.engram.q_weight"].shape == (4, 5120)
    assert by_name_a["layers.1.engram.k_weight"].shape == (4, 5120)

    for q8_name in (
        "embed",
        "head",
        "layers.0.attn.wo_a",
        "layers.0.attn.wq_a",
        "layers.0.attn.wkv",
        "layers.1.engram.wkv",
        "layers.2.attn.indexer.wq_b",
        "mtp.2.markov_head.embed",
        "mtp.2.markov_head.head",
    ):
        assert by_name_a[q8_name].format_id == "oq_affine_q8_g64_bf16_v1", q8_name

    for fp4_name in (
        "layers.0.attn.wq_b",
        "layers.0.attn.wo_b",
        "layers.0.ffn.shared_experts.w1",
        "mtp.0.main_proj",
    ):
        assert by_name_a[fp4_name].format_id == "mivfp4_gauss_g64_s16_v1", fp4_name
        assert by_name_a[fp4_name].input_transform == "fwht64"

    for frag_name in (
        "layers.0.ffn.gate",
        "layers.0.hc_attn_fn",
        "layers.1.engram.q_weight",
        "layers.1.engram.k_weight",
        "layers.2.attn.compressor.wkv",
        "mtp.2.confidence_head.proj.weight",
    ):
        assert by_name_a[frag_name].format_id in ("direct_bf16_v1", "direct_f32_v1"), frag_name

    assert {e.name: e for e in plan_woa_fp4.entries}["layers.0.attn.wo_a"].format_id == "mivfp4_gauss_g64_s16_v1"

    # 2. Independent mtp.miv split + zero-t2 Tier A/B/C budgets + paired (w1, w3) lock
    mtp_a = [e for e in plan_a.entries if e.name.startswith("mtp.")]
    assert mtp_a and all(e.target_artifact == "mtp" for e in mtp_a)
    assert all(e.target_artifact == "model" for e in plan_a.entries if not e.name.startswith("mtp.") and e.category != "engram_ssd")
    assert plan_a.model_uma_bytes + plan_a.mtp_uma_bytes == plan_a.total_uma_bytes

    for p, cap in ((plan_a, 205_000_000_000), (plan_b, 210_000_000_000), (plan_c, 210_000_000_000)):
        assert p.total_uma_bytes <= cap
        assert p.pair_consistency_ok()
        assert p.routed_format_counts()["mivt_syav_t2_v1"] == 0

    assert plan_a.routed_by_proj_counts()["w2"]["mivt_syav_t3_v1"] == 40
    assert plan_a.routed_format_counts()["mivt_syav_t3_v1"] < plan_b.routed_format_counts()["mivt_syav_t3_v1"]
    assert plan_b.routed_format_counts()["mivt_syav_t3_v1"] < plan_c.routed_format_counts()["mivt_syav_t3_v1"]
    assert plan_a.breakdown_by_category().get("engram_ssd", 0) == 0
    assert abs(plan_a.total_ssd_bytes / 1e9 - 202.758) < 0.1
    assert plan_c.breakdown_by_category().get("companion_mtp", 0) == 0

    # 3. Stress-test redline protection + atomic (w1, w3) pair downgrade under tight 175 GB budget
    plan_stress = mq.plan_mivt_bit_budget(full_cfg, tier="A", target_resident_gb=175.0)
    assert plan_stress.total_uma_bytes <= 175_000_000_000
    assert plan_stress.pair_consistency_ok()
    assert plan_stress.routed_format_counts()["mivt_syav_t2_v1"] > 0
    for e in plan_stress.entries:
        if e.category == "routed_expert" and e.no_t2:
            assert e.format_id != "mivt_syav_t2_v1", f"Protected tensor {e.name} downgraded to t2!"


def test_stage4_wi45_e2e_tiny_1214_encode_cpp_inspect_and_resume(tmp_path: Path) -> None:
    """E2E mixed-precision 1214 encode -> C++ inspect_artifact/Stage3 parity + atomic --resume SHA-256."""
    trellis_dir = _find_trellis_dir()
    inspector = _find_cpp_inspector()
    assert inspector is not None, "omlx_m5_inspect_artifact binary not found"
    s3_pair = _find_stage3_verifier()
    assert s3_pair is not None, "omlx_m5_dsv41_stage3_tests binary not found"
    s3_exe, s3_metal_dir = s3_pair

    rng = np.random.default_rng(20261214)
    h = 256
    inter = 256
    vocab = 256
    q_heads = 4
    head_dim = 64
    q_lora = 64
    o_lora = 64
    experts = 4

    config = {
        "model_type": "deepseek_v41",
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "hidden_size": h,
            "num_hidden_layers": 2,
            "moe_intermediate_size": inter,
            "vocab_size": vocab,
            "num_attention_heads": q_heads,
            "num_key_value_heads": 1,
            "head_dim": head_dim,
            "qk_rope_head_dim": 16,
            "q_lora_rank": q_lora,
            "o_lora_rank": o_lora,
            "o_groups": 2,
            "n_routed_experts": experts,
            "num_experts_per_tok": 2,
            "hc_mult": 4,
            "compress_ratios": [2, 1],
            "kv_source_layer_ids": [0, 1],
            "index_source_layer_ids": [1],
            "index_n_heads": 4,
            "index_head_dim": 32,
            "engram_layer_ids": [1],
            "engram_max_ngram_size": 3,
            "engram_n_heads": 2,
            "engram_vocab_size": 64,
            "engram_compressed_vocab_size": 256,
            "engram_pad_token_id": 2,
            "engram_num_embeddings": [256],
            "num_nextn_predict_layers": 1,
            "mtp_n_routed_experts": experts,
            "rope_theta": 1000000.0,
        },
        "vision_config": {"hidden_size": 64},
    }

    def _add_fp8(tdict: dict[str, tuple[str, list[int], bytes]], mod: str, r: int, c: int) -> None:
        wt, sc, _ = _encode_fp8_block32_pair(rng.normal(0.0, 0.04, size=(r, c)).astype(np.float32))
        tdict[f"{mod}.weight"] = wt
        tdict[f"{mod}.scale"] = sc

    def _add_fp4(tdict: dict[str, tuple[str, list[int], bytes]], mod: str, r: int, c: int) -> np.ndarray:
        wt, sc, ref = _encode_mxfp4_pair(rng.normal(0.0, 0.04, size=(r, c)).astype(np.float32))
        tdict[f"{mod}.weight"] = wt
        tdict[f"{mod}.scale"] = sc
        return ref

    def _bf16(shp: list[int], scale: float = 0.03, bias: float = 0.0) -> tuple[str, list[int], bytes]:
        vals = rng.normal(bias, scale, size=shp).astype(np.float32)
        return ("BF16", shp, _bf16_bytes(vals))

    def _f32(shp: list[int], scale: float = 0.01, bias: float = 0.0) -> tuple[str, list[int], bytes]:
        return ("F32", shp, rng.normal(bias, scale, size=shp).astype("<f4").tobytes())

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    tensors["embed.weight"] = _bf16([vocab, h], 0.05)
    tensors["norm.weight"] = _bf16([h], 0.02, 1.0)
    tensors["head.weight"] = _bf16([vocab, h], 0.05)

    exp_ref_map: dict[tuple[int, str], np.ndarray] = {}
    eng_w_u8 = rng.integers(0, 240, size=(256, 256), dtype=np.uint8)
    eng_w_u8[(eng_w_u8 & np.uint8(0x7F)) == np.uint8(0x7F)] ^= np.uint8(1)
    eng_s_u8 = rng.integers(122, 130, size=(256, 8), dtype=np.uint8)

    for l_idx in range(2):
        lp = f"layers.{l_idx}."
        tensors[lp + "attn_norm.weight"] = _bf16([h], 0.02, 1.0)
        tensors[lp + "ffn_norm.weight"] = _bf16([h], 0.02, 1.0)
        for site in ("attn", "ffn"):
            tensors[lp + f"hc_{site}_base"] = _f32([24], 0.01)
            tensors[lp + f"hc_{site}_fn"] = _f32([24, h * 4], 0.005)
            tensors[lp + f"hc_{site}_scale"] = _f32([3], 0.0, 1.0)
        _add_fp8(tensors, lp + "attn.wq_a", q_lora, h)
        _add_fp8(tensors, lp + "attn.wq_b", q_heads * head_dim, q_lora)
        _add_fp8(tensors, lp + "attn.wkv", head_dim, h)
        _add_fp8(tensors, lp + "attn.wo_a", 2 * o_lora, (q_heads * head_dim) // 2)
        _add_fp8(tensors, lp + "attn.wo_b", h, 2 * o_lora)
        tensors[lp + "attn.q_norm.weight"] = _bf16([q_lora], 0.02, 1.0)
        tensors[lp + "attn.kv_norm.weight"] = _bf16([head_dim], 0.02, 1.0)
        tensors[lp + "attn.attn_sink"] = _f32([q_heads], 0.01)
        tensors[lp + "attn.compressor.norm.weight"] = _bf16([head_dim], 0.02, 1.0)
        _add_fp8(tensors, lp + "attn.compressor.wkv", head_dim, head_dim)
        if l_idx == 0:
            _add_fp8(tensors, lp + "attn.compressor.wgate", 64, head_dim)
        if l_idx == 1:
            _add_fp8(tensors, lp + "attn.indexer.weights_proj", 32, h)
            _add_fp8(tensors, lp + "attn.indexer.wq_b", 128, 64)
            tensors[lp + "engram.embed.weight"] = ("F8_E4M3", [256, 256], eng_w_u8.tobytes())
            tensors[lp + "engram.embed.scale"] = ("F8_E8M0", [256, 8], eng_s_u8.tobytes())
            _add_fp8(tensors, lp + "engram.wkv", 5 * h, h)
            tensors[lp + "engram.q_weight"] = _bf16([4, h], 0.02)
            tensors[lp + "engram.k_weight"] = _bf16([4, h], 0.02)

        tensors[lp + "ffn.gate.weight"] = _bf16([experts, h], 0.03)
        tensors[lp + "ffn.gate.bias"] = _f32([experts], 0.01)
        tensors[lp + "ffn.gate.bias_vl"] = _f32([experts], 0.01)
        for s_proj, r_d, c_d in (("w1", inter, h), ("w2", h, inter), ("w3", inter, h)):
            _add_fp8(tensors, lp + f"ffn.shared_experts.{s_proj}", r_d, c_d)
            e_refs = []
            for eid in range(experts):
                e_refs.append(_add_fp4(tensors, lp + f"ffn.experts.{eid}.{s_proj}", r_d, c_d))
            exp_ref_map[(l_idx, s_proj)] = np.stack(e_refs, axis=0)

    tensors["vision.blocks.0.attn.wqkv.weight"] = _bf16([192, 64], 0.02)
    _add_fp8(tensors, "mtp.0.main_proj", h, h * 2)
    _add_fp8(tensors, "mtp.0.markov_head.embed", vocab, 64)
    _add_fp8(tensors, "mtp.0.markov_head.head", vocab, 64)
    tensors["mtp.0.confidence_head.proj.weight"] = _bf16([1, h], 0.02)
    for eid in range(experts):
        for s_proj, r_d, c_d in (("w1", inter, h), ("w2", h, inter), ("w3", inter, h)):
            _add_fp4(tensors, f"mtp.0.ffn.experts.{eid}.{s_proj}", r_d, c_d)

    ckpt_dir = _write_safetensors_checkpoint(tmp_path / "dsv41_1214_synth", config, tensors)
    tokens = [[1, 7, 15, 31, 63, 127, 42, 99, 5, 19, 88, 144, 210, 3, 77, 12]] * 4

    # 1. Full uninterrupted 3-file run with locked WI4.0 contract (rot_block=64, wo_a=q8, share_w2_isign=True)
    out_full = tmp_path / "miv_full"
    rep_full = mq.quantize_deepseek_v41_to_mivt(
        ckpt_dir,
        out_full,
        tier="A",
        rot_block=64,
        token_batches=tokens,
        metal_dir=trellis_dir,
    )
    assert rep_full["status"] == "completed"
    assert rep_full["rot_block"] == 64
    assert rep_full["wo_a_format"] == "q8"
    assert rep_full["share_w2_isign"] is True
    assert rep_full["pair_consistency_ok"] is True
    model_miv = out_full / "model.miv"
    mtp_miv = out_full / "mtp.miv"
    engram_miv = out_full / "engram.miv"
    assert model_miv.is_file() and mtp_miv.is_file() and engram_miv.is_file()

    # 2. Verify 3-file decoupling + Python/C++ inspect_artifact across model.miv, mtp.miv, engram.miv
    _, manifest_m = ma.read_artifact(model_miv, verify_payload=True)
    _, manifest_mtp = ma.read_artifact(mtp_miv, verify_payload=True)
    _, _ = ma.read_artifact(engram_miv, verify_payload=True)

    assert not any(o["name"].startswith("mtp.") or o["name"].endswith(".engram.embed") for o in manifest_m["objects"])
    mtp_names = {o["name"] for o in manifest_mtp["objects"]}
    assert {"mtp.0.main_proj", "mtp.0.markov_head.embed", "mtp.0.ffn.experts.w1", "mtp.0.ffn.experts.w2", "mtp.0.ffn.experts.w3"} <= mtp_names

    for miv_file in (model_miv, mtp_miv, engram_miv):
        res = subprocess.run(
            [str(inspector), str(miv_file), "--verify-payload"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert json.loads(res.stdout)["payload_verified"] is True

    # Non-expert 4-tier precision & shared isign parity (w1/w3 AND layer-shared w2)
    objs_m = {o["name"]: o for o in manifest_m["objects"]}
    assert objs_m["layers.0.attn.wo_a"]["format"] == "oq_affine_q8_g64_bf16_v1"
    assert objs_m["layers.0.attn.wo_b"]["format"] == "mivfp4_gauss_g64_s16_v1"
    assert objs_m["layers.1.engram.q_weight"]["format"] == "direct_bf16_v1"
    with model_miv.open("rb") as fh:
        sum_m, _ = ma.read_artifact(model_miv, verify_payload=False)
        p_off = int(sum_m["payload_offset"])
        w1_ip = [p for p in objs_m["layers.0.ffn.experts.w1"]["planes"] if p["kind"] == "tq_isign"][0]
        w3_ip = [p for p in objs_m["layers.0.ffn.experts.w3"]["planes"] if p["kind"] == "tq_isign"][0]
        fh.seek(p_off + int(w1_ip["offset"]))
        b1 = fh.read(int(w1_ip["bytes"]))
        fh.seek(p_off + int(w3_ip["offset"]))
        b3 = fh.read(int(w3_ip["bytes"]))
        assert b1 == b3, "Layer 0 experts w1 and w3 must share bit-identical tq_isign"

        # Verify layer-shared w2 tq_isign across experts in layer 0
        w2_ip = [p for p in objs_m["layers.0.ffn.experts.w2"]["planes"] if p["kind"] == "tq_isign"][0]
        fh.seek(p_off + int(w2_ip["offset"]))
        b2_all = fh.read(int(w2_ip["bytes"]))
        b2_per_exp = len(b2_all) // experts
        for eid in range(1, experts):
            assert b2_all[:b2_per_exp] == b2_all[eid * b2_per_exp : (eid + 1) * b2_per_exp]

    # C++ decode_weight_row vs Python decode_artifact_row + cosine quality check (model.miv + mtp.miv)
    for miv_path, m_manifest, obj_name, do_cos in (
        (model_miv, manifest_m, "layers.0.ffn.experts.w1", True),
        (model_miv, manifest_m, "layers.1.ffn.experts.w2", True),
        (model_miv, manifest_m, "layers.1.ffn.experts.w3", True),
        (mtp_miv, manifest_mtp, "mtp.0.ffn.experts.w1", False),
    ):
        row_idx = inter + 7  # expert 1, row 7
        py_row = ma.decode_artifact_row(miv_path, m_manifest, obj_name, row_idx, 0, h)
        cpp_res = subprocess.run(
            [
                str(inspector),
                str(miv_path),
                "--sample-object",
                obj_name,
                "--sample-row",
                str(row_idx),
                "--sample-start",
                "0",
                "--sample-count",
                str(h),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        cpp_vals = np.array(json.loads(cpp_res.stdout)["sample"]["values"], dtype=np.float32)
        np.testing.assert_allclose(cpp_vals, py_row, rtol=0.0, atol=1e-5)

        if do_cos:
            l_i = int(obj_name.split(".")[1])
            pr_i = obj_name.rsplit(".", 1)[-1]
            ref_row = exp_ref_map[(l_i, pr_i)][1, 7]
            cos = float(np.dot(cpp_vals, ref_row) / (np.linalg.norm(cpp_vals) * np.linalg.norm(ref_row)))
            assert cos >= 0.93, f"Cosine too low for {obj_name} row {row_idx}: {cos:.4f}"

    # Verify engram.miv via Stage 3 C++ --verify-artifact (0 B Metal resident + 0-ULP FP8)
    out_bf16 = tmp_path / "eng_s3_bf16.bin"
    out_f32 = tmp_path / "eng_s3_f32.bin"
    subprocess.run(
        [
            str(s3_exe),
            "--verify-artifact",
            str(engram_miv),
            "layers.1.engram.embed",
            str(s3_metal_dir),
            str(out_bf16),
            str(out_f32),
        ],
        check=True,
    )
    gpu_f32 = np.fromfile(out_f32, dtype="<f4").reshape(256, 256)
    ref_eng = ma.decode_engram_row_interleaved_f32(
        ma.pack_engram_fp8_row_interleaved(eng_w_u8, eng_s_u8), 256, "engram_fp8_e4m3_ue8m0_row_v1"
    )
    assert np.array_equal(gpu_f32.view(np.uint32), ref_eng.view(np.uint32))

    # 3. Partial run (--stop-after-layer 0) + --resume bit-for-bit identical SHA-256 on ALL 3 files
    out_res = tmp_path / "miv_resume"
    rep_stop = mq.quantize_deepseek_v41_to_mivt(
        ckpt_dir,
        out_res,
        tier="A",
        rot_block=64,
        token_batches=tokens,
        metal_dir=trellis_dir,
        stop_after_layer=0,
    )
    assert rep_stop["status"] == "stopped_after_layer"
    assert not (out_res / "model.miv").exists()
    assert (out_res / ".mivt_calib" / "manifest.json").is_file()

    rep_res = mq.quantize_deepseek_v41_to_mivt(
        ckpt_dir,
        out_res,
        tier="A",
        rot_block=64,
        token_batches=tokens,
        metal_dir=trellis_dir,
        resume=True,
    )
    assert rep_res["status"] == "completed"
    assert rep_res["model_artifact"]["sha256"] == rep_full["model_artifact"]["sha256"]
    assert rep_res["mtp_artifact"]["sha256"] == rep_full["mtp_artifact"]["sha256"]
    assert rep_res["engram_artifact"]["sha256"] == rep_full["engram_artifact"]["sha256"]
    assert hashlib.sha256((out_res / "model.miv").read_bytes()).hexdigest() == rep_full["model_artifact"]["sha256"]
    assert hashlib.sha256((out_res / "mtp.miv").read_bytes()).hexdigest() == rep_full["mtp_artifact"]["sha256"]

    # 4. Verify --no-mtp omits mtp.miv AND rot_block=256 also passes C++ --verify-payload cleanly
    out_r256 = tmp_path / "miv_r256_nomtp"
    rep_r256 = mq.quantize_deepseek_v41_to_mivt(
        ckpt_dir,
        out_r256,
        tier="B",
        rot_block=256,
        with_mtp=False,
        token_batches=tokens,
        metal_dir=trellis_dir,
    )
    assert rep_r256["status"] == "completed"
    assert rep_r256["mtp_artifact"] is None
    assert not (out_r256 / "mtp.miv").exists()
    res256 = subprocess.run(
        [str(inspector), str(out_r256 / "model.miv"), "--verify-payload"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(res256.stdout)["payload_verified"] is True


def test_stage4_streaming_2worker_bit_parity_and_external_stage_dir(tmp_path: Path) -> None:
    """Verify chunked 2-worker streaming MIVT matches single-shot quantize bit-for-bit and supports --stage-dir."""
    trellis_dir = _find_trellis_dir()
    rng = np.random.default_rng(121499)
    e_cnt, n_dim, k_dim = 10, 64, 128
    w3d = rng.normal(0.0, 0.03, size=(e_cnt, n_dim, k_dim)).astype(np.float32)
    x_s = rng.normal(0.0, 1.0, size=(32, k_dim)).astype(np.float32)
    h_in = (x_s.astype(np.float64).T @ x_s.astype(np.float64)) / 32.0
    sh_isign = mq.generate_mivt_signs("stream.parity.isign", k_dim)

    with mt.MetalTrellisEncoder(trellis_dir) as enc:
        for use_shared in (True, False):
            sh = sh_isign if use_shared else None
            p_ref, m_ref = mq.quantize_mivt_weights(
                w3d,
                "mivt_syav_t2p5_v1",
                64,
                enc,
                h_in=h_in,
                x_sample=x_s,
                shared_isign=sh,
                seed_prefix=f"parity.{use_shared}",
            )
            p_str, m_str = mq.quantize_mivt_expert_stack_streaming(
                e_cnt,
                n_dim,
                k_dim,
                lambda e0, cnt: w3d[e0 : e0 + cnt].copy(),
                "mivt_syav_t2p5_v1",
                64,
                enc,
                h_in=h_in,
                x_sample=x_s,
                shared_isign=sh,
                seed_prefix=f"parity.{use_shared}",
                workers=2,
                chunk_experts=3,
            )
            assert [k for k, _ in p_ref] == [k for k, _ in p_str]
            for (k0, a0), (k1, a1) in zip(p_ref, p_str):
                assert k0 == k1
                assert np.array_equal(a0, a1), f"Bit mismatch in {k0} (shared={use_shared})"
            assert abs(m_ref["sqnr_db"] - m_str["sqnr_db"]) < 1e-9
            assert abs(m_ref["hessian_sqnr_db"] - m_str["hessian_sqnr_db"]) < 1e-9

    # Verify kv_owners=[1] on L0 fallback + vision excluded by default + separate --stage-dir
    h, inter, experts = 128, 128, 20
    cfg = {
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "hidden_size": h,
            "num_hidden_layers": 2,
            "moe_intermediate_size": inter,
            "vocab_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "qk_rope_head_dim": 16,
            "q_lora_rank": 64,
            "o_lora_rank": 64,
            "o_groups": 1,
            "n_routed_experts": experts,
            "num_experts_per_tok": 2,
            "hc_mult": 4,
            "compress_ratios": [1, 1],
            "kv_source_layer_ids": [1],
            "rope_theta": 10000.0,
        },
        "vision_config": {"hidden_size": 64},
    }
    def _fp8(d: dict[str, tuple[str, list[int], bytes]], m: str, r: int, c: int) -> None:
        wt, sc, _ = _encode_fp8_block32_pair(rng.normal(0.0, 0.03, size=(r, c)).astype(np.float32))
        d[f"{m}.weight"] = wt
        d[f"{m}.scale"] = sc
    def _bf(shp: list[int], b: float = 0.0) -> tuple[str, list[int], bytes]:
        return ("BF16", shp, _bf16_bytes(rng.normal(b, 0.02, size=shp).astype(np.float32)))
    def _f32(shp: list[int], b: float = 0.0) -> tuple[str, list[int], bytes]:
        return ("F32", shp, rng.normal(b, 0.01, size=shp).astype("<f4").tobytes())

    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "embed.weight": _bf([128, h]),
        "norm.weight": _bf([h], 1.0),
        "head.weight": _bf([128, h]),
        "vision.blocks.0.attn.wqkv.weight": _bf([64, 64]),
    }
    for li in range(2):
        lp = f"layers.{li}."
        tensors[lp + "attn_norm.weight"] = _bf([h], 1.0)
        tensors[lp + "ffn_norm.weight"] = _bf([h], 1.0)
        for site in ("attn", "ffn"):
            tensors[lp + f"hc_{site}_base"] = _f32([24])
            tensors[lp + f"hc_{site}_fn"] = _f32([24, h * 4])
            tensors[lp + f"hc_{site}_scale"] = _f32([3], 1.0)
        _fp8(tensors, lp + "attn.wq_a", 64, h)
        _fp8(tensors, lp + "attn.wq_b", 128, 64)
        _fp8(tensors, lp + "attn.wkv", 64, h)
        _fp8(tensors, lp + "attn.wo_a", 64, 128)
        _fp8(tensors, lp + "attn.wo_b", h, 64)
        tensors[lp + "attn.q_norm.weight"] = _bf([64], 1.0)
        tensors[lp + "attn.kv_norm.weight"] = _bf([64], 1.0)
        tensors[lp + "attn.attn_sink"] = _f32([2])
        if li == 1:
            tensors[lp + "attn.compressor.norm.weight"] = _bf([64], 1.0)
            _fp8(tensors, lp + "attn.compressor.wkv", 64, 64)
        tensors[lp + "ffn.gate.weight"] = _bf([experts, h])
        tensors[lp + "ffn.gate.bias"] = _f32([experts])
        tensors[lp + "ffn.gate.bias_vl"] = _f32([experts])
        for sp, r_d, c_d in (("w1", inter, h), ("w2", h, inter), ("w3", inter, h)):
            _fp8(tensors, lp + f"ffn.shared_experts.{sp}", r_d, c_d)
            for eid in range(experts):
                wt, sc, _ = _encode_mxfp4_pair(rng.normal(0.0, 0.03, size=(r_d, c_d)).astype(np.float32))
                tensors[lp + f"ffn.experts.{eid}.{sp}.weight"] = wt
                tensors[lp + f"ffn.experts.{eid}.{sp}.scale"] = sc

    ckpt = _write_safetensors_checkpoint(tmp_path / "ckpt_stream", cfg, tensors)
    ext_stage = tmp_path / "external_stage"
    out_dir = tmp_path / "out_dir"
    rep = mq.quantize_deepseek_v41_to_mivt(
        ckpt,
        out_dir,
        stage_dir=ext_stage,
        tier="A",
        rot_block=64,
        with_vision=False,
        workers=2,
        token_batches=[[1, 5, 9, 13, 17, 21, 25, 29]] * 2,
        metal_dir=trellis_dir,
    )
    assert rep["status"] == "completed"
    assert (ext_stage / "plan.json").is_file()
    assert not (out_dir / ".mivt_resume").exists()
    _, manifest_m = ma.read_artifact(out_dir / "model.miv", verify_payload=True)
    assert not any(o["name"] == "vision.packed_weights" for o in manifest_m["objects"])
    assert "host_resource_plan" in rep
    assert rep["host_resource_plan"]["tier"] in {"compact", "pro", "max", "ultra"}


def test_stage4_host_scheduler_tiers_live_clamping_and_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify m5_host_scheduler replaces hardcoded 40 GiB cap across tiers, live memory & CLI."""
    def _hw(mem_gib: int, cores: int, s: int, p: int, e: int) -> hs.HostHardware:
        return hs.HostHardware(
            total_mem_bytes=mem_gib * mq.GIB,
            s_cores=s,
            p_cores=p,
            e_cores=e,
            total_cores=cores,
            perf_levels=(("Super", s), ("Performance", p), ("Efficiency", e)),
            cpu_brand="Apple M5 Synthetic",
            metal_available=True,
            metal_device_name="Apple M5 GPU",
            metal_recommended_working_set_bytes=int(mem_gib * 0.75 * mq.GIB),
            page_size=16384,
        )

    src_763b = 600 * mq.GB
    layer_ws = 3 * mq.GIB

    sched_compact = mq.resolve_mivt_host_schedule(
        hw=_hw(24, 10, 0, 4, 6),
        use_metal=True,
        source_bytes=src_763b,
        max_layer_fp32_bytes=layer_ws,
        available_mem_bytes=20 * mq.GIB,
    )
    sched_pro = mq.resolve_mivt_host_schedule(
        hw=_hw(64, 18, 4, 10, 4),
        use_metal=True,
        source_bytes=src_763b,
        max_layer_fp32_bytes=layer_ws,
        available_mem_bytes=56 * mq.GIB,
    )
    sched_max = mq.resolve_mivt_host_schedule(
        hw=_hw(128, 18, 6, 12, 0),
        use_metal=True,
        source_bytes=src_763b,
        max_layer_fp32_bytes=layer_ws,
        available_mem_bytes=115 * mq.GIB,
    )
    sched_ultra = mq.resolve_mivt_host_schedule(
        hw=_hw(256, 32, 8, 24, 0),
        use_metal=True,
        source_bytes=src_763b,
        max_layer_fp32_bytes=layer_ws,
        available_mem_bytes=240 * mq.GIB,
    )

    assert sched_compact.tier == "compact"
    assert sched_pro.tier == "pro"
    assert sched_max.tier == "max"
    assert sched_ultra.tier == "ultra"

    # 256 GiB Ultra gets ~78% (~199.68 GiB) dynamic budget, NOT capped at 40 GiB.
    assert sched_ultra.effective_rss_limit_gib == pytest.approx(256.0 * 0.78, rel=1e-2)
    assert sched_compact.effective_rss_limit_gib < sched_pro.effective_rss_limit_gib
    assert sched_pro.effective_rss_limit_gib < sched_max.effective_rss_limit_gib
    assert sched_max.effective_rss_limit_gib < sched_ultra.effective_rss_limit_gib
    assert sched_compact.prefetch_depth == 0
    assert sched_ultra.prefetch_depth == 3
    assert sched_compact.chunk_experts_cap <= sched_ultra.chunk_experts_cap
    assert sched_ultra.blas_threading == "single_threaded"
    assert sched_ultra.blas_threading_enum == hs.BLAS_THREADING_SINGLE_THREADED

    # Live available memory clamping on pressured 256 GiB host
    sched_pressured = mq.resolve_mivt_host_schedule(
        hw=_hw(256, 32, 8, 24, 0),
        use_metal=True,
        source_bytes=src_763b,
        max_layer_fp32_bytes=layer_ws,
        available_mem_bytes=48 * mq.GIB,
    )
    assert sched_pressured.effective_rss_limit_gib == pytest.approx(48.0 * 0.88, rel=1e-2)
    assert sched_pressured.effective_rss_limit_gib < 48.0

    # Explicit overrides (--rss-limit-gib & --workers=1)
    sched_override = mq.resolve_mivt_host_schedule(
        hw=_hw(256, 32, 8, 24, 0),
        use_metal=True,
        source_bytes=src_763b,
        max_layer_fp32_bytes=layer_ws,
        rss_limit_gib=32.0,
        workers=1,
        available_mem_bytes=240 * mq.GIB,
    )
    assert sched_override.rss_limit_overridden is True
    assert sched_override.workers_overridden is True
    assert sched_override.effective_rss_limit_gib == pytest.approx(32.0, rel=1e-3)
    assert sched_override.workers == 1
    assert sched_override.blas_threading is None
    assert sched_override.blas_threading_enum == hs.BLAS_THREADING_MULTI_THREADED

    # CLI defaults: --resource-profile=auto, --rss-limit-gib=None, --workers=None
    args = mq._build_cli_parser().parse_args(["--source", str(tmp_path), "--plan-only"])
    assert args.resource_profile == "auto"
    assert args.rss_limit_gib is None
    assert args.workers is None

    # --plan-only emits dynamic host_resource_plan
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "text_config": {
                    "hidden_size": 128,
                    "num_hidden_layers": 2,
                    "moe_intermediate_size": 128,
                    "vocab_size": 128,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 64,
                    "qk_rope_head_dim": 16,
                    "q_lora_rank": 64,
                    "o_lora_rank": 64,
                    "o_groups": 1,
                    "n_routed_experts": 16,
                    "num_experts_per_tok": 2,
                    "hc_mult": 4,
                    "compress_ratios": [1, 1],
                    "kv_source_layer_ids": [1],
                    "rope_theta": 10000.0,
                    "num_nextn_predict_layers": 1,
                    "dspark_target_layer_ids": [1],
                }
            }
        ),
        encoding="utf-8",
    )
    assert mq.main(["--source", str(cfg_path), "--plan-only", "--no-metal"]) == 0
    out_json = json.loads(capsys.readouterr().out)
    assert "host_resource_plan" in out_json
    assert out_json["host_resource_plan"]["resource_profile"] == "auto"
    assert out_json["host_resource_plan"]["rss_limit_overridden"] is False


def test_stage4_streaming_multiworker_enables_blas_single_threaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-worker streaming encode initializes worker threads with BLAS_THREADING_SINGLE_THREADED."""
    blas_calls: list[str] = []
    qos_calls: list[str] = []
    real_make_init = hs.make_worker_initializer

    def _spy_make_init(worker_qos: str, *, blas_threading: str | None = None):
        qos_calls.append(worker_qos)
        if blas_threading is not None:
            blas_calls.append(blas_threading)
        inner = real_make_init(worker_qos, blas_threading=blas_threading)

        def _wrapped():
            inner()
            if blas_threading == "single_threaded" and sys.platform == "darwin":
                cur = hs.get_current_thread_blas_threading()
                if cur is not None:
                    assert cur == "single_threaded"

        return _wrapped

    monkeypatch.setattr(hs, "make_worker_initializer", _spy_make_init)
    rng = np.random.default_rng(20261216)
    w3d = rng.normal(0.0, 0.03, size=(6, 64, 64)).astype(np.float32)
    planes, metrics = mq.quantize_mivt_expert_stack_streaming(
        6,
        64,
        64,
        lambda e0, cnt: w3d[e0 : e0 + cnt].copy(),
        "mivt_syav_t2p5_v1",
        64,
        None,
        workers=2,
        chunk_experts=3,
        rss_limit_bytes=64 * mq.GIB,
        worker_qos="utility",
        blas_threading="single_threaded",
    )
    assert len(planes) > 0
    assert metrics["cosine"] > 0.90
    assert qos_calls == ["utility"]
    assert blas_calls == ["single_threaded"]


def test_stage4_wp0_compute_block_udl_rank_guard_and_damp_ratio() -> None:
    """Verify WP0 compute_block_udl defaults to damp_ratio=0.05 and guards low-rank Hessians."""
    import inspect

    sig = inspect.signature(mq.compute_block_udl)
    assert sig.parameters["damp_ratio"].default == pytest.approx(0.05)

    k = 64
    rng = np.random.default_rng(20261217)
    # 1. Severely rank-deficient (<25% rank -> 8 / 64): disables LDLQ propagation safely
    x_low = rng.normal(0.0, 1.0, size=(8, k)).astype(np.float64)
    h_low = x_low.T @ x_low
    cw_low, u_low = mq.compute_block_udl(h_low)
    assert len(cw_low) == k // 16
    for cw in cw_low:
        np.testing.assert_allclose(cw, np.ones((16,), dtype=np.float32))
    assert all(u_low[b][j] is None for b in range(k // 16) for j in range(k // 16))

    # 2. Moderate rank-deficiency (25..75% rank -> 28 / 64): bounded Cholesky, no NaN/Inf
    x_mid = rng.normal(0.0, 1.0, size=(28, k)).astype(np.float64)
    h_mid = x_mid.T @ x_mid
    cw_mid, u_mid = mq.compute_block_udl(h_mid)
    assert len(cw_mid) == k // 16
    assert any(u_mid[0][j] is not None for j in range(1, k // 16))
    for cw in cw_mid:
        assert np.all(np.isfinite(cw)) and np.all(cw > 0.0)
    for b in range(k // 16):
        for j in range(b + 1, k // 16):
            assert u_mid[b][j] is not None and np.all(np.isfinite(u_mid[b][j]))

    # 3. Full rank: upper-triangular propagation valid and finite
    x_full = rng.normal(0.0, 1.0, size=(256, k)).astype(np.float64)
    h_full = x_full.T @ x_full
    cw_full, u_full = mq.compute_block_udl(h_full)
    assert all(np.all(np.isfinite(cw)) for cw in cw_full)
    assert all(u_full[b][j] is not None and np.all(np.isfinite(u_full[b][j])) for b in range(k // 16) for j in range(b + 1, k // 16))


def test_stage4_wp0_w2_ldlq_default_v2_calib_skip_flags_and_engram_hash_table(
    tmp_path: Path,
) -> None:
    """Verify WP0 defaults (w2_ldlq=False, Gram rscale refit), v2 calib reuse, --skip-engram/mtp, and hash table export."""
    trellis_dir = mt.discover_metal_trellis_dir()
    rng = np.random.default_rng(20261218)
    h = 128
    inter = 128
    vocab = 256
    q_heads = 4
    head_dim = 64
    q_lora = 64
    o_lora = 64
    experts = 4

    # Minimal 256-vocab byte-level tokenizer.json for export_dsv41_engram_hash_table
    tok_vocab = {f"tok_{i}": i for i in range(vocab)}
    tok_json = {
        "version": "1.0",
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": tok_vocab, "unk_token": "tok_0"},
    }

    config = {
        "model_type": "deepseek_v41",
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "hidden_size": h,
            "num_hidden_layers": 2,
            "moe_intermediate_size": inter,
            "vocab_size": vocab,
            "num_attention_heads": q_heads,
            "num_key_value_heads": 1,
            "head_dim": head_dim,
            "qk_rope_head_dim": 16,
            "q_lora_rank": q_lora,
            "o_lora_rank": o_lora,
            "o_groups": 2,
            "n_routed_experts": experts,
            "num_experts_per_tok": 2,
            "hc_mult": 4,
            "compress_ratios": [2, 1],
            "kv_source_layer_ids": [0, 1],
            "index_source_layer_ids": [1],
            "index_n_heads": 4,
            "index_head_dim": 32,
            "engram_layer_ids": [1],
            "engram_max_ngram_size": 3,
            "engram_n_heads": 2,
            "engram_vocab_size": 64,
            "engram_compressed_vocab_size": 256,
            "engram_pad_token_id": 2,
            "engram_num_embeddings": [256],
            "num_nextn_predict_layers": 1,
            "mtp_n_routed_experts": experts,
            "rope_theta": 1000000.0,
        },
    }

    def _add_fp8(tdict: dict[str, tuple[str, list[int], bytes]], mod: str, r: int, c: int) -> None:
        wt, sc, _ = _encode_fp8_block32_pair(rng.normal(0.0, 0.04, size=(r, c)).astype(np.float32))
        tdict[f"{mod}.weight"] = wt
        tdict[f"{mod}.scale"] = sc

    def _add_fp4(tdict: dict[str, tuple[str, list[int], bytes]], mod: str, r: int, c: int) -> None:
        wt, sc, _ = _encode_mxfp4_pair(rng.normal(0.0, 0.04, size=(r, c)).astype(np.float32))
        tdict[f"{mod}.weight"] = wt
        tdict[f"{mod}.scale"] = sc

    def _bf16(shp: list[int], scale: float = 0.03, bias: float = 0.0) -> tuple[str, list[int], bytes]:
        return ("BF16", shp, _bf16_bytes(rng.normal(bias, scale, size=shp).astype(np.float32)))

    def _f32(shp: list[int], scale: float = 0.01, bias: float = 0.0) -> tuple[str, list[int], bytes]:
        return ("F32", shp, rng.normal(bias, scale, size=shp).astype("<f4").tobytes())

    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "embed.weight": _bf16([vocab, h], 0.05),
        "norm.weight": _bf16([h], 0.02, 1.0),
        "head.weight": _bf16([vocab, h], 0.05),
    }
    eng_w_u8 = rng.integers(0, 240, size=(256, 256), dtype=np.uint8)
    eng_w_u8[(eng_w_u8 & np.uint8(0x7F)) == np.uint8(0x7F)] ^= np.uint8(1)
    eng_s_u8 = rng.integers(122, 130, size=(256, 8), dtype=np.uint8)

    for l_idx in range(2):
        lp = f"layers.{l_idx}."
        tensors[lp + "attn_norm.weight"] = _bf16([h], 0.02, 1.0)
        tensors[lp + "ffn_norm.weight"] = _bf16([h], 0.02, 1.0)
        for site in ("attn", "ffn"):
            tensors[lp + f"hc_{site}_base"] = _f32([24], 0.01)
            tensors[lp + f"hc_{site}_fn"] = _f32([24, h * 4], 0.005)
            tensors[lp + f"hc_{site}_scale"] = _f32([3], 0.0, 1.0)
        _add_fp8(tensors, lp + "attn.wq_a", q_lora, h)
        _add_fp8(tensors, lp + "attn.wq_b", q_heads * head_dim, q_lora)
        _add_fp8(tensors, lp + "attn.wkv", head_dim, h)
        _add_fp8(tensors, lp + "attn.wo_a", 2 * o_lora, (q_heads * head_dim) // 2)
        _add_fp8(tensors, lp + "attn.wo_b", h, 2 * o_lora)
        tensors[lp + "attn.q_norm.weight"] = _bf16([q_lora], 0.02, 1.0)
        tensors[lp + "attn.kv_norm.weight"] = _bf16([head_dim], 0.02, 1.0)
        tensors[lp + "attn.attn_sink"] = _f32([q_heads], 0.01)
        tensors[lp + "attn.compressor.norm.weight"] = _bf16([head_dim], 0.02, 1.0)
        _add_fp8(tensors, lp + "attn.compressor.wkv", head_dim, head_dim)
        if l_idx == 0:
            _add_fp8(tensors, lp + "attn.compressor.wgate", 64, head_dim)
        if l_idx == 1:
            _add_fp8(tensors, lp + "attn.indexer.weights_proj", 32, h)
            _add_fp8(tensors, lp + "attn.indexer.wq_b", 128, 64)
            tensors[lp + "engram.embed.weight"] = ("F8_E4M3", [256, 256], eng_w_u8.tobytes())
            tensors[lp + "engram.embed.scale"] = ("F8_E8M0", [256, 8], eng_s_u8.tobytes())
            _add_fp8(tensors, lp + "engram.wkv", 5 * h, h)
            tensors[lp + "engram.q_weight"] = _bf16([4, h], 0.02)
            tensors[lp + "engram.k_weight"] = _bf16([4, h], 0.02)
        tensors[lp + "ffn.gate.weight"] = _bf16([experts, h], 0.03)
        tensors[lp + "ffn.gate.bias"] = _f32([experts], 0.01)
        tensors[lp + "ffn.gate.bias_vl"] = _f32([experts], 0.01)
        for s_proj, r_d, c_d in (("w1", inter, h), ("w2", h, inter), ("w3", inter, h)):
            _add_fp8(tensors, lp + f"ffn.shared_experts.{s_proj}", r_d, c_d)
            for eid in range(experts):
                _add_fp4(tensors, lp + f"ffn.experts.{eid}.{s_proj}", r_d, c_d)

    tensors["mtp.0.main_proj.weight"], tensors["mtp.0.main_proj.scale"], _ = _encode_fp8_block32_pair(
        rng.normal(0.0, 0.04, size=(h, h * 2)).astype(np.float32)
    )
    ckpt_dir = _write_safetensors_checkpoint(tmp_path / "dsv41_wp0_ckpt", config, tensors)
    (ckpt_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")

    # Pre-seed dsv41-official-calib-gram-v2 cache with deliberate sentinel schema + mismatching corpus_sha256
    out_dir = tmp_path / "miv_wp0_out"
    calib_dir = out_dir / ".mivt_calib"
    calib_dir.mkdir(parents=True, exist_ok=True)
    x_dummy = rng.normal(0.0, 1.0, size=(256, h)).astype(np.float32)
    h_in = (x_dummy.T @ x_dummy).astype(np.float64)
    x_w2 = rng.normal(0.0, 1.0, size=(256, inter)).astype(np.float32)
    h_w2 = (x_w2.T @ x_w2).astype(np.float64)
    for li in range(2):
        np.savez(calib_dir / f"layer_{li:02d}.npz", h_moe_in=h_in, h_w2_in=h_w2)
    (calib_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "dsv41-official-calib-gram-v2",
                "corpus_sha256": "deliberately-mismatched-sha",
                "num_layers": 2,
                "hidden_size": h,
            }
        ),
        encoding="utf-8",
    )

    rep = mq.quantize_deepseek_v41_to_mivt(
        ckpt_dir,
        out_dir,
        tier="A",
        rot_block=64,
        token_batches=[[1, 2, 3, 4]] * 2,
        metal_dir=trellis_dir,
        skip_engram=True,
        skip_mtp=True,
    )
    assert rep["status"] == "completed"
    assert rep["w2_ldlq"] is False
    assert rep["ldlq_damp_ratio"] == pytest.approx(0.05)
    assert rep["skip_engram"] is True
    assert rep["skip_mtp"] is True
    assert (out_dir / "model.miv").is_file()
    assert not (out_dir / "mtp.miv").exists()
    assert not (out_dir / "engram.miv").exists()
    assert rep["engram_hash_table"] is not None
    ht_path = out_dir / "engram_hash_table.json"
    assert ht_path.is_file()
    assert json.loads(ht_path.read_text(encoding="utf-8"))["schema"] == "dsv41-engram-hash-table-v1"

    # Also exercise batched Pure Viterbi + Gram rscale refit via quantize_mivt_expert_stack_streaming
    w3d = rng.normal(0.0, 0.03, size=(4, h, h)).astype(np.float32)
    planes_refit, m_refit = mq.quantize_mivt_expert_stack_streaming(
        4,
        h,
        h,
        lambda e0, cnt: w3d[e0 : e0 + cnt].copy(),
        "mivt_syav_t3_v1",
        64,
        None,
        h_in=h_in,
        workers=1,
        chunk_experts=4,
        ldlq_damp_ratio=0.05,
    )
    assert len(planes_refit) > 0 and np.isfinite(m_refit["cosine"]) and m_refit["cosine"] > 0.90
