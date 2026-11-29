"""Stage 3A Acceptance Suite: DeepSeek MLA + Sigmoid/Bias/Grouped-TopK MoE packing, inspection, SpinQuant R_1 (R_2 skipped), Q8 bottleneck protection & Matrix Absorption parity."""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MIV_TOOLS = REPO_ROOT / "miv" / "tools"
if str(MIV_TOOLS) not in sys.path:
    sys.path.insert(0, str(MIV_TOOLS))

import m5_artifact as ma
import m5_mivfp4_quantize as mq


def _bf16_bytes(values: np.ndarray) -> bytes:
    return ma._float32_to_bf16_u16(np.asarray(values, dtype=np.float32)).tobytes(order="C")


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
    revision: str = "rev-mla-test",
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


def _build_deepseek_v3_mla_moe_ckpt(
    model_dir: Path,
    *,
    q_lora_rank: int = 64,
    use_fp8: bool = False,
    include_v41_ext: bool = False,
    seed: int = 202630,
) -> tuple[Path, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    h = 128
    inter = 128
    moe_inter = 64
    shared_inter = 64
    vocab = 96
    n_heads = 4
    kv_lora_rank = 64
    qk_nope = 32
    qk_rope = 16
    v_dim = 32
    n_experts = 4
    top_k = 2
    n_layers = 2
    first_k_dense = 1

    cfg: dict[str, Any] = {
        "model_type": "deepseek_v3",
        "hidden_size": h,
        "intermediate_size": inter,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": shared_inter,
        "num_hidden_layers": n_layers,
        "first_k_dense_replace": first_k_dense,
        "vocab_size": vocab,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_heads,
        "kv_lora_rank": kv_lora_rank,
        "qk_nope_head_dim": qk_nope,
        "qk_rope_head_dim": qk_rope,
        "v_head_dim": v_dim,
        "n_routed_experts": n_experts,
        "n_shared_experts": 1,
        "num_experts_per_tok": top_k,
        "scoring_func": "sigmoid",
        "n_group": 2,
        "topk_group": 1,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
    }
    if q_lora_rank > 0:
        cfg["q_lora_rank"] = q_lora_rank
    if use_fp8:
        cfg["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [128, 128]}

    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.embed_tokens.weight": ("BF16", [vocab, h], _bf16_bytes(rng.normal(0, 0.12, (vocab, h)))),
        "model.norm.weight": ("BF16", [h], _bf16_bytes(rng.uniform(0.8, 1.3, (h,)))),
        "lm_head.weight": ("BF16", [vocab, h], _bf16_bytes(rng.normal(0, 0.10, (vocab, h)))),
    }

    def _add_lin(mod: str, out_d: int, in_d: int, *, force_bf16: bool = False) -> None:
        w = rng.normal(0.0, 0.08, size=(out_d, in_d)).astype(np.float32)
        if use_fp8 and not force_bf16:
            sc = np.full((max(1, (out_d + 127) // 128), max(1, (in_d + 127) // 128)), 0.003, dtype=np.float32)
            tensors[mod + ".weight"] = ("F8_E4M3FN", [out_d, in_d], _encode_f8_e4m3fn(w / 0.003).tobytes())
            tensors[mod + ".weight_scale_inv"] = ("F32", list(sc.shape), sc.tobytes())
        else:
            tensors[mod + ".weight"] = ("BF16", [out_d, in_d], _bf16_bytes(w))

    for l_idx in range(n_layers):
        lp = f"model.layers.{l_idx}."
        tensors[lp + "input_layernorm.weight"] = ("BF16", [h], _bf16_bytes(rng.uniform(0.8, 1.3, (h,))))
        tensors[lp + "post_attention_layernorm.weight"] = ("BF16", [h], _bf16_bytes(rng.uniform(0.8, 1.3, (h,))))
        ap = lp + "self_attn."
        if q_lora_rank > 0:
            _add_lin(ap + "q_a_proj", q_lora_rank, h)
            tensors[ap + "q_a_layernorm.weight"] = ("BF16", [q_lora_rank], _bf16_bytes(np.ones(q_lora_rank, dtype=np.float32)))
            _add_lin(ap + "q_b_proj", n_heads * (qk_nope + qk_rope), q_lora_rank)
        else:
            _add_lin(ap + "q_proj", n_heads * (qk_nope + qk_rope), h)
        _add_lin(ap + "kv_a_proj_with_mqa", kv_lora_rank + qk_rope, h)
        tensors[ap + "kv_a_layernorm.weight"] = ("BF16", [kv_lora_rank], _bf16_bytes(np.ones(kv_lora_rank, dtype=np.float32)))
        _add_lin(ap + "kv_b_proj", n_heads * (qk_nope + v_dim), kv_lora_rank)
        _add_lin(ap + "o_proj", h, n_heads * v_dim)

        if include_v41_ext and l_idx == 1:
            tensors[ap + "indexer.weights_proj.weight"] = ("BF16", [4, h], _bf16_bytes(rng.normal(0, 0.05, (4, h))))

        mp = lp + "mlp."
        if l_idx < first_k_dense:
            _add_lin(mp + "gate_proj", inter, h)
            _add_lin(mp + "up_proj", inter, h)
            _add_lin(mp + "down_proj", h, inter)
        else:
            _add_lin(mp + "gate", n_experts, h, force_bf16=True)
            tensors[mp + "gate.e_score_correction_bias"] = (
                "F32",
                [n_experts],
                rng.uniform(-0.1, 0.1, size=(n_experts,)).astype("<f4").tobytes(),
            )
            for e_i in range(n_experts):
                _add_lin(f"{mp}experts.{e_i}.gate_proj", moe_inter, h)
                _add_lin(f"{mp}experts.{e_i}.up_proj", moe_inter, h)
                _add_lin(f"{mp}experts.{e_i}.down_proj", h, moe_inter)
            _add_lin(mp + "shared_experts.gate_proj", shared_inter, h)
            _add_lin(mp + "shared_experts.up_proj", shared_inter, h)
            _add_lin(mp + "shared_experts.down_proj", h, shared_inter)

    return _write_ckpt(model_dir, cfg, tensors), cfg


def test_stage3a_deepseek_mla_inspect_pack_encode_and_matrix_absorption(tmp_path: Path) -> None:
    """Verify DeepSeek-V3 MLA+MoE passes inspect-source, packs direct_bf16, and encodes to mivfp4e with R_1 (no R_2), Q8 bottleneck protection, and Matrix Absorption equivalence."""
    ckpt, cfg = _build_deepseek_v3_mla_moe_ckpt(tmp_path / "ds_v3_bf16", q_lora_rank=64, use_fp8=False, include_v41_ext=True)

    # 1) inspect-source MUST accept DeepSeek MLA (no unsupported_arch_mla blocker!)
    insp = ma.inspect_source_checkpoint(ckpt)
    assert insp["eligible"] is True, f"DeepSeek MLA wrongly rejected: {insp}"
    assert insp["graph_gate"]["is_mla"] is True
    assert insp["graph_gate"]["topology"] == "deepseek_mla_moe"
    assert insp["graph_gate"]["mla"]["kv_lora_rank"] == 64
    assert insp["graph_gate"]["mla"]["q_lora_rank"] == 64
    assert insp["graph_gate"]["mla"]["first_k_dense_replace"] == 1
    assert insp["graph_gate"]["mla"]["has_v41_ext"] is True

    # 2) Direct BF16 .miv packing succeeds
    bf16_art = tmp_path / "ds_v3_bf16.miv"
    src = ma.SafeTensorSource(ckpt, None)
    try:
        ma.write_artifact(src, bf16_art, "test/deepseek-v3-bf16", "direct_bf16")
    finally:
        src.close()
    assert bf16_art.is_file()

    # 3) 5-stage mivfp4e SpinQuant+AWQ+GPTQ+MACaQ encoding succeeds with MLA rules!
    out_dir = tmp_path / "ds_v3_mivfp4e"
    rep = mq.quantize_to_mivfp4(
        ckpt,
        out_dir,
        "test/deepseek-v3-mivfp4e",
        tier="mivfp4e",
        closed_loop=True,
        calibration_samples=4,
        calibration_seq_len=16,
        spinquant_steps=6,
    )
    out_art = out_dir / "model.miv"
    assert out_art.is_file()
    assert (out_dir / "miv_rotation_basis.safetensors").is_file()

    _, manifest = ma.read_artifact(out_art, verify_payload=True)
    ff = manifest["format_features"]
    assert ff["spinquant_r1"] is True
    assert ff["spinquant_r2_layers"] == 0, "GQA R_2 must be skipped on MLA layers!"
    assert manifest["model"]["is_mla"] is True
    assert manifest["model"]["mla"]["kv_lora_rank"] == 64

    objs = {o["name"]: o for o in manifest["objects"]}
    # MLA bottleneck projections + router + lm_head MUST be auto-protected in Q8 NAX!
    for prot in (
        "lm_head",
        "model.layers.0.self_attn.q_a_proj",
        "model.layers.0.self_attn.kv_a_proj_with_mqa",
        "model.layers.1.self_attn.q_a_proj",
        "model.layers.1.self_attn.kv_a_proj_with_mqa",
        "model.layers.1.mlp.gate",
    ):
        assert objs[prot]["format"] == "oq_affine_q8_g64_bf16_v1", f"{prot} should be Q8 protected"
    # kv_b_proj MUST remain unrotated (input_transform != fwht64) for Decode Matrix Absorption!
    assert objs["model.layers.0.self_attn.kv_b_proj"].get("input_transform", "none") == "none"
    # Unstacked HF experts normalized into 3D switch_mlp mivfp4_expert_nax_lane_g64_v2!
    assert objs["model.layers.1.mlp.switch_mlp.gate_proj"]["layout"] == "mivfp4_expert_nax_lane_g64_v2"
    assert objs["model.layers.1.mlp.switch_mlp.down_proj"]["layout"] == "mivfp4_expert_nax_lane_g64_v2"
    assert "model.layers.1.mlp.gate.e_score_correction_bias" in objs

    # 4) Verify mathematical Matrix Absorption identity on decoded MLA weights:
    #    Prefill full K/V expansion vs Decode Matrix Absorption (q_nope @ W_UK -> latent attn -> @ W_UV)
    w_kvb = np.array(
        [
            ma.decode_artifact_row(out_art, manifest, "model.layers.0.self_attn.kv_b_proj", r, 0, 64, logical_unrotated=True)
            for r in range(4 * (32 + 32))
        ],
        dtype=np.float32,
    ).reshape(4, 64, 64)
    w_uk = w_kvb[:, :32, :]  # [H, d_nope, kv_rank]
    w_uv = w_kvb[:, 32:, :]  # [H, v_dim, kv_rank]

    rng = np.random.default_rng(99)
    q_nope = rng.normal(0, 0.5, size=(4, 32)).astype(np.float32)  # [H, d_nope]
    q_pe = rng.normal(0, 0.5, size=(4, 16)).astype(np.float32)    # [H, d_rope]
    c_kv = rng.normal(0, 0.5, size=(12, 64)).astype(np.float32)   # [S, kv_rank]
    k_pe = rng.normal(0, 0.5, size=(12, 16)).astype(np.float32)   # [S, d_rope]
    scale = 1.0 / math.sqrt(32.0 + 16.0)

    # Full expansion (Prefill)
    k_nope_full = np.einsum("sc,hdc->hsd", c_kv, w_uk)  # [H, S, d_nope]
    v_full = np.einsum("sc,hvc->hsv", c_kv, w_uv)       # [H, S, v_dim]
    scores_full = (np.einsum("hd,hsd->hs", q_nope, k_nope_full) + np.einsum("hr,sr->hs", q_pe, k_pe)) * scale
    p_full = np.exp(scores_full - np.max(scores_full, axis=-1, keepdims=True))
    p_full /= np.sum(p_full, axis=-1, keepdims=True)
    out_full = np.einsum("hs,hsv->hv", p_full, v_full)

    # Matrix Absorption (Decode)
    q_absorbed = np.einsum("hd,hdc->hc", q_nope, w_uk)  # [H, kv_rank]
    scores_abs = (np.einsum("hc,sc->hs", q_absorbed, c_kv) + np.einsum("hr,sr->hs", q_pe, k_pe)) * scale
    p_abs = np.exp(scores_abs - np.max(scores_abs, axis=-1, keepdims=True))
    p_abs /= np.sum(p_abs, axis=-1, keepdims=True)
    latent_ctx = np.einsum("hs,sc->hc", p_abs, c_kv)    # [H, kv_rank]
    out_abs = np.einsum("hc,hvc->hv", latent_ctx, w_uv) # [H, v_dim]

    np.testing.assert_allclose(out_abs, out_full, rtol=1e-5, atol=1e-5)


def test_stage3a_deepseek_mla_fp8_and_no_qlora_variant(tmp_path: Path) -> None:
    """Verify FP8 blockwise DeepSeek MLA checkpoint without q_lora_rank (direct q_proj) encodes cleanly."""
    ckpt, _ = _build_deepseek_v3_mla_moe_ckpt(tmp_path / "ds_v3_fp8_noq", q_lora_rank=0, use_fp8=True, seed=202631)
    cls = mq.classify_mivfp4_source(ckpt)
    assert cls.kind == "fp8" and cls.allow_mivfp4

    out_art = tmp_path / "ds_v3_fp8_noq.miv"
    rep = mq.quantize_to_mivfp4(
        ckpt,
        out_art,
        "test/ds-v3-fp8-noq",
        tier="mivfp4e",
        closed_loop=True,
        calibration_samples=4,
        calibration_seq_len=16,
        spinquant_steps=4,
    )
    assert out_art.is_file()
    _, manifest = ma.read_artifact(out_art, verify_payload=True)
    objs = {o["name"]: o for o in manifest["objects"]}
    assert "model.layers.0.self_attn.q_proj" in objs
    assert objs["model.layers.0.self_attn.kv_a_proj_with_mqa"]["format"] == "oq_affine_q8_g64_bf16_v1"
    assert rep["spinquant"]["r2_layers"] == 0
