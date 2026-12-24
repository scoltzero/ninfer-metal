"""Synthetic Qwen4-exp fixture matching real Qwen4 GDN/QSA/PLE tree geometry (kd=128, vd=128, hd=256, gqa=8)."""

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "encoder"), str(ROOT / "packer"), str(Path(__file__).resolve().parent)]
import m5_mivfp4_quantize as encoder
import m5_artifact as ma
from test_m2_mivfp4_quantizer import _write_ckpt


def build_tree_fixture(dest: Path) -> Path:
    rng = np.random.default_rng(1337)
    h = 256
    f = 64
    e = 16
    streams = 4
    rank = 64
    kh, kd = 2, 128
    vh, vd = 4, 128
    qk_w = kh * kd
    v_w = vh * vd
    qkv_w = 2 * qk_w + v_w
    qh, kvh, hd = 8, 1, 256

    cfg = dict(
        model_type="qwen4_exp_text",
        hidden_size=h,
        num_hidden_layers=2,
        num_attention_heads=qh,
        num_key_value_heads=kvh,
        head_dim=hd,
        linear_key_head_dim=kd,
        linear_value_head_dim=vd,
        linear_num_key_heads=kh,
        linear_num_value_heads=vh,
        linear_conv_kernel_dim=4,
        hc_count=streams,
        hc_lowrank=rank,
        num_experts=e,
        num_experts_per_tok=4,
        moe_intermediate_size=f,
        shared_expert_intermediate_size=f,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        ple_layer_ids=[1],
        ple_embed_dim=h,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        split_ngram_parts=4,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=16,
        output_gate_type="sigmoid",
        rms_norm_eps=1.0e-6,
        max_position_embeddings=8192,
        eos_token_id=7,
        vocab_size=128,
        hidden_act="silu",
        partial_rotary_factor=0.25,
        rope_theta=10000,
        tie_word_embeddings=False,
    )
    weights = {}

    def weight(name, shape, scale=0.05):
        v = rng.normal(0.0, scale, shape).astype(np.float32)
        weights[name] = ("BF16", list(shape), ma._float32_to_bf16_u16(v).tobytes())

    def hc(prefix, inject=True):
        for leaf, shape in [
            ("hc_norm", (streams * h,)),
            ("input_mix_weight_down", (rank, streams * h)),
            ("input_mix_weight_up", (streams * h, rank)),
        ]:
            weight(prefix + leaf + ".weight", shape)
        if inject:
            weight(prefix + "block_inject_weight.weight", (streams, streams * h))

    root = "model.language_model."
    weight(root + "embed_tokens.weight", (128, h))
    weight("lm_head.weight", (128, h))
    hc(root + "hyper_connection_mixer.", False)
    for i in range(2):
        lp = root + f"layers.{i}."
        hc(lp + "attn_hyper_connection.")
        hc(lp + "mlp_hyper_connection.")
        if i == 0:
            for leaf, n in [
                ("in_proj_qkv", qkv_w),
                ("in_proj_z", v_w),
                ("in_proj_a", vh),
                ("in_proj_b", vh),
            ]:
                weight(lp + "linear_attn." + leaf + ".weight", (n, h))
            for leaf, shape in [
                ("out_proj.weight", (h, v_w)),
                ("norm.weight", (vd,)),
                ("A_log", (vh,)),
                ("dt_bias", (vh,)),
                ("conv1d.weight", (qkv_w, 1, 4)),
            ]:
                weight(lp + "linear_attn." + leaf, shape)
            pre = lp + "ple."
            for leaf, shape in [
                ("key_proj", (streams * h, h)),
                ("value_proj", (h, h)),
                ("conv1d", (streams * h, 1, 4)),
                ("norm_key", (streams * h,)),
                ("norm_query", (streams * h,)),
                ("norm_conv", (streams * h,)),
            ]:
                weight(pre + leaf + ".weight", shape)
            ep = pre + "ple_embedding."
            for leaf, values in [
                ("layer_multipliers", [2**62 + 17, 314159, 27183]),
                ("ngram_heads_offsets", [0, 17, 36, 59]),
                ("ngram_heads_vocab_sizes", [17, 19, 23, 29]),
            ]:
                weights[ep + leaf] = ("I64", [len(values)], np.array(values, dtype="<i8").tobytes())
            for j in range(4):
                weight(ep + f"ngram_embedding.shard_{j}.weight", (24, h // 4))
        else:
            a = lp + "self_attn."
            for leaf, shape in [
                ("q_proj", (qh * hd * 2, h)),
                ("k_proj", (kvh * hd, h)),
                ("v_proj", (kvh * hd, h)),
                ("o_proj", (h, qh * hd)),
                ("q_norm", (hd,)),
                ("k_norm", (hd,)),
                ("indexer.index_qk_proj", (5 * 128, h)),
                ("indexer.q_layernorm", (128,)),
                ("indexer.k_layernorm", (128,)),
            ]:
                weight(a + leaf + ".weight", shape)
        mp = lp + "mlp."
        weight(mp + "gate.weight", (e, h))
        weight(mp + "experts.gate_up_proj", (e, 2 * f, h))
        weight(mp + "experts.down_proj", (e, h, f))
        weight(mp + "shared_expert_gate.weight", (1, h))
        for leaf, shape in [("gate_proj", (f, h)), ("up_proj", (f, h)), ("down_proj", (h, f))]:
            weight(mp + "shared_expert." + leaf + ".weight", shape)

    src = _write_ckpt(dest / "source", {"model_type": "qwen4_exp", "text_config": cfg}, weights)
    encoder.quantize_to_mivfp4(
        src,
        dest / "model.miv",
        closed_loop=True,
        calibration_samples=1,
        calibration_seq_len=12,
        jobs=1,
        fwht64=False,
        nax_pretile=False,
    )
    return dest


if __name__ == "__main__":
    build_tree_fixture(Path(sys.argv[1]))
