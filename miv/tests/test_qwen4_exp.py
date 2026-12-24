"""Qwen4 raw-HF encoder, compact rows and integer hash metadata."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "encoder"), str(ROOT / "packer")]
import m5_mivfp4_quantize as encoder
import m5_artifact as ma
from test_m2_mivfp4_quantizer import _write_ckpt


def fixture(path, *, packed_tables=False, fp8=False):
    rng = np.random.default_rng(42)
    h, f, e, streams, rank = 128, 64, 16, 4, 64
    cfg = dict(
        model_type="qwen4_exp_text",
        hidden_size=h,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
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
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_compress_ratio=2,
        indexer_budget=4,
        output_gate_type="sigmoid",
        rms_norm_eps=1.0e-6,
        max_position_embeddings=8192,
        eos_token_id=7,
        vocab_size=128,
        hidden_act="silu",
        partial_rotary_factor=0.5,
        rope_theta=10000,
        tie_word_embeddings=False,
    )
    weights = {}

    def weight(name, shape):
        v = rng.normal(0, 0.06, shape).astype(np.float32)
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
            for leaf, n in [("in_proj_qkv", 256), ("in_proj_z", 128), ("in_proj_a", 4), ("in_proj_b", 4)]:
                weight(lp + "linear_attn." + leaf + ".weight", (n, h))
            for leaf, shape in [
                ("out_proj.weight", (h, 128)),
                ("norm.weight", (32,)),
                ("A_log", (4,)),
                ("dt_bias", (4,)),
                ("conv1d.weight", (256, 1, 4)),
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
                weight(ep + f"ngram_embedding.shard_{j}.weight", (24, 32))
        else:
            a = lp + "self_attn."
            for leaf, shape in [
                ("q_proj", (256, h)),
                ("k_proj", (64, h)),
                ("v_proj", (64, h)),
                ("o_proj", (h, 128)),
                ("q_norm", (64,)),
                ("k_norm", (64,)),
                ("indexer.index_qk_proj", (96, h)),
                ("indexer.q_layernorm", (32,)),
                ("indexer.k_layernorm", (32,)),
            ]:
                weight(a + leaf + ".weight", shape)
        mp = lp + "mlp."
        weight(mp + "gate.weight", (e, h))
        weight(mp + "experts.gate_up_proj", (e, 2 * f, h))
        weight(mp + "experts.down_proj", (e, h, f))
        weight(mp + "shared_expert_gate.weight", (1, h))
        for leaf, shape in [("gate_proj", (f, h)), ("up_proj", (f, h)), ("down_proj", (h, f))]:
            weight(mp + "shared_expert." + leaf + ".weight", shape)
    cfg["mtp_num_hidden_layers"] = 1
    hc("mtp.hyper_connection_mixer.", False)
    for leaf, shape in [
        ("pre_fc_norm_embedding", (h,)),
        ("pre_fc_norm_hidden", (h * streams,)),
        ("fc_embedding", (h, h)),
        ("fc_hidden", (h, h)),
    ]:
        weight("mtp." + leaf + ".weight", shape)
    prefix = root + "layers.1."
    weights.update(
        {
            "mtp.layers.0." + name[len(prefix) :]: entry
            for name, entry in weights.items()
            if name.startswith(prefix)
        }
    )
    if fp8:
        name = root + "layers.1.self_attn.indexer.index_qk_proj.weight"
        _, shape, _ = weights[name]
        weights[name] = ("F8_E4M3", shape, np.full(shape, 0x18, dtype=np.uint8).tobytes())
    if packed_tables:
        weights[root + "layers.0.ple.ple_embedding.ngram_embedding.weight_scale"] = (
            "F32",
            [1],
            np.array([0.75], dtype="<f4").tobytes(),
        )
        for i in range(cfg["split_ngram_parts"]):
            module = root + f"layers.0.ple.ple_embedding.ngram_embedding.shard_{i}"
            raw = weights[module + ".weight"]
            values = ma._bf16_u16_to_float32(np.frombuffer(raw[2], dtype="<u2")).reshape(raw[1])
            codes, sc, bi, _, _ = ma.quantize_oq_affine_f32(values, 4, 32)
            weights[module + ".weight"] = ("U32", [24, 4], (codes[:, ::2] | (codes[:, 1::2] << 4)).tobytes())
            for key, plane in (("scales", sc), ("biases", bi)):
                weights[module + "." + key] = ("BF16", [24, 1], plane.tobytes())
    _write_ckpt(path, {"model_type": "qwen4_exp", "text_config": cfg}, weights)
    return path


def test_raw_qwen4_closed_loop(tmp_path):
    src = fixture(tmp_path / "source")
    dst = tmp_path / "result.miv"
    estimate = encoder.estimate_mivfp4_job(src)
    assert estimate["output_size_bytes"] > 0
    encoded = []

    def track(stage, percent, message, extra=None):
        if stage == "quantizing":
            encoded.append((percent, message))

    report = encoder.quantize_to_mivfp4(
        src,
        dst,
        closed_loop=True,
        calibration_samples=1,
        calibration_seq_len=12,
        jobs=1,
        fwht64=False,
        nax_pretile=False,
        progress_cb=track,
    )
    assert encoded[-1][0] == 93.0
    assert any(".ngram_embedding.shards." in message for _, message in encoded)
    _, manifest = ma.read_artifact(dst, verify_payload=True)
    objects = {o["name"]: o for o in manifest["objects"]}
    ep = "model.language_model.layers.0.ple.ple_embedding."
    table = ep + "ngram_embedding."
    assert objects[table + "weight_scale"]["format"] == "direct_bf16_v1"
    for i in range(4):
        obj = objects[table + f"shards.{i}"]
        assert (obj["format"], obj["layout"], obj["padded_k"]) == (
            "oq_affine_q4_g32_bf16_v1",
            "oq_rowsplit_k32_v1",
            32,
        )
    obj = objects[ep + "layer_multipliers"]
    assert obj["format"] == "direct_i64_v1"
    summary, _ = ma.read_artifact(dst)
    with dst.open("rb") as f:
        f.seek(summary["payload_offset"] + obj["planes"][0]["offset"])
        assert np.frombuffer(f.read(24), "<i8").tolist() == [2**62 + 17, 314159, 27183]
    assert (
        objects["model.language_model.layers.1.self_attn.indexer.index_qk_proj"]["format"]
        == "oq_affine_q8_g64_bf16_v1"
    )
    assert all(
        leaf in objects for leaf in ("mtp.fc_embedding", "mtp.fc_hidden", "mtp.pre_fc_norm_hidden.weight")
    )
    quantized = [obj for obj in objects.values() if not obj["format"].startswith("direct_")]
    expected_bpw = (
        8.0 * sum(obj["object_bytes"] for obj in quantized) / sum(ma.product(obj["shape"]) for obj in quantized)
    )
    assert report["effective_bpw"] == round(expected_bpw, 4)
    assert "qwen4_exp_hyper_connections" in json.dumps(report)


def test_fp8_backbone_preserves_packed_ple(tmp_path):
    bf16_src = fixture(tmp_path / "bf16_raw")
    bf16_inspected = ma.inspect_source_checkpoint(bf16_src)
    assert bf16_inspected["graph_gate"]["eligible"] is True
    assert bf16_inspected["graph_gate"]["topology"] == "qwen4_exp_hc_qsa_ple_moe"
    assert bf16_inspected["blocker_code"] not in ("unsupported_model_type", "unsupported_architecture", "missing_required_tensor")
    src = fixture(tmp_path / "mixed", packed_tables=True, fp8=True)
    inspected = ma.inspect_source_checkpoint(src)
    assert inspected["graph_gate"]["eligible"] is True
    assert inspected["graph_gate"]["topology"] == "qwen4_exp_hc_qsa_ple_moe"
    dst = tmp_path / "mixed.miv"
    assert encoder.classify_mivfp4_source(src).kind == "fp8"
    encoder.quantize_to_mivfp4(
        src,
        dst,
        closed_loop=True,
        preserve_mtp=True,
        calibration_samples=1,
        calibration_seq_len=12,
        jobs=1,
        fwht64=False,
        nax_pretile=False,
    )
    summary, manifest = ma.read_artifact(dst, verify_payload=True)
    assert (
        next(o for o in manifest["objects"] if o["name"].endswith("ngram_embedding.weight_scale"))["format"]
        == "direct_bf16_v1"
    )
    source = ma.SafeTensorSource(src)
    try:
        with dst.open("rb") as f:
            for obj in manifest["objects"]:
                if ".ngram_embedding.shards." not in obj["name"]:
                    continue
                raw = obj["name"].replace(".shards.", ".shard_")
                for plane in obj["planes"]:
                    suffix = {"base_code": "weight", "scale": "scales", "bias": "biases"}[plane["kind"]]
                    f.seek(summary["payload_offset"] + plane["offset"])
                    with source.view(raw + "." + suffix) as v:
                        assert f.read(plane["bytes"]) == v
    finally:
        source.close()


def _resolve_test_metal_encoder_dir() -> Path | None:
    from m5_mivfp4_metal import discover_metal_encoder_dir

    explicit = os.environ.get("MIV_TEST_METAL_ENCODER_DIR")
    return discover_metal_encoder_dir(explicit)


@pytest.mark.skipif(
    _resolve_test_metal_encoder_dir() is None, reason="compiled Metal encoder not supplied"
)
def test_metal_gauss_preserves_full_artifact(tmp_path, monkeypatch):
    metal_dir = _resolve_test_metal_encoder_dir()
    assert metal_dir is not None
    src = fixture(tmp_path / "source")
    options = dict(
        closed_loop=True,
        preserve_mtp=True,
        calibration_samples=1,
        calibration_seq_len=12,
        jobs=2,
        fwht64=True,
        nax_pretile=True,
    )
    cpu = tmp_path / "cpu.miv"
    gpu = tmp_path / "gpu.miv"
    monkeypatch.setenv("MIV_METAL_ENCODER_DIR", "off")
    cpu_report = encoder.quantize_to_mivfp4(src, cpu, **options)
    assert "metal_gaussian_fit" not in cpu_report
    monkeypatch.setenv("MIV_METAL_ENCODER_DIR", str(metal_dir))
    report = encoder.quantize_to_mivfp4(src, gpu, **options)
    _, cpu_manifest = ma.read_artifact(cpu, verify_payload=True)
    _, gpu_manifest = ma.read_artifact(gpu, verify_payload=True)
    assert cpu_manifest["objects"] == gpu_manifest["objects"]
    assert cpu_manifest["bindings"] == gpu_manifest["bindings"]
    assert report["metal_gaussian_fit"]["fitted_weights"] > 0
    assert report["metal_gaussian_fit"]["reference_fallbacks"] == 0


def _write_dflash2_companion(
    out_dir: Path,
    *,
    num_layers: int,
    h: int,
    inter: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    target_layer_ids: list[int],
    num_target_layers: int,
    vocab: int,
    selector_rank: int,
    sliding_window: int,
    target_model_dir: Path | None = None,
) -> None:
    rng = np.random.default_rng(20261206 + h)
    src = out_dir.parent / (out_dir.name + "_src")
    src.mkdir(parents=True, exist_ok=True)
    q = q_heads * head_dim
    kv = kv_heads * head_dim
    conv_group = 16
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
        "max_position_embeddings": 262144,
        "sliding_window": sliding_window,
        "rms_norm_eps": 1e-6,
        "layer_types": ["sliding_attention"] * num_layers,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": conv_group,
            "conv_kernel_size": 2,
            "mask_token_id": vocab - 1,
            "selector_rank": selector_rank,
            "selector_top_k": 16,
            "target_layer_ids": target_layer_ids,
        },
        "num_target_layers": num_target_layers,
    }
    weights: dict[str, tuple[str, list[int], bytes]] = {}

    def _w(name: str, shape: list[int], ones: bool = False) -> None:
        arr = (
            rng.uniform(0.9, 1.1, size=shape).astype(np.float32)
            if ones
            else rng.normal(0.0, 0.04, size=shape).astype(np.float32)
        )
        weights[name] = ("BF16", shape, ma._float32_to_bf16_u16(arr).tobytes())

    _w("fc.weight", [h, len(target_layer_ids) * h])
    _w("hidden_norm.weight", [h], ones=True)
    _w("norm.weight", [h], ones=True)
    _w("candidate_selector.hidden_projection.weight", [selector_rank, h])
    _w("candidate_selector.predecessor_codebook", [vocab, selector_rank])
    _w("candidate_selector.successor_codebook", [vocab, selector_rank])
    for li in range(num_layers):
        p = f"layers.{li}."
        _w(p + "input_layernorm.weight", [h], ones=True)
        _w(p + "post_attention_layernorm.weight", [h], ones=True)
        _w(p + "self_attn.q_proj.weight", [q, h])
        _w(p + "self_attn.k_proj.weight", [kv, h])
        _w(p + "self_attn.v_proj.weight", [kv, h])
        _w(p + "self_attn.q_norm.weight", [head_dim], ones=True)
        _w(p + "self_attn.k_norm.weight", [head_dim], ones=True)
        _w(p + "self_attn.o_proj.weight", [h, q])
        _w(p + "mlp.gate_proj.weight", [inter, h])
        _w(p + "mlp.up_proj.weight", [inter, h])
        _w(p + "mlp.down_proj.weight", [h, inter])
        _w(p + "attention_conv.base_kernel", [2, 2, h])
        _w(p + "attention_conv.kernel_projection.weight", [4 * h // conv_group, h])
        _w(p + "mlp_conv.base_kernel", [2, 2, h])
        _w(p + "mlp_conv.kernel_projection.weight", [4 * h // conv_group, h])

    _write_ckpt(src, cfg, weights)
    (src / "REVISION").write_text("qwen4-dflash2-fixture\n", encoding="utf-8")
    tgt_cfg, r1_opt = (
        ma.resolve_dflash2_target_model(target_model_dir)
        if target_model_dir is not None
        else (None, None)
    )
    st_src = ma.SafeTensorSource(src, None)
    try:
        ma.write_dflash2_artifact(
            st_src,
            out_dir,
            "incoai/Qwen3.8-Flash-Next-DFlash2",
            dflash2_quant="q8",
            r1_f32=r1_opt,
            target_config=tgt_cfg,
            nax_pretile=True,
            jobs=2,
        )
    finally:
        st_src.close()


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    source = fixture(dest / "source")
    encoder.quantize_to_mivfp4(
        source,
        dest / "model.miv",
        closed_loop=True,
        # 12-token synthetic fixture is under-determined for 16-expert closed-loop calibration.
        expert_closed_loop=False,
        calibration_samples=1,
        calibration_seq_len=12,
        jobs=1,
        fwht64=False,
        nax_pretile=False,
    )
    # 1) Companion DFlash2 Q8 pack aligned with `dest / "source"` (`h=128, vocab=128`)
    #    for NativeBackend B=1/B=2 DFlash2 + embedded-MTP-skip end-to-end testing.
    _write_dflash2_companion(
        dest / "dflash2",
        num_layers=1,
        h=128,
        inter=256,
        q_heads=4,
        kv_heads=1,
        head_dim=64,
        target_layer_ids=[0, 1],
        num_target_layers=2,
        vocab=128,
        selector_rank=32,
        sliding_window=256,
        target_model_dir=dest / "source",
    )
    # 2) Exact `Qwen3.8-Flash-Next-DFlash2` geometry (`h=2560, inter=7680,
    #    q_heads=32, kv_heads=8, head_dim=128 -> q_width=4096 > h,
    #    target_layer_ids=[5,15,25,35,45] -> feature_dim=12800, conv_group=16,
    #    selector_rank=256, sliding_window=2048`) in Q8 pre-tiled `pi64_quartet_v2`.
    _write_dflash2_companion(
        dest / "dflash2_2560",
        num_layers=1,
        h=2560,
        inter=7680,
        q_heads=32,
        kv_heads=8,
        head_dim=128,
        target_layer_ids=[5, 15, 25, 35, 45],
        num_target_layers=48,
        vocab=256,
        selector_rank=256,
        sliding_window=2048,
    )
