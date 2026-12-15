"""Stage 7 WI7.4: Single-plane row-interleaved PLE (q4/q6/fp8), concurrent pread, and MTLSharedEvent async mmap chain."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "encoder"), str(ROOT / "packer"), str(Path(__file__).resolve().parent)]
import m5_artifact as ma  # noqa: E402
import m5_mivfp4_quantize as mq  # noqa: E402
from test_m2_mivfp4_quantizer import _write_ckpt  # noqa: E402
from test_qwen4_exp import _write_dflash2_companion, fixture as qwen4_fixture  # noqa: E402
from test_stage7_wi72_three_file_decoupling import _find_release_build_binaries  # noqa: E402


def _quant_opts(**extra) -> dict:
    base = dict(
        closed_loop=True,
        preserve_mtp=True,
        calibration_samples=1,
        calibration_seq_len=12,
        jobs=1,
        fwht64=False,
        nax_pretile=False,
    )
    base.update(extra)
    return base


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _qwen4_fixture_layer1_ple(path: Path) -> Path:
    """2-layer Qwen4 fixture with PLE on Layer 1 (Layer 0 runs first -> overlaps PLE async pread)."""
    rng = np.random.default_rng(20261215)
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
        ple_layer_ids=[2],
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
    weights: dict[str, tuple[str, list[int], bytes]] = {}

    def weight(name: str, shape: list[int] | tuple[int, ...]) -> None:
        v = rng.normal(0, 0.06, shape).astype(np.float32)
        weights[name] = ("BF16", list(shape), ma._float32_to_bf16_u16(v).tobytes())

    def hc(prefix: str, inject: bool = True) -> None:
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
            if name.startswith(prefix) and ".ple." not in name
        }
    )
    return _write_ckpt(path, cfg, weights)


def test_wi74_row_interleaved_formats_and_resume(tmp_path: Path):
    src_bf16 = qwen4_fixture(tmp_path / "src_bf16")
    src_u32 = qwen4_fixture(tmp_path / "src_u32", packed_tables=True)

    with pytest.raises(ValueError, match="requires --ple-layout row_interleaved"):
        mq.quantize_to_mivfp4(
            src_bf16,
            tmp_path / "invalid_dir",
            **_quant_opts(ple_layout="split3", ple_format="q6"),
        )

    # BF16 source: compare split3 Q4 vs row_interleaved Q4/Q6/FP8
    split3_dir = tmp_path / "bf16_split3"
    ri_q4_dir = tmp_path / "bf16_ri_q4"
    ri_q6_dir = tmp_path / "bf16_ri_q6"
    ri_fp8_dir = tmp_path / "bf16_ri_fp8"
    mq.quantize_to_mivfp4(src_bf16, split3_dir, **_quant_opts(ple_layout="split3"))
    mq.quantize_to_mivfp4(src_bf16, ri_q4_dir, **_quant_opts(ple_layout="row_interleaved", ple_format="q4"))
    mq.quantize_to_mivfp4(src_bf16, ri_q6_dir, **_quant_opts(ple_layout="row_interleaved", ple_format="q6"))
    mq.quantize_to_mivfp4(src_bf16, ri_fp8_dir, **_quant_opts(ple_layout="row_interleaved", ple_format="fp8"))

    # Load ground-truth shard 0 BF16->F32
    s_src = ma.SafeTensorSource(src_bf16)
    try:
        shard_name = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"
        with s_src.view(shard_name) as v:
            raw_u16 = np.frombuffer(v, dtype="<u2").reshape(24, 32).copy()
            gt_f32 = ma._bf16_u16_to_float32(raw_u16)
    finally:
        s_src.close()

    def _read_split3_shard0(dir_path: Path) -> np.ndarray:
        sum_d, man = ma.read_artifact(dir_path / "engram.miv", verify_payload=True)
        assert (sum_d["container_flags"] & ma.FLAG_ENGRAM_ROW_INTERLEAVED) == 0
        obj = next(o for o in man["objects"] if o["name"].endswith(".shards.0"))
        assert obj["layout"] == "oq_rowsplit_k32_v1"
        planes = {p["kind"]: p for p in obj["planes"]}
        with (dir_path / "engram.miv").open("rb") as f:
            f.seek(sum_d["payload_offset"] + planes["base_code"]["offset"])
            base = np.frombuffer(f.read(planes["base_code"]["bytes"]), dtype=np.uint8).reshape(24, 16)
            f.seek(sum_d["payload_offset"] + planes["scale"]["offset"])
            sc_u16 = np.frombuffer(f.read(planes["scale"]["bytes"]), dtype="<u2").reshape(24, 1)
            f.seek(sum_d["payload_offset"] + planes["bias"]["offset"])
            bi_u16 = np.frombuffer(f.read(planes["bias"]["bytes"]), dtype="<u2").reshape(24, 1)
        codes = np.empty((24, 32), dtype=np.float32)
        codes[:, 0::2] = (base & 0xF).astype(np.float32)
        codes[:, 1::2] = ((base >> 4) & 0xF).astype(np.float32)
        sc = (sc_u16.astype(np.uint32) << 16).view(np.float32)
        bi = (bi_u16.astype(np.uint32) << 16).view(np.float32)
        return codes * sc + bi

    def _read_ri_shard0(dir_path: Path, exp_fmt: str, exp_rb: int) -> np.ndarray:
        sum_d, man = ma.read_artifact(dir_path / "engram.miv", verify_payload=True)
        assert (sum_d["container_flags"] & ma.FLAG_ENGRAM_ROW_INTERLEAVED) != 0
        obj = next(o for o in man["objects"] if o["name"].endswith(".shards.0"))
        assert obj["layout"] == "engram_row_interleaved_v1"
        assert obj["format"] == exp_fmt
        assert len(obj["planes"]) == 1 and obj["planes"][0]["kind"] == "data"
        assert obj["planes"][0]["bytes"] == 24 * exp_rb
        with (dir_path / "engram.miv").open("rb") as f:
            f.seek(sum_d["payload_offset"] + obj["planes"][0]["offset"])
            raw = np.frombuffer(f.read(24 * exp_rb), dtype=np.uint8).reshape(24, exp_rb)
        return ma.decode_ple_row_interleaved_f32(raw, 32, exp_fmt)

    dec_s3 = _read_split3_shard0(split3_dir)
    dec_q4 = _read_ri_shard0(ri_q4_dir, "oq_affine_q4_g32_bf16_row_v1", 20)
    dec_q6 = _read_ri_shard0(ri_q6_dir, "oq_affine_q6_g32_bf16_row_v1", 28)
    dec_fp8 = _read_ri_shard0(ri_fp8_dir, "fp8_e4m3_ue8m0_g32_row_v1", 33)

    assert np.array_equal(dec_s3.view(np.uint32), dec_q4.view(np.uint32))
    mse_q4 = float(np.mean((dec_q4 - gt_f32) ** 2))
    mse_q6 = float(np.mean((dec_q6 - gt_f32) ** 2))
    mse_fp8 = float(np.mean((dec_fp8 - gt_f32) ** 2))
    assert np.isfinite(mse_q6) and mse_q6 < mse_q4 * 0.25
    assert np.isfinite(mse_fp8) and mse_fp8 < mse_q4 * 0.25

    # U32 lossless repack parity: split3 vs row_interleaved Q4
    u32_s3 = tmp_path / "u32_split3"
    u32_ri = tmp_path / "u32_ri_q4"
    mq.quantize_to_mivfp4(src_u32, u32_s3, **_quant_opts(ple_layout="split3"))
    mq.quantize_to_mivfp4(src_u32, u32_ri, **_quant_opts(ple_layout="row_interleaved", ple_format="q4"))
    assert np.array_equal(_read_split3_shard0(u32_s3).view(np.uint32), _read_ri_shard0(u32_ri, "oq_affine_q4_g32_bf16_row_v1", 20).view(np.uint32))

    # --resume SHA-256 bit-identity across all 3 decoupled files under row_interleaved
    full_res_dir = tmp_path / "full_ri"
    stop_res_dir = tmp_path / "stop_ri"
    mq.quantize_to_mivfp4(src_bf16, full_res_dir, **_quant_opts(ple_layout="row_interleaved", ple_format="q6"))
    res_stop = mq.quantize_to_mivfp4(
        src_bf16,
        stop_res_dir,
        **_quant_opts(ple_layout="row_interleaved", ple_format="q6", stop_after_layer=0),
    )
    assert res_stop["status"] == "stopped_after_layer"
    mq.quantize_to_mivfp4(
        src_bf16,
        stop_res_dir,
        **_quant_opts(ple_layout="row_interleaved", ple_format="q6", resume=True),
    )
    for fname in ("model.miv", "mtp.miv", "engram.miv"):
        assert _sha256_file(full_res_dir / fname) == _sha256_file(stop_res_dir / fname)


def test_wi74_runtime_row_interleaved_and_mtl_shared_event_chain(tmp_path: Path):
    bins = _find_release_build_binaries()
    if bins is None:
        if os.environ.get("OMLX_M5_REQUIRE_CPP_TESTS") == "1":
            raise AssertionError("Release C++ binaries missing under build/release")
        pytest.skip("C++ release binaries not built in this tree")
    _serve_bin, test_bin, metallib_dir = bins

    src = _qwen4_fixture_layer1_ple(tmp_path / "src_l1_ple")
    split3_dir = tmp_path / "out_split3"
    ri_q4_dir = tmp_path / "out_ri_q4"
    ri_q6_dir = tmp_path / "out_ri_q6"
    ri_fp8_dir = tmp_path / "out_ri_fp8"
    dflash_dir = tmp_path / "dflash2"

    mq.quantize_to_mivfp4(src, split3_dir, **_quant_opts(ple_layout="split3"))
    mq.quantize_to_mivfp4(src, ri_q4_dir, **_quant_opts(ple_layout="row_interleaved", ple_format="q4"))
    mq.quantize_to_mivfp4(src, ri_q6_dir, **_quant_opts(ple_layout="row_interleaved", ple_format="q6"))
    mq.quantize_to_mivfp4(src, ri_fp8_dir, **_quant_opts(ple_layout="row_interleaved", ple_format="fp8"))

    _write_dflash2_companion(
        dflash_dir,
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
        target_model_dir=src,
    )

    parity = subprocess.run(
        [
            str(test_bin),
            "--row-interleaved-parity",
            str(metallib_dir),
            str(split3_dir),
            str(ri_q4_dir),
            str(ri_q6_dir),
            str(ri_fp8_dir),
            str(dflash_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert parity.returncode == 0, (
        f"rc={parity.returncode}\nstdout:\n{parity.stdout}\nstderr:\n{parity.stderr}"
    )
    assert "[PASS] Row-interleaved PLE" in parity.stdout


def test_wi75_engram_only_bit_identical_and_decoupled_mount(tmp_path: Path):
    src_bf16 = qwen4_fixture(tmp_path / "src_bf16")
    src_u32 = qwen4_fixture(tmp_path / "src_u32", packed_tables=True)

    with pytest.raises(ValueError, match="requires --ple-layout row_interleaved"):
        mq.export_engram_artifact(
            src_bf16,
            tmp_path / "invalid_engram.miv",
            ple_layout="split3",
            ple_format="q6",
            jobs=1,
        )

    # 1. Bit-identical SHA-256 vs full quantize_to_mivfp4 across BF16 (split3, q4, q6, fp8) & U32 (q4)
    cases = [
        ("bf16_split3_q4", src_bf16, "split3", "q4"),
        ("bf16_ri_q4", src_bf16, "row_interleaved", "q4"),
        ("bf16_ri_q6", src_bf16, "row_interleaved", "q6"),
        ("bf16_ri_fp8", src_bf16, "row_interleaved", "fp8"),
        ("u32_ri_q4", src_u32, "row_interleaved", "q4"),
    ]
    for label, src, lay, fmt in cases:
        full_dir = tmp_path / f"full_{label}"
        rep_full = mq.quantize_to_mivfp4(
            src,
            full_dir,
            **_quant_opts(mtp_output_mode="separate", ple_output_mode="separate", ple_layout=lay, ple_format=fmt),
        )
        engram_only_path = tmp_path / f"only_{label}.miv"
        rep_only = mq.export_engram_artifact(
            src,
            engram_only_path,
            ple_layout=lay,
            ple_format=fmt,
            jobs=1,
        )
        assert rep_only["schema"] == "miv-engram-export-v1"
        assert rep_only["engram_artifact_sha256"] == rep_full["engram_artifact_sha256"]
        assert _sha256_file(engram_only_path) == _sha256_file(full_dir / "engram.miv")

    # 2. CLI `--engram-only --engram-output PATH` on 2-layer L1-PLE fixture + auto-discovery isolation + C++ parity
    src_l1 = _qwen4_fixture_layer1_ple(tmp_path / "src_l1_ple")
    decoupled_q6 = tmp_path / "decoupled_q6"
    mq.quantize_to_mivfp4(
        src_l1,
        decoupled_q6,
        **_quant_opts(
            mtp_output_mode="separate",
            ple_output_mode="separate",
            ple_layout="row_interleaved",
            ple_format="q6",
        ),
    )
    q6_sha_before = _sha256_file(decoupled_q6 / "engram.miv")
    model_sha_before = _sha256_file(decoupled_q6 / "model.miv")

    engram_q4_sibling = decoupled_q6 / "engram_q4.miv"
    cli_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "encoder" / "m5_mivfp4_quantize.py"),
            "--source",
            str(src_l1),
            "--engram-only",
            "--ple-layout",
            "row_interleaved",
            "--ple-format",
            "q4",
            "--engram-output",
            str(engram_q4_sibling),
            "--jobs",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cli_rep = json.loads(cli_proc.stdout)
    assert Path(cli_rep["engram_artifact"]).resolve() == engram_q4_sibling.resolve()
    assert cli_rep["ple_format"] == "q4"
    # Existing model.miv & default q6 engram.miv untouched
    assert _sha256_file(decoupled_q6 / "engram.miv") == q6_sha_before
    assert _sha256_file(decoupled_q6 / "model.miv") == model_sha_before
    # Sibling engram_q4.miv does not break classify_mivfp4_source on clean dir
    comp_dir = tmp_path / "comp_check"
    comp_dir.mkdir()
    (comp_dir / "config.json").write_text("{}", encoding="utf-8")
    (comp_dir / "engram_q4.miv").write_bytes(b"stub")
    assert mq.classify_mivfp4_source(comp_dir).kind == "unsupported"

    bins = _find_release_build_binaries()
    if bins is None:
        if os.environ.get("OMLX_M5_REQUIRE_CPP_TESTS") == "1":
            raise AssertionError("Release C++ binaries missing under build/release")
        pytest.skip("C++ release binaries not built in this tree")
    serve_bin, test_bin, metallib_dir = bins

    # Default auto-discovery picks ONLY engram.miv (never engram_q4.miv)
    desc_def = subprocess.run(
        [
            str(serve_bin),
            "--no-default-config",
            "--describe-models",
            "--model-dir",
            str(decoupled_q6),
            "--spec-backend",
            "auto",
            "--metallib-dir",
            str(metallib_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    eng_def = json.loads(desc_def.stdout)[0]["engine"]
    assert Path(eng_def["engram_artifact"]).resolve() == (decoupled_q6 / "engram.miv").resolve()

    # Explicit --engram-artifact switches cleanly to engram_q4.miv
    desc_q4 = subprocess.run(
        [
            str(serve_bin),
            "--no-default-config",
            "--describe-models",
            "--model-dir",
            str(decoupled_q6),
            "--engram-artifact",
            str(engram_q4_sibling),
            "--spec-backend",
            "auto",
            "--metallib-dir",
            str(metallib_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    eng_q4 = json.loads(desc_q4.stdout)[0]["engine"]
    assert Path(eng_q4["engram_artifact"]).resolve() == engram_q4_sibling.resolve()

    # Replace companion engram.miv with CLI/API `--engram-only` exports and confirm 0-bit runtime parity
    split3_dir = tmp_path / "rt_split3"
    ri_q4_dir = tmp_path / "rt_ri_q4"
    ri_q6_dir = tmp_path / "rt_ri_q6"
    ri_fp8_dir = tmp_path / "rt_ri_fp8"
    dflash_dir = tmp_path / "rt_dflash2"
    mq.quantize_to_mivfp4(src_l1, split3_dir, **_quant_opts(ple_layout="split3"))
    mq.quantize_to_mivfp4(src_l1, ri_q4_dir, **_quant_opts(ple_layout="row_interleaved", ple_format="q6"))
    mq.quantize_to_mivfp4(src_l1, ri_q6_dir, **_quant_opts(ple_layout="row_interleaved", ple_format="q4"))
    mq.quantize_to_mivfp4(src_l1, ri_fp8_dir, **_quant_opts(ple_layout="row_interleaved", ple_format="q4"))
    # Swap in standalone --engram-only exports for q4, q6, and fp8 onto shared trunk models
    mq.export_engram_artifact(src_l1, ri_q4_dir / "engram.miv", ple_layout="row_interleaved", ple_format="q4", jobs=1)
    mq.export_engram_artifact(src_l1, ri_q6_dir / "engram.miv", ple_layout="row_interleaved", ple_format="q6", jobs=1)
    mq.export_engram_artifact(src_l1, ri_fp8_dir / "engram.miv", ple_layout="row_interleaved", ple_format="fp8", jobs=1)
    _write_dflash2_companion(
        dflash_dir,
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
        target_model_dir=src_l1,
    )
    parity_swap = subprocess.run(
        [
            str(test_bin),
            "--row-interleaved-parity",
            str(metallib_dir),
            str(split3_dir),
            str(ri_q4_dir),
            str(ri_q6_dir),
            str(ri_fp8_dir),
            str(dflash_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert parity_swap.returncode == 0, (
        f"rc={parity_swap.returncode}\nstdout:\n{parity_swap.stdout}\nstderr:\n{parity_swap.stderr}"
    )
    assert "[PASS] Row-interleaved PLE" in parity_swap.stdout
