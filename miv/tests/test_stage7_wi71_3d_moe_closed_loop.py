"""Stage 7 WI7.1: 3D routed MoE expert closed-loop LDLQ + Simulated-A8 scale refit tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "encoder"), str(ROOT / "packer"), str(Path(__file__).resolve().parent)]
import m5_artifact as ma  # noqa: E402
import m5_mivfp4_quantize as mq  # noqa: E402
from test_qwen4_exp import fixture as qwen4_fixture  # noqa: E402


def _decode_obj_rows(art_path: Path, manifest: dict, name: str) -> np.ndarray:
    obj = next(o for o in manifest["objects"] if o["name"] == name)
    rows = ma.product(obj["shape"][:-1])
    cols = int(obj["shape"][-1])
    dec = [
        ma.decode_artifact_row(art_path, manifest, name, r, 0, cols, logical_unrotated=True)
        for r in range(rows)
    ]
    return np.asarray(dec, dtype=np.float32).reshape(obj["shape"])


def _correlated_acts(rng: np.random.Generator, t_rows: int, k_dim: int, rank: int = 24) -> np.ndarray:
    """Create ill-conditioned correlated activations matching transformer FFN spectra."""
    latent = rng.normal(0.0, 1.0, (t_rows, rank)).astype(np.float32)
    basis = rng.normal(0.0, 0.4, (rank, k_dim)).astype(np.float32)
    scale = np.geomspace(4.0, 0.1, k_dim).astype(np.float32)
    return np.ascontiguousarray((latent @ basis) * scale[None, :], dtype=np.float32)


def test_compute_block_udl_g64_exact_identity():
    rng = np.random.default_rng(7)
    k = 192  # 3 x 64 blocks
    x = _correlated_acts(rng, 48, k, rank=20)
    h = (x.astype(np.float64).T @ x.astype(np.float64)) / float(x.shape[0])

    cw, u_tails = mq.compute_block_udl_g64(h, damp_ratio=0.015)
    assert len(cw) == 3
    assert all(c.shape == (64,) and np.all(c > 0.0) for c in cw)
    assert u_tails[0].shape == (64, 128)
    assert u_tails[1].shape == (64, 64)
    assert u_tails[2] is None

    # Verify LDLQ Cholesky identity: R is upper-triangular such that adding E_b @ F[b, b+1:]
    # makes quant errors satisfy ((Eps @ (I - F)) @ R) == Eps @ block_diag(R).
    diag_mean = float(np.mean(np.diag(h)))
    damp = max(0.015 * diag_mean, 1e-7)
    c_rev = np.linalg.cholesky((h + damp * np.eye(k))[::-1, ::-1])
    r_upper = c_rev[::-1, ::-1]
    bdiag = np.zeros((k, k), dtype=np.float64)
    f_mat = np.zeros((k, k), dtype=np.float64)
    for b in range(3):
        s0, s1 = b * 64, (b + 1) * 64
        bdiag[s0:s1, s0:s1] = r_upper[s0:s1, s0:s1]
        if u_tails[b] is not None:
            f_mat[s0:s1, s1:] = u_tails[b].astype(np.float64)

    eps = rng.normal(0.0, 0.1, (16, k)).astype(np.float64)
    lhs = (eps @ (np.eye(k) - f_mat)) @ r_upper
    rhs = eps @ bdiag
    np.testing.assert_allclose(lhs, rhs, rtol=1e-4, atol=1e-5)


def test_ldlq_and_sim_a8_scale_refit_beat_plain_gauss():
    rng = np.random.default_rng(19)
    t_rows, rows, k_dim = 96, 128, 256
    x_fp = _correlated_acts(rng, t_rows, k_dim, rank=24)
    x_a8, _, _ = mq.simulate_apple10_a8_g64(x_fp)
    w_fp = rng.normal(0.0, 0.05, (rows, k_dim)).astype(np.float32)
    # Add realistic outlier channels in weights so scale refit + Hessian weighting shine.
    w_fp[:, :64] *= 2.5

    # Baseline: plain Gauss weight-only quantization.
    c_plain, m_plain, _, _ = ma.quantize_mivfp4_f32(w_fp, codebook="gauss")
    q_plain = ma.decode_mivfp4_arrays_f32(c_plain, m_plain, "gauss")
    y_fp = x_fp @ w_fp.T
    mse_plain = float(np.mean((x_a8 @ q_plain.T - y_fp) ** 2))

    # WI7.1: H + block-64 LDLQ + Sim-A8 S_g refit (unrotated gate/up path).
    h_in = (x_fp.astype(np.float64).T @ x_fp.astype(np.float64)) / float(t_rows)
    cw, ut = mq.compute_block_udl_g64(h_in)
    c_ldlq, m_ldlq = mq.ldlq_mivfp4_quantize_2d(w_fp, cw, ut)
    q_ldlq = ma.decode_mivfp4_arrays_f32(c_ldlq, m_ldlq, "gauss")
    mse_ldlq = float(np.mean((x_a8 @ q_ldlq.T - y_fp) ** 2))
    assert mse_ldlq < mse_plain

    m_refit = mq.refit_mivfp4_simulated_a8_scales_2d(w_fp, c_ldlq, m_ldlq, x_fp, passes=1)
    q_refit = ma.decode_mivfp4_arrays_f32(c_ldlq, m_refit, "gauss")
    mse_refit = float(np.mean((x_a8 @ q_refit.T - y_fp) ** 2))
    assert mse_refit <= mse_ldlq
    assert mse_refit < mse_plain * 0.90

    # Rotated FWHT-64 + per-expert AWQ inverse scale path (down_proj).
    awq_s = rng.uniform(0.6, 1.8, size=(k_dim,)).astype(np.float32)
    w_rot = np.ascontiguousarray(w_fp * awq_s[None, :], dtype=np.float32)
    ma.fwht64_f32_inplace(w_rot)
    inv_s = (1.0 / awq_s).astype(np.float64)
    x_e = np.ascontiguousarray(x_fp * inv_s.astype(np.float32)[None, :], dtype=np.float32)
    ma.fwht64_f32_inplace(x_e)
    x_e_a8, _, _ = mq.simulate_apple10_a8_g64(x_e)

    c_p2, m_p2, _, _ = ma.quantize_mivfp4_f32(w_rot, codebook="gauss")
    mse_p2 = float(np.mean((x_e_a8 @ ma.decode_mivfp4_arrays_f32(c_p2, m_p2, "gauss").T - y_fp) ** 2))

    h_e = mq._rotate_fwht64_gram((h_in * np.outer(inv_s, inv_s)).astype(np.float32), k_dim)
    cw_e, ut_e = mq.compute_block_udl_g64(h_e)
    c_e, m_e = mq.ldlq_mivfp4_quantize_2d(w_rot, cw_e, ut_e)
    m_e = mq.refit_mivfp4_simulated_a8_scales_2d(w_rot, c_e, m_e, x_e, passes=1)
    mse_e = float(np.mean((x_e_a8 @ ma.decode_mivfp4_arrays_f32(c_e, m_e, "gauss").T - y_fp) ** 2))
    assert mse_e < mse_p2


def test_end_to_end_qwen4_3d_moe_closed_loop_ab(tmp_path):
    # Inject low-rank correlated embeddings & realistic outlier weights so calibration H has real structure.
    src = qwen4_fixture(tmp_path / "src_qwen4")
    rng = np.random.default_rng(123)
    s = ma.SafeTensorSource(src)
    try:
        h = int(s.config["text_config"]["hidden_size"])
        tensors = {}
        for name in s.tensors:
            info = s.tensors[name]
            with s.view(name) as mv:
                raw = bytes(mv)
            if name.endswith("embed_tokens.weight"):
                emb = _correlated_acts(rng, info.shape[0], h, rank=12) * np.float32(0.15)
                raw = ma._float32_to_bf16_u16(emb).tobytes()
            elif ".experts.gate_up_proj" in name or ".experts.down_proj" in name:
                w = ma._bf16_u16_to_float32(np.frombuffer(raw, dtype=np.uint16).copy()).reshape(info.shape)
                w[..., :32] *= np.float32(2.4)
                raw = ma._float32_to_bf16_u16(w).tobytes()
            tensors[name] = (info.dtype, list(info.shape), raw)
    finally:
        s.close()
    from test_m2_mivfp4_quantizer import _write_ckpt

    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    corr_src = _write_ckpt(tmp_path / "corr_src", raw_cfg, tensors)

    dry_on = mq.plan_mivfp4_encode(corr_src, closed_loop=True, expert_closed_loop=True, fwht64=True, nax_pretile=True)
    dry_off = mq.plan_mivfp4_encode(corr_src, closed_loop=True, expert_closed_loop=False, fwht64=True, nax_pretile=True)
    assert dry_on["features"]["expert_closed_loop"] is True
    assert dry_off["features"]["expert_closed_loop"] is False

    out_off = tmp_path / "out_off.miv"
    out_on = tmp_path / "out_on.miv"
    rep_off = mq.quantize_to_mivfp4(
        corr_src,
        out_off,
        closed_loop=True,
        expert_closed_loop=False,
        calibration_samples=2,
        calibration_seq_len=24,
        jobs=1,
        fwht64=True,
        nax_pretile=True,
    )
    rep_on = mq.quantize_to_mivfp4(
        corr_src,
        out_on,
        closed_loop=True,
        expert_closed_loop=True,
        calibration_samples=2,
        calibration_seq_len=24,
        jobs=1,
        fwht64=True,
        nax_pretile=True,
    )
    assert rep_off["expert_closed_loop"] is False
    assert rep_on["expert_closed_loop"] is True

    _, man_off = ma.read_artifact(out_off, verify_payload=True)
    _, man_on = ma.read_artifact(out_on, verify_payload=True)
    assert [o["name"] for o in man_off["objects"]] == [o["name"] for o in man_on["objects"]]
    assert [o["object_bytes"] for o in man_off["objects"]] == [o["object_bytes"] for o in man_on["objects"]]
    assert man_on["format_features"]["expert_closed_loop"] is True
    assert man_off["format_features"]["expert_closed_loop"] is False

    # MTP 3D experts have no calibration activations -> must remain identical plain_gauss.
    for mtp_sw in ("gate_proj", "up_proj", "down_proj"):
        mname = f"mtp.layers.0.mlp.switch_mlp.{mtp_sw}"
        np.testing.assert_array_equal(
            _decode_obj_rows(out_on, man_on, mname),
            _decode_obj_rows(out_off, man_off, mname),
        )

    # Routed target 3D down_proj uses plain_gauss (+ AWQ/FWHT64) so it stays identical to out_off,
    # while shared-input gate_proj/up_proj use damped LDLQ closed-loop calibration.
    for obj in man_on["objects"]:
        dname = obj["name"]
        if dname.startswith("model.") and dname.endswith(".mlp.switch_mlp.down_proj"):
            np.testing.assert_array_equal(
                _decode_obj_rows(out_on, man_on, dname),
                _decode_obj_rows(out_off, man_off, dname),
            )

    # Evaluate true 3D MoE block activation MSE on the target layers against FP32 ground truth.
    cal_src = ma.SafeTensorSource(corr_src)
    try:
        mq._canonicalize_qwen4_source(cal_src)
        splan = ma.resolve_source_plan(cal_src.config, cal_src.tensors).require_valid()
        vocab = int(cal_src.config["text_config"]["vocab_size"])
        toks = mq._load_calibration_token_batches(corr_src, vocab, num_samples=2, seq_len=24)
        _, act_map, gram_map = mq._collect_streaming_calibration_activations(
            cal_src, toks, source_plan=splan, collect_expert_grams=True
        )
        tcfg = splan.text_config
        top_k = int(tcfg["num_experts_per_tok"])
        rel_errs_off, rel_errs_on = [], []
        for l_idx in range(len(splan.layers)):
            lp = f"model.language_model.layers.{l_idx}."
            xp = act_map[f"layer.{l_idx}.post_unit"].astype(np.float32)
            assert f"layer.{l_idx}.h_ffn_in" in gram_map
            assert f"layer.{l_idx}.h_down_in" in gram_map
            w_r = mq._read_any_module_f32(cal_src, tcfg, lp + "mlp.gate")
            w_g_fp = mq._read_any_module_f32(cal_src, tcfg, lp + "mlp.switch_mlp.gate_proj", moe_groups=splan.moe_expert_groups)
            w_u_fp = mq._read_any_module_f32(cal_src, tcfg, lp + "mlp.switch_mlp.up_proj", moe_groups=splan.moe_expert_groups)
            w_d_fp = mq._read_any_module_f32(cal_src, tcfg, lp + "mlp.switch_mlp.down_proj", moe_groups=splan.moe_expert_groups)

            logits = xp @ w_r.T
            top_idx = np.argpartition(-logits, kth=top_k - 1, axis=1)[:, :top_k]
            top_v = np.take_along_axis(logits, top_idx, axis=1)
            top_e = np.exp(top_v - np.max(top_v, axis=1, keepdims=True))
            top_sc = top_e / np.sum(top_e, axis=1, keepdims=True)

            def _run_routed(wg, wu, wd) -> np.ndarray:
                out = np.zeros_like(xp)
                for eid in range(wg.shape[0]):
                    ht, hs = np.nonzero(top_idx == eid)
                    if ht.size == 0:
                        continue
                    xe = xp[ht]
                    pe = mq._silu_f32(xe @ wg[eid].T) * (xe @ wu[eid].T)
                    out[ht] += (pe @ wd[eid].T) * top_sc[ht, hs][:, None]
                return out

            y_fp = _run_routed(w_g_fp, w_u_fp, w_d_fp)
            y_off = _run_routed(
                _decode_obj_rows(out_off, man_off, lp + "mlp.switch_mlp.gate_proj"),
                _decode_obj_rows(out_off, man_off, lp + "mlp.switch_mlp.up_proj"),
                _decode_obj_rows(out_off, man_off, lp + "mlp.switch_mlp.down_proj"),
            )
            y_on = _run_routed(
                _decode_obj_rows(out_on, man_on, lp + "mlp.switch_mlp.gate_proj"),
                _decode_obj_rows(out_on, man_on, lp + "mlp.switch_mlp.up_proj"),
                _decode_obj_rows(out_on, man_on, lp + "mlp.switch_mlp.down_proj"),
            )
            rel_errs_off.append(float(np.mean((y_off - y_fp) ** 2)))
            rel_errs_on.append(float(np.mean((y_on - y_fp) ** 2)))

        assert sum(rel_errs_on) < sum(rel_errs_off), f"on={rel_errs_on} vs off={rel_errs_off}"
    finally:
        cal_src.close()


def test_ldlq_rank_deficient_heldout_generalization_with_quantize_fn():
    """Verify damp_ratio=2.0 + custom quantize_fn generalizes to unseen activations when T < K."""
    rng = np.random.default_rng(42)
    t_cal, t_val, rows, k_dim = 64, 128, 128, 256
    # Shared low-rank subspace across calib & held-out with T_cal < K (rank-deficient H).
    basis = rng.normal(0.0, 0.4, (32, k_dim)).astype(np.float32)
    col_scale = np.geomspace(5.0, 0.1, k_dim).astype(np.float32)
    x_cal = np.ascontiguousarray((rng.normal(0.0, 1.0, (t_cal, 32)).astype(np.float32) @ basis) * col_scale[None, :])
    x_val = np.ascontiguousarray((rng.normal(0.0, 1.0, (t_val, 32)).astype(np.float32) @ basis) * col_scale[None, :])
    ma.fwht64_f32_inplace(x_cal)
    ma.fwht64_f32_inplace(x_val)

    w_rot = rng.normal(0.0, 0.04, (rows, k_dim)).astype(np.float32)
    ma.fwht64_f32_inplace(w_rot)

    plain_calls = 0

    def _plain_wls3(blk: np.ndarray):
        nonlocal plain_calls
        plain_calls += 1
        return ma.quantize_mivfp4_f32(blk, codebook="gauss", wls_iters=3)

    c_plain, m_plain, _, _ = _plain_wls3(w_rot)
    q_plain = ma.decode_mivfp4_arrays_f32(c_plain, m_plain, "gauss")
    y_val = x_val @ w_rot.T
    mse_val_plain = float(np.mean((x_val @ q_plain.T - y_val) ** 2))

    plain_calls = 0
    h_cal = (x_cal.astype(np.float64).T @ x_cal.astype(np.float64)) / float(t_cal)
    cw, ut = mq.compute_block_udl_g64(h_cal, logical_k=k_dim, damp_ratio=2.0)
    c_ldlq, m_ldlq = mq.ldlq_mivfp4_quantize_2d(
        w_rot, cw, ut, codebook="gauss", quantize_fn=_plain_wls3
    )
    assert plain_calls == k_dim // 64
    q_ldlq = ma.decode_mivfp4_arrays_f32(c_ldlq, m_ldlq, "gauss")
    mse_val_ldlq = float(np.mean((x_val @ q_ldlq.T - y_val) ** 2))
    assert mse_val_ldlq < mse_val_plain * 0.90
