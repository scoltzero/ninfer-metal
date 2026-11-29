"""Stage 4 Acceptance Suite: Apple Silicon MLX `mivfp4` QLoRA training, dual export (native hot-swap + inverse-rotated HF PEFT), numerical equivalence, and C++ `miv/` Metal GPU closed-loop verification."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MIV_TOOLS = REPO_ROOT / "miv" / "tools"
for p in (REPO_ROOT, MIV_TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import m5_artifact as ma
import m5_mivfp4_quantize as mq
from qlora.miv_loader import MivArtifactReader, load_rotation_basis
from qlora.mivfp4_qlora import load_miv_qlora_model
from qlora.train_qlora import train_mivfp4_qlora


def _bf16_bytes(values: np.ndarray) -> bytes:
    return ma._float32_to_bf16_u16(np.asarray(values, dtype=np.float32)).tobytes(order="C")


def _write_safetensors_ckpt(
    model_dir: Path,
    config: dict[str, Any],
    tensors: dict[str, tuple[str, list[int], bytes]],
    *,
    revision: str = "rev-qlora-e2e",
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
    (model_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (model_dir / "REVISION").write_text(revision + "\n", encoding="utf-8")
    return model_dir


def _read_safetensors_f32(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        out: dict[str, np.ndarray] = {}
        for k, entry in hdr.items():
            if k == "__metadata__":
                continue
            dt = entry["dtype"]
            shp = tuple(int(d) for d in entry["shape"])
            s, e = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
            fh.seek(base + s)
            raw = fh.read(e - s)
            if dt == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2")
                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shp).copy()
            elif dt == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shp).copy()
            else:
                raise ValueError(f"Unexpected dtype {dt} for {k}")
            out[k] = arr
    return out


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = math.sqrt(max(float(np.dot(af, af) * np.dot(bf, bf)), 1e-24))
    return float(np.dot(af, bf) / denom)


def _build_qwen3_bf16_ckpt(model_dir: Path, *, seed: int = 202640) -> tuple[Path, dict[str, Any], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    h = 128
    inter = 192
    vocab = 96
    n_heads = 4
    kv_heads = 2
    head_dim = 32
    n_layers = 2

    cfg: dict[str, Any] = {
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "vocab_size": vocab,
        "num_attention_heads": n_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
    }

    weights_f32: dict[str, np.ndarray] = {}
    tensors: dict[str, tuple[str, list[int], bytes]] = {}

    def _put(name: str, arr: np.ndarray) -> None:
        bf_u16 = ma._float32_to_bf16_u16(arr.astype(np.float32))
        bf_f32 = (bf_u16.astype(np.uint32) << 16).view(np.float32).reshape(arr.shape)
        weights_f32[name] = bf_f32
        tensors[name] = ("BF16", list(arr.shape), bf_u16.tobytes(order="C"))

    _put("model.embed_tokens.weight", rng.normal(0.0, 0.14, (vocab, h)))
    _put("model.norm.weight", rng.uniform(0.75, 1.35, (h,)))
    _put("lm_head.weight", rng.normal(0.0, 0.10, (vocab, h)))

    for li in range(n_layers):
        lp = f"model.layers.{li}."
        _put(lp + "input_layernorm.weight", rng.uniform(0.75, 1.35, (h,)))
        _put(lp + "post_attention_layernorm.weight", rng.uniform(0.75, 1.35, (h,)))
        _put(lp + "self_attn.q_proj.weight", rng.normal(0.0, 0.08, (n_heads * head_dim, h)))
        _put(lp + "self_attn.k_proj.weight", rng.normal(0.0, 0.08, (kv_heads * head_dim, h)))
        _put(lp + "self_attn.v_proj.weight", rng.normal(0.0, 0.08, (kv_heads * head_dim, h)))
        _put(lp + "self_attn.o_proj.weight", rng.normal(0.0, 0.08, (h, n_heads * head_dim)))
        _put(lp + "mlp.gate_proj.weight", rng.normal(0.0, 0.08, (inter, h)))
        _put(lp + "mlp.up_proj.weight", rng.normal(0.0, 0.08, (inter, h)))
        _put(lp + "mlp.down_proj.weight", rng.normal(0.0, 0.08, (h, inter)))

    return _write_safetensors_ckpt(model_dir, cfg, tensors), cfg, weights_f32


def _qwen3_numpy_forward(
    weights: dict[str, np.ndarray],
    cfg: dict[str, Any],
    token_ids: list[int],
    *,
    peft_lora: dict[str, np.ndarray] | None = None,
    lora_scale: float = 0.0,
) -> np.ndarray:
    """Exact unrotated FP32 NumPy reference for Qwen3 with optional standard HF PEFT LoRA."""
    w = {k: v.astype(np.float64, copy=True) for k, v in weights.items()}
    if peft_lora is not None:
        mods: set[str] = set()
        for k in peft_lora:
            if k.endswith(".lora_A.weight"):
                mods.add(k[: -len(".lora_A.weight")])
        for m in mods:
            a = peft_lora[m + ".lora_A.weight"].astype(np.float64)
            b = peft_lora[m + ".lora_B.weight"].astype(np.float64)
            wname = m[len("base_model.model.") :] + ".weight"
            w[wname] = w[wname] + lora_scale * (b @ a)

    def _rms(x: np.ndarray, g: np.ndarray) -> np.ndarray:
        inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + float(cfg["rms_norm_eps"]))
        return x * inv * g[None, :]

    def _rope(x: np.ndarray) -> np.ndarray:
        seq, _, d = x.shape
        half = d // 2
        pos = np.arange(seq, dtype=np.float64)[:, None]
        exps = np.arange(0, d, 2, dtype=np.float64) / float(d)
        ang = pos / (float(cfg["rope_parameters"]["rope_theta"]) ** exps)[None, :]
        c = np.cos(ang)[:, None, :]
        s = np.sin(ang)[:, None, :]
        x0, x1 = x[..., :half], x[..., half:]
        return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)

    seq = len(token_ids)
    n_heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    x = w["model.embed_tokens.weight"][token_ids].copy()

    for li in range(int(cfg["num_hidden_layers"])):
        lp = f"model.layers.{li}."
        xn = _rms(x, w[lp + "input_layernorm.weight"])
        q = _rope((xn @ w[lp + "self_attn.q_proj.weight"].T).reshape(seq, n_heads, hd))
        k = _rope((xn @ w[lp + "self_attn.k_proj.weight"].T).reshape(seq, kv_heads, hd))
        v = (xn @ w[lp + "self_attn.v_proj.weight"].T).reshape(seq, kv_heads, hd)
        rep = n_heads // kv_heads
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)
        scores = np.einsum("thd,shd->hts", q, k) / math.sqrt(float(hd))
        mask = np.triu(np.full((seq, seq), -1e9, dtype=np.float64), k=1)
        scores = scores + mask[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        ctx = np.einsum("hts,shd->thd", probs, v).reshape(seq, n_heads * hd)
        x = x + ctx @ w[lp + "self_attn.o_proj.weight"].T

        xp = _rms(x, w[lp + "post_attention_layernorm.weight"])
        g = xp @ w[lp + "mlp.gate_proj.weight"].T
        u = xp @ w[lp + "mlp.up_proj.weight"].T
        act = (g / (1.0 + np.exp(-g))) * u
        x = x + act @ w[lp + "mlp.down_proj.weight"].T

    x = _rms(x, w["model.norm.weight"])
    return (x @ w["lm_head.weight"].T).astype(np.float32)


def test_stage4_qwen3_mivfp4e_qlora_train_dual_export_and_metal_gpu_parity(tmp_path: Path) -> None:
    """Full closed-loop test: BF16 Qwen3 -> mivfp4e SpinQuant+AWQ -> MLX QLoRA training -> dual export -> Python unrotated equivalence & C++ miv/ Metal GPU parity."""
    ckpt_dir, cfg, orig_weights = _build_qwen3_bf16_ckpt(tmp_path / "qwen3_bf16")

    # 1) Encode to mivfp4e with full SpinQuant R_1 + R_2 + AWQ + FWHT-64 + miv_rotation_basis.safetensors
    miv_dir = tmp_path / "qwen3_mivfp4e"
    mq.quantize_to_mivfp4(
        ckpt_dir,
        miv_dir,
        "test/qwen3-qlora-e2e",
        tier="mivfp4e",
        closed_loop=True,
        calibration_samples=4,
        calibration_seq_len=16,
        spinquant_steps=6,
    )
    assert (miv_dir / "model.miv").is_file()
    assert (miv_dir / "miv_rotation_basis.safetensors").is_file()

    # 2) Train BF16 QLoRA adapters directly on frozen 4.50 bpw .miv planes via Apple Silicon MLX!
    base_seq = [1, 5, 12, 23, 7, 3, 19, 4, 15, 29, 8, 2, 11, 21, 6, 9, 14]
    seq2 = [31, 35, 42, 53, 37, 33, 49, 34, 45, 59, 38, 32, 41, 51, 36, 39, 44]
    seqs = np.asarray([base_seq, seq2], dtype=np.int32)
    native_dir = tmp_path / "lora_native"
    std_dir = tmp_path / "lora_standard_peft"
    rep = train_mivfp4_qlora(
        miv_model=miv_dir,
        sequences=seqs,
        output_dir=native_dir,
        export_standard_dir=std_dir,
        rank=8,
        alpha=16.0,
        steps=55,
        lr=6e-3,
        batch_size=2,
        seed=42,
        export_dtype="BF16",
    )

    # 3) Memory footprint & convergence assertions
    mem = rep["memory_report"]
    assert mem["lora_module_count"] == 14, f"Expected 14 LoRA modules (7 projs x 2 layers), got {mem}"
    assert mem["effective_base_bpw"] < 6.5, f"Base weights were NOT kept compact: {mem}"
    assert mem["trainable_lora_bytes"] > 0
    assert rep["initial_loss"] is not None and rep["final_loss"] is not None
    assert rep["final_loss"] < rep["initial_loss"] * 0.55, (
        f"QLoRA training loss did not decrease cleanly: {rep['initial_loss']} -> {rep['final_loss']}"
    )

    # 4) Verify dual export metadata contract
    nat_cfg = json.loads((native_dir / "adapter_config.json").read_text(encoding="utf-8"))
    std_cfg = json.loads((std_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert nat_cfg["miv_rotation_basis_sha256"] == rep["rotation_basis_sha256"]
    assert len(nat_cfg["miv_rotation_basis_sha256"]) == 64
    assert "miv_rotation_basis_sha256" not in std_cfg

    # 5) Verify Python unrotated BF16 + exported standard PEFT LoRA matches rotated .miv + native LoRA!
    std_tensors = _read_safetensors_f32(std_dir / "adapter_model.safetensors")
    nat_tensors = _read_safetensors_f32(native_dir / "adapter_model.safetensors")
    assert set(std_tensors.keys()) == set(nat_tensors.keys())

    # Exact basis round-trip check: forward-projecting standard adapter reproduces native adapter
    basis = load_rotation_basis(miv_dir / "miv_rotation_basis.safetensors", rep["rotation_basis_sha256"])
    r1 = basis.tensors["spinquant.r1"].astype(np.float64)
    for li in range(2):
        g_in = basis.tensors[f"norm.layer.{li}.input_layernorm"].astype(np.float64)
        a_std = std_tensors[f"base_model.model.model.layers.{li}.self_attn.q_proj.lora_A.weight"].astype(np.float64)
        a_nat = nat_tensors[f"base_model.model.model.layers.{li}.self_attn.q_proj.lora_A.weight"].astype(np.float64)
        a_reproj = (a_std * g_in[None, :]) @ r1
        assert _cos_sim(a_reproj, a_nat) > 0.9995, f"q_proj R1+gamma round-trip mismatch on layer {li}"

        s_awq = basis.tensors[f"awq.layer.{li}.mlp_down"].astype(np.float64)
        a_down_std = std_tensors[f"base_model.model.model.layers.{li}.mlp.down_proj.lora_A.weight"].astype(np.float64)
        a_down_nat = nat_tensors[f"base_model.model.model.layers.{li}.mlp.down_proj.lora_A.weight"].astype(np.float64)
        b_down_std = std_tensors[f"base_model.model.model.layers.{li}.mlp.down_proj.lora_B.weight"].astype(np.float64)
        b_down_nat = nat_tensors[f"base_model.model.model.layers.{li}.mlp.down_proj.lora_B.weight"].astype(np.float64)
        assert _cos_sim(a_down_std * s_awq[None, :], a_down_nat) > 0.9995
        assert _cos_sim(r1.T @ b_down_std, b_down_nat) > 0.9995

    # Compare logit shift on unrotated BF16 model (+ std LoRA) vs quantized .miv (+ native LoRA)
    eval_tokens = [1, 5, 12, 23, 7, 3]
    logits_unrot_base = _qwen3_numpy_forward(orig_weights, cfg, eval_tokens)
    logits_unrot_lora = _qwen3_numpy_forward(
        orig_weights, cfg, eval_tokens, peft_lora=std_tensors, lora_scale=16.0 / 8.0
    )

    m_base, r_base = load_miv_qlora_model(miv_dir, rank=0, alpha=16.0)
    try:
        logits_miv_base = np.array(
            m_base(mx.array([eval_tokens], dtype=mx.int32))[0].astype(mx.float32),
            dtype=np.float32,
        )
    finally:
        r_base.close()

    m_nat, r_nat = load_miv_qlora_model(miv_dir, rank=8, alpha=16.0)
    try:
        for mod in m_nat.qlora_linear_modules():
            if mod.rank > 0:
                pfx = f"base_model.model.{mod.module_name[:-7] if mod.module_name.endswith('.weight') else mod.module_name}"
                mod.lora_a = mx.array(nat_tensors[pfx + ".lora_A.weight"], dtype=mx.bfloat16)
                mod.lora_b = mx.array(nat_tensors[pfx + ".lora_B.weight"], dtype=mx.bfloat16)
        logits_miv_nat = np.array(
            m_nat(mx.array([eval_tokens], dtype=mx.int32))[0].astype(mx.float32),
            dtype=np.float32,
        )
    finally:
        r_nat.close()

    delta_unrot = logits_unrot_lora - logits_unrot_base
    delta_miv = logits_miv_nat - logits_miv_base
    assert float(np.max(np.abs(delta_unrot))) > 0.05
    assert _cos_sim(logits_unrot_lora, logits_miv_nat) > 0.96, (
        f"Unrotated BF16 + std LoRA vs rotated mivfp4e + native LoRA cos too low: "
        f"{_cos_sim(logits_unrot_lora, logits_miv_nat)}"
    )
    assert _cos_sim(delta_unrot, delta_miv) > 0.95, (
        f"LoRA logit delta mismatch between unrotated BF16 and rotated mivfp4e: "
        f"{_cos_sim(delta_unrot, delta_miv)}"
    )

    # 6) C++ `miv/` Metal GPU closed-loop verification: native hot-swap (zero transform) vs standard HF PEFT (basis projected) in BOTH bypass & merge!
    cpp_bin = REPO_ROOT / "build" / "release" / "miv" / "omlx_m5_lora_dual_mode_tests"
    metallib_dir = REPO_ROOT / "build" / "release" / "miv" / "metallib"
    assert cpp_bin.is_file(), f"Missing C++ Metal verifier binary: {cpp_bin}"
    proc = subprocess.run(
        [str(cpp_bin), str(metallib_dir), "--verify-e2e", str(miv_dir), str(native_dir), str(std_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"C++ Metal GPU E2E check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    ok_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("VERIFY_E2E_OK ")]
    assert ok_lines, f"Missing VERIFY_E2E_OK marker in output:\n{proc.stdout}"
    gpu_rep = json.loads(ok_lines[-1][len("VERIFY_E2E_OK ") :])
    assert gpu_rep["min_proj_cos"] > 0.999
    assert gpu_rep["cos_native_vs_std_bypass"] > 0.997
    assert gpu_rep["cos_native_vs_std_merge"] > 0.997
    assert gpu_rep["max_diff_vs_base"] > 0.05


def test_stage4_cli_and_deepseek_mla_moe_qlora_dual_export(tmp_path: Path) -> None:
    """Verify `qlora/train_qlora.py` CLI runs end-to-end on a hybrid Dense+MoE DeepSeek-V3 MLA `mivfp4e` checkpoint and passes C++ Metal GPU verification."""
    from miv.tests.test_deepseek_mla_pack_encode import _build_deepseek_v3_mla_moe_ckpt

    ckpt_dir, cfg = _build_deepseek_v3_mla_moe_ckpt(
        tmp_path / "ds_v3_bf16", q_lora_rank=64, use_fp8=False, seed=202641
    )
    miv_dir = tmp_path / "ds_v3_mivfp4e"
    mq.quantize_to_mivfp4(
        ckpt_dir,
        miv_dir,
        "test/ds-v3-qlora-cli",
        tier="mivfp4e",
        closed_loop=True,
        calibration_samples=4,
        calibration_seq_len=16,
        spinquant_steps=4,
    )

    data_path = tmp_path / "train.jsonl"
    seq1 = [1, 5, 12, 23, 7, 3, 19, 4, 15, 29, 8, 2, 11, 21, 6, 9, 14]
    seq2 = [31, 35, 42, 53, 37, 33, 49, 34, 45, 59, 38, 32, 41, 51, 36, 39, 44]
    data_path.write_text(
        json.dumps({"input_ids": seq1}) + "\n" + json.dumps({"input_ids": seq2}) + "\n",
        encoding="utf-8",
    )

    native_dir = tmp_path / "ds_lora_native"
    std_dir = tmp_path / "ds_lora_std"
    # Target MLA + dense/shared MLP projections compatible with both Decode Matrix Absorption and Prefill
    targets = "q_a_proj,q_b_proj,kv_a_proj_with_mqa,o_proj,gate_proj,up_proj,down_proj"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "qlora" / "train_qlora.py"),
            "--miv-model",
            str(miv_dir),
            "--data",
            str(data_path),
            "--output",
            str(native_dir),
            "--export-standard-output",
            str(std_dir),
            "--rank",
            "4",
            "--alpha",
            "8",
            "--steps",
            "32",
            "--lr",
            "6e-3",
            "--batch-size",
            "2",
            "--seq-len",
            "17",
            "--target-modules",
            targets,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"train_qlora.py CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["memory_report"]["effective_base_bpw"] < 6.5
    assert cli_rep["final_loss"] < cli_rep["initial_loss"] * 0.65

    nat_cfg = json.loads((native_dir / "adapter_config.json").read_text(encoding="utf-8"))
    std_cfg = json.loads((std_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert nat_cfg["miv_rotation_basis_sha256"] == cli_rep["rotation_basis_sha256"]
    assert "miv_rotation_basis_sha256" not in std_cfg

    # Verify the trained DeepSeek-V3 MLA + MoE QLoRA adapter runs identically in native & standard modes on Metal GPU!
    cpp_bin = REPO_ROOT / "build" / "release" / "miv" / "omlx_m5_lora_dual_mode_tests"
    metallib_dir = REPO_ROOT / "build" / "release" / "miv" / "metallib"
    gpu_proc = subprocess.run(
        [str(cpp_bin), str(metallib_dir), "--verify-e2e", str(miv_dir), str(native_dir), str(std_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gpu_proc.returncode == 0, (
        f"DeepSeek MLA C++ Metal GPU E2E failed:\nSTDOUT:\n{gpu_proc.stdout}\nSTDERR:\n{gpu_proc.stderr}"
    )
    ok_lines = [ln for ln in gpu_proc.stdout.splitlines() if ln.startswith("VERIFY_E2E_OK ")]
    assert ok_lines
    gpu_rep = json.loads(ok_lines[-1][len("VERIFY_E2E_OK ") :])
    assert gpu_rep["min_proj_cos"] > 0.999
    assert gpu_rep["cos_native_vs_std_bypass"] > 0.997
    assert gpu_rep["cos_native_vs_std_merge"] > 0.997
