"""Stage 1 Acceptance Suite for DeepSeek-V4.1-Flash (.miv v2 MIVT, Engram, Inspect-Source, C++ Parity)."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKER_DIR = REPO_ROOT / "packer"
if str(PACKER_DIR) not in sys.path:
    sys.path.insert(0, str(PACKER_DIR))

import m5_artifact  # noqa: E402


def _bf16_bytes(values: np.ndarray) -> bytes:
    arr = np.asarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    lsb = (bits >> 16) & 1
    rounded = bits + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype("<u2").tobytes()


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
    (model_dir / "REVISION").write_text("rev-dsv41-stage1\n", encoding="utf-8")
    return model_dir


def _find_cpp_inspector() -> Path | None:
    env_bin = os.environ.get("OMLX_M5_INSPECT_ARTIFACT")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for cand in (
        REPO_ROOT / "build" / "stage1" / "miv" / "omlx_m5_inspect_artifact",
        REPO_ROOT / "build" / "release" / "miv" / "omlx_m5_inspect_artifact",
    ):
        if cand.is_file():
            return cand
    return None


def test_deepseek_v41_tiny_inspect_source_and_latency(tmp_path: Path) -> None:
    """Official-layout tiny DeepSeek-V4.1 checkpoint passes inspect_source_checkpoint with zero unclassified/missing."""
    h = 128
    inter = 128
    vocab = 256
    q_heads = 4
    kv_heads = 1
    head_dim = 64
    q_lora = 64
    o_lora = 64
    o_groups = 2
    experts = 4

    def _fp8_pair(rows: int, cols: int) -> tuple[tuple[str, list[int], bytes], tuple[str, list[int], bytes]]:
        w = np.full((rows, cols), 0x38, dtype=np.uint8).tobytes()
        s = np.full((rows // 32, cols // 32), 127, dtype=np.uint8).tobytes()
        return ("F8_E4M3", [rows, cols], w), ("F8_E8M0", [rows // 32, cols // 32], s)

    def _fp4_pair(rows: int, cols: int) -> tuple[tuple[str, list[int], bytes], tuple[str, list[int], bytes]]:
        w = np.full((rows, cols // 2), 0x22, dtype=np.uint8).tobytes()
        s = np.full((rows, cols // 32), 127, dtype=np.uint8).tobytes()
        return ("I8", [rows, cols // 2], w), ("F8_E8M0", [rows, cols // 32], s)

    def _bf16(shape: list[int], val: float = 1.0) -> tuple[str, list[int], bytes]:
        return ("BF16", shape, _bf16_bytes(np.full(shape, val, dtype=np.float32)))

    def _f32(shape: list[int], val: float = 0.0) -> tuple[str, list[int], bytes]:
        return ("F32", shape, np.full(shape, val, dtype="<f4").tobytes())

    def _add_fp8(tensors: dict[str, tuple[str, list[int], bytes]], mod: str, r: int, c: int) -> None:
        wt, sc = _fp8_pair(r, c)
        tensors[f"{mod}.weight"] = wt
        tensors[f"{mod}.scale"] = sc

    def _add_fp4(tensors: dict[str, tuple[str, list[int], bytes]], mod: str, r: int, c: int) -> None:
        wt, sc = _fp4_pair(r, c)
        tensors[f"{mod}.weight"] = wt
        tensors[f"{mod}.scale"] = sc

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
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "qk_rope_head_dim": 16,
            "q_lora_rank": q_lora,
            "o_lora_rank": o_lora,
            "o_groups": o_groups,
            "n_routed_experts": experts,
            "num_experts_per_tok": 2,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "compress_ratios": [2, 1, 2],
            "compress_rope_theta": 10000.0,
            "kv_source_layer_ids": [0, 1],
            "index_source_layer_ids": [1],
            "index_n_heads": 4,
            "index_head_dim": 32,
            "index_topk": 64,
            "engram_layer_ids": [1],
            "engram_num_embeddings": [512],
            "num_nextn_predict_layers": 1,
            "max_position_embeddings": 32768,
            "rope_theta": 1000000.0,
        },
        "vision_config": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "patch_size": 14,
            "downsample_ratio": 3,
            "max_image_tokens": 64,
            "out_hidden_size": h,
        },
        "image_token_id": 250,
        "vision_start_token_id": 251,
        "vision_end_token_id": 252,
    }

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    tensors["embed.weight"] = _bf16([vocab, h], 0.5)
    tensors["norm.weight"] = _bf16([h], 1.0)
    _add_fp8(tensors, "head", vocab, h)

    for l_idx in range(2):
        lp = f"layers.{l_idx}."
        tensors[lp + "attn_norm.weight"] = _bf16([h])
        tensors[lp + "ffn_norm.weight"] = _bf16([h])
        for site in ("attn", "ffn"):
            tensors[lp + f"hc_{site}_base"] = _f32([24])
            tensors[lp + f"hc_{site}_fn"] = _f32([24, h * 4])
            tensors[lp + f"hc_{site}_scale"] = _f32([3], 1.0)
        _add_fp8(tensors, lp + "attn.wq_a", q_lora, h)
        _add_fp8(tensors, lp + "attn.wq_b", q_heads * head_dim, q_lora)
        _add_fp8(tensors, lp + "attn.wkv", head_dim, h)
        _add_fp8(tensors, lp + "attn.wo_a", o_lora, q_heads * head_dim)
        _add_fp8(tensors, lp + "attn.wo_b", h, o_lora)
        tensors[lp + "attn.q_norm.weight"] = _bf16([q_lora])
        tensors[lp + "attn.kv_norm.weight"] = _bf16([head_dim])
        tensors[lp + "attn.attn_sink"] = _f32([q_heads])

        # Layer 0 has compress_ratio=2 -> wgate present; layer 1 has compress_ratio=1 -> NO wgate
        tensors[lp + "attn.compressor.norm.weight"] = _bf16([head_dim])
        _add_fp8(tensors, lp + "attn.compressor.wkv", head_dim, head_dim)
        if l_idx == 0:
            _add_fp8(tensors, lp + "attn.compressor.wgate", 64, head_dim)

        if l_idx == 1:
            _add_fp8(tensors, lp + "attn.indexer.weights_proj", 32, h)
            _add_fp8(tensors, lp + "attn.indexer.wq_b", 128, 64)
            # Engram layer 1
            _add_fp4(tensors, lp + "engram.embed", 512, 256)
            # Override embed to F8_E4M3 per official 1214 Engram schema (256-dim)
            w_eng = np.full((512, 256), 0x38, dtype=np.uint8).tobytes()
            s_eng = np.full((512, 8), 127, dtype=np.uint8).tobytes()
            tensors[lp + "engram.embed.weight"] = ("F8_E4M3", [512, 256], w_eng)
            tensors[lp + "engram.embed.scale"] = ("F8_E8M0", [512, 8], s_eng)
            _add_fp8(tensors, lp + "engram.wkv", 256, h)
            tensors[lp + "engram.q_weight"] = _bf16([h, h])
            tensors[lp + "engram.k_weight"] = _bf16([256, h])

        tensors[lp + "ffn.gate.weight"] = _bf16([experts, h])
        tensors[lp + "ffn.gate.bias"] = _f32([experts])
        tensors[lp + "ffn.gate.bias_vl"] = _f32([experts])
        for s_proj, r_dim, c_dim in (("w1", inter, h), ("w2", h, inter), ("w3", inter, h)):
            _add_fp8(tensors, lp + f"ffn.shared_experts.{s_proj}", r_dim, c_dim)
            for eid in range(experts):
                _add_fp4(tensors, lp + f"ffn.experts.{eid}.{s_proj}", r_dim, c_dim)

    # Vision + Aligner + image markers (non-text) + DSpark MTP
    tensors["vision.blocks.0.attn.wqkv.weight"] = _bf16([192, 64])
    tensors["vision.blocks.0.attn.wqkv.bias"] = _bf16([192])
    tensors["aligner.w1.weight"] = _bf16([h, 128])
    tensors["aligner.w1.bias"] = _bf16([h])
    tensors["image_start"] = _bf16([h])
    tensors["image_end"] = _bf16([h])
    tensors["image_newline"] = _bf16([h])
    _add_fp8(tensors, "mtp.0.main_proj", h, h * 2)
    tensors["mtp.0.confidence_head.proj.weight"] = _bf16([1, h])
    for eid in range(experts):
        _add_fp4(tensors, f"mtp.0.ffn.experts.{eid}.w1", inter, h)

    ckpt_dir = _write_safetensors_checkpoint(tmp_path / "dsv41_tiny", config, tensors)
    _ = m5_artifact.inspect_source_checkpoint(ckpt_dir, strip_non_text=True)  # warm-up
    t0 = time.perf_counter()
    rep = m5_artifact.inspect_source_checkpoint(ckpt_dir, strip_non_text=True)
    warm_ms = (time.perf_counter() - t0) * 1000.0

    assert rep["eligible"] is True, rep
    assert rep["topology"] == "deepseek_v41_ced_moe384_engram_v1"
    assert rep["detected_profile"] == "deepseek_v41_fp8_fp4_mixed"
    assert rep["source_plan"]["unclassified_tensors"] == []
    assert rep["source_plan"]["missing_required_slots"] == []
    assert warm_ms < 50.0, f"inspect_source_checkpoint warm took {warm_ms:.2f} ms"

    entries = {e["name"]: e for e in rep["repack_plan"]["entries"]}
    assert entries["layers.0.ffn.experts.w1"]["format"] == "mivt_syav_t2p5_v1"
    assert entries["layers.0.ffn.experts.w1"]["layout"] == "mivt_expert_tile16_q4_v1"
    assert entries["mtp.0.ffn.experts.w1"]["format"] == "mivt_syav_t3_v1"
    assert entries["mtp.0.ffn.experts.w1"]["category"] == "companion_mtp"
    assert entries["layers.1.engram.embed"]["format"] == "engram_fp8_e4m3_ue8m0_row_v1"
    assert entries["layers.1.engram.embed"]["layout"] == "engram_row_interleaved_v1"
    assert "image_start" in rep["skipped_tensors"]
    assert "vision.blocks.0.attn.wqkv.weight" in rep["skipped_tensors"]


def _build_mivt_and_engram_v2_artifact(out_path: Path) -> tuple[dict[str, np.ndarray], Path]:
    rng = np.random.default_rng(20261214)

    def _f16_rscale(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        vals = rng.choice(np.array([0.5, 0.75, 1.0, 1.5], dtype=np.float32), size=shape).astype("<f2")
        return vals, vals.astype(np.float32)

    mivt_specs = [
        ("mivt_t2_2d", "mivt_syav_t2_v1", "mivt_tile16_q4_v1", "none", (19, 128), 16),
        ("mivt_t2p5_3d", "mivt_syav_t2p5_v1", "mivt_expert_tile16_q4_v1", "rht64", (3, 19, 128), 20),
        ("mivt_t3_2d", "mivt_syav_t3_v1", "mivt_tile16_q4_v1", "rht256", (32, 256), 24),
    ]
    raw_objects: list[dict[str, Any]] = []
    expected_rows: dict[str, np.ndarray] = {}

    for name, fmt, lay, xform, shp, w_words in mivt_specs:
        e_cnt = shp[0] if len(shp) == 3 else 1
        n_dim = shp[-2]
        k_dim = shp[-1]
        pn = m5_artifact.align_up(n_dim, 16)
        nt = pn // 16
        kt = k_dim // 16
        words = rng.integers(0, 1 << 32, size=(e_cnt, nt, kt, w_words), dtype=np.uint32)
        rscale_f16, rscale_f32 = _f16_rscale((e_cnt, pn))
        isign = rng.integers(0, 256, size=(e_cnt, k_dim // 8), dtype=np.uint8)
        osign = rng.integers(0, 256, size=(e_cnt, pn // 8), dtype=np.uint8)
        planes = m5_artifact.pack_mivt_planes(words, rscale_f16, isign, osign, shp, k_dim, fmt)

        # Compute independent logical reference
        ks, _, unit = m5_artifact._MIVT_FORMATS[fmt]
        ref = np.zeros((e_cnt, n_dim, k_dim), dtype=np.float32)
        rht_b = 256 if xform == "rht256" else (64 if xform == "rht64" else 0)
        for e in range(e_cnt):
            for tn in range(nt):
                panel = np.zeros((16, k_dim), dtype=np.float32)
                for tk in range(kt):
                    u8_tile = m5_artifact.decode_syav_tile_u8(words[e, tn, tk], fmt)
                    rsc = rscale_f32[e, tn * 16 : (tn + 1) * 16, None]
                    panel[:, tk * 16 : (tk + 1) * 16] = (
                        rsc * np.float32(unit) * (u8_tile.astype(np.float32) - m5_artifact._MIVT_SYAV_CENTRE)
                    )
                if rht_b > 0:
                    panel = m5_artifact.fwht_f32_inplace(panel.copy(), rht_b)
                    panel = m5_artifact.fwht_f32_inplace(panel.T.copy(), 16).T
                    is_bits = np.unpackbits(isign[e], bitorder="little")[:k_dim]
                    os_bits = np.unpackbits(osign[e], bitorder="little")[tn * 16 : (tn + 1) * 16]
                    is_vec = np.where(is_bits != 0, -1.0, 1.0).astype(np.float32)
                    os_vec = np.where(os_bits != 0, -1.0, 1.0).astype(np.float32)
                    panel = panel * os_vec[:, None] * is_vec[None, :]
                valid_r = min(16, n_dim - tn * 16)
                ref[e, tn * 16 : tn * 16 + valid_r, :] = panel[:valid_r, :]
        expected_rows[name] = ref.reshape(-1, k_dim)
        raw_objects.append(
            {
                "name": name,
                "format": fmt,
                "layout": lay,
                "input_transform": xform,
                "shape": list(shp),
                "padded_k": k_dim,
                "planes": [(k, bytes(v.tobytes())) for k, v in planes],
            }
        )

    # Engram FP8 + UE8M0 & Engram Q6 G64
    w_fp8 = rng.integers(0, 240, size=(8, 256), dtype=np.uint8)
    w_fp8[(w_fp8 & 0x7F) == 0x7F] ^= 0x01
    s_fp8 = rng.integers(123, 130, size=(8, 8), dtype=np.uint8)
    eng_fp8_bytes = m5_artifact.pack_engram_fp8_row_interleaved(w_fp8, s_fp8)
    expected_rows["layers.1.engram.embed"] = m5_artifact.decode_engram_row_interleaved_f32(
        eng_fp8_bytes, 256, "engram_fp8_e4m3_ue8m0_row_v1"
    )
    raw_objects.append(
        {
            "name": "layers.1.engram.embed",
            "format": "engram_fp8_e4m3_ue8m0_row_v1",
            "layout": "engram_row_interleaved_v1",
            "input_transform": "none",
            "shape": [8, 256],
            "padded_k": 256,
            "planes": [("data", bytes(eng_fp8_bytes.tobytes()))],
        }
    )

    q6_codes = rng.integers(0, 64, size=(8, 256), dtype=np.uint8)
    q6_sc_bf = np.frombuffer(
        _bf16_bytes(rng.uniform(0.01, 0.05, size=(8, 4)).astype(np.float32)), dtype="<u2"
    ).reshape(8, 4)
    q6_bi_bf = np.frombuffer(
        _bf16_bytes(rng.uniform(-0.5, 0.5, size=(8, 4)).astype(np.float32)), dtype="<u2"
    ).reshape(8, 4)
    eng_q6_bytes = m5_artifact.pack_engram_q6_row_interleaved(q6_codes, q6_sc_bf, q6_bi_bf)
    expected_rows["layers.14.engram.embed"] = m5_artifact.decode_engram_row_interleaved_f32(
        eng_q6_bytes, 256, "engram_affine_q6_g64_row_v1"
    )
    raw_objects.append(
        {
            "name": "layers.14.engram.embed",
            "format": "engram_affine_q6_g64_row_v1",
            "layout": "engram_row_interleaved_v1",
            "input_transform": "none",
            "shape": [8, 256],
            "padded_k": 256,
            "planes": [("data", bytes(eng_q6_bytes.tobytes()))],
        }
    )

    payload = bytearray()

    def _align(al: int) -> None:
        rem = len(payload) % al
        if rem:
            payload.extend(b"\x00" * (al - rem))

    manifest_objs: list[dict[str, Any]] = []
    for oid, obj in enumerate(raw_objects):
        _align(256)
        o_off = len(payload)
        planes_meta = []
        for pkind, pbytes in obj["planes"]:
            _align(256)
            p_off = len(payload)
            payload.extend(pbytes)
            planes_meta.append(
                {
                    "alignment": 256,
                    "bytes": len(pbytes),
                    "crc32": f"{(zlib.crc32(pbytes) & 0xFFFFFFFF):08x}",
                    "kind": pkind,
                    "offset": p_off,
                    "sha256": hashlib.sha256(pbytes).hexdigest(),
                }
            )
        o_bytes = len(payload) - o_off
        o_slice = bytes(payload[o_off : o_off + o_bytes])
        manifest_objs.append(
            {
                "format": obj["format"],
                "id": oid,
                "input_transform": obj["input_transform"],
                "layout": obj["layout"],
                "name": obj["name"],
                "object_bytes": o_bytes,
                "object_offset": o_off,
                "object_sha256": hashlib.sha256(o_slice).hexdigest(),
                "padded_k": obj["padded_k"],
                "planes": planes_meta,
                "shape": obj["shape"],
                "source_tensors": [obj["name"]],
            }
        )

    bindings = [
        {
            "activation_policy": "A16Only",
            "format": obj["format"],
            "in_features": int(obj["shape"][-1]),
            "leading_shape": list(obj["shape"][:-2]),
            "name": obj["name"],
            "object_id": obj["id"],
            "out_features": int(obj["shape"][-2]),
            "use": (
                "deepseek_engram_embed"
                if "engram" in obj["name"]
                else ("moe_expert_gate" if len(obj["shape"]) == 3 else "linear")
            ),
        }
        for obj in manifest_objs
    ]
    flags, features = m5_artifact._compute_v2_flags_and_features(manifest_objs)
    manifest = {
        "bindings": bindings,
        "container_version": 2,
        "format_features": features,
        "model": {
            "source_profile": "deepseek_v41_fp8_fp4_mixed",
            "source_repo": "test/stage1-mivt",
            "source_revision": "v2",
        },
        "objects": manifest_objs,
        "payload_bytes": len(payload),
        "schema": m5_artifact.SCHEMA_V2,
        "views": [],
    }
    m_bytes = m5_artifact.canonical_json(manifest)
    p_off = m5_artifact.align_up(m5_artifact.HEADER_BYTES + len(m_bytes), m5_artifact.PAYLOAD_ALIGNMENT)
    header_prefix = struct.pack(
        "<8sIIQQQQII",
        m5_artifact.MAGIC,
        2,
        m5_artifact.HEADER_BYTES,
        m5_artifact.HEADER_BYTES,
        len(m_bytes),
        p_off,
        len(payload),
        len(manifest_objs),
        zlib.crc32(m_bytes) & 0xFFFFFFFF,
    )
    header_crc = zlib.crc32(header_prefix) & 0xFFFFFFFF
    header = header_prefix + struct.pack("<II", header_crc, flags)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(header)
        fh.write(m_bytes)
        fh.write(b"\x00" * (p_off - m5_artifact.HEADER_BYTES - len(m_bytes)))
        fh.write(payload)
    return expected_rows, out_path


def test_mivt_and_engram_python_cpp_cross_parity(tmp_path: Path) -> None:
    """Verify .miv v2 MIVT (t2/t2p5/t3) + Engram (FP8/Q6) roundtrip and C++ inspector parity."""
    miv_path = tmp_path / "stage1_mivt_engram.miv"
    expected_rows, miv_path = _build_mivt_and_engram_v2_artifact(miv_path)

    summary, manifest = m5_artifact.read_artifact(miv_path, verify_payload=True)
    assert summary["container_version"] == 2
    assert (summary["container_flags"] & m5_artifact.FLAG_MIVT_TRELLIS) != 0
    assert (summary["container_flags"] & m5_artifact.FLAG_ENGRAM_ROW_INTERLEAVED) != 0

    for obj_name, ref_mat in expected_rows.items():
        row_idx = ref_mat.shape[0] - 1
        dec_py = m5_artifact.decode_artifact_row(
            miv_path, manifest, obj_name, row_idx, 0, ref_mat.shape[1]
        )
        tol = 1e-5 if obj_name in ("mivt_t2p5_3d", "mivt_t3_2d") else 0.0
        np.testing.assert_allclose(dec_py, ref_mat[row_idx], rtol=0.0, atol=tol)

    inspector = _find_cpp_inspector()
    assert inspector is not None, (
        "omlx_m5_inspect_artifact binary not found; pass OMLX_M5_INSPECT_ARTIFACT"
    )
    for obj_name, ref_mat in expected_rows.items():
        row_idx = ref_mat.shape[0] - 1
        k_dim = ref_mat.shape[1]
        res = subprocess.run(
            [
                str(inspector),
                str(miv_path),
                "--verify-payload",
                "--sample-object",
                obj_name,
                "--sample-row",
                str(row_idx),
                "--sample-start",
                "0",
                "--sample-count",
                str(k_dim),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        parsed = json.loads(res.stdout)
        assert parsed["payload_verified"] is True
        cpp_vals = np.array(parsed["sample"]["values"], dtype=np.float32)
        tol = 1e-5 if obj_name in ("mivt_t2p5_3d", "mivt_t3_2d") else 0.0
        np.testing.assert_allclose(cpp_vals, ref_mat[row_idx], rtol=0.0, atol=tol)


def test_component_classification_and_weight_uses() -> None:
    assert m5_artifact.classify_component_name("layers.1.engram.embed") == "ple_ngram"
    assert m5_artifact.classify_component_name("layers.1.engram.wkv") == "text"
    assert m5_artifact.classify_component_name("vision.blocks.0.attn.wqkv.weight") == "vision"
    assert m5_artifact.classify_component_name("aligner.w1.weight") == "vision"
    assert m5_artifact.classify_component_name("image_start") == "vision"
    assert m5_artifact.classify_component_name("mtp.0.ffn.experts.w1") == "mtp"

    assert m5_artifact.infer_weight_use("layers.1.engram.embed") == "deepseek_engram_embed"
    assert m5_artifact.infer_weight_use("layers.0.ffn.experts.w1") == "moe_expert_gate"
    assert m5_artifact.infer_weight_use("layers.0.ffn.shared_experts.w2") == "moe_shared_expert_down"
    assert m5_artifact.infer_weight_use("layers.0.attn.wo_a") == "deepseek_o_a"
    assert m5_artifact.infer_weight_use("layers.0.attn.compressor.wkv") == "deepseek_compressor"
    assert m5_artifact.infer_weight_use("layers.2.attn.indexer.wq_b") == "deepseek_indexer"
    assert m5_artifact.infer_weight_use("embed") == "embedding"
    assert m5_artifact.infer_weight_use("head") == "lm_head"


def test_oq_requant_forbidden_guardrail(tmp_path: Path) -> None:
    """Preserve M1 invariant: lossy oQ4e -> 4-bit requantization stays blocked with [oq_requant_forbidden]."""
    src_miv = tmp_path / "oq4.miv"
    w_arr = np.zeros((16, 128), dtype=np.float32)
    packed_u32 = np.zeros((16, 16), dtype="<u4")
    scales_u16 = np.full((16, 2), 0x3F80, dtype="<u2")
    biases_u16 = np.zeros((16, 2), dtype="<u2")
    payload = packed_u32.tobytes() + scales_u16.tobytes() + biases_u16.tobytes()
    _ = w_arr  # keep intent explicit

    # Write minimal valid v2 oq_affine_q4_g64_bf16_v1 artifact via write_artifact synthetic checkpoint
    q_weights = np.zeros((16, 16), dtype="<u4").tobytes()
    q_scales = np.full((16, 2), 0x3F80, dtype="<u2").tobytes()
    q_biases = np.zeros((16, 2), dtype="<u2").tobytes()
    _ = payload
    ckpt = _write_safetensors_checkpoint(
        tmp_path / "oq_ckpt",
        {
            "model_type": "qwen3",
            "quantization": {"bits": 4, "group_size": 64},
        },
        {
            "model.layers.0.mlp.down_proj.weight": ("U32", [16, 16], q_weights),
            "model.layers.0.mlp.down_proj.scales": ("BF16", [16, 2], q_scales),
            "model.layers.0.mlp.down_proj.biases": ("BF16", [16, 2], q_biases),
        },
    )
    src = m5_artifact.SafeTensorSource(ckpt)
    m5_artifact.write_artifact(src, src_miv, "test/oq4", profile="oq_affine", artifact_version=2, nax_pretile=True)
    with pytest.raises(ValueError, match="oq_requant_forbidden"):
        m5_artifact.transcode_to_mivfp4(src_miv, tmp_path / "blocked.miv", "test/oq4")
