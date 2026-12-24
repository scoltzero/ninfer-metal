"""End-to-end unit tests for MIV.app conversion/packing routing, DFlash2 precision UI, and release tools."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT_ROOT = REPO_ROOT / "miv-app" / "ModelTools" / "Snapshot"
PACKER_DIR = REPO_ROOT / "packer"
ENCODER_DIR = REPO_ROOT / "encoder"
MIV_TOOLS_DIR = REPO_ROOT / "miv" / "tools"

for _p in (str(SNAPSHOT_ROOT), str(PACKER_DIR), str(ENCODER_DIR), str(MIV_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_m5_release  # type: ignore
import m5_artifact as ma  # type: ignore
from omlx.admin.mivfp4_manager import (  # type: ignore
    MIVFP4Manager,
    inspect_model_capability,
)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for c in chunks:
            fh.write(c)


def _bf16_bytes(arr_f32: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    return (u32 >> 16).astype("<u2").tobytes()


def _make_dflash2_checkpoint(dst: Path) -> Path:
    tests_dir = REPO_ROOT / "miv" / "tests"
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))
    import test_dflash2_quantization as df_test  # type: ignore

    df_dir, _ = df_test._make_dflash2_checkpoint(dst, num_layers=2)
    return df_dir


def _make_oq_checkpoint(dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForCausalLM"],
        "hidden_size": 128,
        "num_hidden_layers": 1,
        "quantization": {"bits": 4, "group_size": 64},
    }
    (dst / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    w = np.zeros((128, 16), dtype=np.uint32).tobytes()
    s = _bf16_bytes(np.ones((128, 2), dtype=np.float32))
    b = _bf16_bytes(np.zeros((128, 2), dtype=np.float32))
    _write_safetensors(
        dst / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.weight": ("U32", (128, 16), w),
            "model.layers.0.self_attn.q_proj.scales": ("BF16", (128, 2), s),
            "model.layers.0.self_attn.q_proj.biases": ("BF16", (128, 2), b),
        },
    )
    return dst


def test_dflash2_estimate_and_pack_all_tiers(tmp_path: Path) -> None:
    df_dir = _make_dflash2_checkpoint(tmp_path / "Qwen3.8-Demo-DFlash2")

    cap_before = inspect_model_capability(str(df_dir))
    assert cap_before["is_draft"] is True
    assert cap_before["source_kind"] == "dflash2"
    assert cap_before["status"] == "needs_repack"
    assert cap_before["can_repack"] is True

    mgr = MIVFP4Manager([str(tmp_path)])
    est_bf16 = mgr.estimate(str(df_dir), tier="dflash2_bf16", dflash2_quant="bf16")
    est_q8 = mgr.estimate(str(df_dir), tier="dflash2_q8", dflash2_quant="q8")
    est_m4 = mgr.estimate(str(df_dir), tier="dflash2_mivfp4", dflash2_quant="mivfp4")

    assert est_q8["source_kind"] == "dflash2"
    assert est_q8["recommended_tier"] == "q8"
    assert est_q8["dflash2_quant"] == "q8"
    assert est_m4["output_size_bytes"] < est_q8["output_size_bytes"] < est_bf16["output_size_bytes"]

    for tier in ("q8", "mivfp4", "bf16"):
        async def _run(q: str) -> dict:
            task = await mgr.start_pack_job(
                str(df_dir), target_format="nax_pretile", dflash2_quant=q
            )
            active = mgr._active_tasks.get(task.task_id)
            if active is not None:
                await active
            return task.to_dict()

        result = asyncio.run(_run(tier))
        assert result["status"] == "completed", result.get("error")
        miv_path = df_dir / "model.miv"
        assert miv_path.is_file()
        _, manifest = ma.read_artifact(miv_path, verify_payload=True)
        assert manifest["model"]["source_profile"] == f"dflash2_{tier}"
        formats = {obj["format"] for obj in manifest["objects"]}
        if tier == "q8":
            assert "oq_affine_q8_g64_bf16_v1" in formats
        elif tier == "mivfp4":
            assert "mivfp4_gauss_g64_s16_v1" in formats
        else:
            assert formats == {"direct_bf16_v1"}

        cap_after = inspect_model_capability(str(df_dir))
        assert cap_after["status"] == "ready"
        assert cap_after["source_kind"] == "dflash2"
        assert tier.upper() in cap_after["format_label"]
        assert cap_after["can_repack"] is True


def test_oq_blocks_secondary_quantization(tmp_path: Path) -> None:
    oq_dir = _make_oq_checkpoint(tmp_path / "Qwen3.8-Demo-oQ4e")
    mgr = MIVFP4Manager([str(tmp_path)])

    async def _attempt() -> None:
        await mgr.start_job(str(oq_dir), tier="mivfp4e", closed_loop=True)

    with pytest.raises(ValueError):
        asyncio.run(_attempt())


def test_release_bundles_canonical_packer_and_encoder_standalone(tmp_path: Path) -> None:
    artifact_src = build_m5_release.resolve_shipped_tool_source("m5_artifact.py")
    quantize_src = build_m5_release.resolve_shipped_tool_source("m5_mivfp4_quantize.py")

    assert artifact_src == (REPO_ROOT / "packer" / "m5_artifact.py")
    assert quantize_src == (REPO_ROOT / "encoder" / "m5_mivfp4_quantize.py")
    scheduler_src = build_m5_release.resolve_shipped_tool_source("m5_host_scheduler.py")
    assert scheduler_src == (REPO_ROOT / "packer" / "m5_host_scheduler.py")
    assert "m5_host_scheduler.py" in build_m5_release.SHIPPED_TOOLS
    assert "m5_artifact.py" in build_m5_release.SHIPPED_TOOLS
    assert "m5_mivfp4_quantize.py" in build_m5_release.SHIPPED_TOOLS
    assert "m5_mivfp4_metal.py" in build_m5_release.SHIPPED_TOOLS
    assert build_m5_release.resolve_shipped_tool_source("m5_mivfp4_metal.py") == ENCODER_DIR / "m5_mivfp4_metal.py"
    assert "qwen4_exp_hc_qsa_ple_moe" in build_m5_release.PROVIDER_SUPPORTED_TOPOLOGIES
    assert "qwen4_exp_hc_qsa_moe" in build_m5_release.PROVIDER_SUPPORTED_TOPOLOGIES
    assert build_m5_release.PROVIDER_CONVERTER["encoder_entrypoint"] == "tools/m5_mivfp4_quantize.py"
    assert build_m5_release.PROVIDER_CONVERTER["default_dflash2_quant"] == "q8"
    assert set(build_m5_release.PROVIDER_CONVERTER["supported_dflash2_quant_modes"]) == {
        "q8",
        "mivfp4",
        "bf16",
    }

    # Verify shipped tools copied side-by-side into an isolated tools/ dir import cleanly with zero repo references
    iso_tools = tmp_path / "tools"
    iso_tools.mkdir()
    shutil.copy2(scheduler_src, iso_tools / "m5_host_scheduler.py")
    shutil.copy2(artifact_src, iso_tools / "m5_artifact.py")
    shutil.copy2(quantize_src, iso_tools / "m5_mivfp4_quantize.py")

    spec = importlib.util.spec_from_file_location(
        "iso_m5_mivfp4_quantize", iso_tools / "m5_mivfp4_quantize.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        assert hasattr(mod, "rotate_companion_dflash2_checkpoint")
        assert hasattr(mod.ma, "write_dflash2_artifact")
    finally:
        sys.modules.pop(spec.name, None)


def test_deepseek_v41_mivt25e_release_and_ui_routing():
    assert "deepseek_v41_ced_moe384_engram_v1" in build_m5_release.PROVIDER_SUPPORTED_TOPOLOGIES
    assert "deepseek_v41" in build_m5_release.PROVIDER_SUPPORTED_MODEL_TYPES
    assert "mivt25e" in build_m5_release.PROVIDER_CONVERTER["supported_quant_modes"]
    assert build_m5_release.PROVIDER_CONVERTER["mivt_encoder_entrypoint"] == "tools/m5_mivt_quantize.py"
    assert "m5_mivt_quantize.py" in build_m5_release.SHIPPED_TOOLS
    assert "m5_mivt_metal.py" in build_m5_release.SHIPPED_TOOLS
    assert build_m5_release.resolve_shipped_tool_source("m5_mivt_quantize.py") == ENCODER_DIR / "m5_mivt_quantize.py"

    import m5_mivt_quantize as _mvt  # type: ignore
    import omlx.admin.mivfp4_manager as _mivfp4_manager  # type: ignore

    assert _mivfp4_manager._is_deepseek_v41_config({"model_type": "deepseek_v41"}) is True
    assert _mivfp4_manager._is_deepseek_v41_config({"model_type": "qwen3_5"}) is False
    assert _mivfp4_manager._normalize_engram_format("q6") == "q6"
    assert _mivfp4_manager._normalize_engram_format("bad") == "fp8"
    assert callable(_mvt.estimate_mivt_job)
    assert issubclass(_mvt.MivtCancelledError, RuntimeError)

