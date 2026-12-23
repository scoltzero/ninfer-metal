"""Targeted P1 regression tests for TOOL-1, TOOL-2, TOOL-4, and TOOL-5."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MIV_TOOLS = REPO_ROOT / "miv" / "tools"
if str(MIV_TOOLS) not in sys.path:
    sys.path.insert(0, str(MIV_TOOLS))

import download_b0_models
import build_m5_release
import m5_artifact
import m5_env
import m5_ultra_tuning

MIV_TESTS = REPO_ROOT / "miv" / "tests"
if str(MIV_TESTS) not in sys.path:
    sys.path.insert(0, str(MIV_TESTS))

import d1_quantization_parity


def _bf16_bytes(values: np.ndarray) -> bytes:
    arr = np.asarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    lsb = (bits >> 16) & 1
    rounded = bits + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype("<u2").tobytes()


def _pack_codes(codes: np.ndarray, bits: int) -> bytes:
    rows, k = codes.shape
    bit_mat = ((codes[:, :, None] >> np.arange(bits, dtype=np.uint8)) & 1).reshape(
        rows, k * bits
    )
    packed = np.packbits(bit_mat, axis=1, bitorder="little")
    return np.ascontiguousarray(packed).tobytes()


def _write_safetensors(
    path: Path, tensors: dict[str, tuple[str, list[int], bytes]]
) -> int:
    header: dict[str, dict] = {}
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
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for name in sorted(tensors):
            handle.write(tensors[name][2])
    return path.stat().st_size


def _write_checkpoint(
    model_dir: Path,
    *,
    revision: str,
    config: dict,
    tensors: dict[str, tuple[str, list[int], bytes]],
    with_index: bool = True,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    shard = "model.safetensors"
    size = _write_safetensors(model_dir / shard, tensors)
    (model_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if with_index:
        index = {
            "metadata": {"total_size": size},
            "weight_map": {name: shard for name in sorted(tensors)},
        }
        (model_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    (model_dir / "REVISION").write_text(revision + "\n", encoding="utf-8")
    return model_dir


def _header_manifest_crc(path: Path) -> str:
    with path.open("rb") as handle:
        header = handle.read(m5_artifact.HEADER_BYTES)
    manifest_crc = m5_artifact.HEADER_STRUCT.unpack(header)[8]
    return f"{manifest_crc:08x}"


def _make_oq_checkpoint(model_dir: Path, *, include_mtp: bool = False) -> Path:
    rng = np.random.default_rng(7)
    n, k = 16, 512
    q4_codes = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    q6_codes = rng.integers(0, 64, size=(n, k), dtype=np.uint8)
    scales_g64 = np.full((n, k // 64), 0.25, dtype=np.float32)
    biases_g64 = np.full((n, k // 64), -0.5, dtype=np.float32)
    scales_g128 = np.full((n, k // 128), 0.125, dtype=np.float32)
    biases_g128 = np.full((n, k // 128), -1.0, dtype=np.float32)

    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.layers.0.self_attn.q_proj.weight": (
            "U32",
            [n, k * 4 // 32],
            _pack_codes(q4_codes, 4),
        ),
        "model.layers.0.self_attn.q_proj.scales": (
            "BF16",
            [n, k // 64],
            _bf16_bytes(scales_g64),
        ),
        "model.layers.0.self_attn.q_proj.biases": (
            "BF16",
            [n, k // 64],
            _bf16_bytes(biases_g64),
        ),
        "model.layers.0.mlp.down_proj.weight": (
            "U32",
            [n, k * 6 // 32],
            _pack_codes(q6_codes, 6),
        ),
        "model.layers.0.mlp.down_proj.scales": (
            "BF16",
            [n, k // 128],
            _bf16_bytes(scales_g128),
        ),
        "model.layers.0.mlp.down_proj.biases": (
            "BF16",
            [n, k // 128],
            _bf16_bytes(biases_g128),
        ),
        "model.norm.weight": ("BF16", [k], _bf16_bytes(np.ones(k, dtype=np.float32))),
    }
    quant_cfg: dict = {
        "bits": 4,
        "group_size": 64,
        "mode": "affine",
        "model.layers.0.mlp.down_proj": {
            "bits": 6,
            "group_size": 128,
            "mode": "affine",
        },
    }
    if include_mtp:
        mtp_codes = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
        tensors["mtp.fc.weight"] = (
            "U32",
            [n, k * 4 // 32],
            _pack_codes(mtp_codes, 4),
        )
        tensors["mtp.fc.scales"] = (
            "BF16",
            [n, k // 64],
            _bf16_bytes(scales_g64),
        )
        tensors["mtp.fc.biases"] = (
            "BF16",
            [n, k // 64],
            _bf16_bytes(biases_g64),
        )
    return _write_checkpoint(
        model_dir,
        revision="rev-oq-test-001",
        config={"model_type": "qwen3_8", "quantization": quant_cfg},
        tensors=tensors,
    )


def _make_bf16_checkpoint(model_dir: Path) -> Path:
    rng = np.random.default_rng(13)
    n, k = 16, 512
    w_q = rng.normal(0.0, 0.25, size=(n, k)).astype(np.float32)
    w_down = rng.normal(0.0, 0.25, size=(n, k)).astype(np.float32)
    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.layers.0.self_attn.q_proj.weight": ("BF16", [n, k], _bf16_bytes(w_q)),
        "model.layers.0.mlp.down_proj.weight": ("BF16", [n, k], _bf16_bytes(w_down)),
        "model.norm.weight": ("BF16", [k], _bf16_bytes(np.ones(k, dtype=np.float32))),
    }
    return _write_checkpoint(
        model_dir,
        revision="rev-bf16-test-002",
        config={"model_type": "qwen3_8", "hidden_size": k},
        tensors=tensors,
    )


def _make_mxfp4_checkpoint(model_dir: Path) -> Path:
    rng = np.random.default_rng(23)
    n, k = 16, 512
    codes = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    packed_nibs = (codes[:, 0::2] & 0xF) | ((codes[:, 1::2] & 0xF) << 4)
    scales = np.full((n, k // 32), 127, dtype=np.uint8)
    q8_codes = rng.integers(0, 256, size=(4, 128), dtype=np.uint8)
    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.layers.0.self_attn.q_proj.weight": (
            "U32",
            [n, k // 8],
            np.ascontiguousarray(packed_nibs).tobytes(),
        ),
        "model.layers.0.self_attn.q_proj.scales": (
            "U8",
            [n, k // 32],
            scales.tobytes(),
        ),
        "model.layers.0.mlp.gate.weight": (
            "U32",
            [4, 128 * 8 // 32],
            _pack_codes(q8_codes, 8),
        ),
        "model.layers.0.mlp.gate.scales": (
            "BF16",
            [4, 2],
            _bf16_bytes(np.full((4, 2), 0.0625, dtype=np.float32)),
        ),
        "model.layers.0.mlp.gate.biases": (
            "BF16",
            [4, 2],
            _bf16_bytes(np.full((4, 2), -1.0, dtype=np.float32)),
        ),
    }
    return _write_checkpoint(
        model_dir,
        revision="rev-mx-test-003",
        config={
            "model_type": "qwen3_6_moe",
            "quantization": {
                "bits": 4,
                "group_size": 32,
                "mode": "mxfp4",
                "model.layers.0.mlp.gate": {"bits": 8, "group_size": 64},
            },
        },
        tensors=tensors,
    )


# ---------------------------------------------------------------------------
# TOOL-1: --nax-pretile conversion sidecar, orphan cleanup & report metadata
# ---------------------------------------------------------------------------


def test_tool1_convert_nax_pretile_writes_final_sidecar_and_cleans_tmp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = _make_oq_checkpoint(tmp_path / "src_oq")
    out_art = tmp_path / "out" / "model.omlxm5"
    args = m5_artifact.build_parser().parse_args(
        [
            "convert",
            "--source",
            str(src),
            "--output",
            str(out_art),
            "--source-repo",
            "test/oq-pretile",
            "--expected-revision",
            "rev-oq-test-001",
            "--profile",
            "oq_affine",
            "--nax-pretile",
        ]
    )
    m5_artifact.command_convert(args)
    stdout_report = json.loads(capsys.readouterr().out)

    # No orphan .untiled.tmp or .untiled.tmp.conversion.json files remain.
    out_files = sorted(p.name for p in out_art.parent.iterdir())
    assert out_files == ["model.omlxm5", "model.omlxm5.conversion.json"]

    summary, manifest = m5_artifact.read_artifact(out_art, verify_payload=True)
    conv_report = json.loads(
        (out_art.parent / "model.omlxm5.conversion.json").read_text(encoding="utf-8")
    )
    actual_sha = m5_artifact.sha256_file(out_art)
    actual_crc = _header_manifest_crc(out_art)
    expected_cfg_sha = m5_artifact.sha256_file(src / "config.json")

    for rep in (stdout_report, conv_report):
        assert rep["artifact"] == str(out_art.resolve())
        assert rep["artifact_bytes"] == out_art.stat().st_size
        assert rep["artifact_sha256"] == actual_sha
        assert rep["manifest_crc32"] == actual_crc
        assert rep["manifest_sha256"] == summary["manifest_sha256"]
        assert rep["payload_bytes"] == summary["payload_bytes"]
        assert rep["pretiled_objects"] == 2
        assert rep["source_config_sha256"] == expected_cfg_sha
        assert rep["source_revision"] == "rev-oq-test-001"

    assert len(conv_report["objects"]) == len(manifest["objects"])
    for rep_obj, man_obj in zip(conv_report["objects"], manifest["objects"], strict=True):
        assert rep_obj["id"] == man_obj["id"]
        assert rep_obj["name"] == man_obj["name"]
        assert rep_obj["bytes"] == man_obj["object_bytes"]
        assert rep_obj["sha256"] == man_obj["object_sha256"]


def test_tool1_extract_mtp_nax_pretile_updates_all_hashes_and_cleans_tmp(
    tmp_path: Path,
) -> None:
    src = _make_oq_checkpoint(tmp_path / "src_oq_mtp", include_mtp=True)
    mtp_out = tmp_path / "out" / "mtp.omlxm5"

    report = m5_artifact.extract_mtp_artifact(
        src,
        mtp_out,
        "test/oq-mtp",
        expected_revision="rev-oq-test-001",
        profile="oq_affine",
        nax_pretile=True,
    )

    out_files = sorted(p.name for p in mtp_out.parent.iterdir())
    assert out_files == ["mtp.omlxm5"]

    summary, manifest = m5_artifact.read_artifact(mtp_out, verify_payload=True)
    assert report["artifact"] == str(mtp_out.resolve())
    assert report["artifact_bytes"] == mtp_out.stat().st_size
    assert report["artifact_sha256"] == m5_artifact.sha256_file(mtp_out)
    assert report["manifest_crc32"] == _header_manifest_crc(mtp_out)
    assert report["manifest_sha256"] == summary["manifest_sha256"]
    assert report["payload_bytes"] == summary["payload_bytes"]
    assert report["pretiled_objects"] == 1
    assert manifest["objects"][0]["layout"] == "oq_nax_tiled_g64_v1"


# ---------------------------------------------------------------------------
# TOOL-2: qda-search --output-artifact provenance + already-quantized sources
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nax_pretile", [False, True])
def test_tool2_qda_bf16_preserves_source_provenance_and_sidecar(
    tmp_path: Path, nax_pretile: bool
) -> None:
    src = _make_bf16_checkpoint(tmp_path / "src_bf16")
    out_art = tmp_path / "out" / f"qda_{'pt' if nax_pretile else 'raw'}.omlxm5"

    recipe = m5_artifact.qda_search_checkpoint(src, target_bpw=4.5)
    rep = m5_artifact.quantize_source_with_recipe_to_artifact(
        src, recipe, out_art, "test/bf16-qda", nax_pretile=nax_pretile
    )

    out_files = sorted(p.name for p in out_art.parent.iterdir())
    assert out_files == [out_art.name, f"{out_art.name}.conversion.json"]

    summary, manifest = m5_artifact.read_artifact(out_art, verify_payload=True)
    conv = json.loads(
        (out_art.parent / f"{out_art.name}.conversion.json").read_text(encoding="utf-8")
    )

    expected_cfg_sha = m5_artifact.sha256_file(src / "config.json")
    expected_idx_sha = m5_artifact.sha256_file(src / "model.safetensors.index.json")

    assert manifest["model"]["source_config_sha256"] == expected_cfg_sha
    assert manifest["model"]["source_index_sha256"] == expected_idx_sha
    assert manifest["model"]["source_revision"] == "rev-bf16-test-002"

    for doc in (rep, conv):
        assert doc["artifact"] == str(out_art.resolve())
        assert doc["artifact_bytes"] == out_art.stat().st_size
        assert doc["artifact_sha256"] == m5_artifact.sha256_file(out_art)
        assert doc["manifest_crc32"] == _header_manifest_crc(out_art)
        assert doc["manifest_sha256"] == summary["manifest_sha256"]
        assert doc["payload_bytes"] == summary["payload_bytes"]
        assert doc["source_config_sha256"] == expected_cfg_sha
        assert doc["source_index_sha256"] == expected_idx_sha
        assert doc["source_revision"] == "rev-bf16-test-002"
    if nax_pretile:
        assert rep["pretiled_objects"] == 2


@pytest.mark.parametrize("nax_pretile", [False, True])
def test_tool2_qda_already_quantized_oq_checkpoint_succeeds(
    tmp_path: Path, nax_pretile: bool
) -> None:
    src = _make_oq_checkpoint(tmp_path / "src_quant_oq")
    out_art = tmp_path / "out" / f"oq_qda_{'pt' if nax_pretile else 'raw'}.omlxm5"

    # Choose a bpw that assigns different tiers than the source checkpoint (Q4/Q6)
    # to ensure passthrough preserves the source tensors' real quantization specs.
    recipe = m5_artifact.qda_search_checkpoint(src, target_bpw=3.5)
    rep = m5_artifact.quantize_source_with_recipe_to_artifact(
        src, recipe, out_art, "test/already-oq", nax_pretile=nax_pretile
    )

    summary, manifest = m5_artifact.read_artifact(out_art, verify_payload=True)
    assert manifest["model"]["source_config_sha256"] == m5_artifact.sha256_file(
        src / "config.json"
    )
    assert manifest["model"]["source_revision"] == "rev-oq-test-001"
    assert rep["artifact_sha256"] == m5_artifact.sha256_file(out_art)
    assert rep["manifest_sha256"] == summary["manifest_sha256"]
    formats = {obj["name"]: obj["format"] for obj in manifest["objects"]}
    assert formats["model.layers.0.self_attn.q_proj"] == "oq_affine_q4_g64_bf16_v1"
    assert formats["model.layers.0.mlp.down_proj"] == "oq_affine_q6_g128_bf16_v1"


def test_tool2_qda_already_quantized_mxfp4_checkpoint_succeeds(tmp_path: Path) -> None:
    src = _make_mxfp4_checkpoint(tmp_path / "src_quant_mx")
    out_art = tmp_path / "out" / "mx_qda.omlxm5"

    recipe = m5_artifact.qda_search_checkpoint(src, target_bpw=4.25)
    rep = m5_artifact.quantize_source_with_recipe_to_artifact(
        src, recipe, out_art, "test/already-mx", nax_pretile=True
    )

    _, manifest = m5_artifact.read_artifact(out_art, verify_payload=True)
    assert manifest["model"]["source_config_sha256"] == m5_artifact.sha256_file(
        src / "config.json"
    )
    assert manifest["model"]["source_revision"] == "rev-mx-test-003"
    assert rep["artifact_sha256"] == m5_artifact.sha256_file(out_art)
    formats = {obj["name"]: obj["format"] for obj in manifest["objects"]}
    assert formats["model.layers.0.self_attn.q_proj"] == "mxfp4_e2m1_g32_e8m0_v1"
    assert formats["model.layers.0.mlp.gate"] == "oq_affine_q8_g64_bf16_v1"


# ---------------------------------------------------------------------------
# TOOL-4: download_b0_models.py full 64-hex SHA-256 & pin validation
# ---------------------------------------------------------------------------


def test_tool4_all_pins_have_valid_64_hex_sha256_and_validation_enforced() -> None:
    assert (
        download_b0_models.PINS["q38_27_oq"].lfs_sha256[
            "model-00003-of-00004.safetensors"
        ]
        == "d3555aff4d37c9b4d76ad42a654a62ef3054cded714922d011968b410fa9359f"
    )
    for key, pin in download_b0_models.PINS.items():
        for fname, digest in pin.lfs_sha256.items():
            assert re.fullmatch(r"[0-9a-f]{64}", digest), (
                f"{key}/{fname} invalid digest: {digest!r}"
            )

    with pytest.raises(ValueError, match="expected 64 lowercase hex chars"):
        download_b0_models.ModelPin(
            key="bad_len",
            repo="org/model",
            revision="0" * 40,
            files=("model.safetensors",),
            lfs_sha256={"model.safetensors": "a" * 60},
        )

    with pytest.raises(ValueError, match="expected 64 lowercase hex chars"):
        download_b0_models.ModelPin(
            key="bad_hex",
            repo="org/model",
            revision="0" * 40,
            files=("model.safetensors",),
            lfs_sha256={"model.safetensors": "G" * 64},
        )


# ---------------------------------------------------------------------------
# TOOL-5: no hardcoded root tools/ paths across miv/tools/
# ---------------------------------------------------------------------------


def test_tool5_stage_a_scripts_have_no_root_tools_invocations() -> None:
    for script_name in (
        "run_stage_a_27b_pipeline.sh",
        "run_stage_a_batch2_batch3.sh",
    ):
        text = (MIV_TOOLS / script_name).read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            assert not re.search(r"(^|[\s\"'])\.?/?tools/", stripped), (
                f"{script_name}:{lineno} still references root tools/: {stripped}"
            )


def test_tool5_m5_env_works_in_clean_clone_without_root_tools(tmp_path: Path) -> None:
    fake_repo = tmp_path / "clean_clone"
    (fake_repo / "miv" / "tools").mkdir(parents=True)
    (fake_repo / ".gitignore").write_text("/tools/\n", encoding="utf-8")
    (fake_repo / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.24)\n", encoding="utf-8")
    (fake_repo / "CMakePresets.json").write_text("{}\n", encoding="utf-8")
    shutil.copy2(MIV_TOOLS / "m5_env.py", fake_repo / "miv" / "tools" / "m5_env.py")
    (fake_repo / "miv" / "tools" / "validate_d0_assets.py").write_text(
        "# stub\n", encoding="utf-8"
    )

    tree_id_1 = m5_env.source_tree_id(fake_repo)
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", tree_id_1)

    (fake_repo / "miv" / "tools" / "validate_d0_assets.py").write_text(
        "# stub v2\n", encoding="utf-8"
    )
    tree_id_2 = m5_env.source_tree_id(fake_repo)
    assert tree_id_2 != tree_id_1

    # Also invoke copied m5_env.py CLI in the clean clone (no tools/ and no models/).
    out_json = tmp_path / "env.json"
    proc = subprocess.run(
        [sys.executable, str(fake_repo / "miv" / "tools" / "m5_env.py"), "--output", str(out_json)],
        cwd=fake_repo,
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["source_id"] == tree_id_2
    assert payload["model_revision"] is None


def test_tool5_m5_ultra_tuning_does_not_depend_on_missing_b2_scripts(
    tmp_path: Path,
) -> None:
    assert m5_ultra_tuning.discover_b2_scripts(tmp_path) == []

    # Plan-only run must not emit nonexistent root tools/reproduce_b2_*.sh paths.
    plan_out = tmp_path / "plan_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(MIV_TOOLS / "m5_ultra_tuning.py"),
            "--output-dir",
            str(plan_out),
            "--build-dir",
            str(tmp_path / "nonexistent_build"),
            "--plan-only",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["scripts"] == []

    # Default --stages all must skip absent legacy b2 scripts instead of raising FileNotFoundError.
    run_out = tmp_path / "run_out"
    h1_l_dir = run_out / "h1_l"
    h1_l_dir.mkdir(parents=True)
    (h1_l_dir / "sample.json").write_text(
        json.dumps(
            {
                "schema": "omlx-m5-projection-candidate-v1",
                "artifact": "sample.omlxm5",
                "object": "layers.0.q_proj",
                "format": "oq_affine_q4_g64_bf16_v1",
                "t": 1,
                "n": 64,
                "k": 512,
                "candidate": "row_exact_portable",
                "old_gpu_ms": [1.0, 1.1],
                "new_gpu_ms": [0.8, 0.9],
            }
        ),
        encoding="utf-8",
    )
    proc_run = subprocess.run(
        [
            sys.executable,
            str(MIV_TOOLS / "m5_ultra_tuning.py"),
            "--output-dir",
            str(run_out),
            "--build-dir",
            str(tmp_path / "nonexistent_build"),
            "--allow-non-target",
            "--iterations",
            "2",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    gate = json.loads(proc_run.stdout)
    assert "h1_complete" in gate
    result = json.loads((run_out / "tuning.json").read_text(encoding="utf-8"))
    assert result["scripts"] == []
    assert result["eligible_curve_count"] == 2


@pytest.mark.parametrize(
    "module_name",
    [
        "m5_ultra_tuning",
        "m5_ultra_capability",
        "m5_ultra_full_model",
        "m5_hw_trace_stats",
        "bench_omlx_vs_m5rt",
    ],
)
def test_tool5_python_tools_import_without_root_tools_dir(
    tmp_path: Path, module_name: str
) -> None:
    # Copy the module + its miv/tools dependencies into an isolated fake repo with NO root tools/.
    src_text = (MIV_TOOLS / f"{module_name}.py").read_text(encoding="utf-8")
    assert 'ROOT / "tools"' not in src_text and "ROOT / 'tools'" not in src_text
    fake_repo = tmp_path / f"iso_{module_name}"
    fake_miv_tools = fake_repo / "miv" / "tools"
    fake_miv_tools.mkdir(parents=True)
    for helper in ("m5_target_guard.py", "m5_silicon_profile.py", f"{module_name}.py"):
        shutil.copy2(MIV_TOOLS / helper, fake_miv_tools / helper)

    # Import by path from fake_repo CWD with clean sys.path (no miv/tools pre-inserted).
    code = (
        "import importlib.util, pathlib, sys; "
        f"p = pathlib.Path({str(fake_miv_tools / (module_name + '.py'))!r}); "
        f"spec = importlib.util.spec_from_file_location({module_name!r}, p); "
        "mod = importlib.util.module_from_spec(spec); "
        f"sys.modules[{module_name!r}] = mod; "
        "spec.loader.exec_module(mod); "
        "bad = [e for e in sys.path if e.endswith('/tools') and not e.endswith('/miv/tools')]; "
        "assert not bad, f'unexpected root tools on sys.path: {bad}'"
    )
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=fake_repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


# ---------------------------------------------------------------------------
# TOOL-3: mx_nax_tiled_bk128_v1 & oq_nax_tiled_g64_v1 geometry parity with C++
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "padded_k"),
    [
        ([16, 256], 256),        # logical_k < 512
        ([16, 576], 640),        # logical_k % 128 != 0
        ([2, 16, 512], 512),     # rank != 2
    ],
)
def test_tool3_mx_nax_tiled_rejects_invalid_geometry_in_validator_and_decoder(
    tmp_path: Path, shape: list[int], padded_k: int
) -> None:
    record = {
        "id": 0,
        "name": "bad_mx",
        "format": "mxfp4_e2m1_g32_e8m0_v1",
        "layout": "mx_nax_tiled_bk128_v1",
        "shape": shape,
        "padded_k": padded_k,
        "planes": [
            {"kind": "nax_data", "offset": 0, "bytes": 16 * padded_k // 2},
            {"kind": "nax_scale", "offset": 16 * padded_k // 2, "bytes": 16 * padded_k // 32},
        ],
    }
    with pytest.raises(ValueError, match="MXFP4 NAX tiled geometry mismatch"):
        m5_artifact._expected_plane_bytes(record)

    # Also verify decode_artifact_row rejects directly on an unvalidated manifest.
    dummy_art = tmp_path / "dummy.omlxm5"
    dummy_art.write_bytes(b"\x00" * (m5_artifact.HEADER_BYTES + 4096))
    with pytest.raises(ValueError, match="MXFP4 NAX tiled geometry mismatch"):
        m5_artifact.decode_artifact_row(
            dummy_art, {"objects": [record]}, "bad_mx", 0, 0, 16
        )


def test_tool3_oq_nax_tiled_rejects_rank3_and_valid_mx_passes(tmp_path: Path) -> None:
    bad_oq = {
        "id": 0,
        "name": "bad_oq_rank3",
        "format": "oq_affine_q4_g64_bf16_v1",
        "layout": "oq_nax_tiled_g64_v1",
        "shape": [2, 16, 512],
        "padded_k": 512,
        "planes": [],
    }
    with pytest.raises(ValueError, match="affine NAX tiled geometry mismatch"):
        m5_artifact._expected_plane_bytes(bad_oq)

    dummy_art = tmp_path / "dummy_oq.omlxm5"
    dummy_art.write_bytes(b"\x00" * (m5_artifact.HEADER_BYTES + 4096))
    with pytest.raises(ValueError, match="affine NAX tiled geometry mismatch"):
        m5_artifact.decode_artifact_row(
            dummy_art, {"objects": [bad_oq]}, "bad_oq_rank3", 0, 0, 16
        )

    valid_mx = {
        "id": 0,
        "name": "good_mx",
        "format": "mxfp4_e2m1_g32_e8m0_v1",
        "layout": "mx_nax_tiled_bk128_v1",
        "shape": [16, 512],
        "padded_k": 512,
    }
    assert m5_artifact._expected_plane_bytes(valid_mx) == {
        "nax_data": 16 * 512 // 2,
        "nax_scale": 16 * 512 // 32,
    }


# ---------------------------------------------------------------------------
# TOOL-6: build_m5_release.py install.sh atomic macOS symlink flip
# ---------------------------------------------------------------------------


def _make_stub_release_bundle(bundle_dir: Path, version: str) -> Path:
    for sub in ("bin", "metallib", "python", "tools", "calibrations", "config", "scripts"):
        (bundle_dir / sub).mkdir(parents=True, exist_ok=True)
    for exe in ("mseries_backendd", "ninfer-metal-serve", "omlx_m5_probe"):
        path = bundle_dir / "bin" / exe
        path.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
        path.chmod(0o755)
    (bundle_dir / "metallib" / "dummy.metallib").write_bytes(b"MTLB")
    (bundle_dir / "tools" / "dummy.py").write_text("# stub\n", encoding="utf-8")
    (bundle_dir / "RELEASE-MANIFEST.json").write_text("{}\n", encoding="utf-8")
    (bundle_dir / "provider.json").write_text(
        json.dumps({"version": version}) + "\n", encoding="utf-8"
    )
    (bundle_dir / "README-RELEASE.md").write_text("# test\n", encoding="utf-8")
    install_sh = bundle_dir / "install.sh"
    install_sh.write_text(
        build_m5_release.build_install_script(version), encoding="utf-8"
    )
    install_sh.chmod(0o755)
    return install_sh


def test_tool6_install_script_atomic_symlink_flip_on_macos(tmp_path: Path) -> None:
    script_v1 = build_m5_release.build_install_script("v0.8.0-test.1")
    assert "mv -T" not in script_v1

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    provider_root = (
        fake_home / "Library" / "Application Support" / "oMLX" / "Providers" / "io.ninfer.metal"
    )
    env = dict(os.environ, HOME=str(fake_home))

    # 1) Fresh install
    install_v1 = _make_stub_release_bundle(tmp_path / "bundle_v1", "v0.8.0-test.1")
    subprocess.run(["zsh", "-n", str(install_v1)], check=True)
    subprocess.run(["bash", "-n", str(install_v1)], check=True)
    res1 = subprocess.run(
        [str(install_v1)], env=env, capture_output=True, text=True
    )
    assert res1.returncode == 0, res1.stderr
    current_link = provider_root / "current"
    assert current_link.is_symlink()
    assert current_link.resolve() == (provider_root / "versions" / "v0.8.0-test.1").resolve()
    assert not any("current.tmp" in p.name for p in provider_root.iterdir())

    # 2) Upgrade install atomically flips existing symlink without leaving temp files
    install_v2 = _make_stub_release_bundle(tmp_path / "bundle_v2", "v0.8.0-test.2")
    res2 = subprocess.run(
        [str(install_v2)], env=env, capture_output=True, text=True
    )
    assert res2.returncode == 0, res2.stderr
    assert current_link.is_symlink()
    assert current_link.resolve() == (provider_root / "versions" / "v0.8.0-test.2").resolve()
    assert not any("current.tmp" in p.name for p in provider_root.iterdir())

    # 3) Real directory at current must fail safely without nesting a symlink inside it
    current_link.unlink()
    current_link.mkdir()
    res3 = subprocess.run(
        [str(install_v2)], env=env, capture_output=True, text=True
    )
    assert res3.returncode != 0
    assert "real directory" in res3.stderr
    assert list(current_link.iterdir()) == []
    assert not any("current.tmp" in p.name for p in provider_root.iterdir())


# ---------------------------------------------------------------------------
# TEST-4: d1_quantization_parity
# ---------------------------------------------------------------------------


def test_tool_test4_d1_quantization_parity_catches_truncation_and_nan() -> None:
    ref = [float(i) * 0.01 for i in range(64)]
    err = d1_quantization_parity.verify_sample_parity("m", 4, list(ref), ref)
    assert err == 0.0

    # Truncated output (previously silently passed due to non-strict zip) must fail.
    with pytest.raises(AssertionError, match="sample length mismatch"):
        d1_quantization_parity.verify_sample_parity("m", 4, ref[:1], ref)
    with pytest.raises(AssertionError, match="sample length mismatch"):
        d1_quantization_parity.verify_sample_parity("m", 4, ref[:63], ref[:63])

    # Non-first-element NaN (previously masked by max([0.0, nan]) == 0.0) must fail.
    bad_mid = list(ref)
    bad_mid[37] = float("nan")
    with pytest.raises(AssertionError, match="non-finite"):
        d1_quantization_parity.verify_sample_parity("m", 4, bad_mid, ref)
    with pytest.raises(AssertionError, match="non-finite"):
        d1_quantization_parity.verify_sample_parity("m", 4, ref, bad_mid)

    # First-element NaN (previously bypassed `nan > 1e-4` == False) must fail.
    bad_first = list(ref)
    bad_first[0] = float("nan")
    with pytest.raises(AssertionError, match="non-finite"):
        d1_quantization_parity.verify_sample_parity("m", 4, bad_first, ref)

    # Error above 1e-4 must fail.
    bad_err = list(ref)
    bad_err[10] += 2e-4
    with pytest.raises(AssertionError, match="decoder mismatch"):
        d1_quantization_parity.verify_sample_parity("m", 4, bad_err, ref)


# ---------------------------------------------------------------------------
# TASK-1: affine8 (q8_g64 & q8_g128) NAX pre-tile, mixed MXFP4+affine8 & matmul
# ---------------------------------------------------------------------------


def _read_plane_raw(path: Path, manifest: dict, obj_name: str, kind: str) -> bytes:
    rec = next(item for item in manifest["objects"] if item["name"] == obj_name)
    plane = next(p for p in rec["planes"] if p["kind"] == kind)
    with path.open("rb") as handle:
        payload_offset = m5_artifact.HEADER_STRUCT.unpack(
            handle.read(m5_artifact.HEADER_BYTES)
        )[5]
        handle.seek(payload_offset + int(plane["offset"]))
        return handle.read(int(plane["bytes"]))


def _bf16_round_f32(values: np.ndarray) -> np.ndarray:
    raw = _bf16_bytes(values)
    u16 = np.frombuffer(raw, dtype="<u2")
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(values.shape)


def _dequant_affine_ref(
    codes: np.ndarray, scales_f32: np.ndarray, biases_f32: np.ndarray, group_size: int
) -> np.ndarray:
    n, k = codes.shape
    sc = np.repeat(_bf16_round_f32(scales_f32), group_size, axis=1)
    bi = np.repeat(_bf16_round_f32(biases_f32), group_size, axis=1)
    assert sc.shape == (n, k) and bi.shape == (n, k)
    return sc * codes.astype(np.float32) + bi


def _dequant_mxfp4_ref(codes: np.ndarray, scales_e8m0: np.ndarray) -> np.ndarray:
    lut = np.array(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=np.float32,
    )
    vals = lut[codes & 0xF]
    exps = np.where(scales_e8m0 == 0, -127, scales_e8m0.astype(np.int32) - 127)
    sc = np.ldexp(np.ones_like(exps, dtype=np.float32), exps)
    return vals * np.repeat(sc, 32, axis=1)


def _decode_full_matrix(path: Path, manifest: dict, obj_name: str) -> np.ndarray:
    rec = next(item for item in manifest["objects"] if item["name"] == obj_name)
    n, k = int(rec["shape"][0]), int(rec["shape"][1])
    rows = [
        m5_artifact.decode_artifact_row(path, manifest, obj_name, r, 0, k)
        for r in range(n)
    ]
    return np.asarray(rows, dtype=np.float32)


def _simulate_affine8_nax_tiled_matmul(
    x_f32: np.ndarray,
    nax_codes_bytes: bytes,
    nax_sb_bytes: bytes,
    n: int,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate Metal 4 NAX group-64 tiled matmul directly from raw nax_codes & nax_sb planes.

    Returns (y_valid [T, n], y_padded_tail [T, padded_n - n]).
    """
    bn = 32 if n >= 65536 else 16
    padded_n = m5_artifact.align_up(n, bn)
    groups = k // 64
    x_bf16 = _bf16_round_f32(x_f32)
    t_rows = x_bf16.shape[0]

    codes_tiled = np.frombuffer(nax_codes_bytes, dtype=np.uint8).reshape(
        padded_n // bn, groups, bn, 64
    )
    sb_u32 = np.frombuffer(nax_sb_bytes, dtype="<u4").reshape(groups, padded_n)
    sc_f32 = ((sb_u32 & 0xFFFF) << 16).view(np.float32)
    bi_f32 = (sb_u32 & 0xFFFF0000).view(np.float32)

    acc = np.zeros((t_rows, padded_n), dtype=np.float32)
    for g in range(groups):
        xg = x_bf16[:, g * 64 : (g + 1) * 64]  # [T, 64]
        xsum = np.sum(xg, axis=1, keepdims=True)  # [T, 1]
        cg = codes_tiled[:, g, :, :].reshape(padded_n, 64).astype(np.float32)
        dot = xg @ cg.T  # [T, padded_n]
        acc += dot * sc_f32[g][None, :] + xsum * bi_f32[g][None, :]
    return acc[:, :n], acc[:, n:]


def test_affine8_pure_q8_g64_and_g128_nax_pretile_roundtrip_and_matmul(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = np.random.default_rng(101)
    # Use unaligned row counts (19 -> padded_n=32, 24 -> padded_n=32) and
    # non-128-multiple K=576 (padded_k=640) for q8_g64 alongside K=512 for q8_g128.
    n_q, k_q = 19, 576
    n_d, k_d = 24, 512
    q_codes = rng.integers(0, 256, size=(n_q, k_q), dtype=np.uint8)
    q_scales = rng.uniform(0.01, 0.2, size=(n_q, k_q // 64)).astype(np.float32)
    q_biases = rng.uniform(-3.0, 1.0, size=(n_q, k_q // 64)).astype(np.float32)

    d_codes = rng.integers(0, 256, size=(n_d, k_d), dtype=np.uint8)
    d_scales = rng.uniform(0.01, 0.2, size=(n_d, k_d // 128)).astype(np.float32)
    d_biases = rng.uniform(-2.0, 2.0, size=(n_d, k_d // 128)).astype(np.float32)

    emb_codes = rng.integers(0, 256, size=(16, 512), dtype=np.uint8)
    emb_scales = np.full((16, 512 // 64), 0.0625, dtype=np.float32)
    emb_biases = np.full((16, 512 // 64), -1.0, dtype=np.float32)

    exp_codes = rng.integers(0, 256, size=(2 * 4, 512), dtype=np.uint8)
    exp_scales = np.full((2 * 4, 512 // 64), 0.125, dtype=np.float32)
    exp_biases = np.full((2 * 4, 512 // 64), -0.5, dtype=np.float32)

    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.embed_tokens.weight": (
            "U32",
            [16, 512 * 8 // 32],
            _pack_codes(emb_codes, 8),
        ),
        "model.embed_tokens.scales": ("BF16", [16, 512 // 64], _bf16_bytes(emb_scales)),
        "model.embed_tokens.biases": ("BF16", [16, 512 // 64], _bf16_bytes(emb_biases)),
        "model.layers.0.self_attn.q_proj.weight": (
            "U32",
            [n_q, k_q * 8 // 32],
            _pack_codes(q_codes, 8),
        ),
        "model.layers.0.self_attn.q_proj.scales": (
            "BF16",
            [n_q, k_q // 64],
            _bf16_bytes(q_scales),
        ),
        "model.layers.0.self_attn.q_proj.biases": (
            "BF16",
            [n_q, k_q // 64],
            _bf16_bytes(q_biases),
        ),
        "model.layers.0.mlp.down_proj.weight": (
            "U32",
            [n_d, k_d * 8 // 32],
            _pack_codes(d_codes, 8),
        ),
        "model.layers.0.mlp.down_proj.scales": (
            "BF16",
            [n_d, k_d // 128],
            _bf16_bytes(d_scales),
        ),
        "model.layers.0.mlp.down_proj.biases": (
            "BF16",
            [n_d, k_d // 128],
            _bf16_bytes(d_biases),
        ),
        "model.layers.0.mlp.switch_mlp.gate_proj.weight": (
            "U32",
            [2, 4, 512 * 8 // 32],
            _pack_codes(exp_codes, 8),
        ),
        "model.layers.0.mlp.switch_mlp.gate_proj.scales": (
            "BF16",
            [2, 4, 512 // 64],
            _bf16_bytes(exp_scales),
        ),
        "model.layers.0.mlp.switch_mlp.gate_proj.biases": (
            "BF16",
            [2, 4, 512 // 64],
            _bf16_bytes(exp_biases),
        ),
        "model.norm.weight": (
            "BF16",
            [512],
            _bf16_bytes(np.ones(512, dtype=np.float32)),
        ),
    }
    src = _write_checkpoint(
        tmp_path / "src_pure_q8",
        revision="rev-pure-q8-001",
        config={
            "model_type": "qwen3_8",
            "quantization": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine",
                "model.layers.0.mlp.down_proj": {
                    "bits": 8,
                    "group_size": 128,
                    "mode": "affine",
                },
            },
        },
        tensors=tensors,
    )

    untiled_art = tmp_path / "out_untiled" / "model.omlxm5"
    pretiled_art = tmp_path / "out_pretiled" / "model.omlxm5"
    two_step_art = tmp_path / "out_twostep" / "model.omlxm5"

    # 1) Untiled convert + two-step pretile vs single-step convert --nax-pretile
    m5_artifact.command_convert(
        m5_artifact.build_parser().parse_args(
            [
                "convert",
                "--source",
                str(src),
                "--output",
                str(untiled_art),
                "--source-repo",
                "test/pure-q8",
                "--expected-revision",
                "rev-pure-q8-001",
                "--artifact-version",
                "1",
            ]
        )
    )
    _ = capsys.readouterr()

    m5_artifact.command_convert(
        m5_artifact.build_parser().parse_args(
            [
                "convert",
                "--source",
                str(src),
                "--output",
                str(pretiled_art),
                "--source-repo",
                "test/pure-q8",
                "--expected-revision",
                "rev-pure-q8-001",
                "--artifact-version",
                "1",
                "--nax-pretile",
            ]
        )
    )
    pt_stdout = json.loads(capsys.readouterr().out)
    assert pt_stdout["pretiled_objects"] == 2

    two_step_art.parent.mkdir(parents=True, exist_ok=True)
    pt_summary = m5_artifact.pretile_artifact(untiled_art, two_step_art)
    assert pt_summary["pretiled_objects"] == 2
    assert pretiled_art.read_bytes() == two_step_art.read_bytes()

    _, untiled_manifest = m5_artifact.read_artifact(untiled_art, verify_payload=True)
    _, pretiled_manifest = m5_artifact.read_artifact(pretiled_art, verify_payload=True)

    objs = {obj["name"]: obj for obj in pretiled_manifest["objects"]}
    # Embedding and 3D expert tensors must remain untiled; rank-2 linear Q8 layers pre-tile.
    assert objs["model.embed_tokens"]["layout"] == "oq_rowsplit_k128_v1"
    assert [p["kind"] for p in objs["model.embed_tokens"]["planes"]] == [
        "code",
        "scale",
        "bias",
    ]
    assert (
        objs["model.layers.0.mlp.switch_mlp.gate_proj"]["layout"]
        == "oq_expert_rowsplit_k128_v1"
    )

    q_obj = objs["model.layers.0.self_attn.q_proj"]
    assert q_obj["format"] == "oq_affine_q8_g64_bf16_v1"
    assert q_obj["layout"] == "oq_nax_tiled_g64_v1"
    assert q_obj["padded_k"] == 640
    assert [(p["kind"], p["bytes"]) for p in q_obj["planes"]] == [
        ("nax_codes", 32 * 576),
        ("nax_sb", 32 * (576 // 64) * 4),
    ]

    d_obj = objs["model.layers.0.mlp.down_proj"]
    assert d_obj["format"] == "oq_affine_q8_g128_bf16_v1"
    assert d_obj["layout"] == "oq_nax_tiled_g64_v1"
    assert d_obj["padded_k"] == 512
    assert [(p["kind"], p["bytes"]) for p in d_obj["planes"]] == [
        ("nax_codes", 32 * 512),
        ("nax_sb", 32 * (512 // 64) * 4),
    ]

    # Verify g128 nax_sb repeats each 128-group (scale, bias) across 2 consecutive g64 slots.
    d_sb_raw = _read_plane_raw(
        pretiled_art, pretiled_manifest, "model.layers.0.mlp.down_proj", "nax_sb"
    )
    d_sb_u32 = np.frombuffer(d_sb_raw, dtype="<u4").reshape(k_d // 64, 32)
    for g128 in range(k_d // 128):
        np.testing.assert_array_equal(
            d_sb_u32[2 * g128, :n_d], d_sb_u32[2 * g128 + 1, :n_d]
        )
    # Padding rows [n_d:32] must be strictly zero in both nax_sb and nax_codes.
    assert np.all(d_sb_u32[:, n_d:] == 0)
    d_codes_raw = _read_plane_raw(
        pretiled_art, pretiled_manifest, "model.layers.0.mlp.down_proj", "nax_codes"
    )
    d_codes_tiled = np.frombuffer(d_codes_raw, dtype=np.uint8).reshape(2, 8, 16, 64)
    assert np.all(d_codes_tiled[1, :, 8:, :] == 0)

    # 2) Full-matrix dequantization bit-exactness (untiled == pretiled == BF16 reference)
    w_q_ref = _dequant_affine_ref(q_codes, q_scales, q_biases, 64)
    w_q_untiled = _decode_full_matrix(
        untiled_art, untiled_manifest, "model.layers.0.self_attn.q_proj"
    )
    w_q_pretiled = _decode_full_matrix(
        pretiled_art, pretiled_manifest, "model.layers.0.self_attn.q_proj"
    )
    np.testing.assert_array_equal(w_q_untiled, w_q_ref)
    np.testing.assert_array_equal(w_q_pretiled, w_q_ref)

    w_d_ref = _dequant_affine_ref(d_codes, d_scales, d_biases, 128)
    w_d_untiled = _decode_full_matrix(
        untiled_art, untiled_manifest, "model.layers.0.mlp.down_proj"
    )
    w_d_pretiled = _decode_full_matrix(
        pretiled_art, pretiled_manifest, "model.layers.0.mlp.down_proj"
    )
    np.testing.assert_array_equal(w_d_untiled, w_d_ref)
    np.testing.assert_array_equal(w_d_pretiled, w_d_ref)

    # 3) Numerical matmul consistency across T=1 decode and T=16 prefill
    q_codes_raw = _read_plane_raw(
        pretiled_art, pretiled_manifest, "model.layers.0.self_attn.q_proj", "nax_codes"
    )
    q_sb_raw = _read_plane_raw(
        pretiled_art, pretiled_manifest, "model.layers.0.self_attn.q_proj", "nax_sb"
    )
    for t_batch in (1, 16):
        x_q = _bf16_round_f32(rng.normal(0.0, 0.5, size=(t_batch, k_q)).astype(np.float32))
        y_q_ref = x_q @ w_q_ref.T
        y_q_untiled = x_q @ w_q_untiled.T
        y_q_pretiled = x_q @ w_q_pretiled.T
        y_q_nax, y_q_pad = _simulate_affine8_nax_tiled_matmul(
            x_q, q_codes_raw, q_sb_raw, n_q, k_q
        )
        np.testing.assert_array_equal(y_q_pretiled, y_q_untiled)
        np.testing.assert_allclose(y_q_nax, y_q_ref, rtol=5e-5, atol=5e-4)
        assert np.all(y_q_pad == 0.0)

        x_d = _bf16_round_f32(rng.normal(0.0, 0.5, size=(t_batch, k_d)).astype(np.float32))
        y_d_ref = x_d @ w_d_ref.T
        y_d_untiled = x_d @ w_d_untiled.T
        y_d_pretiled = x_d @ w_d_pretiled.T
        y_d_nax, y_d_pad = _simulate_affine8_nax_tiled_matmul(
            x_d, d_codes_raw, d_sb_raw, n_d, k_d
        )
        np.testing.assert_array_equal(y_d_pretiled, y_d_untiled)
        np.testing.assert_allclose(y_d_nax, y_d_ref, rtol=5e-5, atol=5e-4)
        assert np.all(y_d_pad == 0.0)


@pytest.mark.parametrize("group_size", [64, 128])
def test_affine8_large_n_bn32_pretile_and_boundary_decode(
    tmp_path: Path, group_size: int
) -> None:
    rng = np.random.default_rng(202 + group_size)
    n, k = 65540, 512  # n >= 65536 triggers bn = 32 -> padded_n = 65568
    codes = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
    scales = rng.uniform(0.02, 0.1, size=(n, k // group_size)).astype(np.float32)
    biases = rng.uniform(-1.5, 1.5, size=(n, k // group_size)).astype(np.float32)

    src = _write_checkpoint(
        tmp_path / f"src_bn32_g{group_size}",
        revision="rev-bn32-q8",
        config={
            "model_type": "qwen3_8",
            "quantization": {"bits": 8, "group_size": group_size, "mode": "affine"},
        },
        tensors={
            "lm_head.weight": ("U32", [n, k * 8 // 32], _pack_codes(codes, 8)),
            "lm_head.scales": ("BF16", [n, k // group_size], _bf16_bytes(scales)),
            "lm_head.biases": ("BF16", [n, k // group_size], _bf16_bytes(biases)),
        },
    )
    out_art = tmp_path / f"out_bn32_g{group_size}.omlxm5"
    args = m5_artifact.build_parser().parse_args(
        [
            "convert",
            "--source",
            str(src),
            "--output",
            str(out_art),
            "--source-repo",
            "test/bn32-q8",
            "--artifact-version",
            "1",
            "--nax-pretile",
        ]
    )
    m5_artifact.command_convert(args)

    _, manifest = m5_artifact.read_artifact(out_art, verify_payload=True)
    obj = manifest["objects"][0]
    assert obj["format"] == f"oq_affine_q8_g{group_size}_bf16_v1"
    assert obj["layout"] == "oq_nax_tiled_g64_v1"
    padded_n = 65568  # align_up(65540, 32)
    assert [(p["kind"], p["bytes"]) for p in obj["planes"]] == [
        ("nax_codes", padded_n * k),
        ("nax_sb", padded_n * (k // 64) * 4),
    ]

    # Spot-check rows straddling bn=16 and bn=32 tile boundaries and the final row.
    sc_bf16 = _bf16_round_f32(scales)
    bi_bf16 = _bf16_round_f32(biases)
    for row in (0, 15, 16, 31, 32, 65535, 65536, 65539):
        decoded = m5_artifact.decode_artifact_row(out_art, manifest, "lm_head", row, 0, k)
        expected = (
            np.repeat(sc_bf16[row], group_size) * codes[row].astype(np.float32)
            + np.repeat(bi_bf16[row], group_size)
        )
        np.testing.assert_array_equal(np.asarray(decoded, dtype=np.float32), expected)

    # Verify tail padding rows 65540..65567 in nax_codes and nax_sb are zero.
    raw_codes = _read_plane_raw(out_art, manifest, "lm_head", "nax_codes")
    last_tile = np.frombuffer(raw_codes, dtype=np.uint8).reshape(
        padded_n // 32, k // 64, 32, 64
    )[-1]
    assert np.all(last_tile[:, 4:, :] == 0)  # 65540 % 32 == 4


@pytest.mark.parametrize("default_mode", ["mxfp4", "affine"])
def test_mixed_mxfp4_and_affine8_per_layer_pretile_and_matmul_consistency(
    tmp_path: Path, default_mode: str
) -> None:
    rng = np.random.default_rng(303)
    k = 512
    n_mx = 16
    n_q8_g64 = 20
    n_q8_g128 = 18

    mx_codes = rng.integers(0, 16, size=(n_mx, k), dtype=np.uint8)
    mx_packed = (mx_codes[:, 0::2] & 0xF) | ((mx_codes[:, 1::2] & 0xF) << 4)
    mx_scales = rng.integers(124, 130, size=(n_mx, k // 32), dtype=np.uint8)

    o_codes = rng.integers(0, 256, size=(n_q8_g64, k), dtype=np.uint8)
    o_scales = rng.uniform(0.01, 0.15, size=(n_q8_g64, k // 64)).astype(np.float32)
    o_biases = rng.uniform(-2.0, 2.0, size=(n_q8_g64, k // 64)).astype(np.float32)

    down_codes = rng.integers(0, 256, size=(n_q8_g128, k), dtype=np.uint8)
    down_scales = rng.uniform(0.01, 0.15, size=(n_q8_g128, k // 128)).astype(np.float32)
    down_biases = rng.uniform(-2.0, 2.0, size=(n_q8_g128, k // 128)).astype(np.float32)

    router_codes = rng.integers(0, 256, size=(4, 128), dtype=np.uint8)
    router_scales = np.full((4, 2), 0.0625, dtype=np.float32)
    router_biases = np.full((4, 2), -1.0, dtype=np.float32)

    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.layers.0.self_attn.q_proj.weight": (
            "U32",
            [n_mx, k // 8],
            np.ascontiguousarray(mx_packed).tobytes(),
        ),
        "model.layers.0.self_attn.q_proj.scales": (
            "U8",
            [n_mx, k // 32],
            mx_scales.tobytes(),
        ),
        "model.layers.0.self_attn.o_proj.weight": (
            "U32",
            [n_q8_g64, k * 8 // 32],
            _pack_codes(o_codes, 8),
        ),
        "model.layers.0.self_attn.o_proj.scales": (
            "BF16",
            [n_q8_g64, k // 64],
            _bf16_bytes(o_scales),
        ),
        "model.layers.0.self_attn.o_proj.biases": (
            "BF16",
            [n_q8_g64, k // 64],
            _bf16_bytes(o_biases),
        ),
        "model.layers.0.mlp.down_proj.weight": (
            "U32",
            [n_q8_g128, k * 8 // 32],
            _pack_codes(down_codes, 8),
        ),
        "model.layers.0.mlp.down_proj.scales": (
            "BF16",
            [n_q8_g128, k // 128],
            _bf16_bytes(down_scales),
        ),
        "model.layers.0.mlp.down_proj.biases": (
            "BF16",
            [n_q8_g128, k // 128],
            _bf16_bytes(down_biases),
        ),
        "model.layers.0.mlp.gate.weight": (
            "U32",
            [4, 128 * 8 // 32],
            _pack_codes(router_codes, 8),
        ),
        "model.layers.0.mlp.gate.scales": (
            "BF16",
            [4, 2],
            _bf16_bytes(router_scales),
        ),
        "model.layers.0.mlp.gate.biases": (
            "BF16",
            [4, 2],
            _bf16_bytes(router_biases),
        ),
    }

    if default_mode == "mxfp4":
        quant_cfg: dict = {
            "bits": 4,
            "group_size": 32,
            "mode": "mxfp4",
            "model.layers.0.self_attn.o_proj": {"bits": 8, "group_size": 64},
            "model.layers.0.mlp.down_proj": {
                "bits": 8,
                "group_size": 128,
                "mode": "affine",
            },
            "model.layers.0.mlp.gate": {"bits": 8, "group_size": 64},
        }
    else:
        quant_cfg = {
            "bits": 8,
            "group_size": 64,
            "mode": "affine",
            "model.layers.0.self_attn.q_proj": {
                "bits": 4,
                "group_size": 32,
                "mode": "mxfp4",
            },
            "model.layers.0.mlp.down_proj": {
                "bits": 8,
                "group_size": 128,
                "mode": "affine",
            },
        }

    src = _write_checkpoint(
        tmp_path / f"src_mixed_{default_mode}",
        revision=f"rev-mixed-{default_mode}",
        config={"model_type": "qwen3_6_moe", "quantization": quant_cfg},
        tensors=tensors,
    )
    untiled_art = tmp_path / f"mixed_{default_mode}_untiled.omlxm5"
    pretiled_art = tmp_path / f"mixed_{default_mode}_pretiled.omlxm5"

    for out_p, flag in ((untiled_art, []), (pretiled_art, ["--nax-pretile"])):
        args = m5_artifact.build_parser().parse_args(
            [
                "convert",
                "--source",
                str(src),
                "--output",
                str(out_p),
                "--source-repo",
                f"test/mixed-{default_mode}",
                "--artifact-version",
                "1",
                *flag,
            ]
        )
        m5_artifact.command_convert(args)

    _, u_manifest = m5_artifact.read_artifact(untiled_art, verify_payload=True)
    pt_summary, p_manifest = m5_artifact.read_artifact(pretiled_art, verify_payload=True)
    assert pt_summary["formats"] == {
        "mxfp4_e2m1_g32_e8m0_v1": 1,
        "oq_affine_q8_g128_bf16_v1": 1,
        "oq_affine_q8_g64_bf16_v1": 2,
    }

    objs = {obj["name"]: obj for obj in p_manifest["objects"]}
    assert objs["model.layers.0.self_attn.q_proj"]["layout"] == "mx_nax_tiled_bk128_v1"
    assert [
        p["kind"] for p in objs["model.layers.0.self_attn.q_proj"]["planes"]
    ] == ["nax_data", "nax_scale"]

    assert objs["model.layers.0.self_attn.o_proj"]["layout"] == "oq_nax_tiled_g64_v1"
    assert [(p["kind"], p["bytes"]) for p in objs["model.layers.0.self_attn.o_proj"]["planes"]] == [
        ("nax_codes", 32 * k),
        ("nax_sb", 32 * (k // 64) * 4),
    ]

    assert objs["model.layers.0.mlp.down_proj"]["layout"] == "oq_nax_tiled_g64_v1"
    assert [(p["kind"], p["bytes"]) for p in objs["model.layers.0.mlp.down_proj"]["planes"]] == [
        ("nax_codes", 32 * k),
        ("nax_sb", 32 * (k // 64) * 4),
    ]

    # Router with K=128 (< 512) remains untiled oq_rowsplit_k128_v1.
    assert objs["model.layers.0.mlp.gate"]["layout"] == "oq_rowsplit_k128_v1"
    assert [p["kind"] for p in objs["model.layers.0.mlp.gate"]["planes"]] == [
        "code",
        "scale",
        "bias",
    ]

    bindings = {b["name"]: b for b in p_manifest["bindings"]}
    assert bindings["model.layers.0.self_attn.q_proj"]["activation_policy"] == "AllowA4"
    assert bindings["model.layers.0.self_attn.o_proj"]["activation_policy"] == "A16Only"
    assert bindings["model.layers.0.mlp.down_proj"]["activation_policy"] == "A16Only"

    # Verify dequantization & matmul consistency across all mixed layers.
    w_mx_ref = _dequant_mxfp4_ref(mx_codes, mx_scales)
    w_o_ref = _dequant_affine_ref(o_codes, o_scales, o_biases, 64)
    w_down_ref = _dequant_affine_ref(down_codes, down_scales, down_biases, 128)

    for obj_name, w_ref in (
        ("model.layers.0.self_attn.q_proj", w_mx_ref),
        ("model.layers.0.self_attn.o_proj", w_o_ref),
        ("model.layers.0.mlp.down_proj", w_down_ref),
    ):
        w_u = _decode_full_matrix(untiled_art, u_manifest, obj_name)
        w_p = _decode_full_matrix(pretiled_art, p_manifest, obj_name)
        np.testing.assert_array_equal(w_u, w_ref)
        np.testing.assert_array_equal(w_p, w_ref)

    for t_batch in (1, 12):
        x = _bf16_round_f32(rng.normal(0.0, 0.5, size=(t_batch, k)).astype(np.float32))
        y_mx_p = x @ _decode_full_matrix(
            pretiled_art, p_manifest, "model.layers.0.self_attn.q_proj"
        ).T
        np.testing.assert_allclose(y_mx_p, x @ w_mx_ref.T, rtol=1e-6, atol=1e-6)

        for obj_name, n_rows, w_ref in (
            ("model.layers.0.self_attn.o_proj", n_q8_g64, w_o_ref),
            ("model.layers.0.mlp.down_proj", n_q8_g128, w_down_ref),
        ):
            y_nax, y_pad = _simulate_affine8_nax_tiled_matmul(
                x,
                _read_plane_raw(pretiled_art, p_manifest, obj_name, "nax_codes"),
                _read_plane_raw(pretiled_art, p_manifest, obj_name, "nax_sb"),
                n_rows,
                k,
            )
            np.testing.assert_allclose(y_nax, x @ w_ref.T, rtol=5e-5, atol=5e-4)
            assert np.all(y_pad == 0.0)


def test_affine8_nax_tiled_rejects_high_planes_and_invalid_geometry(
    tmp_path: Path,
) -> None:
    dummy_art = tmp_path / "dummy_q8.omlxm5"
    dummy_art.write_bytes(b"\x00" * (m5_artifact.HEADER_BYTES + 4096))

    # 1) Invalid geometries rejected by both _expected_plane_bytes and decode_artifact_row
    for fmt, shape, padded_k in (
        ("oq_affine_q8_g64_bf16_v1", [16, 256], 256),     # k < 512
        ("oq_affine_q8_g128_bf16_v1", [16, 576], 640),    # k % 128 != 0
        ("oq_affine_q8_g64_bf16_v1", [2, 16, 512], 512),  # rank != 2
    ):
        bad_rec = {
            "id": 0,
            "name": "bad_q8",
            "format": fmt,
            "layout": "oq_nax_tiled_g64_v1",
            "shape": shape,
            "padded_k": padded_k,
            "planes": [],
        }
        with pytest.raises(ValueError, match="affine NAX tiled geometry mismatch"):
            m5_artifact._expected_plane_bytes(bad_rec)
        with pytest.raises(ValueError, match="affine NAX tiled geometry mismatch"):
            m5_artifact.decode_artifact_row(
                dummy_art, {"objects": [bad_rec]}, "bad_q8", 0, 0, 16
            )

    # 2) Spurious nax_high2 / nax_high1 plane or 4-bit nax_codes size rejected when bits == 8
    base_valid = {
        "id": 0,
        "name": "q8_obj",
        "format": "oq_affine_q8_g64_bf16_v1",
        "layout": "oq_nax_tiled_g64_v1",
        "shape": [16, 512],
        "padded_k": 512,
        "object_offset": 0,
        "object_bytes": 16 * 512 + 16 * 8 * 4,
        "object_sha256": "0" * 64,
        "source_tensors": ["q8_obj.weight", "q8_obj.scales", "q8_obj.biases"],
        "planes": [
            {"kind": "nax_codes", "offset": 0, "bytes": 16 * 512},
            {"kind": "nax_sb", "offset": 16 * 512, "bytes": 16 * 8 * 4},
        ],
    }
    m5_artifact._validate_object_contract(base_valid, 0)

    for high_kind in ("nax_high1", "nax_high2"):
        with_high = {
            **base_valid,
            "planes": [
                {"kind": "nax_codes", "offset": 0, "bytes": 16 * 512},
                {"kind": high_kind, "offset": 16 * 512, "bytes": 16 * 128},
                {"kind": "nax_sb", "offset": 16 * 512 + 16 * 128, "bytes": 16 * 8 * 4},
            ],
        }
        with pytest.raises(ValueError, match="quantized layout contract mismatch"):
            m5_artifact._validate_object_contract(with_high, 0)

    wrong_code_size = {
        **base_valid,
        "planes": [
            {"kind": "nax_codes", "offset": 0, "bytes": 16 * 512 // 2},
            {"kind": "nax_sb", "offset": 16 * 512 // 2, "bytes": 16 * 8 * 4},
        ],
    }
    with pytest.raises(ValueError, match="quantized plane size mismatch"):
        m5_artifact._validate_object_contract(wrong_code_size, 0)


def test_miv_v2_cli_defaults_qda_bf16_prerotate_dflash2_and_mtp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1) Case 1: unquantized BF16 checkpoint -> qda-search v2 rotates in FP32 BEFORE quantization
    bf16_src = _make_bf16_checkpoint(tmp_path / "bf16_v2_src")
    v2_art = tmp_path / "bf16_v2.miv"
    args = m5_artifact.build_parser().parse_args(
        [
            "qda-search",
            "--source",
            str(bf16_src),
            "--target-bpw",
            "4.5",
            "--output-artifact",
            str(v2_art),
            "--source-repo",
            "test/bf16-v2",
            "--nax-pretile",
            "--jobs",
            "2",
        ]
    )
    assert args.artifact_version == 2
    assert args.fwht64 is None
    assert args.fwht64_o_proj is True
    m5_artifact.command_qda_search(args)
    _ = capsys.readouterr()

    summary, manifest = m5_artifact.read_artifact(v2_art, verify_payload=True)
    assert v2_art.read_bytes()[:8] == b"MIV00001"
    assert summary["container_magic"] == "MIV00001"
    assert summary["container_version"] == 2
    assert summary["container_flags"] == (m5_artifact.FLAG_FWHT64 | m5_artifact.FLAG_NAX_LANE_V2)
    assert summary["schema"] == "miv-artifact-v2"
    assert manifest["converter"]["name"] == "miv-artifact"
    assert manifest["format_features"]["fwht64_prerotated"] is True
    assert manifest["format_features"]["nax_lane_layout"] == "pi64_quartet_v2"
    objs = {o["name"]: o for o in manifest["objects"]}
    assert objs["model.layers.0.mlp.down_proj"]["input_transform"] == "fwht64"
    assert objs["model.layers.0.mlp.down_proj"]["layout"] in (
        "oq_nax_lane_g64_v2",
        "oq_nax_lane_g128_v2",
    )
    assert objs["model.layers.0.self_attn.q_proj"].get("input_transform", "none") == "none"

    # 2) dflash2_bf16 profile auto-disables fwht64 even under v2 default
    df_src = _write_checkpoint(
        tmp_path / "dflash2_src",
        revision="rev-df2",
        config={"architectures": ["DFlash2DraftModel"], "model_type": "qwen3"},
        tensors={
            "layers.0.mlp.down_proj.weight": (
                "BF16",
                [16, 64],
                _bf16_bytes(np.ones((16, 64), dtype=np.float32)),
            ),
        },
    )
    df_out = tmp_path / "dflash2_v2.miv"
    m5_artifact.command_convert(
        m5_artifact.build_parser().parse_args(
            [
                "convert",
                "--source",
                str(df_src),
                "--output",
                str(df_out),
                "--source-repo",
                "test/dflash2",
                "--profile",
                "dflash2_bf16",
            ]
        )
    )
    _ = capsys.readouterr()
    df_sum, df_man = m5_artifact.read_artifact(df_out, verify_payload=True)
    assert df_sum["container_version"] == 2
    assert df_sum["container_flags"] == 0
    assert df_man["format_features"]["fwht64_prerotated"] is False
    assert all(o.get("input_transform", "none") == "none" for o in df_man["objects"])

    # 3) extract-mtp & bundle-mtp preserve v2 format/flags/input_transform
    mtp_ckpt = _make_oq_checkpoint(tmp_path / "oq_mtp_v2_src", include_mtp=True)
    full_v2 = tmp_path / "full_v2.miv"
    mtp_v2 = tmp_path / "mtp_v2.miv"
    m5_artifact.command_convert(
        m5_artifact.build_parser().parse_args(
            [
                "convert",
                "--source",
                str(mtp_ckpt),
                "--output",
                str(full_v2),
                "--source-repo",
                "test/oq-mtp-v2",
                "--nax-pretile",
                "--jobs",
                "2",
            ]
        )
    )
    _ = capsys.readouterr()
    m5_artifact.command_extract_mtp(
        m5_artifact.build_parser().parse_args(
            [
                "extract-mtp",
                "--source",
                str(full_v2),
                "--output",
                str(mtp_v2),
            ]
        )
    )
    _ = capsys.readouterr()
    mtp_sum, mtp_man = m5_artifact.read_artifact(mtp_v2, verify_payload=True)
    assert mtp_sum["container_magic"] == "MIV00001"
    assert mtp_sum["schema"] == "miv-artifact-v2"
    assert mtp_man["converter"]["name"] == "miv-artifact"
    assert mtp_sum["container_version"] == 2
    assert (mtp_sum["container_flags"] & m5_artifact.FLAG_NAX_LANE_V2) != 0
    assert mtp_man["objects"][0]["layout"] in ("oq_nax_lane_g64_v2", "oq_nax_lane_g128_v2")


def test_dual_magic_and_schema_branding_interop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import struct
    import zlib

    src = _make_oq_checkpoint(tmp_path / "brand_src", include_mtp=True)

    # 1) Default writes emit MIV00001 + miv-artifact-v{1,2} + converter.name == "miv-artifact"
    #    --legacy-magic emits OMLXM5A1 + omlx-m5-artifact-v{1,2} + converter.name == "omlx-m5-artifact"
    cases = [
        ("new_v2.miv", [], b"MIV00001", 2, "miv-artifact-v2", "miv-artifact"),
        ("new_v1.miv", ["--artifact-version", "1"], b"MIV00001", 1, "miv-artifact-v1", "miv-artifact"),
        ("legacy_v2.miv", ["--legacy-magic"], b"OMLXM5A1", 2, "omlx-m5-artifact-v2", "omlx-m5-artifact"),
        (
            "legacy_v1.miv",
            ["--artifact-version", "1", "--legacy-magic"],
            b"OMLXM5A1",
            1,
            "omlx-m5-artifact-v1",
            "omlx-m5-artifact",
        ),
    ]
    paths: dict[str, Path] = {}
    for filename, extra_args, exp_magic, exp_ver, exp_schema, exp_conv in cases:
        out = tmp_path / filename
        paths[filename] = out
        m5_artifact.command_convert(
            m5_artifact.build_parser().parse_args(
                [
                    "convert",
                    "--source",
                    str(src),
                    "--output",
                    str(out),
                    "--source-repo",
                    "test/brand-interop",
                    "--jobs",
                    "2",
                    *extra_args,
                ]
            )
        )
        _ = capsys.readouterr()
        assert out.read_bytes()[:8] == exp_magic
        summary, manifest = m5_artifact.read_artifact(out, verify_payload=True)
        assert summary["container_magic"] == exp_magic.decode("ascii")
        assert summary["container_version"] == exp_ver
        assert summary["schema"] == exp_schema
        assert manifest["converter"]["name"] == exp_conv

    # 2) pretile reads legacy OMLXM5A1 v1 and emits new MIV00001 v2 by default (or legacy with --legacy-magic)
    upgraded = tmp_path / "legacy_to_new_v2.miv"
    m5_artifact.command_pretile(
        m5_artifact.build_parser().parse_args(
            [
                "pretile",
                "--input",
                str(paths["legacy_v1.miv"]),
                "--output",
                str(upgraded),
                "--jobs",
                "2",
            ]
        )
    )
    _ = capsys.readouterr()
    assert upgraded.read_bytes()[:8] == b"MIV00001"
    up_sum, up_man = m5_artifact.read_artifact(upgraded, verify_payload=True)
    assert up_sum["container_magic"] == "MIV00001"
    assert up_sum["container_version"] == 2
    assert up_sum["schema"] == "miv-artifact-v2"
    assert up_man["converter"]["name"] == "miv-artifact"

    kept_legacy = tmp_path / "legacy_to_legacy_v1.miv"
    m5_artifact.command_pretile(
        m5_artifact.build_parser().parse_args(
            [
                "pretile",
                "--input",
                str(paths["legacy_v1.miv"]),
                "--output",
                str(kept_legacy),
                "--artifact-version",
                "1",
                "--legacy-magic",
                "--jobs",
                "2",
            ]
        )
    )
    _ = capsys.readouterr()
    assert kept_legacy.read_bytes()[:8] == b"OMLXM5A1"
    kl_sum, kl_man = m5_artifact.read_artifact(kept_legacy, verify_payload=True)
    assert kl_sum["container_magic"] == "OMLXM5A1"
    assert kl_sum["container_version"] == 1
    assert kl_sum["schema"] == "omlx-m5-artifact-v1"
    assert kl_man["converter"]["name"] == "omlx-m5-artifact"

    # 3) extract-mtp and bundle-mtp support both reading legacy and emitting new/legacy
    mtp_legacy = tmp_path / "mtp_legacy.miv"
    m5_artifact.command_extract_mtp(
        m5_artifact.build_parser().parse_args(
            [
                "extract-mtp",
                "--source",
                str(paths["legacy_v1.miv"]),
                "--output",
                str(mtp_legacy),
                "--legacy-magic",
            ]
        )
    )
    _ = capsys.readouterr()
    assert mtp_legacy.read_bytes()[:8] == b"OMLXM5A1"
    ml_sum, ml_man = m5_artifact.read_artifact(mtp_legacy, verify_payload=True)
    assert ml_sum["schema"] == "omlx-m5-artifact-v1"
    assert ml_man["converter"]["name"] == "omlx-m5-artifact"

    bundled_new = tmp_path / "bundled_new.miv"
    m5_artifact.command_bundle_mtp(
        m5_artifact.build_parser().parse_args(
            [
                "bundle-mtp",
                "--base",
                str(paths["legacy_v1.miv"]),
                "--mtp",
                str(mtp_legacy),
                "--output",
                str(bundled_new),
            ]
        )
    )
    _ = capsys.readouterr()
    assert bundled_new.read_bytes()[:8] == b"MIV00001"
    bn_sum, bn_man = m5_artifact.read_artifact(bundled_new, verify_payload=True)
    assert bn_sum["schema"] == "miv-artifact-v1"
    assert bn_man["converter"]["name"] == "miv-artifact"

    # 4) Reject invalid magics (including rejected alternate magic) and version/schema mismatches
    for bad_magic in (b"MIVART" + b"01", b"BADMAGIC"):
        bad_path = tmp_path / f"bad_magic_{bad_magic.decode('ascii')}.miv"
        raw = bytearray(paths["new_v2.miv"].read_bytes())
        raw[:8] = bad_magic
        struct.pack_into("<I", raw, 56, zlib.crc32(raw[:56]) & 0xFFFFFFFF)
        bad_path.write_bytes(raw)
        with pytest.raises(ValueError, match="unsupported artifact header"):
            m5_artifact.read_artifact(bad_path, verify_payload=False)

    def _rewrite_schema(src_art: Path, dst_art: Path, new_schema: str) -> None:
        raw = src_art.read_bytes()
        hdr = m5_artifact.HEADER_STRUCT.unpack(raw[: m5_artifact.HEADER_BYTES])
        magic, ver, _, m_off, m_len, old_pay_off, pay_len, _, _, _, flags = hdr
        man = json.loads(raw[m_off : m_off + m_len])
        man["schema"] = new_schema
        enc = m5_artifact.canonical_json(man)
        pay_off = m5_artifact.align_up(m5_artifact.HEADER_BYTES + len(enc), m5_artifact.PAYLOAD_ALIGNMENT)
        m_crc = m5_artifact.crc32(enc)
        prefix = m5_artifact.HEADER_STRUCT.pack(
            magic, ver, m5_artifact.HEADER_BYTES, m5_artifact.HEADER_BYTES,
            len(enc), pay_off, pay_len, len(man["objects"]), m_crc, 0, flags
        )
        h_crc = m5_artifact.crc32(prefix[:56])
        full_hdr = m5_artifact.HEADER_STRUCT.pack(
            magic, ver, m5_artifact.HEADER_BYTES, m5_artifact.HEADER_BYTES,
            len(enc), pay_off, pay_len, len(man["objects"]), m_crc, h_crc, flags
        )
        dst_art.write_bytes(
            full_hdr + enc + bytes(pay_off - m5_artifact.HEADER_BYTES - len(enc)) + raw[old_pay_off : old_pay_off + pay_len]
        )

    for src_key, bad_schema in (
        ("new_v1.miv", "miv-artifact-v2"),
        ("legacy_v1.miv", "omlx-m5-artifact-v2"),
        ("new_v2.miv", "miv-artifact-v1"),
        ("legacy_v2.miv", "omlx-m5-artifact-v1"),
        ("new_v2.miv", "bogus-artifact-v2"),
    ):
        dst = tmp_path / f"mismatch_{src_key}_{bad_schema}.miv"
        _rewrite_schema(paths[src_key], dst, bad_schema)
        with pytest.raises(ValueError, match="artifact manifest contract mismatch"):
            m5_artifact.read_artifact(dst, verify_payload=False)


# ---------------------------------------------------------------------------
# Stage-2 P3: Qwen4 HC MIVFP4+FWHT64, MoE Gate/Up Co-Location & Surgical Repack
# ---------------------------------------------------------------------------


def _import_encoder_and_repacker():
    enc_dir = str(REPO_ROOT / "encoder")
    tools_dir = str(REPO_ROOT / "tools")
    for p in (enc_dir, tools_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    import m5_mivfp4_quantize as enc_mod
    import repack_qwen4_p3 as repack_mod

    return enc_mod, repack_mod


def _make_mini_qwen4_bf16_checkpoint(
    model_dir: Path,
    *,
    outlier_hc_tensor: str | None = None,
) -> Path:
    """Create a synthetic mini-Qwen4 (Trunk 2L: GDN + QSA + MoE + final_hc + MTP L0 + mtp_hc)."""
    rng = np.random.default_rng(20261202)
    h, f, e, streams, rank = 128, 64, 4, 4, 64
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
        num_experts_per_tok=2,
        moe_intermediate_size=f,
        shared_expert_intermediate_size=f,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        ple_layer_ids=[1],
        ple_embed_dim=h,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        split_ngram_parts=2,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_compress_ratio=2,
        indexer_budget=4,
        output_gate_type="sigmoid",
        rms_norm_eps=1.0e-6,
        max_position_embeddings=4096,
        eos_token_id=7,
        vocab_size=128,
        hidden_act="silu",
        partial_rotary_factor=0.5,
        rope_theta=10000,
        tie_word_embeddings=False,
        mtp_num_hidden_layers=1,
    )
    tensors: dict[str, tuple[str, list[int], bytes]] = {}

    def add_bf16(name: str, shape: tuple[int, ...], vals: np.ndarray | None = None) -> None:
        arr = (
            np.asarray(vals, dtype=np.float32)
            if vals is not None
            else rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        )
        tensors[name] = ("BF16", list(shape), _bf16_bytes(arr))

    def add_hc(prefix: str, inject: bool = True) -> None:
        add_bf16(prefix + "hc_norm.weight", (streams * h,), np.full((streams * h,), 0.02, dtype=np.float32))
        for leaf, shp in (
            ("input_mix_weight_down.weight", (rank, streams * h)),
            ("input_mix_weight_up.weight", (streams * h, rank)),
        ):
            tname = prefix + leaf
            if tname == outlier_hc_tensor:
                # Construct a post-FWHT64 high-outlier matrix: 1 spike (18.0) + 15 mid-gap values
                # (2.0) per 16-element sub-group -> exact ~15.6 dB SQNR (<< 18.5 dB Auto-Q8 guard!).
                sub16 = np.array([18.0] + [2.0] * 15, dtype=np.float32)
                rot_pattern = np.tile(sub16, (shp[0], shp[1] // 16)).astype(np.float32)
                # FWHT-64 is an involution: bf16_w = FWHT64(rot_pattern) => FWHT64(bf16_w) == rot_pattern
                logical_w = rot_pattern.copy()
                m5_artifact.fwht64_f32_inplace(logical_w)
                add_bf16(tname, shp, logical_w)
            else:
                add_bf16(tname, shp)
        if inject:
            add_bf16(prefix + "block_inject_weight.weight", (streams, streams * h))

    root = "model.language_model."
    add_bf16(root + "embed_tokens.weight", (128, h))
    add_bf16("lm_head.weight", (128, h))
    add_hc(root + "hyper_connection_mixer.", inject=False)

    for i in range(2):
        lp = root + f"layers.{i}."
        add_hc(lp + "attn_hyper_connection.", inject=True)
        add_hc(lp + "mlp_hyper_connection.", inject=True)
        if i == 0:
            for leaf, n_out in (
                ("in_proj_qkv", 256),
                ("in_proj_z", 128),
                ("in_proj_a", 4),
                ("in_proj_b", 4),
            ):
                add_bf16(lp + f"linear_attn.{leaf}.weight", (n_out, h))
            add_bf16(lp + "linear_attn.out_proj.weight", (h, 128))
            add_bf16(lp + "linear_attn.norm.weight", (32,))
            add_bf16(lp + "linear_attn.A_log", (4,))
            add_bf16(lp + "linear_attn.dt_bias", (4,))
            add_bf16(lp + "linear_attn.conv1d.weight", (256, 1, 4))

            pre = lp + "ple."
            for leaf, shp in (
                ("key_proj", (streams * h, h)),
                ("value_proj", (h, h)),
                ("conv1d", (streams * h, 1, 4)),
                ("norm_key", (streams * h,)),
                ("norm_query", (streams * h,)),
                ("norm_conv", (streams * h,)),
            ):
                add_bf16(pre + leaf + ".weight", shp)
            ep = pre + "ple_embedding."
            for leaf, vals in (
                ("layer_multipliers", [2**62 + 17, 314159, 27183]),
                ("ngram_heads_offsets", [0, 17, 36, 59]),
                ("ngram_heads_vocab_sizes", [17, 19, 23, 29]),
            ):
                tensors[ep + leaf] = ("I64", [len(vals)], np.array(vals, dtype="<i8").tobytes())
            for j in range(2):
                add_bf16(ep + f"ngram_embedding.shard_{j}.weight", (24, 32))
        else:
            ap = lp + "self_attn."
            for leaf, shp in (
                ("q_proj", (256, h)),
                ("k_proj", (64, h)),
                ("v_proj", (64, h)),
                ("o_proj", (h, 128)),
                ("q_norm", (64,)),
                ("k_norm", (64,)),
                ("indexer.index_qk_proj", (96, h)),
                ("indexer.q_layernorm", (32,)),
                ("indexer.k_layernorm", (32,)),
            ):
                add_bf16(ap + leaf + ".weight", shp)
        mp = lp + "mlp."
        add_bf16(mp + "gate.weight", (e, h))
        add_bf16(mp + "experts.gate_up_proj", (e, 2 * f, h))
        add_bf16(mp + "experts.down_proj", (e, h, f))
        add_bf16(mp + "shared_expert_gate.weight", (1, h))
        for leaf, shp in (("gate_proj", (f, h)), ("up_proj", (f, h)), ("down_proj", (h, f))):
            add_bf16(mp + "shared_expert." + leaf + ".weight", shp)

    add_hc("mtp.hyper_connection_mixer.", inject=False)
    for leaf, shp in (
        ("pre_fc_norm_embedding", (h,)),
        ("pre_fc_norm_hidden", (h * streams,)),
        ("fc_embedding", (h, h)),
        ("fc_hidden", (h, h)),
    ):
        add_bf16("mtp." + leaf + ".weight", shp)
    src_l1_prefix = root + "layers.1."
    for k, entry in list(tensors.items()):
        if k.startswith(src_l1_prefix):
            mtp_k = "mtp.layers.0." + k[len(src_l1_prefix) :]
            if mtp_k == outlier_hc_tensor:
                continue
            # Ensure MTP HC weights don't accidentally inherit the trunk outlier matrix
            if k == outlier_hc_tensor:
                add_bf16(mtp_k, tuple(entry[1]))
            else:
                tensors[mtp_k] = entry

    ckpt = _write_checkpoint(
        model_dir,
        revision="rev-mini-qwen4-p3",
        config={"model_type": "qwen4_exp", "text_config": cfg},
        tensors=tensors,
    )
    (ckpt / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (ckpt / "tokenizer_config.json").write_text('{"model_max_length":4096}\n', encoding="utf-8")
    return ckpt


def test_p3_packer_hc_fwht64_eligibility_and_colocated_plane_specs() -> None:
    fmt = "mivfp4_gauss_g64_s16_v1"
    for hc_name, shp in (
        ("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down", (320, 10240)),
        ("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up", (10240, 320)),
        ("model.language_model.hyper_connection_mixer.input_mix_weight_down", (320, 10240)),
        ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up", (10240, 320)),
        ("mtp.hyper_connection_mixer.input_mix_weight_down", (320, 10240)),
    ):
        # Default behavior: FWHT-64 remains disabled unless opted in
        assert not m5_artifact.is_fwht64_eligible(
            hc_name, shp, fmt, profile="oq_affine", fwht64=True
        )
        # Opt-in: enabled when K % 64 == 0
        assert m5_artifact.is_fwht64_eligible(
            hc_name, shp, fmt, profile="oq_affine", fwht64=True, fwht64_qwen4_hc=True
        )
        # Disabled if fwht64 itself is False
        assert not m5_artifact.is_fwht64_eligible(
            hc_name, shp, fmt, profile="oq_affine", fwht64=False, fwht64_qwen4_hc=True
        )

    # Non-divisible-by-64 K and block_inject_weight must stay ineligible
    assert not m5_artifact.is_fwht64_eligible(
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up",
        (10240, 300),
        fmt,
        profile="oq_affine",
        fwht64=True,
        fwht64_qwen4_hc=True,
        allow_pad64=True,
    )
    assert not m5_artifact.is_fwht64_eligible(
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight",
        (4, 10240),
        fmt,
        profile="oq_affine",
        fwht64=True,
        fwht64_qwen4_hc=True,
    )

    # Exact Qwen3.8-Flash-Next co-located plane byte formulas: [512, 640, 2560]
    coloc_specs = m5_artifact._plan_plane_specs(
        fmt, "mivfp4_expert_gate_up_colocated_g64_v1", [512, 640, 2560], 2560
    )
    assert coloc_specs == [
        ("nax_codes", 512 * 40 * 40 * 1024),
        ("nax_ms", 512 * 40 * 160 * 32),
    ]
    alias_specs = m5_artifact._plan_plane_specs(
        fmt, "mivfp4_expert_colocated_alias_v1", [512, 640, 2560], 2560
    )
    assert alias_specs == [("colocated_alias", 256)]

    # Bit-exact lossless interleave / de-interleave roundtrip (including padded N=20 -> 32)
    rng = np.random.default_rng(99)
    for num_e, n_rows, padded_k in ((4, 64, 128), (3, 20, 192)):
        padded_n = m5_artifact.align_up(n_rows, 16)
        tiles_n = padded_n // 16
        groups = padded_k // 64
        g_c = rng.integers(0, 256, size=(num_e, tiles_n, groups, 16, 32), dtype=np.uint8)
        u_c = rng.integers(0, 256, size=(num_e, tiles_n, groups, 16, 32), dtype=np.uint8)
        g_m = rng.integers(0, 2**32, size=(num_e, groups, padded_n), dtype=np.uint32)
        u_m = rng.integers(0, 2**32, size=(num_e, groups, padded_n), dtype=np.uint32)

        col_c = m5_artifact.interleave_mivfp4_expert_gate_up_codes(
            g_c, u_c, num_experts=num_e, expert_rows=n_rows, padded_k=padded_k
        )
        col_m = m5_artifact.interleave_mivfp4_expert_gate_up_ms(
            g_m, u_m, num_experts=num_e, expert_rows=n_rows, padded_k=padded_k
        )
        assert col_c.shape == (num_e, tiles_n, groups, 2, 512)
        assert col_m.shape == (num_e, groups, padded_n // 4, 2, 4)

        dg_c, du_c, dg_m, du_m = m5_artifact.deinterleave_mivfp4_expert_gate_up_planes(
            col_c, col_m, num_experts=num_e, expert_rows=n_rows, padded_k=padded_k
        )
        assert np.array_equal(dg_c, g_c)
        assert np.array_equal(du_c, u_c)
        assert np.array_equal(dg_m, g_m)
        assert np.array_equal(du_m, u_m)


def _verify_miv_dir_artifacts(
    model_dir: Path, *, use_read_artifact: bool = False
) -> tuple[dict[str, tuple[dict[str, Any], dict[str, Any]]], dict[str, dict[str, Any]], dict[str, Path]]:
    """Verify `model.miv` plus optional `mtp.miv`/`engram.miv` and merge their objects."""
    reader = m5_artifact.read_artifact if use_read_artifact else m5_artifact.verify_artifact
    artifacts: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    merged_objs: dict[str, dict[str, Any]] = {}
    owners: dict[str, Path] = {}
    for fname in ("model.miv", "mtp.miv", "engram.miv"):
        fpath = model_dir / fname
        if fname == "model.miv" or fpath.is_file():
            summary, manifest = reader(fpath, verify_payload=True)
            artifacts[fname] = (summary, manifest)
            for obj in manifest["objects"]:
                name = str(obj["name"])
                merged_objs[name] = obj
                owners[name] = fpath
    return artifacts, merged_objs, owners


def test_p3_encoder_quantize_qwen4_hc_optin_preserves_default_and_inject_q8(
    tmp_path: Path,
) -> None:
    enc_mod, _ = _import_encoder_and_repacker()
    bf16_dir = _make_mini_qwen4_bf16_checkpoint(tmp_path / "bf16_qwen4")

    # 1) Explicit v1 compat (`quantize_qwen4_hc="q8"`, `colocate_moe_gate_up=False`):
    #    all HC matrices remain Q8 without FWHT-64 and routed MoE stays split.
    out_v1 = tmp_path / "v1_compat_miv"
    enc_mod.quantize_to_mivfp4(
        bf16_dir,
        out_v1,
        tier="mivfp4e",
        closed_loop=False,
        preserve_mtp=True,
        fwht64=True,
        quantize_qwen4_hc="q8",
        colocate_moe_gate_up=False,
        nax_pretile=True,
        jobs=1,
    )
    _, v1_objs, _ = _verify_miv_dir_artifacts(out_v1)
    for obj in v1_objs.values():
        use = m5_artifact.infer_weight_use(obj["name"])
        if use in ("qwen4_hc_down", "qwen4_hc_up", "qwen4_hc_inject"):
            assert obj["format"] == "oq_affine_q8_g64_bf16_v1"
            assert obj.get("input_transform", "none") == "none"

    # 2) Explicit `quantize_qwen4_hc="mivfp4_fwht64"` + `keep_mtp_hc_q8=False`:
    #    all 16 trunk + MTP HC down/up -> MIVFP4+FWHT64, inject stays Q8.
    plan = enc_mod.plan_mivfp4_encode(
        bf16_dir,
        tier="mivfp4e",
        closed_loop=False,
        preserve_mtp=True,
        fwht64=True,
        nax_pretile=True,
        quantize_qwen4_hc="mivfp4_fwht64",
        keep_mtp_hc_q8=False,
    )
    assert plan["valid"] is True

    out_hc = tmp_path / "hc_mivfp4_miv"
    enc_mod.quantize_to_mivfp4(
        bf16_dir,
        out_hc,
        tier="mivfp4e",
        closed_loop=False,
        preserve_mtp=True,
        fwht64=True,
        nax_pretile=True,
        quantize_qwen4_hc="mivfp4_fwht64",
        keep_mtp_hc_q8=False,
        jobs=1,
    )
    hc_arts, hc_objs, _ = _verify_miv_dir_artifacts(out_hc)
    assert "mtp.miv" in hc_arts
    hc_down_up_count = 0
    hc_inject_count = 0
    for obj in hc_objs.values():
        use = m5_artifact.infer_weight_use(obj["name"])
        if use in ("qwen4_hc_down", "qwen4_hc_up"):
            hc_down_up_count += 1
            assert obj["format"] == "mivfp4_gauss_g64_s16_v1"
            assert obj["layout"] == "mivfp4_nax_lane_g64_v2"
            assert obj.get("input_transform") == "fwht64"
        elif use == "qwen4_hc_inject":
            hc_inject_count += 1
            assert obj["format"] == "oq_affine_q8_g64_bf16_v1"
            assert obj.get("input_transform", "none") == "none"
    assert hc_down_up_count == 16  # 2 trunk layers * 4 + final_hc * 2 + mtp L0 * 4 + mtp_hc * 2
    assert hc_inject_count == 6
    all_fwht_targets: set[str] = set()
    for _, man in hc_arts.values():
        all_fwht_targets.update(man.get("format_features", {}).get("fwht64_targets", ()))
    assert "qwen4_hc_down" in all_fwht_targets
    assert "qwen4_hc_up" in all_fwht_targets


def test_p3_encoder_qwen4_default_single_pass_recipe_dry_run_snr_fallback_and_v1_compat(
    tmp_path: Path,
) -> None:
    enc_mod, _ = _import_encoder_and_repacker()
    bf16_dir = _make_mini_qwen4_bf16_checkpoint(tmp_path / "bf16_qwen4_clean")

    # 1) CLI parser defaults on both encoder and packer CLIs match P3 defaults
    enc_args = enc_mod._build_cli_parser().parse_args(["--source", str(bf16_dir)])
    assert enc_args.quantize_qwen4_hc == "auto"
    assert enc_args.keep_mtp_hc_q8 is True
    assert enc_args.hc_snr_fallback_db == pytest.approx(18.0)
    assert enc_args.colocate_moe_gate_up is None

    pack_args = m5_artifact.build_parser().parse_args(
        ["quantize-mivfp4", "--source", str(bf16_dir)]
    )
    assert pack_args.quantize_qwen4_hc == "auto"
    assert pack_args.keep_mtp_hc_q8 is True
    assert pack_args.hc_snr_fallback_db == pytest.approx(18.0)
    assert pack_args.colocate_moe_gate_up is None

    # 2) Default --dry-run (zero P3 flags) matches actual single-pass P3 encode 100%
    dry_plan = enc_mod.plan_mivfp4_encode(
        bf16_dir,
        tier="mivfp4e",
        closed_loop=False,
        preserve_mtp=True,
    )
    assert dry_plan["valid"] is True
    assert dry_plan["features"]["colocated_moe_gate_up"] is True
    assert dry_plan["features"]["qwen4_hc_quant"] == "mivfp4_fwht64"
    assert dry_plan["features"]["keep_mtp_hc_q8"] is True
    assert dry_plan["pass2_artifact"]["colocated_moe_pairs"] == 3

    out_p3 = tmp_path / "out_default_p3"
    rep_p3 = enc_mod.quantize_to_mivfp4(
        bf16_dir,
        out_p3,
        tier="mivfp4e",
        closed_loop=False,
        preserve_mtp=True,
        jobs=2,
    )
    p3_arts, objs_p3, p3_owners = _verify_miv_dir_artifacts(out_p3)
    _, man_p3 = p3_arts["model.miv"]
    p2 = dry_plan["pass2_artifact"]
    ple_meta_suffixes = (
        ".ple.ple_embedding.layer_multipliers",
        ".ple.ple_embedding.ngram_heads_offsets",
        ".ple.ple_embedding.ngram_heads_vocab_sizes",
        ".ple.ple_embedding.ngram_embedding.weight_scale",
    )
    model_obj_names = {str(o["name"]) for o in man_p3["objects"]}
    engram_dup_bytes = 0
    if "engram.miv" in p3_arts:
        engram_man = p3_arts["engram.miv"][1]
        overlap = {str(o["name"]) for o in engram_man["objects"]} & model_obj_names
        assert all(n.endswith(ple_meta_suffixes) for n in overlap), (
            f"unexpected model/engram object overlap: {sorted(overlap)}"
        )
        engram_dup_bytes = sum(
            int(o["object_bytes"])
            for o in engram_man["objects"]
            if str(o["name"]) in overlap
        )
    assert len(objs_p3) == p2["object_count"]
    assert sum(len(m["bindings"]) for _, m in p3_arts.values()) == p2["binding_count"]
    comp_counts = p2["component_object_counts"]
    assert len(p3_arts["mtp.miv"][1]["objects"]) == comp_counts["mtp"]
    total_dedup_payload = sum(int(s["payload_bytes"]) for s, _ in p3_arts.values()) - engram_dup_bytes
    assert abs(total_dedup_payload - int(p2["base_payload_bytes"])) <= 256 * len(p3_arts)
    p3_fmt_hist: dict[str, int] = {}
    p3_lay_hist: dict[str, int] = {}
    for o in objs_p3.values():
        p3_fmt_hist[str(o["format"])] = p3_fmt_hist.get(str(o["format"]), 0) + 1
        p3_lay_hist[str(o["layout"])] = p3_lay_hist.get(str(o["layout"]), 0) + 1
    assert p3_fmt_hist == p2["format_histogram"]
    assert p3_lay_hist == p2["layout_histogram"]
    assert rep_p3["colocated_moe_pairs"] == 3
    assert rep_p3["hc_snr_fallbacks"] == []
    assert man_p3["format_features"]["colocated_moe_gate_up"] is True
    assert man_p3["format_features"]["qwen4_hc_quant"] == "mivfp4_fwht64"

    trunk_hc_mivfp4 = 0
    mtp_hc_q8 = 0
    inject_q8 = 0
    shared_indep = 0
    for name, o in objs_p3.items():
        use = m5_artifact.infer_weight_use(name)
        is_mtp = m5_artifact._is_mtp_object_name(name)
        if use in ("qwen4_hc_down", "qwen4_hc_up"):
            if is_mtp:
                mtp_hc_q8 += 1
                assert o["format"] == "oq_affine_q8_g64_bf16_v1"
                assert o["layout"] == "oq_nax_lane_g64_v2"
                assert o.get("input_transform", "none") == "none"
            else:
                trunk_hc_mivfp4 += 1
                assert o["format"] == "mivfp4_gauss_g64_s16_v1"
                assert o["layout"] == "mivfp4_nax_lane_g64_v2"
                assert o.get("input_transform") == "fwht64"
        elif use == "qwen4_hc_inject":
            inject_q8 += 1
            assert o["format"] == "oq_affine_q8_g64_bf16_v1"
            assert o.get("input_transform", "none") == "none"
        elif use in ("moe_shared_expert_gate", "moe_shared_expert_up"):
            shared_indep += 1
            assert o["layout"] == "mivfp4_nax_lane_g64_v2"
    assert trunk_hc_mivfp4 == 10
    assert mtp_hc_q8 == 6
    assert inject_q8 == 6
    assert shared_indep == 6

    expected_pairs = [
        (
            "model.language_model.layers.0.mlp.switch_mlp.gate_proj",
            "model.language_model.layers.0.mlp.switch_mlp.up_proj",
        ),
        (
            "model.language_model.layers.1.mlp.switch_mlp.gate_proj",
            "model.language_model.layers.1.mlp.switch_mlp.up_proj",
        ),
        (
            "mtp.layers.0.mlp.switch_mlp.gate_proj",
            "mtp.layers.0.mlp.switch_mlp.up_proj",
        ),
    ]
    for g_name, u_name in expected_pairs:
        assert objs_p3[g_name]["layout"] == "mivfp4_expert_gate_up_colocated_g64_v1"
        u_obj = objs_p3[u_name]
        assert u_obj["layout"] == "mivfp4_expert_colocated_alias_v1"
        assert u_obj["colocated_with"] == g_name
        assert u_obj["object_bytes"] == 256
        assert u_obj["planes"][0]["kind"] == "colocated_alias"
        assert u_obj["planes"][0]["bytes"] == 256

    # 3) Explicit `--quantize-qwen4-hc q8 --no-colocate-moe-gate-up` produces valid split v1
    #    and matches single-pass co-located MoE gate/up rows bit-for-bit (0-ULP).
    v1_args = enc_mod._build_cli_parser().parse_args(
        [
            "--source",
            str(bf16_dir),
            "--quantize-qwen4-hc",
            "q8",
            "--no-colocate-moe-gate-up",
        ]
    )
    assert v1_args.quantize_qwen4_hc == "q8"
    assert v1_args.colocate_moe_gate_up is False

    out_v1 = tmp_path / "out_v1_split"
    enc_mod.quantize_to_mivfp4(
        bf16_dir,
        out_v1,
        tier="mivfp4e",
        closed_loop=False,
        preserve_mtp=True,
        quantize_qwen4_hc="q8",
        colocate_moe_gate_up=False,
        jobs=1,
    )
    v1_arts, objs_v1, v1_owners = _verify_miv_dir_artifacts(out_v1)
    _, man_v1 = v1_arts["model.miv"]
    assert not man_v1["format_features"].get("colocated_moe_gate_up", False)
    for g_name, u_name in expected_pairs:
        assert objs_v1[g_name]["layout"] == "mivfp4_expert_nax_lane_g64_v2"
        assert objs_v1[u_name]["layout"] == "mivfp4_expert_nax_lane_g64_v2"
        g_p3_path = p3_owners[g_name]
        u_p3_path = p3_owners[u_name]
        g_v1_path = v1_owners[g_name]
        u_v1_path = v1_owners[u_name]
        g_p3_man = p3_arts[g_p3_path.name][1]
        u_p3_man = p3_arts[u_p3_path.name][1]
        g_v1_man = v1_arts[g_v1_path.name][1]
        u_v1_man = v1_arts[u_v1_path.name][1]
        num_e, n_rows, _ = objs_p3[g_name]["shape"]
        pk = int(objs_p3[g_name]["padded_k"])
        for e_idx in (0, num_e - 1):
            for r_in_e in (0, n_rows - 1):
                row = e_idx * n_rows + r_in_e
                assert m5_artifact.decode_artifact_row(
                    g_p3_path, g_p3_man, g_name, row, 0, pk
                ) == m5_artifact.decode_artifact_row(
                    g_v1_path, g_v1_man, g_name, row, 0, pk
                )
                assert m5_artifact.decode_artifact_row(
                    u_p3_path, u_p3_man, u_name, row, 0, pk
                ) == m5_artifact.decode_artifact_row(
                    u_v1_path, u_v1_man, u_name, row, 0, pk
                )

    # 4) Coupled-pair HC SNR fallback (< 18.0 dB): when either down or up in an
    #    HC module triggers fallback, BOTH (down, up) fall back together to Q8
    #    (oq_nax_lane_g64_v2, input_transform="none") without breaking container
    #    or leaving mixed half-Q8 / half-MIVFP4 pairs off the fast kernels.
    outlier_mod = "model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_down"
    outlier_pair = "model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_up"
    bf16_outlier = _make_mini_qwen4_bf16_checkpoint(
        tmp_path / "bf16_qwen4_outlier",
        outlier_hc_tensor=outlier_mod + ".weight",
    )
    out_fb = tmp_path / "out_p3_snr_fallback"
    rep_fb = enc_mod.quantize_to_mivfp4(
        bf16_outlier,
        out_fb,
        tier="mivfp4e",
        closed_loop=False,
        preserve_mtp=True,
        jobs=2,
    )
    _, man_fb = m5_artifact.verify_artifact(out_fb / "model.miv", verify_payload=True)
    objs_fb = {o["name"]: o for o in man_fb["objects"]}
    bindings_fb = {b["name"]: b for b in man_fb["bindings"]}
    fb_by_name = {e["name"]: e for e in rep_fb["hc_snr_fallbacks"]}
    assert sorted(fb_by_name) == sorted([outlier_mod, outlier_pair])
    assert fb_by_name[outlier_mod]["effective_sqnr_db"] < 18.0
    assert "coupled_pair_of" not in fb_by_name[outlier_mod]
    assert fb_by_name[outlier_pair]["coupled_pair_of"] == outlier_mod
    for mod_name in (outlier_mod, outlier_pair):
        assert objs_fb[mod_name]["format"] == "oq_affine_q8_g64_bf16_v1"
        assert objs_fb[mod_name]["layout"] == "oq_nax_lane_g64_v2"
        assert objs_fb[mod_name].get("input_transform", "none") == "none"
        assert bindings_fb[mod_name]["format"] == "oq_affine_q8_g64_bf16_v1"
    # All other non-MTP HC pairs stay homogeneous MIVFP4+FWHT64; all injects stay Q8 none.
    for o in man_fb["objects"]:
        oname = o["name"]
        ouse = m5_artifact.infer_weight_use(oname)
        if ouse == "qwen4_hc_inject":
            assert o["format"] == "oq_affine_q8_g64_bf16_v1"
            assert o.get("input_transform", "none") == "none"
        elif ouse in ("qwen4_hc_down", "qwen4_hc_up") and not m5_artifact._is_mtp_object_name(oname):
            if oname in (outlier_mod, outlier_pair):
                assert o["format"] == "oq_affine_q8_g64_bf16_v1"
            else:
                assert o["format"] == "mivfp4_gauss_g64_s16_v1"
                assert o["layout"] == "mivfp4_nax_lane_g64_v2"
                assert o.get("input_transform") == "fwht64"
    assert man_fb["format_features"]["colocated_moe_gate_up"] is True
    assert man_fb["format_features"]["qwen4_hc_quant"] == "mivfp4_fwht64"
    # Verify decoded fallback rows for BOTH down & coupled up match BF16 with Q8 fidelity (> 40 dB)
    bf16_src = m5_artifact.SafeTensorSource(bf16_outlier, None, windowed=True)
    try:
        for mod_name in (outlier_mod, outlier_pair):
            bf16_w = m5_artifact._read_raw_float_or_fp8_f32(bf16_src, mod_name + ".weight")
            dec_row = np.asarray(
                m5_artifact.decode_artifact_row(
                    out_fb / "model.miv", man_fb, mod_name, 0, 0, bf16_w.shape[1]
                ),
                dtype=np.float32,
            )
            fb_sqnr = 10.0 * np.log10(
                float(np.sum(bf16_w[0] ** 2))
                / max(float(np.sum((dec_row - bf16_w[0]) ** 2)), 1e-12)
            )
            assert fb_sqnr >= 40.0
    finally:
        bf16_src.close()

    # Reverse direction: outlier on input_mix_weight_up couples input_mix_weight_down to Q8 as well
    outlier_up = "model.language_model.hyper_connection_mixer.input_mix_weight_up"
    outlier_dn = "model.language_model.hyper_connection_mixer.input_mix_weight_down"
    bf16_outlier_up = _make_mini_qwen4_bf16_checkpoint(
        tmp_path / "bf16_qwen4_outlier_up",
        outlier_hc_tensor=outlier_up + ".weight",
    )
    out_fb_up = tmp_path / "out_p3_snr_fallback_up"
    rep_fb_up = enc_mod.quantize_to_mivfp4(
        bf16_outlier_up,
        out_fb_up,
        tier="mivfp4e",
        closed_loop=False,
        preserve_mtp=True,
        jobs=2,
    )
    _, man_fb_up = m5_artifact.verify_artifact(out_fb_up / "model.miv", verify_payload=True)
    objs_fb_up = {o["name"]: o for o in man_fb_up["objects"]}
    fb_up_by_name = {e["name"]: e for e in rep_fb_up["hc_snr_fallbacks"]}
    assert sorted(fb_up_by_name) == sorted([outlier_dn, outlier_up])
    assert fb_up_by_name[outlier_up]["effective_sqnr_db"] < 18.0
    assert "coupled_pair_of" not in fb_up_by_name[outlier_up]
    assert fb_up_by_name[outlier_dn]["coupled_pair_of"] == outlier_up
    for mod_name in (outlier_dn, outlier_up):
        assert objs_fb_up[mod_name]["format"] == "oq_affine_q8_g64_bf16_v1"
        assert objs_fb_up[mod_name]["layout"] == "oq_nax_lane_g64_v2"
        assert objs_fb_up[mod_name].get("input_transform", "none") == "none"

    # Contract self-check rejects heterogeneous (half-MIVFP4 / half-Q8) HC pairs & non-Q8 injects
    mixed_recs = [
        {
            "name": outlier_mod,
            "format": "mivfp4_gauss_g64_s16_v1",
            "layout": "mivfp4_nax_lane_g64_v2",
            "input_transform": "fwht64",
        },
        {
            "name": outlier_pair,
            "format": "oq_affine_q8_g64_bf16_v1",
            "layout": "oq_nax_lane_g64_v2",
        },
    ]
    with pytest.raises(ValueError, match="pair homogeneity violation"):
        enc_mod._validate_qwen4_hc_fast_kernel_contract(mixed_recs, nax_pretile=True)
    bad_inj_recs = [
        {
            "name": "model.language_model.layers.0.attn_hyper_connection.block_inject_weight",
            "format": "mivfp4_gauss_g64_s16_v1",
            "layout": "mivfp4_nax_lane_g64_v2",
            "input_transform": "fwht64",
        }
    ]
    with pytest.raises(ValueError, match="contract violation"):
        enc_mod._validate_qwen4_hc_fast_kernel_contract(bad_inj_recs, nax_pretile=True)

    # 5) MIVFP4Manager estimate uses P3 auto defaults cleanly
    est_p3 = enc_mod.estimate_mivfp4_job(bf16_dir, tier="mivfp4e", preserve_mtp=True)
    est_v1 = enc_mod.estimate_mivfp4_job(
        bf16_dir, tier="mivfp4e", preserve_mtp=True, quantize_qwen4_hc="q8"
    )
    assert est_p3["output_size_bytes"] < est_v1["output_size_bytes"]


def test_p3_repack_qwen4_mini_trunk_mtp_roundtrip_coloc_and_auto_q8_guard(
    tmp_path: Path,
) -> None:
    enc_mod, repack_mod = _import_encoder_and_repacker()
    outlier_mod = "model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_down"
    bf16_dir = _make_mini_qwen4_bf16_checkpoint(
        tmp_path / "bf16_src",
        outlier_hc_tensor=outlier_mod + ".weight",
    )

    # Build baseline v1-style Q8-HC / split-MoE .miv directory
    src_miv_dir = tmp_path / "src_miv"
    enc_mod.quantize_to_mivfp4(
        bf16_dir,
        src_miv_dir,
        tier="mivfp4e",
        closed_loop=False,
        preserve_mtp=True,
        fwht64=True,
        quantize_qwen4_hc="q8",
        colocate_moe_gate_up=False,
        nax_pretile=True,
        jobs=1,
    )
    # Add a synthetic miv_rotation_basis.safetensors to verify sidecar copying
    (src_miv_dir / "miv_rotation_basis.safetensors").write_bytes(b"SYNTHETIC_BASIS_STUB")
    src_arts, src_objs, src_owners = _verify_miv_dir_artifacts(
        src_miv_dir, use_read_artifact=True
    )
    assert "mtp.miv" in src_arts

    # Optional calibration cache testing --calib-dir activation & Hessian ingestion
    calib_dir = tmp_path / "calib_cache"
    calib_dir.mkdir()
    rng_cal = np.random.default_rng(77)
    np.savez(
        calib_dir / "hc_calib.npz",
        **{
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down": (
                rng_cal.normal(0.0, 1.0, size=(32, 512)).astype(np.float32)
            ),
            "h_diag.model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up": (
                np.ones(64, dtype=np.float32) * 1.5
            ),
        },
    )

    # 1) --dry-run inspects cleanly without creating output files (default keep_mtp_hc_q8=True)
    out_p3_dir = tmp_path / "out_p3"
    dry_plan = repack_mod.repack_qwen4_p3(
        src_miv=src_miv_dir,
        bf16_dir=bf16_dir,
        calib_dir=calib_dir,
        hc_min_sqnr_db=18.5,
        colocate_moe_gate_up=True,
        include_mtp=True,
        out_dir=out_p3_dir,
        dry_run=True,
    )
    assert dry_plan["dry_run"] is True
    assert not out_p3_dir.exists()
    assert dry_plan["options"]["keep_mtp_hc_q8"] is True
    assert dry_plan["p3a_hc_candidates"] == 10  # 2 trunk layers * 4 + final_hc * 2 (MTP HC kept Q8)
    assert dry_plan["p3a_hc_kept_q8_mtp"] == 6  # MTP L0 * 4 + mtp_hc * 2
    assert dry_plan["p3a_hc_inject_untouched"] == 6
    assert dry_plan["p3b_moe_colocated_pairs"] == 3  # 2 trunk + 1 MTP
    assert dry_plan["p3b_shared_experts_untouched"] == 6
    assert dry_plan["calib_modules_matched"] == 2

    # 2) Default P3a + P3b Trunk + MTP repack (keep_mtp_hc_q8=True: MTP HC stays Q8, MTP MoE co-located)
    report = repack_mod.repack_qwen4_p3(
        src_miv=src_miv_dir,
        bf16_dir=bf16_dir,
        calib_dir=calib_dir,
        hc_min_sqnr_db=18.5,
        colocate_moe_gate_up=True,
        include_mtp=True,
        out_dir=out_p3_dir,
        rehash_passthrough=True,
        verify_output=True,
    )
    out_miv = out_p3_dir / "model.miv"
    out_arts, out_objs, out_owners = _verify_miv_dir_artifacts(
        out_p3_dir, use_read_artifact=True
    )
    out_summary, out_manifest = out_arts["model.miv"]
    assert "mtp.miv" in out_arts

    # (c) Manifest CRC32, sidecars, and quantization report checks
    assert report["options"]["keep_mtp_hc_q8"] is True
    assert report["manifest_crc32"] == _header_manifest_crc(out_miv)
    assert report["manifest_sha256"] == out_summary["manifest_sha256"]
    assert out_manifest["format_features"]["colocated_moe_gate_up"] is True
    assert out_manifest["format_features"]["qwen4_hc_quant"] == "mivfp4_fwht64"
    for sidecar in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model_pack.json",
        "miv_rotation_basis.safetensors",
        "model.miv.quantization.json",
    ):
        assert (out_p3_dir / sidecar).is_file(), f"Missing sidecar: {sidecar}"
    q_report = json.loads((out_p3_dir / "model.miv.quantization.json").read_text(encoding="utf-8"))
    assert q_report["options"]["keep_mtp_hc_q8"] is True
    assert len(q_report["p3a_hc"]["per_matrix"]) == 10

    # (b) P3a Trunk HC quantization + Auto-Q8 guard on outlier + MTP HC & inject kept Q8 verbatim
    assert report["p3a_hc"]["total_candidates"] == 10
    assert report["p3a_hc"]["quantized_mivfp4_count"] == 9
    assert report["p3a_hc"]["kept_q8_guard_count"] == 1
    assert report["p3a_hc"]["kept_q8_mtp_count"] == 6
    assert report["p3a_hc"]["kept_q8_inject_count"] == 6
    assert report["p3a_hc"]["bytes_saved"] > 0

    by_hc_name = {entry["name"]: entry for entry in report["p3a_hc"]["per_matrix"]}
    assert by_hc_name[outlier_mod]["decision"] == "kept_q8_guard"
    assert by_hc_name[outlier_mod]["effective_sqnr_db"] < 18.5
    assert out_objs[outlier_mod]["format"] == "oq_affine_q8_g64_bf16_v1"
    assert out_objs[outlier_mod]["object_sha256"] == src_objs[outlier_mod]["object_sha256"]
    assert out_objs[outlier_mod].get("input_transform", "none") == "none"

    for name, entry in by_hc_name.items():
        assert not m5_artifact._is_mtp_object_name(name)
        if name == outlier_mod:
            continue
        assert entry["decision"] == "mivfp4_fwht64"
        assert entry["effective_sqnr_db"] >= 18.5
        assert out_objs[name]["format"] == "mivfp4_gauss_g64_s16_v1"
        assert out_objs[name]["layout"] == "mivfp4_nax_lane_g64_v2"
        assert out_objs[name]["input_transform"] == "fwht64"

    # Verify all 6 MTP HC down/up matrices stayed untouched in Q8 verbatim by default
    mtp_hc_kept = 0
    for name, o in out_objs.items():
        if m5_artifact._is_mtp_object_name(name) and m5_artifact.infer_weight_use(name) in (
            "qwen4_hc_down",
            "qwen4_hc_up",
        ):
            mtp_hc_kept += 1
            assert o["format"] == "oq_affine_q8_g64_bf16_v1"
            assert o.get("input_transform", "none") == "none"
            assert o["object_sha256"] == src_objs[name]["object_sha256"]
    assert mtp_hc_kept == 6

    # Verify decoded logical unrotated row matches BF16 weights with high fidelity (not Q8-dequantized noise)
    bf16_src = m5_artifact.SafeTensorSource(bf16_dir, None, windowed=True)
    try:
        sample_hc = "model.language_model.hyper_connection_mixer.input_mix_weight_up"
        bf16_w = m5_artifact._read_raw_float_or_fp8_f32(bf16_src, sample_hc + ".weight")
        dec_row = np.asarray(
            m5_artifact.decode_artifact_row(out_miv, out_manifest, sample_hc, 0, 0, bf16_w.shape[1]),
            dtype=np.float32,
        )
        row_sqnr = 10.0 * np.log10(
            float(np.sum(bf16_w[0] ** 2)) / max(float(np.sum((dec_row - bf16_w[0]) ** 2)), 1e-12)
        )
        assert row_sqnr >= 18.0
    finally:
        bf16_src.close()

    # Verify all block_inject_weight untouched in Q8 bit-for-bit
    for name, o in out_objs.items():
        if m5_artifact.infer_weight_use(name) == "qwen4_hc_inject":
            assert o["format"] == "oq_affine_q8_g64_bf16_v1"
            assert o["object_sha256"] == src_objs[name]["object_sha256"]

    # (a) 0-ULP bit-exact lossless de-interleave of co-located MoE gate/up planes (Trunk + MTP)
    expected_moe_pairs = [
        (
            "model.language_model.layers.0.mlp.switch_mlp.gate_proj",
            "model.language_model.layers.0.mlp.switch_mlp.up_proj",
        ),
        (
            "model.language_model.layers.1.mlp.switch_mlp.gate_proj",
            "model.language_model.layers.1.mlp.switch_mlp.up_proj",
        ),
        (
            "mtp.layers.0.mlp.switch_mlp.gate_proj",
            "mtp.layers.0.mlp.switch_mlp.up_proj",
        ),
    ]
    for g_name, u_name in expected_moe_pairs:
        g_out = out_objs[g_name]
        u_out = out_objs[u_name]
        g_src = src_objs[g_name]
        u_src = src_objs[u_name]
        g_src_path, g_src_man = src_owners[g_name], src_arts[src_owners[g_name].name][1]
        u_src_path, u_src_man = src_owners[u_name], src_arts[src_owners[u_name].name][1]
        g_out_path, g_out_man = out_owners[g_name], out_arts[out_owners[g_name].name][1]
        u_out_path, u_out_man = out_owners[u_name], out_arts[out_owners[u_name].name][1]
        g_src_pay_off = int(src_arts[g_src_path.name][0]["payload_offset"])
        u_src_pay_off = int(src_arts[u_src_path.name][0]["payload_offset"])
        g_out_pay_off = int(out_arts[g_out_path.name][0]["payload_offset"])

        assert g_out["layout"] == "mivfp4_expert_gate_up_colocated_g64_v1"
        assert u_out["layout"] == "mivfp4_expert_colocated_alias_v1"
        assert u_out["colocated_with"] == g_name
        assert u_out["object_bytes"] == 256
        assert len(u_out["planes"]) == 1
        assert u_out["planes"][0]["kind"] == "colocated_alias"
        assert u_out["planes"][0]["bytes"] == 256

        num_e, n_rows, _ = g_out["shape"]
        pk = int(g_out["padded_k"])
        g_out_p = {p["kind"]: p for p in g_out["planes"]}
        g_src_p = {p["kind"]: p for p in g_src["planes"]}
        u_src_p = {p["kind"]: p for p in u_src["planes"]}

        with g_out_path.open("rb") as of:
            of.seek(g_out_pay_off + g_out_p["nax_codes"]["offset"])
            col_codes = np.frombuffer(of.read(g_out_p["nax_codes"]["bytes"]), dtype=np.uint8)
            of.seek(g_out_pay_off + g_out_p["nax_ms"]["offset"])
            col_ms = np.frombuffer(of.read(g_out_p["nax_ms"]["bytes"]), dtype=np.uint32)
        with g_src_path.open("rb") as gsf:
            gsf.seek(g_src_pay_off + g_src_p["nax_codes"]["offset"])
            orig_gc = np.frombuffer(gsf.read(g_src_p["nax_codes"]["bytes"]), dtype=np.uint8)
            gsf.seek(g_src_pay_off + g_src_p["nax_ms"]["offset"])
            orig_gm = np.frombuffer(gsf.read(g_src_p["nax_ms"]["bytes"]), dtype=np.uint32)
        with u_src_path.open("rb") as usf:
            usf.seek(u_src_pay_off + u_src_p["nax_codes"]["offset"])
            orig_uc = np.frombuffer(usf.read(u_src_p["nax_codes"]["bytes"]), dtype=np.uint8)
            usf.seek(u_src_pay_off + u_src_p["nax_ms"]["offset"])
            orig_um = np.frombuffer(usf.read(u_src_p["nax_ms"]["bytes"]), dtype=np.uint32)

        dg_c, du_c, dg_m, du_m = m5_artifact.deinterleave_mivfp4_expert_gate_up_planes(
            col_codes, col_ms, num_experts=num_e, expert_rows=n_rows, padded_k=pk
        )
        assert np.array_equal(dg_c.reshape(-1), orig_gc)
        assert np.array_equal(du_c.reshape(-1), orig_uc)
        assert np.array_equal(dg_m.reshape(-1), orig_gm)
        assert np.array_equal(du_m.reshape(-1), orig_um)

        # Verify 0-ULP decode_artifact_row parity on BOTH gate_proj and aliased up_proj
        for e_idx in (0, num_e - 1):
            for r_in_e in (0, 5, 19, n_rows - 1):
                row = e_idx * n_rows + r_in_e
                assert m5_artifact.decode_artifact_row(
                    g_out_path, g_out_man, g_name, row, 0, pk
                ) == m5_artifact.decode_artifact_row(
                    g_src_path, g_src_man, g_name, row, 0, pk
                )
                assert m5_artifact.decode_artifact_row(
                    u_out_path, u_out_man, u_name, row, 0, pk
                ) == m5_artifact.decode_artifact_row(
                    u_src_path, u_src_man, u_name, row, 0, pk
                )

    # Verify shared_expert.{gate,up}_proj and switch_mlp.down_proj untouched
    for name, o in out_objs.items():
        use = m5_artifact.infer_weight_use(name)
        if use in ("moe_shared_expert_gate", "moe_shared_expert_up"):
            assert o["layout"] == "mivfp4_nax_lane_g64_v2"
            assert o["object_sha256"] == src_objs[name]["object_sha256"]
        elif use == "moe_expert_down":
            assert o["layout"] == "mivfp4_expert_nax_lane_g64_v2"
            assert o["object_sha256"] == src_objs[name]["object_sha256"]

    # 2b) Explicit --quantize-mtp-hc (and --keep-mtp-hc-q8 CLI flag verification)
    parser = repack_mod._build_parser()
    assert parser.parse_args(["--src-miv", str(src_miv_dir)]).keep_mtp_hc_q8 is True
    assert (
        parser.parse_args(["--src-miv", str(src_miv_dir), "--keep-mtp-hc-q8"]).keep_mtp_hc_q8
        is True
    )
    assert (
        parser.parse_args(["--src-miv", str(src_miv_dir), "--quantize-mtp-hc"]).keep_mtp_hc_q8
        is False
    )

    out_qmtp_dir = tmp_path / "out_p3_quantize_mtp_hc"
    repack_mod.main(
        [
            "--src-miv",
            str(src_miv_dir),
            "--bf16-dir",
            str(bf16_dir),
            "--hc-min-sqnr-db",
            "18.5",
            "--colocate-moe-gate-up",
            "--include-mtp",
            "--quantize-mtp-hc",
            "--out-dir",
            str(out_qmtp_dir),
        ]
    )
    qmtp_arts, qmtp_objs, qmtp_owners = _verify_miv_dir_artifacts(
        out_qmtp_dir, use_read_artifact=True
    )
    qmtp_report = json.loads(
        (out_qmtp_dir / "model.miv.quantization.json").read_text(encoding="utf-8")
    )
    assert qmtp_report["options"]["keep_mtp_hc_q8"] is False
    assert qmtp_report["p3a_hc"]["total_candidates"] == 16
    assert qmtp_report["p3a_hc"]["quantized_mivfp4_count"] == 15
    assert qmtp_report["p3a_hc"]["kept_q8_guard_count"] == 1
    assert qmtp_report["p3a_hc"]["kept_q8_mtp_count"] == 0
    assert qmtp_report["p3a_hc"]["kept_q8_inject_count"] == 6
    assert qmtp_report["p3b_moe"]["colocated_pairs_count"] == 3

    mtp_hc_quantized = 0
    for name, o in qmtp_objs.items():
        if m5_artifact._is_mtp_object_name(name) and m5_artifact.infer_weight_use(name) in (
            "qwen4_hc_down",
            "qwen4_hc_up",
        ):
            mtp_hc_quantized += 1
            assert o["format"] == "mivfp4_gauss_g64_s16_v1"
            assert o["layout"] == "mivfp4_nax_lane_g64_v2"
            assert o["input_transform"] == "fwht64"
    assert mtp_hc_quantized == 6
    assert (
        qmtp_objs["mtp.layers.0.mlp.switch_mlp.gate_proj"]["layout"]
        == "mivfp4_expert_gate_up_colocated_g64_v1"
    )
    assert (
        qmtp_objs["mtp.layers.0.mlp.switch_mlp.up_proj"]["layout"]
        == "mivfp4_expert_colocated_alias_v1"
    )

    bf16_src_mtp = m5_artifact.SafeTensorSource(bf16_dir, None, windowed=True)
    try:
        mtp_sample_hc = "mtp.hyper_connection_mixer.input_mix_weight_up"
        mtp_bf16_w = m5_artifact._read_raw_float_or_fp8_f32(bf16_src_mtp, mtp_sample_hc + ".weight")
        mtp_hc_path = qmtp_owners[mtp_sample_hc]
        mtp_hc_man = qmtp_arts[mtp_hc_path.name][1]
        mtp_dec_row = np.asarray(
            m5_artifact.decode_artifact_row(
                mtp_hc_path, mtp_hc_man, mtp_sample_hc, 0, 0, mtp_bf16_w.shape[1]
            ),
            dtype=np.float32,
        )
        mtp_row_sqnr = 10.0 * np.log10(
            float(np.sum(mtp_bf16_w[0] ** 2))
            / max(float(np.sum((mtp_dec_row - mtp_bf16_w[0]) ** 2)), 1e-12)
        )
        assert mtp_row_sqnr >= 18.0
    finally:
        bf16_src_mtp.close()

    # 3) Isolated P3b mode (`--no-hc-quant`, no `--bf16-dir` required!)
    out_p3b_dir = tmp_path / "out_p3b_only"
    rep_p3b = repack_mod.repack_qwen4_p3(
        src_miv=src_miv_dir,
        bf16_dir=None,
        colocate_moe_gate_up=True,
        include_mtp=True,
        no_hc_quant=True,
        out_dir=out_p3b_dir,
        verify_output=True,
    )
    assert rep_p3b["p3a_hc"]["total_candidates"] == 0
    assert rep_p3b["p3b_moe"]["colocated_pairs_count"] == 3
    _, man_p3b = m5_artifact.read_artifact(out_p3b_dir / "model.miv", verify_payload=True)
    for o in man_p3b["objects"]:
        if m5_artifact.infer_weight_use(o["name"]).startswith("qwen4_hc_"):
            assert o["format"] == "oq_affine_q8_g64_bf16_v1"
            assert o["object_sha256"] == src_objs[o["name"]]["object_sha256"]

    # 4) Negative validator check: broken colocated_with target is rejected by read_artifact
    bad_miv = tmp_path / "bad_coloc_alias.miv"
    raw = out_miv.read_bytes()
    hdr = m5_artifact.HEADER_STRUCT.unpack(raw[: m5_artifact.HEADER_BYTES])
    magic, ver, _, m_off, m_len, old_pay_off, pay_len, _, _, _, flags = hdr
    bad_man = json.loads(raw[m_off : m_off + m_len])
    for o in bad_man["objects"]:
        if o.get("layout") == "mivfp4_expert_colocated_alias_v1":
            o["colocated_with"] = "nonexistent.gate_proj"
            break
    enc = m5_artifact.canonical_json(bad_man)
    pay_off = m5_artifact.align_up(
        m5_artifact.HEADER_BYTES + len(enc), m5_artifact.PAYLOAD_ALIGNMENT
    )
    m_crc = m5_artifact.crc32(enc)
    pre = m5_artifact.HEADER_STRUCT.pack(
        magic, ver, m5_artifact.HEADER_BYTES, m5_artifact.HEADER_BYTES,
        len(enc), pay_off, pay_len, len(bad_man["objects"]), m_crc, 0, flags,
    )
    h_crc = m5_artifact.crc32(pre[:56])
    full_hdr = m5_artifact.HEADER_STRUCT.pack(
        magic, ver, m5_artifact.HEADER_BYTES, m5_artifact.HEADER_BYTES,
        len(enc), pay_off, pay_len, len(bad_man["objects"]), m_crc, h_crc, flags,
    )
    bad_miv.write_bytes(
        full_hdr
        + enc
        + bytes(pay_off - m5_artifact.HEADER_BYTES - len(enc))
        + raw[old_pay_off : old_pay_off + pay_len]
    )
    with pytest.raises(ValueError, match="colocated alias target mismatch"):
        m5_artifact.read_artifact(bad_miv, verify_payload=False)

    # 5) CLI entrypoint smoke check (trunk-only without --include-mtp leaves MTP untouched)
    out_trunk_only = tmp_path / "out_trunk_only"
    repack_mod.main(
        [
            "--src-miv",
            str(src_miv_dir),
            "--bf16-dir",
            str(bf16_dir),
            "--hc-min-sqnr-db",
            "18.5",
            "--colocate-moe-gate-up",
            "--out-dir",
            str(out_trunk_only),
        ]
    )
    _, trunk_objs, _ = _verify_miv_dir_artifacts(
        out_trunk_only, use_read_artifact=True
    )
    assert (
        trunk_objs["mtp.layers.0.mlp.switch_mlp.gate_proj"]["layout"]
        == "mivfp4_expert_nax_lane_g64_v2"
    )
    assert (
        trunk_objs["mtp.hyper_connection_mixer.input_mix_weight_down"]["format"]
        == "oq_affine_q8_g64_bf16_v1"
    )
    assert (
        trunk_objs["model.language_model.layers.0.mlp.switch_mlp.gate_proj"]["layout"]
        == "mivfp4_expert_gate_up_colocated_g64_v1"
    )
    assert (
        trunk_objs["model.language_model.hyper_connection_mixer.input_mix_weight_down"]["format"]
        == "mivfp4_gauss_g64_s16_v1"
    )


