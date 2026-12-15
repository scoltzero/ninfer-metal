"""Stage 7 WI7.2: Independent three-file packaging (model.miv + mtp.miv + engram.miv) and runtime parity tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "encoder"), str(ROOT / "packer"), str(Path(__file__).resolve().parent)]
import m5_artifact as ma  # noqa: E402
import m5_mivfp4_quantize as mq  # noqa: E402
from test_qwen4_exp import fixture as qwen4_fixture  # noqa: E402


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


def test_wi72_three_file_modes_and_backcompat(tmp_path: Path):
    src = qwen4_fixture(tmp_path / "source")

    # 1. Default directory output: separate model.miv + mtp.miv + engram.miv.
    decoupled_dir = tmp_path / "decoupled"
    rep = mq.quantize_to_mivfp4(src, decoupled_dir, **_quant_opts())

    model_path = decoupled_dir / "model.miv"
    mtp_path = decoupled_dir / "mtp.miv"
    engram_path = decoupled_dir / "engram.miv"
    assert model_path.is_file()
    assert mtp_path.is_file()
    assert engram_path.is_file()

    _, model_man = ma.read_artifact(model_path, verify_payload=True)
    _, mtp_man = ma.read_artifact(mtp_path, verify_payload=True)
    _, engram_man = ma.read_artifact(engram_path, verify_payload=True)

    model_names = {o["name"] for o in model_man["objects"]}
    mtp_names = {o["name"] for o in mtp_man["objects"]}
    engram_names = {o["name"] for o in engram_man["objects"]}

    # No MTP or PLE shard tensors leaked into model.miv.
    assert not any(n.startswith("mtp.") or ".mtp." in n for n in model_names)
    assert not any(".ngram_embedding.shards." in n for n in model_names)
    assert mtp_names and all(n.startswith("mtp.") or ".mtp." in n for n in mtp_names)
    assert any(".ngram_embedding.shards." in n for n in engram_names)

    # Tiny PLE metadata stays in model.miv (for layer_schedule resolver) and is mirrored in engram.miv.
    for suffix in (
        ".ple.ple_embedding.layer_multipliers",
        ".ple.ple_embedding.ngram_heads_offsets",
        ".ple.ple_embedding.ngram_heads_vocab_sizes",
        ".ple.ple_embedding.ngram_embedding.weight_scale",
    ):
        assert any(n.endswith(suffix) for n in model_names)
        assert any(n.endswith(suffix) for n in engram_names)

    # Independent dense object IDs inside each decoupled file.
    for man in (model_man, mtp_man, engram_man):
        ids = [o["id"] for o in man["objects"]]
        assert ids == list(range(len(ids)))

    pack = json.loads((decoupled_dir / "model_pack.json").read_text(encoding="utf-8"))
    assert pack["mtp_artifact"] == "mtp.miv"
    assert pack["engram_artifact"] == "engram.miv"
    assert rep["mtp_output_mode"] == "separate"
    assert rep["ple_output_mode"] == "separate"
    assert Path(rep["mtp_artifact"]).resolve() == mtp_path.resolve()
    assert Path(rep["engram_artifact"]).resolve() == engram_path.resolve()

    # Re-scanning a decoupled directory sees model.miv ("miv"), while a directory
    # with only companion mtp.miv/engram.miv (no model.miv) is NOT treated as an MIV model.
    cls_info = mq.classify_mivfp4_source(decoupled_dir)
    assert cls_info.kind == "miv"
    comp_only = tmp_path / "companion_only"
    comp_only.mkdir(parents=True, exist_ok=True)
    (comp_only / "config.json").write_text((decoupled_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    (comp_only / "engram.miv").write_bytes(engram_path.read_bytes())
    (comp_only / "mtp.miv").write_bytes(mtp_path.read_bytes())
    assert mq.classify_mivfp4_source(comp_only).kind == "unsupported"

    # 2. Explicit embedded + embedded: single bundled model.miv.
    bundled_dir = tmp_path / "bundled"
    rep_emb = mq.quantize_to_mivfp4(
        src,
        bundled_dir,
        **_quant_opts(mtp_output_mode="embedded", ple_output_mode="embedded"),
    )
    assert (bundled_dir / "model.miv").is_file()
    assert not (bundled_dir / "mtp.miv").exists()
    assert not (bundled_dir / "engram.miv").exists()
    _, b_man = ma.read_artifact(bundled_dir / "model.miv", verify_payload=True)
    b_names = {o["name"] for o in b_man["objects"]}
    assert any(n.startswith("mtp.") for n in b_names)
    assert any(".ngram_embedding.shards." in n for n in b_names)
    assert rep_emb["mtp_output_mode"] == "embedded"
    assert rep_emb["ple_output_mode"] == "embedded"

    # 3. mtp_output_mode="none" + ple_output_mode="separate": omit mtp completely.
    no_mtp_dir = tmp_path / "no_mtp"
    mq.quantize_to_mivfp4(
        src,
        no_mtp_dir,
        **_quant_opts(mtp_output_mode="none", ple_output_mode="separate"),
    )
    assert (no_mtp_dir / "model.miv").is_file()
    assert not (no_mtp_dir / "mtp.miv").exists()
    assert (no_mtp_dir / "engram.miv").is_file()
    _, nm_man = ma.read_artifact(no_mtp_dir / "model.miv", verify_payload=True)
    assert not any(n.startswith("mtp.") or ".mtp." in n for n in (o["name"] for o in nm_man["objects"]))

    # 4. Single-file `.miv` destination preserves legacy embedded default.
    single_file = tmp_path / "legacy_single.miv"
    rep_single = mq.quantize_to_mivfp4(src, single_file, **_quant_opts())
    assert single_file.is_file()
    assert not (tmp_path / "mtp.miv").exists()
    assert not (tmp_path / "engram.miv").exists()
    assert rep_single["mtp_output_mode"] == "embedded"
    assert rep_single["ple_output_mode"] == "embedded"
    _, s_man = ma.read_artifact(single_file, verify_payload=True)
    s_names = {o["name"] for o in s_man["objects"]}
    assert any(n.startswith("mtp.") for n in s_names)
    assert any(".ngram_embedding.shards." in n for n in s_names)


def _find_release_build_binaries() -> tuple[Path, Path, Path] | None:
    candidates = []
    if env_dir := os.environ.get("OMLX_M5_BUILD_DIR"):
        candidates.append(Path(env_dir))
    candidates.extend([ROOT / "build" / "release", Path("/tmp/miv-work-fn-s6/build/release")])
    for bdir in candidates:
        serve_bin = bdir / "serve" / "ninfer-metal-serve"
        if not serve_bin.is_file():
            serve_bin = bdir / "ninfer-metal-serve"
        test_bin = bdir / "miv" / "omlx_m5_qwen4_hc_ple_opt_tests"
        if not test_bin.is_file():
            test_bin = bdir / "omlx_m5_qwen4_hc_ple_opt_tests"
        metallib = next(bdir.rglob("omlx_m5_qwen_forward.metallib"), None) if bdir.is_dir() else None
        if serve_bin.is_file() and test_bin.is_file() and metallib is not None and metallib.is_file():
            return serve_bin, test_bin, metallib.parent
    return None


def test_wi72_runtime_engram_parity_and_serve_describe(tmp_path: Path):
    bins = _find_release_build_binaries()
    if bins is None:
        if os.environ.get("OMLX_M5_REQUIRE_CPP_TESTS") == "1":
            raise AssertionError("Release C++ binaries missing under build/release")
        pytest = __import__("pytest")
        pytest.skip("C++ release binaries not built in this tree")
    serve_bin, test_bin, metallib_dir = bins

    src = qwen4_fixture(tmp_path / "source")
    bundled_dir = tmp_path / "bundled"
    decoupled_dir = tmp_path / "decoupled"

    mq.quantize_to_mivfp4(
        src,
        bundled_dir,
        **_quant_opts(mtp_output_mode="embedded", ple_output_mode="embedded"),
    )
    mq.quantize_to_mivfp4(
        src,
        decoupled_dir,
        **_quant_opts(mtp_output_mode="separate", ple_output_mode="separate"),
    )

    desc = subprocess.run(
        [
            str(serve_bin),
            "--no-default-config",
            "--describe-models",
            "--model-dir",
            str(decoupled_dir),
            "--spec-backend",
            "auto",
            "--metallib-dir",
            str(metallib_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    models = json.loads(desc.stdout)
    assert len(models) == 1
    eng = models[0]["engine"]
    assert Path(eng["mtp_artifact"]).resolve() == (decoupled_dir / "mtp.miv").resolve()
    assert Path(eng["engram_artifact"]).resolve() == (decoupled_dir / "engram.miv").resolve()

    parity = subprocess.run(
        [
            str(test_bin),
            "--engram-parity",
            str(metallib_dir),
            str(bundled_dir),
            str(decoupled_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert parity.returncode == 0, f"rc={parity.returncode}\nstdout:\n{parity.stdout}\nstderr:\n{parity.stderr}"
    assert "[PASS] External engram.miv 0-bit logit parity" in parity.stdout
