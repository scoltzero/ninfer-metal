"""Lossless three-file + row-interleaved splitter tests for Qwen4 checkpoints."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "encoder"),
    str(ROOT / "packer"),
    str(Path(__file__).resolve().parent),
]

import m5_artifact as ma  # noqa: E402
import m5_mivfp4_quantize as mq  # noqa: E402
import split_qwen4_three_file as sq  # noqa: E402
from test_stage7_wi72_three_file_decoupling import _find_release_build_binaries  # noqa: E402
from test_stage7_wi74_ple_offload import _qwen4_fixture_layer1_ple, _quant_opts  # noqa: E402


def _unpack_split3_q4(base: bytes, scale: bytes, bias: bytes, rows: int, width: int) -> np.ndarray:
    b_arr = np.frombuffer(base, dtype=np.uint8).reshape(rows, width // 2)
    codes = np.empty((rows, width), dtype=np.uint8)
    codes[:, 0::2] = b_arr & np.uint8(0x0F)
    codes[:, 1::2] = (b_arr >> np.uint8(4)) & np.uint8(0x0F)
    sc = np.frombuffer(scale, dtype="<u2").reshape(rows, width // 32)
    bi = np.frombuffer(bias, dtype="<u2").reshape(rows, width // 32)
    sc_f = (sc.astype(np.uint32) << np.uint32(16)).view(np.float32)
    bi_f = (bi.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return codes.astype(np.float32).reshape(rows, width // 32, 32) * sc_f[:, :, None] + bi_f[:, :, None]


def _unpack_interleaved_q4(data: bytes, rows: int, width: int) -> np.ndarray:
    g = width // 32
    rb = width // 2 + g * 4
    arr = np.frombuffer(data, dtype=np.uint8).reshape(rows, rb)
    b_arr = arr[:, : width // 2]
    codes = np.empty((rows, width), dtype=np.uint8)
    codes[:, 0::2] = b_arr & np.uint8(0x0F)
    codes[:, 1::2] = (b_arr >> np.uint8(4)) & np.uint8(0x0F)
    sc = np.frombuffer(np.ascontiguousarray(arr[:, width // 2 : width // 2 + g * 2]).tobytes(), dtype="<u2").reshape(rows, g)
    bi = np.frombuffer(np.ascontiguousarray(arr[:, width // 2 + g * 2 :]).tobytes(), dtype="<u2").reshape(rows, g)
    sc_f = (sc.astype(np.uint32) << np.uint32(16)).view(np.float32)
    bi_f = (bi.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return codes.astype(np.float32).reshape(rows, g, 32) * sc_f[:, :, None] + bi_f[:, :, None]


def test_lossless_split_qwen4_three_file_and_runtime_parity(tmp_path: Path):
    src_dir = _qwen4_fixture_layer1_ple(tmp_path / "bf16_qwen4")
    bundled_dir = tmp_path / "bundled_qwen4"
    split_dir = tmp_path / "split_qwen4"

    mq.quantize_to_mivfp4(
        src_dir,
        bundled_dir,
        **_quant_opts(
            tier="mivfp4e",
            mtp_output_mode="embedded",
            ple_output_mode="embedded",
            ple_layout="split3",
            ple_format="q4",
        ),
    )

    rep = sq.split_qwen4_three_file(
        bundled_dir,
        split_dir,
        engram_filename="engram_q4.miv",
        default_engram_artifact="engram.miv",
        chunk_rows=7,
    )
    assert rep["schema"] == "miv-qwen4-three-file-split-v1"
    for fname in ("model.miv", "mtp.miv", "engram_q4.miv"):
        ma.read_artifact(split_dir / fname, verify_payload=True)

    src_sum, src_man = ma.read_artifact(bundled_dir / "model.miv", verify_payload=False)
    mod_sum, mod_man = ma.read_artifact(split_dir / "model.miv", verify_payload=False)
    mtp_sum, mtp_man = ma.read_artifact(split_dir / "mtp.miv", verify_payload=False)
    eng_sum, eng_man = ma.read_artifact(split_dir / "engram_q4.miv", verify_payload=False)

    assert (int(eng_sum["container_flags"]) & ma.FLAG_ENGRAM_ROW_INTERLEAVED) != 0
    assert (int(mod_sum["container_flags"]) & ma.FLAG_ENGRAM_ROW_INTERLEAVED) == 0

    src_by_name = {o["name"]: o for o in src_man["objects"]}
    for o in mod_man["objects"]:
        assert ma.infer_weight_use(o["name"]) != "qwen4_ple_ngram"
        assert not ma._is_mtp_object_name(o["name"])
        assert o["object_sha256"] == src_by_name[o["name"]]["object_sha256"]
    for o in mtp_man["objects"]:
        assert ma._is_mtp_object_name(o["name"])
        assert o["object_sha256"] == src_by_name[o["name"]]["object_sha256"]

    ple_shards = [o for o in eng_man["objects"] if ma.infer_weight_use(o["name"]) == "qwen4_ple_ngram"]
    assert len(ple_shards) == 4
    with (bundled_dir / "model.miv").open("rb") as f_src, (split_dir / "engram_q4.miv").open("rb") as f_eng:
        for eng_obj in ple_shards:
            assert eng_obj["layout"] == "engram_row_interleaved_v1"
            assert eng_obj["format"] == "oq_affine_q4_g32_bf16_row_v1"
            src_obj = src_by_name[eng_obj["name"]]
            rows, width = [int(v) for v in src_obj["shape"]]
            pls = {p["kind"]: p for p in src_obj["planes"]}
            f_src.seek(int(src_sum["payload_offset"]) + int(pls["base_code"]["offset"]))
            b = f_src.read(int(pls["base_code"]["bytes"]))
            f_src.seek(int(src_sum["payload_offset"]) + int(pls["scale"]["offset"]))
            s = f_src.read(int(pls["scale"]["bytes"]))
            f_src.seek(int(src_sum["payload_offset"]) + int(pls["bias"]["offset"]))
            bi = f_src.read(int(pls["bias"]["bytes"]))

            pl_d = eng_obj["planes"][0]
            f_eng.seek(int(eng_sum["payload_offset"]) + int(pl_d["offset"]))
            d = f_eng.read(int(pl_d["bytes"]))
            np.testing.assert_array_equal(
                _unpack_interleaved_q4(d, rows, width),
                _unpack_split3_q4(b, s, bi, rows, width),
            )

    pack = json.loads((split_dir / "model_pack.json").read_text(encoding="utf-8"))
    assert pack["artifact"] == "model.miv"
    assert pack["mtp_artifact"] == "mtp.miv"
    assert pack["engram_artifact"] == "engram.miv"

    # Also test default engram.miv naming & C++ runtime 0-bit logit parity if binaries exist
    split_def_dir = tmp_path / "split_qwen4_default"
    sq.split_qwen4_three_file(bundled_dir, split_def_dir, chunk_rows=16)
    bins = _find_release_build_binaries()
    if bins is None:
        if os.environ.get("OMLX_M5_REQUIRE_CPP_TESTS") == "1":
            raise AssertionError("Release C++ binaries missing")
        return
    _, test_bin, metallib_dir = bins
    parity = subprocess.run(
        [
            str(test_bin),
            "--engram-parity",
            str(metallib_dir),
            str(bundled_dir),
            str(split_def_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert parity.returncode == 0, parity.stdout + parity.stderr
    assert "[PASS] External engram.miv 0-bit logit parity" in parity.stdout
