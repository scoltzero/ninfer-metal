#!/usr/bin/env python3
"""Losslessly split a bundled Qwen4 `.miv` into decoupled three-file artifacts.

Preserves all trunk, VLM, norm, projection, and MTP tensors verbatim byte-for-byte
(verified by per-object SHA-256) while separating:
  - `model.miv`: trunk + mirrored tiny PLE metadata objects
  - `mtp.miv`: companion `mtp.*` objects (unless `--skip-mtp`)
  - `engram.miv` (or `--engram-filename`): PLE shards converted losslessly (`0-ULP`)
    from 3-plane `oq_rowsplit_k32_v1` to single-plane `engram_row_interleaved_v1`,
    plus mirrored PLE metadata objects
"""

from __future__ import annotations

import argparse
import copy
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _mod_dir in (_REPO_ROOT / "packer", _REPO_ROOT / "encoder"):
    if _mod_dir.is_dir() and str(_mod_dir) not in sys.path:
        sys.path.insert(0, str(_mod_dir))

import m5_artifact as ma  # noqa: E402

_PLE_META_SUFFIXES = (
    ".ple.ple_embedding.layer_multipliers",
    ".ple.ple_embedding.ngram_heads_offsets",
    ".ple.ple_embedding.ngram_heads_vocab_sizes",
    ".ple.ple_embedding.ngram_embedding.weight_scale",
)
_COPY_CHUNK_BYTES = 16 * 1024 * 1024
_PLE_SPLIT3_LAYOUT = "oq_rowsplit_k32_v1"
_PLE_ROW_INTERLEAVED_Q4_FORMAT = "oq_affine_q4_g32_bf16_row_v1"
_MANAGED_SKIP_FILES = frozenset({
    ".gitattributes",
    "model.miv.conversion.json",
    "model.miv.quantization.json",
    "model_pack.json",
})


def _resolve_source(source_arg: Path) -> tuple[Path, Path]:
    resolved = Path(source_arg).expanduser().resolve()
    if resolved.is_dir():
        cand = resolved / "model.miv"
        if not cand.is_file():
            cand = resolved / "model.omlxm5"
        if not cand.is_file():
            raise FileNotFoundError(f"No model.miv or model.omlxm5 found in {resolved}")
        return cand, resolved
    if not resolved.is_file():
        raise FileNotFoundError(f"Source artifact not found: {resolved}")
    return resolved, resolved.parent


def _resolve_output_dir(out_arg: Path, src_dir: Path) -> Path:
    out_dir = Path(out_arg).expanduser().resolve()
    if out_dir == src_dir:
        raise ValueError("--output-dir must be distinct from source directory")
    return out_dir


def _stream_copy_verbatim_object(
    src_f: Any,
    dst_fd: int,
    *,
    src_payload_offset: int,
    src_obj: dict[str, Any],
    dst_obj_begin: int,
    dst_id: int,
) -> dict[str, Any]:
    obj_bytes = int(src_obj["object_bytes"])
    src_obj_off = int(src_obj["object_offset"])
    abs_src_off = src_payload_offset + src_obj_off
    expected_sha = str(src_obj.get("object_sha256") or "")

    src_f.seek(abs_src_off)
    remaining = obj_bytes
    cursor = dst_obj_begin
    digest = hashlib.sha256()
    while remaining > 0:
        to_read = min(remaining, _COPY_CHUNK_BYTES)
        buf = src_f.read(to_read)
        if len(buf) != to_read:
            raise IOError(
                f"Short read while copying '{src_obj['name']}': expected {to_read}, got {len(buf)}"
            )
        digest.update(buf)
        mv = memoryview(buf)
        written = 0
        while written < len(buf):
            n = os.pwrite(dst_fd, mv[written:], cursor + written)
            if n <= 0:
                raise IOError(f"Short pwrite on '{src_obj['name']}'")
            written += n
        cursor += len(buf)
        remaining -= len(buf)

    copied_sha = digest.hexdigest()
    if expected_sha and copied_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch while copying '{src_obj['name']}': "
            f"expected {expected_sha}, got {copied_sha}"
        )

    rec = copy.deepcopy(src_obj)
    rec["id"] = dst_id
    rec["object_offset"] = dst_obj_begin
    rel_planes: list[dict[str, Any]] = []
    for pl in rec.get("planes", ()):
        rel = int(pl["offset"]) - src_obj_off
        if rel < 0 or rel + int(pl["bytes"]) > obj_bytes:
            raise ValueError(f"Invalid relative plane offset in '{src_obj['name']}'")
        pl_copy = dict(pl)
        pl_copy["offset"] = dst_obj_begin + rel
        rel_planes.append(pl_copy)
    rec["planes"] = rel_planes
    return rec


def _repack_ple_shard_row_interleaved_q4(
    src_f: Any,
    dst_fd: int,
    *,
    src_payload_offset: int,
    src_obj: dict[str, Any],
    dst_obj_begin: int,
    dst_obj_bytes: int,
    dst_plane_layouts: list[tuple[str, int, int, int]],
    dst_id: int,
    chunk_rows: int,
) -> dict[str, Any]:
    shape = [int(v) for v in src_obj["shape"]]
    if len(shape) != 2:
        raise ValueError(f"Expected 2D PLE shard shape on '{src_obj['name']}', got {shape}")
    rows, width = shape
    if width <= 0 or (width % 32) != 0:
        raise ValueError(f"Invalid PLE shard width {width} on '{src_obj['name']}'")
    padded_k = int(src_obj.get("padded_k") or width)
    if padded_k != width:
        raise ValueError(f"Expected padded_k == width on '{src_obj['name']}', got {padded_k} vs {width}")

    planes = {str(p["kind"]): p for p in src_obj["planes"]}
    for req in ("base_code", "scale", "bias"):
        if req not in planes:
            raise ValueError(f"PLE shard '{src_obj['name']}' missing plane '{req}'")

    code_stride = width // 2
    sb_stride_u16 = width // 32
    sb_stride_bytes = sb_stride_u16 * 2
    code_off = src_payload_offset + int(planes["base_code"]["offset"])
    scale_off = src_payload_offset + int(planes["scale"]["offset"])
    bias_off = src_payload_offset + int(planes["bias"]["offset"])

    if int(planes["base_code"]["bytes"]) != rows * code_stride:
        raise ValueError(f"Unexpected base_code bytes on '{src_obj['name']}'")
    if int(planes["scale"]["bytes"]) != rows * sb_stride_bytes:
        raise ValueError(f"Unexpected scale bytes on '{src_obj['name']}'")
    if int(planes["bias"]["bytes"]) != rows * sb_stride_bytes:
        raise ValueError(f"Unexpected bias bytes on '{src_obj['name']}'")

    writers = ma._ObjectStreamWriter(
        dst_fd,
        dst_obj_begin,
        dst_obj_bytes,
        dst_plane_layouts,
        max_buffer_bytes=32 * 1024 * 1024,
    )
    step = max(1, int(chunk_rows))
    for r0 in range(0, rows, step):
        cnt = min(step, rows - r0)
        src_f.seek(code_off + r0 * code_stride)
        code_raw = src_f.read(cnt * code_stride)
        src_f.seek(scale_off + r0 * sb_stride_bytes)
        sc_raw = src_f.read(cnt * sb_stride_bytes)
        src_f.seek(bias_off + r0 * sb_stride_bytes)
        bi_raw = src_f.read(cnt * sb_stride_bytes)

        base_arr = np.frombuffer(code_raw, dtype=np.uint8).reshape(cnt, code_stride)
        sc_arr = np.frombuffer(sc_raw, dtype="<u2").reshape(cnt, sb_stride_u16)
        bi_arr = np.frombuffer(bi_raw, dtype="<u2").reshape(cnt, sb_stride_u16)
        packed = ma.pack_ple_row_interleaved_q4(base_arr, sc_arr, bi_arr)
        writers["data"].write(packed)

    plane_records, obj_sha = writers.finish(str(src_obj["name"]))
    return {
        "id": dst_id,
        "name": src_obj["name"],
        "format": _PLE_ROW_INTERLEAVED_Q4_FORMAT,
        "layout": ma._ENGRAM_ROW_INTERLEAVED_LAYOUT,
        "shape": shape,
        "padded_k": padded_k,
        "object_offset": dst_obj_begin,
        "object_bytes": dst_obj_bytes,
        "object_sha256": obj_sha,
        "planes": plane_records,
        "source_tensors": list(src_obj.get("source_tensors", ())),
    }


def _copy_sidecars(src_dir: Path, out_dir: Path) -> list[str]:
    copied: list[str] = []
    for entry in sorted(src_dir.iterdir(), key=lambda p: p.name):
        name = entry.name
        if name.startswith(".") and name != ".gitattributes":
            continue
        if name in _MANAGED_SKIP_FILES:
            continue
        if entry.is_file():
            if entry.suffix.lower() in (".miv", ".omlxm5"):
                continue
            shutil.copy2(entry, out_dir / name)
            copied.append(name)
        elif entry.is_dir() and name == "tokenizer-compat":
            dst = out_dir / name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(entry, dst)
            copied.append(name + "/")
    return copied


def split_qwen4_three_file(
    source_path: Path | str,
    output_dir: Path | str,
    *,
    engram_filename: str = "engram.miv",
    default_engram_artifact: str | None = None,
    skip_mtp: bool = False,
    chunk_rows: int = 65536,
    verify_payload: bool = True,
) -> dict[str, Any]:
    t0 = time.monotonic()
    src_miv, src_dir = _resolve_source(Path(source_path))
    out_dir = _resolve_output_dir(Path(output_dir), src_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engram_fname = Path(engram_filename).name
    if engram_fname != engram_filename or not engram_fname.endswith((".miv", ".omlxm5")):
        raise ValueError(f"Invalid --engram-filename: {engram_filename!r}")
    eff_default_engram = (
        Path(default_engram_artifact).name if default_engram_artifact else engram_fname
    )

    summary, src_manifest = ma.read_artifact(src_miv, verify_payload=False)
    src_payload_offset = int(summary["payload_offset"])
    legacy_magic = str(summary.get("container_magic", "")) == ma.LEGACY_MAGIC.decode("ascii")
    magic, schema_id, converter_name = ma._branding_for_write(
        ma.VERSION_V2, legacy_magic=legacy_magic
    )

    src_objects = list(src_manifest["objects"])
    src_bindings_by_oid: dict[int, list[dict[str, Any]]] = {}
    for b in src_manifest.get("bindings", ()):
        src_bindings_by_oid.setdefault(int(b["object_id"]), []).append(b)

    plans: dict[str, list[dict[str, Any]]] = {"model": [], "mtp": [], "engram": []}
    cursors: dict[str, int] = {"model": 0, "mtp": 0, "engram": 0}

    has_ple_shards = any(
        ma.infer_weight_use(str(o["name"])) == "qwen4_ple_ngram" for o in src_objects
    )
    if not has_ple_shards:
        raise ValueError(f"Source artifact '{src_miv}' contains no PLE ngram shards")

    def _schedule_obj(group: str, src_obj: dict[str, Any], *, repack_ple_q4: bool) -> None:
        cur = ma.align_up(cursors[group], ma.OBJECT_ALIGNMENT)
        obj_begin = cur
        if repack_ple_q4:
            shape = [int(v) for v in src_obj["shape"]]
            padded_k = int(src_obj.get("padded_k") or shape[-1])
            plane_sizes = ma._plan_plane_specs(
                _PLE_ROW_INTERLEAVED_Q4_FORMAT,
                ma._ENGRAM_ROW_INTERLEAVED_LAYOUT,
                shape,
                padded_k,
            )
            plane_layouts: list[tuple[str, int, int, int]] = []
            for p_kind, p_bytes in plane_sizes:
                cur = ma.align_up(cur, ma.PLANE_ALIGNMENT)
                plane_layouts.append((p_kind, cur, p_bytes, ma.PLANE_ALIGNMENT))
                cur += p_bytes
            obj_bytes = cur - obj_begin
        else:
            obj_bytes = int(src_obj["object_bytes"])
            cur = obj_begin + obj_bytes
            plane_layouts = []

        cursors[group] = cur
        plans[group].append({
            "dst_id": len(plans[group]),
            "src_obj": src_obj,
            "repack_ple_q4": repack_ple_q4,
            "obj_begin": obj_begin,
            "obj_bytes": obj_bytes,
            "plane_layouts": plane_layouts,
        })

    for obj in src_objects:
        name = str(obj["name"])
        if ma._is_mtp_object_name(name):
            if not skip_mtp:
                _schedule_obj("mtp", obj, repack_ple_q4=False)
            continue
        if ma.infer_weight_use(name) == "qwen4_ple_ngram":
            layout = str(obj.get("layout", ""))
            fmt = str(obj.get("format", ""))
            if (
                layout == _PLE_SPLIT3_LAYOUT
                and fmt == "oq_affine_q4_g32_bf16_v1"
            ):
                _schedule_obj("engram", obj, repack_ple_q4=True)
            elif layout == ma._ENGRAM_ROW_INTERLEAVED_LAYOUT:
                _schedule_obj("engram", obj, repack_ple_q4=False)
            else:
                raise ValueError(
                    f"Unsupported PLE shard format/layout on '{name}': {fmt} / {layout}"
                )
            continue
        _schedule_obj("model", obj, repack_ple_q4=False)
        if name.endswith(_PLE_META_SUFFIXES):
            _schedule_obj("engram", obj, repack_ple_q4=False)

    out_paths = {
        "model": out_dir / "model.miv",
        "engram": out_dir / engram_fname,
    }
    if not skip_mtp and plans["mtp"]:
        out_paths["mtp"] = out_dir / "mtp.miv"

    payload_fds: dict[str, int] = {}
    payload_tmps: dict[str, str] = {}
    for art, p in out_paths.items():
        fd, tmp_name = tempfile.mkstemp(prefix=p.name + ".payload.", dir=out_dir)
        os.ftruncate(fd, cursors[art])
        payload_fds[art] = fd
        payload_tmps[art] = tmp_name

    src_features = dict(src_manifest.get("format_features", {}))
    fwht64_o_proj = "attention_o" in src_features.get("fwht64_targets", ())
    src_model_meta = dict(src_manifest.get("model", {}))

    artifact_results: dict[str, dict[str, Any]] = {}
    try:
        with src_miv.open("rb") as src_f:
            for art in ("model", "mtp", "engram"):
                if art not in out_paths:
                    continue
                fd = payload_fds[art]
                records: list[dict[str, Any]] = []
                bindings: list[dict[str, Any]] = []
                for item in plans[art]:
                    src_obj = item["src_obj"]
                    if item["repack_ple_q4"]:
                        rec = _repack_ple_shard_row_interleaved_q4(
                            src_f,
                            fd,
                            src_payload_offset=src_payload_offset,
                            src_obj=src_obj,
                            dst_obj_begin=int(item["obj_begin"]),
                            dst_obj_bytes=int(item["obj_bytes"]),
                            dst_plane_layouts=item["plane_layouts"],
                            dst_id=int(item["dst_id"]),
                            chunk_rows=chunk_rows,
                        )
                    else:
                        rec = _stream_copy_verbatim_object(
                            src_f,
                            fd,
                            src_payload_offset=src_payload_offset,
                            src_obj=src_obj,
                            dst_obj_begin=int(item["obj_begin"]),
                            dst_id=int(item["dst_id"]),
                        )
                    records.append(rec)

                    for b in src_bindings_by_oid.get(int(src_obj["id"]), ()):
                        b_copy = dict(b)
                        b_copy["object_id"] = rec["id"]
                        b_copy["format"] = rec["format"]
                        bindings.append(b_copy)

                os.fsync(fd)
                os.close(fd)
                payload_fds.pop(art, None)

                flags, comp_features = ma._compute_v2_flags_and_features(
                    records, fwht64_o_proj=fwht64_o_proj
                )
                if art == "model":
                    features = dict(src_features)
                    features.update(comp_features)
                else:
                    features = comp_features
                    features["companion_role"] = art
                    if "mivfp4_tier" in src_features:
                        features["mivfp4_tier"] = src_features["mivfp4_tier"]
                    if art == "mtp" and "w4a8_macaq_closed_loop" in src_features:
                        features["w4a8_macaq_closed_loop"] = src_features["w4a8_macaq_closed_loop"]
                features["mtp_output_mode"] = "none" if skip_mtp else ("separate" if "mtp" in out_paths else "embedded")
                features["ple_output_mode"] = "separate"

                model_meta = dict(src_model_meta)
                if art != "model":
                    model_meta["companion_role"] = art

                manifest: dict[str, Any] = {
                    "schema": schema_id,
                    "container_version": ma.VERSION_V2,
                    "model": model_meta,
                    "converter": {
                        "name": converter_name,
                        "version": ma.VERSION_V2,
                        "endianness": "little",
                    },
                    "format_registry": ma._format_registry_for_objects(records),
                    "format_features": features,
                    "objects": records,
                    "views": [],
                    "bindings": bindings,
                    "payload_bytes": cursors[art],
                }
                a_sha, m_crc, m_sha = ma._write_artifact_container(
                    out_paths[art],
                    manifest,
                    payload_tmps[art],
                    artifact_version=ma.VERSION_V2,
                    flags=flags,
                    magic=magic,
                )
                if verify_payload:
                    ma.read_artifact(out_paths[art], verify_payload=True)
                artifact_results[art] = {
                    "path": str(out_paths[art]),
                    "bytes": out_paths[art].stat().st_size,
                    "sha256": a_sha,
                    "manifest_crc32": f"{m_crc:08x}",
                    "manifest_sha256": m_sha,
                    "object_count": len(records),
                    "format_counts": dict(sorted(Counter(str(r["format"]) for r in records).items())),
                    "layout_counts": dict(sorted(Counter(str(r["layout"]) for r in records).items())),
                }
    finally:
        for fd_rem in payload_fds.values():
            try:
                os.close(fd_rem)
            except OSError:
                pass
        for tmp_name in payload_tmps.values():
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    copied_sidecars = _copy_sidecars(src_dir, out_dir)

    src_pack_path = src_dir / "model_pack.json"
    if src_pack_path.is_file():
        pack_meta = json.loads(src_pack_path.read_text(encoding="utf-8"))
    else:
        pack_meta = {
            "schema": "ninfer-metal-model-pack-v1",
            "provider_id": "io.ninfer.metal",
            "engine_id": "m5rt",
        }
    pack_meta["artifact"] = "model.miv"
    pack_meta["engram_artifact"] = eff_default_engram
    if "mtp" in artifact_results:
        pack_meta["mtp_artifact"] = "mtp.miv"
    else:
        pack_meta.pop("mtp_artifact", None)
    (out_dir / "model_pack.json").write_text(
        json.dumps(pack_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    src_miv_sha256: str | None = None
    for report_name in ("model.miv.conversion.json", "model.miv.quantization.json"):
        src_rep = src_dir / report_name
        if not src_rep.is_file():
            continue
        rep = json.loads(src_rep.read_text(encoding="utf-8"))
        if src_miv_sha256 is None and rep.get("artifact_sha256"):
            src_miv_sha256 = str(rep["artifact_sha256"])
        if src_miv_sha256:
            rep["lossless_split_source_sha256"] = src_miv_sha256
        rep["lossless_split_source_artifact"] = str(src_miv)
        rep["artifact"] = artifact_results["model"]["path"]
        rep["artifact_bytes"] = artifact_results["model"]["bytes"]
        rep["artifact_sha256"] = artifact_results["model"]["sha256"]
        rep["manifest_crc32"] = artifact_results["model"]["manifest_crc32"]
        rep["manifest_sha256"] = artifact_results["model"]["manifest_sha256"]
        rep["format_counts"] = artifact_results["model"]["format_counts"]
        rep["layout_counts"] = artifact_results["model"]["layout_counts"]
        rep["mtp_output_mode"] = "none" if skip_mtp else ("separate" if "mtp" in artifact_results else "embedded")
        rep["ple_output_mode"] = "separate"
        if "mtp" in artifact_results:
            rep["mtp_artifact"] = artifact_results["mtp"]["path"]
            rep["mtp_artifact_bytes"] = artifact_results["mtp"]["bytes"]
            rep["mtp_artifact_sha256"] = artifact_results["mtp"]["sha256"]
        rep["engram_artifact"] = artifact_results["engram"]["path"]
        rep["engram_artifact_bytes"] = artifact_results["engram"]["bytes"]
        rep["engram_artifact_sha256"] = artifact_results["engram"]["sha256"]
        (out_dir / report_name).write_text(
            json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    return {
        "schema": "miv-qwen4-three-file-split-v1",
        "source_artifact": str(src_miv),
        "output_dir": str(out_dir),
        "artifacts": artifact_results,
        "copied_sidecars": copied_sidecars,
        "elapsed_seconds": round(time.monotonic() - t0, 4),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Losslessly split a bundled Qwen4 .miv into 3 files + row-interleaved PLE"
    )
    p.add_argument("--source", type=Path, required=True, help="Source .miv or model directory")
    p.add_argument("--output-dir", type=Path, required=True, help="Destination model directory")
    p.add_argument(
        "--engram-filename",
        default="engram.miv",
        help="Filename for split PLE table inside --output-dir (default: engram.miv)",
    )
    p.add_argument(
        "--default-engram-artifact",
        default=None,
        help="Default engram_artifact filename recorded in model_pack.json (defaults to --engram-filename)",
    )
    p.add_argument("--skip-mtp", action="store_true", help="Do not emit companion mtp.miv")
    p.add_argument("--chunk-rows", type=int, default=65536, help="Rows per PLE interleave chunk")
    p.add_argument("--no-verify", action="store_true", help="Skip final read_artifact payload CRC verification")
    args = p.parse_args(argv)

    rep = split_qwen4_three_file(
        args.source,
        args.output_dir,
        engram_filename=args.engram_filename,
        default_engram_artifact=args.default_engram_artifact,
        skip_mtp=bool(args.skip_mtp),
        chunk_rows=int(args.chunk_rows),
        verify_payload=not bool(args.no_verify),
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
