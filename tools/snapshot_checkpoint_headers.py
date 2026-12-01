#!/usr/bin/env python3
"""Export zero-weight JSON checkpoint header snapshots from a local directory or HTTP Range URL.

Reads ONLY `config.json`, sidecar filenames, and the 8-byte length prefix + JSON header of each
`.safetensors` shard (0 bytes of weight payload read from disk or transferred over HTTP).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

SNAPSHOT_SCHEMA = "miv-checkpoint-header-snapshot-v1"
_SKIP_SIDECAR_SUFFIXES = (".safetensors", ".miv", ".omlxm5", ".bin", ".pt", ".pth", ".gguf")


def _parse_safetensors_header_bytes(raw_header: bytes, source_label: str) -> dict[str, list[Any]]:
    header = json.loads(raw_header.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{source_label}: safetensors header must be a JSON object")
    out: dict[str, list[Any]] = {}
    for name, rec in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(rec, dict):
            raise ValueError(f"{source_label}:{name}: invalid tensor descriptor")
        dt = str(rec["dtype"])
        shp = [int(d) for d in rec["shape"]]
        out[str(name)] = [dt, shp]
    return out


def _read_local_safetensors_header(shard_path: Path) -> dict[str, list[Any]]:
    with shard_path.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{shard_path}: truncated safetensors prefix")
        (header_len,) = struct.unpack("<Q", prefix)
        if not (0 < header_len <= 128 * 1024 * 1024):
            raise ValueError(f"{shard_path}: invalid header length {header_len}")
        raw_header = fh.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(f"{shard_path}: truncated safetensors header")
    return _parse_safetensors_header_bytes(raw_header, str(shard_path))


def snapshot_local_directory(
    model_dir: Path | str,
    *,
    repo_id: str = "",
    revision_override: str = "",
) -> dict[str, Any]:
    mdir = Path(model_dir).expanduser().resolve()
    cfg_path = mdir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {mdir}")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    rev_path = mdir / "REVISION"
    revision = revision_override or (
        rev_path.read_text(encoding="utf-8").strip() if rev_path.is_file() else ""
    )
    sidecars = sorted(
        p.name
        for p in mdir.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() not in _SKIP_SIDECAR_SUFFIXES
        and not p.name.endswith(".conversion.json")
        and not p.name.endswith(".quantization.json")
    )

    idx_path = mdir / "model.safetensors.index.json"
    if idx_path.is_file():
        idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = {str(k): str(v) for k, v in idx_doc["weight_map"].items()}
        shard_names = sorted(set(weight_map.values()))
    else:
        single = mdir / "model.safetensors"
        if single.is_file():
            shard_names = [single.name]
        else:
            shard_names = sorted(
                p.name
                for p in mdir.glob("*.safetensors")
                if p.is_file() and not p.name.startswith("adapter_model")
            )
        weight_map = {}
    if not shard_names:
        raise FileNotFoundError(f"No safetensors shards found in {mdir}")

    per_shard: dict[str, dict[str, list[Any]]] = {}
    for sname in shard_names:
        per_shard[sname] = _read_local_safetensors_header(mdir / sname)

    tensors: dict[str, list[Any]] = {}
    if weight_map:
        for tname in sorted(weight_map):
            sname = weight_map[tname]
            tensors[tname] = per_shard[sname][tname]
    else:
        for sname in shard_names:
            for tname, desc in sorted(per_shard[sname].items()):
                tensors[tname] = desc

    return {
        "schema": SNAPSHOT_SCHEMA,
        "repo_id": repo_id or mdir.name,
        "revision": revision,
        "shard_count": len(shard_names),
        "tensor_count": len(tensors),
        "sidecar_files": sidecars,
        "config": config,
        "tensors": dict(sorted(tensors.items())),
    }


def _http_get(url: str, *, byte_range: tuple[int, int] | None = None, token: str = "") -> bytes:
    headers = {"User-Agent": "miv-header-snapshot/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if byte_range is not None:
        lo, hi = byte_range
        headers["Range"] = f"bytes={lo}-{hi}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
        if byte_range is not None:
            expected = byte_range[1] - byte_range[0] + 1
            if len(data) > expected:
                data = data[:expected]
        return data


def _http_safetensors_header(url: str, *, token: str = "") -> dict[str, list[Any]]:
    prefix = _http_get(url, byte_range=(0, 7), token=token)
    if len(prefix) != 8:
        raise ValueError(f"{url}: failed to fetch 8-byte safetensors prefix")
    (header_len,) = struct.unpack("<Q", prefix)
    if not (0 < header_len <= 128 * 1024 * 1024):
        raise ValueError(f"{url}: invalid safetensors header length {header_len}")
    raw_header = _http_get(url, byte_range=(8, 7 + header_len), token=token)
    if len(raw_header) != header_len:
        raise ValueError(f"{url}: truncated HTTP Range header ({len(raw_header)} != {header_len})")
    return _parse_safetensors_header_bytes(raw_header, url)


def snapshot_remote_repo(
    repo_id: str,
    *,
    revision: str = "main",
    endpoint: str = "https://huggingface.co",
    token: str = "",
) -> dict[str, Any]:
    base = endpoint.rstrip("/")
    if "modelscope.cn" in base and not base.endswith("/models"):
        base = base + "/models"
    rev_q = urllib.parse.quote(revision, safe="")
    resolve_base = f"{base}/{repo_id}/resolve/{rev_q}"

    config = json.loads(_http_get(f"{resolve_base}/config.json", token=token).decode("utf-8"))
    sidecars = ["config.json"]
    for probe_file in (
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "processor_config.json",
        "generation_config.json",
    ):
        try:
            _http_get(f"{resolve_base}/{probe_file}", byte_range=(0, 0), token=token)
            sidecars.append(probe_file)
        except urllib.error.HTTPError:
            pass

    weight_map: dict[str, str] = {}
    try:
        idx_raw = _http_get(f"{resolve_base}/model.safetensors.index.json", token=token)
        idx_doc = json.loads(idx_raw.decode("utf-8"))
        weight_map = {str(k): str(v) for k, v in idx_doc["weight_map"].items()}
        shard_names = sorted(set(weight_map.values()))
        sidecars.append("model.safetensors.index.json")
    except urllib.error.HTTPError:
        shard_names = ["model.safetensors"]

    per_shard: dict[str, dict[str, list[Any]]] = {}
    for sname in shard_names:
        sname_q = urllib.parse.quote(sname, safe="/")
        per_shard[sname] = _http_safetensors_header(f"{resolve_base}/{sname_q}", token=token)

    tensors: dict[str, list[Any]] = {}
    if weight_map:
        for tname in sorted(weight_map):
            tensors[tname] = per_shard[weight_map[tname]][tname]
    else:
        for sname in shard_names:
            tensors.update(per_shard[sname])

    return {
        "schema": SNAPSHOT_SCHEMA,
        "repo_id": repo_id,
        "revision": revision,
        "shard_count": len(shard_names),
        "tensor_count": len(tensors),
        "sidecar_files": sorted(set(sidecars)),
        "config": config,
        "tensors": dict(sorted(tensors.items())),
    }


def format_compact_snapshot_json(doc: dict[str, Any]) -> str:
    """Emit compact human-diffable JSON (one line per tensor entry)."""
    meta = {k: v for k, v in doc.items() if k != "tensors"}
    head = json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False)
    assert head.endswith("\n}") or head.endswith("}")
    prefix = head[:-2] + ",\n  \"tensors\": {\n"
    items = list(sorted(doc["tensors"].items()))
    lines = [
        f"    {json.dumps(name)}: {json.dumps(desc, separators=(',', ':'))}"
        + ("," if i + 1 < len(items) else "")
        for i, (name, desc) in enumerate(items)
    ]
    return prefix + "\n".join(lines) + "\n  }\n}\n"


def write_snapshot(doc: dict[str, Any], output_path: Path | str) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_compact_snapshot_json(doc), encoding="utf-8")
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--model-dir", type=Path, help="Local model directory containing config.json + safetensors")
    src.add_argument("--hf-repo", help="Remote HuggingFace / ModelScope repo ID (fetches headers via HTTP Range)")
    p.add_argument("--repo-id", default="", help="Logical repo_id label for --model-dir")
    p.add_argument("--revision", default="", help="Git revision SHA or branch (default: REVISION file or 'main')")
    p.add_argument("--endpoint", default="https://huggingface.co", help="Remote hub endpoint for --hf-repo")
    p.add_argument("--token", default="", help="Optional Bearer token for gated remote repos")
    p.add_argument("--output", type=Path, required=True, help="Output .json snapshot path")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    if args.model_dir is not None:
        doc = snapshot_local_directory(
            args.model_dir,
            repo_id=args.repo_id,
            revision_override=args.revision,
        )
    else:
        doc = snapshot_remote_repo(
            args.hf_repo,
            revision=args.revision or "main",
            endpoint=args.endpoint,
            token=args.token,
        )
    out = write_snapshot(doc, args.output)
    print(
        json.dumps(
            {
                "output": str(out),
                "bytes": out.stat().st_size,
                "repo_id": doc["repo_id"],
                "shard_count": doc["shard_count"],
                "tensor_count": doc["tensor_count"],
            }
        )
    )


if __name__ == "__main__":
    main()
