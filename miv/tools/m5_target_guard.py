#!/usr/bin/env python3
"""Collect safe target facts and fail closed outside an M5 Ultra host."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m5_silicon_profile import probe_silicon_facts, resolve_silicon_profile

TARGET_FAMILIES = ("ultra", "m5-series")


def run(command: list[str]) -> str | None:
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _is_target_device(chip: str, profile_id: str, target_family: str) -> bool:
    chip_lower = chip.casefold()
    if target_family == "ultra":
        return "m5 ultra" in chip_lower
    if target_family == "m5-series":
        return (
            bool(re.search(r"\bm5\b", chip_lower)) and "apple" in chip_lower
        ) or profile_id.startswith("apple-m5")
    raise ValueError(f"unsupported target_family: {target_family}")


def hardware_facts(
    target_family: str = "ultra",
    *,
    facts: dict[str, object] | None = None,
) -> dict[str, object]:
    if target_family not in TARGET_FAMILIES:
        raise ValueError(f"unsupported target_family: {target_family}")
    probed = dict(facts) if facts is not None else probe_silicon_facts()
    profile = resolve_silicon_profile(probed)
    chip = str(probed.get("chip") or "unknown")
    profile_id = str(profile["profile_id"])
    target = _is_target_device(chip, profile_id, target_family)
    if target_family == "m5-series":
        measurement_scope = (
            f"M5 series measurement ({profile_id})"
            if target
            else "non-target harness validation; not M5 series measurement"
        )
    else:
        measurement_scope = (
            f"M5 Ultra measurement ({profile_id})"
            if target
            else "non-target harness validation; not M5 Ultra measurement"
        )
    return {
        "chip": chip,
        "cpu_total_cores": probed.get("cpu_total_cores"),
        "cpu_perf_cores": probed.get("cpu_perf_cores"),
        "cpu_eff_cores": probed.get("cpu_eff_cores"),
        "gpu_core_count": probed.get("gpu_core_count"),
        "agx_io_class": probed.get("agx_io_class"),
        "system_memory_bytes": probed.get("system_memory_bytes"),
        "macos": probed.get("macos"),
        "macos_build": probed.get("macos_build"),
        "xcode": probed.get("xcode"),
        "macos_sdk": probed.get("macos_sdk"),
        "silicon_profile_id": profile_id,
        "silicon_matched_by": profile["matched_by"],
        "result_namespace": profile["result_namespace"],
        "calibration_status": profile["calibration_status"],
        "target_family": target_family,
        "target_device": target,
        "measurement_scope": measurement_scope,
    }


def atomic_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".tmp.", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-non-target", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--target-family",
        choices=list(TARGET_FAMILIES),
        default="ultra",
        help="Target silicon family gate: 'ultra' (M5 Ultra only) or 'm5-series' (any Apple M5 SKU).",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    facts = hardware_facts(target_family=args.target_family)
    allowed = bool(facts["target_device"] or args.allow_non_target or args.plan_only)
    result = {
        "schema": "omlx-m5-target-guard-v1",
        **facts,
        "plan_only": args.plan_only,
        "allowed": allowed,
        "reason": (
            "target_device"
            if facts["target_device"]
            else "explicit_non_target_harness"
            if args.allow_non_target
            else "plan_only"
            if args.plan_only
            else "requires_apple_m5_ultra"
            if args.target_family == "ultra"
            else "requires_apple_m5_series"
        ),
    }
    if args.output:
        atomic_json(args.output.resolve(), result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if allowed else 2


if __name__ == "__main__":
    raise SystemExit(main())
