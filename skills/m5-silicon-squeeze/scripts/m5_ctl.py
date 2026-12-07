#!/usr/bin/env python3
"""M5 Ultra gate, diff singularity/cache-isolation audit, WIP rescue & state helper."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any


def _find_repo_root(start: Path) -> Path:
    for parent in (start, *start.parents):
        if (parent / "miv").is_dir() and (parent / "packer").is_dir():
            return parent
    return start.parents[3]


REPO_ROOT = _find_repo_root(Path(__file__).resolve())
GIANT_FILE_LINE_THRESHOLD = 5000
SINGULARITY_FILE_LIMIT = 4


def _run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, check=check, capture_output=True, text=True)


def check_idle_local(prod_port: int, temp_port: int, max_cpu: float) -> dict[str, Any]:
    import os
    self_pid = os.getpid()
    out = _run(["ps", "aux"]).stdout
    watched = ("ninfer-metal-serve", "mseries_backendd", "oMLX", "ollama", "llama-server", "mlx_lm")
    procs: list[dict[str, Any]] = []
    blockers: list[str] = []
    for line in out.splitlines()[1:]:
        if not any(k in line for k in watched) or "watched = (" in line:
            continue
        parts = line.split(None, 10)
        if len(parts) < 11 or int(parts[1]) == self_pid:
            continue
        cpu = float(parts[2])
        cmd = parts[10]
        rec = {"pid": int(parts[1]), "cpu_pct": cpu, "rss_gib": round(int(parts[5]) / (1024**2), 3), "cmd": cmd}
        procs.append(rec)
        if cpu > max_cpu:
            blockers.append(f"Busy process PID {rec['pid']} (CPU={cpu}% > {max_cpu}%): {cmd[:90]}")

    prod_health: dict[str, Any] | None = None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{prod_port}/health", timeout=2.5) as resp:
            prod_health = json.loads(resp.read().decode("utf-8"))
        if int(prod_health.get("active_requests", 0)) != 0:
            blockers.append(f"Production :{prod_port} has active_requests={prod_health.get('active_requests')}")
    except (urllib.error.URLError, OSError, ValueError):
        pass

    temp_in_use = False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        if s.connect_ex(("127.0.0.1", temp_port)) == 0:
            temp_in_use = True
            blockers.append(f"Temporary benchmark port :{temp_port} is already occupied")

    return {
        "idle": not blockers,
        "prod_port": prod_port,
        "temp_port": temp_port,
        "temp_port_in_use": temp_in_use,
        "prod_health": prod_health,
        "processes": procs,
        "blockers": blockers,
    }


def cmd_check_m5u_idle(args: argparse.Namespace) -> int:
    if args.local or not args.ssh_host:
        res = check_idle_local(args.prod_port, args.temp_port, args.max_cpu)
    else:
        snippet = (
            "import json, os, socket, subprocess, urllib.request\n"
            f"prod_port, temp_port, max_cpu = {args.prod_port}, {args.temp_port}, {args.max_cpu}\n"
            "self_pid = os.getpid()\n"
            "out = subprocess.check_output(['ps', 'aux'], text=True)\n"
            "watched = ('ninfer-metal-serve', 'mseries_backendd', 'oMLX', 'ollama', 'llama-server', 'mlx_lm')\n"
            "procs, blockers = [], []\n"
            "for line in out.splitlines()[1:]:\n"
            "  if not any(k in line for k in watched) or 'watched = (' in line: continue\n"
            "  p = line.split(None, 10)\n"
            "  if len(p) < 11 or int(p[1]) == self_pid: continue\n"
            "  cpu = float(p[2])\n"
            "  procs.append({'pid': int(p[1]), 'cpu_pct': cpu, 'cmd': p[10][:100]})\n"
            "  if cpu > max_cpu: blockers.append(f'Busy PID {p[1]} CPU={cpu}%: {p[10][:80]}')\n"
            "health = None\n"
            "try:\n"
            "  with urllib.request.urlopen(f'http://127.0.0.1:{prod_port}/health', timeout=2.5) as r:\n"
            "    health = json.loads(r.read().decode())\n"
            "  if int(health.get('active_requests', 0)) != 0:\n"
            "    blockers.append(f'Prod :{prod_port} active_requests={health.get(\"active_requests\")}')\n"
            "except Exception: pass\n"
            "with socket.socket() as s:\n"
            "  s.settimeout(0.5)\n"
            "  if s.connect_ex(('127.0.0.1', temp_port)) == 0:\n"
            "    blockers.append(f'Temp port :{temp_port} already in use')\n"
            "print(json.dumps({'idle': not blockers, 'prod_health': health, 'processes': procs, 'blockers': blockers}))\n"
        )
        proc = _run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "ServerAliveInterval=10",
                "-o",
                "ServerAliveCountMax=3",
                args.ssh_host,
                f"{shlex.quote(args.remote_python)} -c {shlex.quote(snippet)}",
            ],
            check=False,
        )
        if proc.returncode != 0:
            print(json.dumps({"idle": False, "error": proc.stderr.strip() or f"ssh rc={proc.returncode}"}))
            return 2
        res = json.loads(proc.stdout)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("idle") else 1


def _is_shim_file(path: Path, expected_target: str) -> bool:
    if not path.is_file():
        return False
    txt = path.read_text(encoding="utf-8", errors="replace")
    return len(txt) < 2048 and expected_target in txt


def _file_sha(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cmd_audit_diff(args: argparse.Namespace) -> int:
    wt = Path(args.worktree).expanduser().resolve()
    # Collect working-tree changes against HEAD (and optionally against --base)
    diff_ref = args.base if args.vs_base else "HEAD"
    names_proc = _run(["git", "diff", "--name-only", diff_ref], cwd=wt, check=False)
    changed = [line.strip() for line in names_proc.stdout.splitlines() if line.strip()]
    untracked_proc = _run(["git", "ls-files", "--others", "--exclude-standard"], cwd=wt, check=False)
    untracked = [line.strip() for line in untracked_proc.stdout.splitlines() if line.strip()]
    all_files = sorted(set(changed + untracked))

    # 1) Singularity routing check
    giant_hits: list[dict[str, Any]] = []
    metal_files: list[str] = []
    forward_cpp_files: list[str] = []
    has_cache_or_spec = False
    for rel in all_files:
        p = wt / rel
        if rel.endswith(".metal"):
            metal_files.append(rel)
        if re.search(r"miv/src/.*forward.*\.cpp$", rel):
            forward_cpp_files.append(rel)
        if any(k in rel for k in ("spec_controller", "prefix", "actkv", "native_backend", "kv_")):
            has_cache_or_spec = True
        if p.is_file():
            try:
                lc = sum(1 for _ in p.open("rb"))
            except OSError:
                lc = 0
            if lc > GIANT_FILE_LINE_THRESHOLD:
                giant_hits.append({"file": rel, "lines": lc})

    singularity_reasons: list[str] = []
    if len(all_files) > SINGULARITY_FILE_LIMIT:
        singularity_reasons.append(f"Changed files ({len(all_files)}) > {SINGULARITY_FILE_LIMIT}")
    if giant_hits:
        singularity_reasons.append(f"Touches >{GIANT_FILE_LINE_THRESHOLD}-line core file(s): {giant_hits}")
    if metal_files and forward_cpp_files and has_cache_or_spec:
        singularity_reasons.append("Crosses Metal kernels + C++ Host forward + cache/spec controller")

    # 2) plan_key_suffix() & silent fallback audit on modified forward C++ files
    cache_warnings: list[str] = []
    if forward_cpp_files:
        diff_txt = _run(["git", "diff", diff_ref, "--", *forward_cpp_files], cwd=wt, check=False).stdout
        added = "\n".join(l[1:] for l in diff_txt.splitlines() if l.startswith("+") and not l.startswith("+++"))
        if ("has_optional_kernel(" in added or "env_flag_enabled(" in added or "getenv(" in added) and (
            "plan_key_suffix" not in added
        ):
            cache_warnings.append(
                "Added optional kernel or env toggle in *_forward.cpp without updating plan_key_suffix(); verify ICB plan cache isolation!"
            )

    # 3) Script copy / ModelTools staging sync audit
    sync_issues: list[str] = []
    if not _is_shim_file(wt / "miv/tools/m5_artifact.py", "packer"):
        sync_issues.append("miv/tools/m5_artifact.py is not a thin shim to packer/m5_artifact.py")
    if not _is_shim_file(wt / "miv/tools/m5_mivfp4_quantize.py", "encoder"):
        sync_issues.append("miv/tools/m5_mivfp4_quantize.py is not a thin shim to encoder/m5_mivfp4_quantize.py")
    for a, b in (
        ("tools/build_m5_release.py", "miv/tools/build_m5_release.py"),
        ("packer/m5_artifact.py", "tools/m5_artifact.py"),
    ):
        sa, sb = _file_sha(wt / a), _file_sha(wt / b)
        if sa and sb and sa != sb:
            sync_issues.append(f"Copy drift detected: {a} != {b} (reconcile before Stage 5 packaging)")
    stage_sh = wt / "miv-app/ModelTools/stage.sh"
    if stage_sh.is_file():
        st_txt = stage_sh.read_text(encoding="utf-8", errors="replace")
        for req in ("packer/m5_artifact.py", "encoder/m5_mivfp4_quantize.py", "encoder/m5_mivfp4_metal.py"):
            if req not in st_txt:
                sync_issues.append(f"miv-app/ModelTools/stage.sh missing canonical reference to {req}")

    result = {
        "worktree": str(wt),
        "diff_ref": diff_ref,
        "changed_count": len(all_files),
        "changed_files": all_files,
        "metal_files_for_validation": metal_files,
        "recommended_tier": "Tier 0 (Carbon High+)" if singularity_reasons else "Tier 1 (Neon XHigh)",
        "singularity_triggers": singularity_reasons,
        "cache_isolation_warnings": cache_warnings,
        "packaging_sync_issues": sync_issues,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if (args.strict and (cache_warnings or sync_issues)) else 0


def cmd_save_wip(args: argparse.Namespace) -> int:
    wt = Path(args.worktree).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_path = out_dir / f"{args.worker}-wip.patch"

    head = _run(["git", "rev-parse", "--short", "HEAD"], cwd=wt).stdout.strip()
    branch = _run(["git", "branch", "--show-current"], cwd=wt).stdout.strip() or "DETACHED"
    tracked_diff = _run(["git", "diff", "HEAD"], cwd=wt).stdout
    untracked = [
        line.strip()
        for line in _run(["git", "ls-files", "--others", "--exclude-standard"], cwd=wt).stdout.splitlines()
        if line.strip()
    ]
    extra_parts: list[str] = []
    for rel in untracked:
        # git diff --no-index exits 1 when files differ (normal for new files)
        proc = _run(["git", "diff", "--no-index", "--", "/dev/null", rel], cwd=wt, check=False)
        if proc.stdout:
            extra_parts.append(proc.stdout)

    header = (
        f"# WIP Rescue Patch | worker={args.worker} | worktree={wt}\n"
        f"# branch={branch} | head={head} | saved_utc={datetime.now(timezone.utc).isoformat()}\n"
        f"# untracked_count={len(untracked)}\n\n"
    )
    body = tracked_diff + ("\n" if tracked_diff and extra_parts else "") + "\n".join(extra_parts)
    patch_path.write_text(header + body, encoding="utf-8")
    digest = hashlib.sha256(patch_path.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "saved": True,
                "patch": str(patch_path),
                "bytes": patch_path.stat().st_size,
                "has_changes": bool(body.strip()),
                "sha256": digest,
            },
            indent=2,
        )
    )
    return 0


def cmd_update_state(args: argparse.Namespace) -> int:
    state_path = Path(args.state).expanduser().resolve()
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {
        "schema": "m5ultra-squeeze-state-v1",
        "stages": [],
        "ab_ledger": [],
    }
    metrics: dict[str, Any] = {}
    for item in args.metric or []:
        if "=" not in item:
            raise SystemExit(f"--metric must be key=value, got: {item}")
        k, v = item.split("=", 1)
        try:
            metrics[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
        except ValueError:
            metrics[k] = v

    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": args.stage,
        "decision": args.decision,
        "metrics": metrics,
        "note": args.note or "",
    }
    if args.ledger:
        state.setdefault("ab_ledger", []).append(entry)
    else:
        state.setdefault("stages", []).append(entry)

    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(state_path)
    print(json.dumps({"updated": str(state_path), "entry": entry}, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-idle", "--check-m5u-idle", dest="check_m5u_idle", action="store_true", help="Verify target M5 :8080 & GPU idle and temp port free")
    mode.add_argument("--audit-diff", action="store_true", help="Audit diff singularity triggers, plan_key_suffix isolation & script sync")
    mode.add_argument("--save-wip", action="store_true", help="Export worktree WIP diff to <out-dir>/<worker>-wip.patch before kill")
    mode.add_argument("--update-state", action="store_true", help="Atomically append a stage or A/B ledger entry to perf_state.json")

    ap.add_argument("--ssh-host", default=os.environ.get("M5_TARGET_HOST", ""), help="Optional SSH target host (default: $M5_TARGET_HOST; empty runs locally)")
    ap.add_argument("--remote-python", default="/usr/bin/python3")
    ap.add_argument("--local", action="store_true", help="Force idle check on local host instead of SSH")
    ap.add_argument("--prod-port", type=int, default=8080)
    ap.add_argument("--temp-port", type=int, default=18080)
    ap.add_argument("--max-cpu", type=float, default=5.0)

    ap.add_argument("--worktree", default=str(REPO_ROOT))
    ap.add_argument("--base", default="main")
    ap.add_argument("--vs-base", action="store_true", help="Diff against --base instead of HEAD")
    ap.add_argument("--strict", action="store_true", help="Return non-zero if audit finds warnings/sync drift")

    ap.add_argument("--worker", default="worker")
    ap.add_argument("--out-dir", default=".")

    ap.add_argument("--state", help="Path to perf_state.json")
    ap.add_argument("--stage", default="stage")
    ap.add_argument("--decision", choices=("baseline", "keep", "drop", "surgical_xb"), default="keep")
    ap.add_argument("--metric", action="append", help="Repeatable key=value metric")
    ap.add_argument("--note", default="")
    ap.add_argument("--ledger", action="store_true", help="Append to ab_ledger instead of stages")

    args = ap.parse_args()
    if args.check_m5u_idle:
        return cmd_check_m5u_idle(args)
    if args.audit_diff:
        return cmd_audit_diff(args)
    if args.save_wip:
        return cmd_save_wip(args)
    if not args.state:
        ap.error("--update-state requires --state <perf_state.json>")
    return cmd_update_state(args)


if __name__ == "__main__":
    raise SystemExit(main())
