#!/usr/bin/env python3
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import socket
import subprocess
import time
import traceback
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

ROOT = Path("/Users/scoltc/.cache/ninfer-checks/qwen4-5fixes-sol")
RES = Path(os.environ.get("QWEN4_SOL_RESULTS", str(ROOT / "results")))
RES.mkdir(parents=True, exist_ok=True)

BUILD_BASE = ROOT / "build-base"
BUILD_CAND = ROOT / "build-cand"
MODEL_P3 = "/Volumes/p44pro/models/Qwen3.8-Flash-Next-MIVFP4e-P3"
MODEL_OQ4E_MIV = "/Users/scoltc/repo/experimental-models/Qwen3.8-Flash-Next-oQ4e-mtp-MIV"
MODEL_OQ4E_SRC = "/Volumes/p44pro/models/Jundot/Qwen3.8-Flash-Next-oQ4e-mtp"
ENGRAM_CACHE = Path("/Users/scoltc/.cache/ninfer-checks/qwen4-engram.5856Wl")
MLX_PY = "/Users/scoltc/repo/omlx-backend-m5ultra-ninfer/omlx/.venv/bin/python3"
PROD_URL = "http://127.0.0.1:8080"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def save_json(name: str, obj: Any) -> Path:
    p = RES / name
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def read_vm_stat() -> dict[str, int]:
    out = subprocess.check_output(["vm_stat"], text=True)
    res: dict[str, int] = {}
    for line in out.splitlines():
        m = re.match(r"^\s*([^:]+):\s+(\d+)\.", line)
        if m:
            k = m.group(1).strip().lower().replace(" ", "_").replace('"', "")
            res[k] = int(m.group(2))
    return res


def vm_delta(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {
        k: b.get(k, 0) - a.get(k, 0)
        for k in ("pageouts", "swapouts", "pageins", "swapins", "pages_compressed")
    }


def http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_get_text(url: str, timeout: float = 10.0) -> str:
    with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
        return r.read().decode("utf-8")


def parse_prom(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


# ---------------- Prod :8080 Guard ----------------

def snapshot_and_pause_prod(on_pause_attempt: Callable[[], None]) -> dict[str, Any]:
    # Wait up to 180s for two consecutive idle readings (2s apart)
    h2: dict[str, Any] = {}
    for attempt in range(36):
        h1 = http_get_json(f"{PROD_URL}/health", timeout=5.0)
        if h1.get("active_requests", -1) == 0:
            time.sleep(2.0)
            h2 = http_get_json(f"{PROD_URL}/health", timeout=5.0)
            if h2.get("active_requests", -1) == 0:
                break
        log(f"Prod :8080 busy (active_requests={h1.get('active_requests')}), waiting 5s ({attempt+1}/36)...")
        time.sleep(5.0)
    else:
        raise RuntimeError("Prod :8080 stayed busy >180s, refusing to pause!")

    ps_out = subprocess.check_output(["ps", "-axo", "pid,ppid,command"], text=True)
    procs = [l.strip() for l in ps_out.splitlines() if "MIVApp" in l or "ninfer-metal-serve" in l]
    models_json = None
    for l in procs:
        m = re.search(r"--model-overrides\s+(\S+)", l)
        if m and os.path.isfile(m.group(1)):
            models_json = json.loads(Path(m.group(1)).read_text(encoding="utf-8"))
            break
    snap = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "health": h2,
        "procs": procs,
        "models_json": models_json,
    }
    save_json("prod_8080_snapshot.json", snap)
    current = http_get_json(f"{PROD_URL}/health", timeout=5.0)
    if current.get("status") != "ok" or current.get("active_requests") != 0:
        raise RuntimeError("Prod :8080 is not healthy and idle immediately before quit")
    log("Saved prod :8080 snapshot. Quitting MIV.app gracefully...")
    # Once quit is attempted, recovery is needed even if exit confirmation fails.
    on_pause_attempt()
    subprocess.run(["osascript", "-e", 'tell application "MIV" to quit'], check=True)
    for _ in range(45):
        ps_now = subprocess.check_output(["ps", "-axo", "pid,command"], text=True)
        still = [
            l for l in ps_now.splitlines()
            if ("MIVApp" in l or ("ninfer-metal-serve" in l and "--port 8080" in l)) and "grep" not in l
        ]
        if not still:
            log("Prod :8080 and MIV.app exited cleanly.")
            time.sleep(2.0)
            return snap
        time.sleep(1.0)
    raise TimeoutError("Prod :8080 did not exit cleanly within 45s")


def restore_prod() -> dict[str, Any]:
    log("Restoring MIV.app (:8080)...")
    subprocess.run(["open", "-a", "/Applications/MIV.app"], check=True)
    for i in range(90):
        try:
            h = http_get_json(f"{PROD_URL}/health", timeout=3.0)
            if h.get("status") == "ok" and h.get("active_requests") == 0 and h.get("models"):
                mname = h.get("model")
                log(f"Prod :8080 restored healthy idle after {i*2}s: model={mname}")
                save_json("prod_8080_restored.json", h)
                return h
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError("Prod :8080 did not return to healthy idle within 180s")


# ---------------- Phase A: 4096 & 16384 QSA + MLX Alignment ----------------

def run_phase_a_qsa() -> dict[str, Any]:
    import numpy as np

    log("=== Phase A: 4096 & 16384 QSA Overlap + MLX Same-Weight Cosine ===")
    qdir = RES / "qsa"
    qdir.mkdir(parents=True, exist_ok=True)

    tok4k = ENGRAM_CACHE / "input-4096.json"
    t4 = json.loads(tok4k.read_text(encoding="utf-8"))
    tok16k = qdir / "input-16384.json"
    tok16k.write_text(json.dumps((t4 * 4)[:16384]), encoding="utf-8")

    native_out: dict[int, tuple[Path, Path]] = {}
    for seq_len, tpath in ((4096, tok4k), (16384, tok16k)):
        logits_bin = qdir / f"native-{seq_len}.bin"
        blocks_json = qdir / f"native-qsa-{seq_len}.json"
        out_json = qdir / f"native-{seq_len}.json"
        if not (logits_bin.is_file() and blocks_json.is_file()):
            cmd = [
                str(BUILD_CAND / "serve" / "omlx_m5_prefill_matrix_bench"),
                "--mode", "prefill-logits",
                "--model-dir", MODEL_OQ4E_MIV,
                "--artifact", str(Path(MODEL_OQ4E_MIV) / "model.miv"),
                "--metallib-dir", str(BUILD_CAND / "miv" / "metallib"),
                "--ple-residency", "mmap",
                "--kv-dtype", "bf16",
                "--sampling-contract", "legacy_rejection_v1",
                "--tokens-file", str(tpath),
                "--max-context", str(seq_len + 128),
                "--max-new-tokens", "0",
                "--capture-layers", "3,47",
                "--qsa-blocks-out", str(blocks_json),
                "--logits-out", str(logits_bin),
                "--out", str(out_json),
            ]
            env = dict(os.environ, OMLX_M5_PREFILL_CHUNK_SIZE="64")
            log(f"Running native oQ4e prefill-logits seq_len={seq_len}...")
            t0 = time.perf_counter()
            subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
            log(f"Native seq_len={seq_len} done in {time.perf_counter()-t0:.1f}s")
        else:
            log(f"Reusing cached native seq_len={seq_len} outputs.")
        native_out[seq_len] = (logits_bin, blocks_json)

    # Check if mlx_vlm is available for 16384 reference
    has_mlx_vlm = subprocess.run(
        [MLX_PY, "-c", "import mlx_vlm"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode == 0
    ref16_npy = qdir / "ref-16384.npy"
    ref16_qsa = qdir / "ref-qsa-16384.json"
    if has_mlx_vlm and not (ref16_npy.is_file() and ref16_qsa.is_file()):
        log("Running MLX reference for seq_len=16384 (oQ4e-mtp, chunk=64)...")
        mlx_script = qdir / "run_mlx_16k.py"
        mlx_script.write_text(
            f"""import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/scoltc/repo/omlx-backend-m5ultra-ninfer/omlx")
from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
src = Path({MODEL_OQ4E_SRC!r})
configure_qwen4_exp_runtime(src, "mmap", mtp_enabled=False)
import mlx.core as mx
from mlx_vlm import load

t0 = time.perf_counter()
model, _ = load(str(src))
lm = model.language_model
print(f"MLX loaded in {{time.perf_counter()-t0:.1f}}s", flush=True)
tokens = json.loads(Path({str(tok16k)!r}).read_text())
captured = {{}}
for lid in (3, 47):
    idx = lm.model.layers[lid].self_attn.indexer
    orig = idx._pooled_selection_mask
    def make_wrap(orig_fn, layer_id):
        def wrapped(query, pooled_keys, past_len, key_len):
            m = orig_fn(query, pooled_keys, past_len, key_len)
            if key_len == len(tokens):
                mx.eval(m)
                arr = np.asarray(m)[0, 0, -1]
                comp = (key_len // 4) * 4
                blk_mask = arr[:comp].reshape(-1, 4)[:, 0]
                captured[str(layer_id)] = [int(x) for x in np.nonzero(blk_mask)[0]]
            return m
        return wrapped
    idx._pooled_selection_mask = make_wrap(orig, lid)

cache = lm.make_cache()
prefix = tokens[:-1]
pos = 0
while pos < len(prefix):
    end = min(pos + 64, len(prefix))
    x = mx.array([prefix[pos:end]], dtype=mx.int32)
    out = lm(x, cache=cache)
    mx.eval(out)
    pos = end
    if pos % 4096 == 0:
        print(f"MLX prefilled {{pos}}/{{len(prefix)}} in {{time.perf_counter()-t0:.1f}}s", flush=True)
last = mx.array([[tokens[-1]]], dtype=mx.int32)
out = lm(last, cache=cache)
mx.eval(out)
logits = np.asarray(out[0, -1].astype(mx.float32))
np.save({str(ref16_npy)!r}, logits)
Path({str(ref16_qsa)!r}).write_text(json.dumps(captured))
lens = {{k: len(v) for k, v in captured.items()}}
print(f"MLX 16384 done in {{time.perf_counter()-t0:.1f}}s, blocks={{lens}}", flush=True)
""",
            encoding="utf-8",
        )
        subprocess.run([MLX_PY, str(mlx_script)], check=True)

    results: dict[str, Any] = {}
    refs = {
        4096: (ENGRAM_CACHE / "ref-4096.npy", ENGRAM_CACHE / "ref-qsa.json"),
        16384: (ref16_npy, ref16_qsa),
    }
    for seq_len in (4096, 16384):
        nb, nq = native_out[seq_len]
        rb, rq = refs[seq_len]
        if not (rb.is_file() and rq.is_file()):
            nat_blocks = json.loads(nq.read_text(encoding="utf-8"))
            results[str(seq_len)] = {
                "skipped_mlx_ref": "mlx_vlm not installed in m5ultra venv",
                "native_qsa_block_counts": {k: len(v) for k, v in nat_blocks.items()},
            }
            continue
        actual = np.fromfile(nb, dtype="<f4").astype("f8")
        ref = np.load(rb).reshape(-1).astype("f8")
        cos = float(np.dot(actual, ref) / (np.linalg.norm(actual) * np.linalg.norm(ref)))
        top1_n, top1_r = int(np.argmax(actual)), int(np.argmax(ref))
        nat_blocks = json.loads(nq.read_text(encoding="utf-8"))
        ref_blocks = json.loads(rq.read_text(encoding="utf-8"))
        ov = {}
        for lyr in ("3", "47"):
            a = set(nat_blocks.get(lyr, []))
            b = set(ref_blocks.get(lyr, []))
            inter = len(a & b)
            denom = max(len(b), 1)
            ov[lyr] = {"matched": inter, "total": denom, "pct": round(100.0 * inter / denom, 2)}
        results[str(seq_len)] = {
            "cosine": round(cos, 6),
            "cosine_pass": cos >= 0.998,
            "top1_native": top1_n,
            "top1_ref": top1_r,
            "top1_equal": top1_n == top1_r,
            "qsa_overlap": ov,
            "qsa_pass": all(v["pct"] >= 98.0 for v in ov.values()),
        }
    save_json("phase_a_qsa.json", results)
    log(f"Phase A summary: {json.dumps(results)}")
    return results


# ---------------- Phase B: 32K & 128K Cold Prefill Base vs Cand ----------------

def run_phase_b_prefill() -> dict[str, Any]:
    log("=== Phase B: 32K & 128K Cold Prefill Baseline (33f35e6d) vs Candidate (71712901) ===")
    pdir = RES / "prefill"
    pdir.mkdir(parents=True, exist_ok=True)
    motif = json.loads((ENGRAM_CACHE / "input-4096.json").read_text(encoding="utf-8"))

    res: dict[str, Any] = {"baseline": {}, "candidate": {}, "speedup": {}}
    for seq_len in (32768, 131072):
        tf = pdir / f"tokens-{seq_len}.json"
        if not tf.is_file():
            tf.write_text(json.dumps((motif * (seq_len // len(motif) + 1))[:seq_len]), encoding="utf-8")

    for label, bdir in (("baseline", BUILD_BASE), ("candidate", BUILD_CAND)):
        for seq_len in (32768, 131072):
            out_json = pdir / f"{label}-{seq_len}.json"
            vm0 = read_vm_stat()
            cmd = [
                str(bdir / "serve" / "omlx_m5_prefill_matrix_bench"),
                "--mode", "prefill-logits",
                "--model-dir", MODEL_P3,
                "--metallib-dir", str(bdir / "miv" / "metallib"),
                "--ple-residency", "resident",
                "--kv-dtype", "affine4_g128",
                "--prefill-linear-mode", "w4a8",
                "--prefill-attention-mode", "sage2",
                "--max-context", "262144",
                "--max-new-tokens", "0",
                "--tokens-file", str(pdir / f"tokens-{seq_len}.json"),
                "--out", str(out_json),
            ]
            log(f"Running cold prefill {label} seq_len={seq_len}...")
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            proc_s = time.perf_counter() - t0
            vm1 = read_vm_stat()
            d = json.loads(out_json.read_text(encoding="utf-8"))
            tps = d.get("prefill_tok_per_s")
            ws = d.get("prefill_wall_s")
            res[label][str(seq_len)] = {
                "prefill_wall_s": ws,
                "prefill_tok_per_s": tps,
                "process_wall_s": round(proc_s, 3),
                "last_token_argmax": d.get("last_token_argmax"),
                "vm_delta": vm_delta(vm0, vm1),
            }
            log(f"  -> {label} {seq_len}: {tps} tok/s, wall={ws}s")

    for seq_len in ("32768", "131072"):
        b_tps = res["baseline"][seq_len]["prefill_tok_per_s"]
        c_tps = res["candidate"][seq_len]["prefill_tok_per_s"]
        res["speedup"][seq_len] = round(c_tps / b_tps, 4) if b_tps else None
    save_json("phase_b_prefill.json", res)
    log(f"Phase B speedup: {json.dumps(res['speedup'])}")
    return res


# ---------------- Phase C: HTTP Serving ----------------

DUMMY_TOOLS = [{
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a workspace file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
}]


def stream_chat(base_url: str, payload: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    content = []
    reasoning = []
    chunks = 0
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            ds = line[6:]
            if ds == "[DONE]":
                break
            now = time.perf_counter()
            obj = json.loads(ds)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if not ch:
                continue
            delta = ch[0].get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
            tc = delta.get("tool_calls") or []
            if c or r or tc:
                if t_first is None:
                    t_first = now
                t_last = now
                chunks += 1
                if c:
                    content.append(c)
                if r:
                    reasoning.append(r)
    t_end = time.perf_counter()
    ctok = int(usage.get("completion_tokens") or chunks)
    ptok = int(usage.get("prompt_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    dec_s = (t_last - t_first) if (t_first and t_last and t_last > t_first) else 0.0
    tps = (ctok - 1) / dec_s if (ctok > 1 and dec_s > 0) else 0.0
    return {
        "prompt_tokens": ptok,
        "cached_tokens": cached,
        "completion_tokens": ctok,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "decode_tok_s": round(tps, 2),
        "total_s": round(t_end - t0, 3),
        "content": "".join(content),
        "reasoning_len": len("".join(reasoning)),
    }


def spec_delta(mb: dict[str, float], ma: dict[str, float]) -> dict[str, Any]:
    r = int(ma.get("ninfer_metal_spec_rounds_total", 0) - mb.get("ninfer_metal_spec_rounds_total", 0))
    p = int(ma.get("ninfer_metal_spec_proposal_tokens_total", 0) - mb.get("ninfer_metal_spec_proposal_tokens_total", 0))
    a = int(ma.get("ninfer_metal_spec_accepted_tokens_total", 0) - mb.get("ninfer_metal_spec_accepted_tokens_total", 0))
    return {
        "spec_rounds": r,
        "spec_proposed": p,
        "spec_accepted": a,
        "accept_rate": round(a / p, 4) if p > 0 else 0.0,
        "mean_k": round(p / r, 2) if r > 0 else 0.0,
    }


@lru_cache(maxsize=1)
def passkey_tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(MODEL_P3) / "tokenizer.json"))


def build_passkey_doc(target_tokens: int, seed_tag: str) -> tuple[str, list[tuple[str, str]]]:
    filler = (
        f"Archive {seed_tag}: regional cluster telemetry nominal, thermal margin steady, "
        "storage latency stable, zero packet drops across backbone links.\n"
    )
    def count(text: str) -> int:
        return len(passkey_tokenizer().encode(text, add_special_tokens=False).ids)

    # Reserve room for the chat template, the question and the requested output.
    budget = target_tokens - 160
    n_lines = budget // count(f"[row 000000] {filler}")
    for _ in range(4):
        doc, queries = passkey_rows(n_lines, seed_tag, filler)
        measured = count(doc)
        if 0 <= budget - measured <= 128:
            return doc, queries
        n_lines += (budget - measured) * n_lines // measured
    raise RuntimeError(f"Cannot size {seed_tag} archive: {measured} tokens, budget {budget}")


def passkey_rows(n_lines: int, seed_tag: str, filler: str) -> tuple[str, list[tuple[str, str]]]:
    hops = [
        (int(n_lines * 0.12), int(n_lines * 0.15),
         f"KEY-LINK-1 ({seed_tag}): Project ORION is assigned to Vault-Alpha-71.",
         f"KEY-VALUE-1 ({seed_tag}): Vault-Alpha-71 has secret passcode 849201.",
         "Using the archive above, follow the link for Project ORION to its Vault and reply with ONLY the 6-digit secret passcode.",
         "849201"),
        (int(n_lines * 0.49), int(n_lines * 0.52),
         f"KEY-LINK-2 ({seed_tag}): Project LYRA is assigned to Vault-Beta-39.",
         f"KEY-VALUE-2 ({seed_tag}): Vault-Beta-39 has secret passcode 537914.",
         "Using the archive above, follow the link for Project LYRA to its Vault and reply with ONLY the 6-digit secret passcode.",
         "537914"),
        (int(n_lines * 0.86), int(n_lines * 0.89),
         f"KEY-LINK-3 ({seed_tag}): Project VELA is assigned to Vault-Gamma-64.",
         f"KEY-VALUE-3 ({seed_tag}): Vault-Gamma-64 has secret passcode 206483.",
         "Using the archive above, follow the link for Project VELA to its Vault and reply with ONLY the 6-digit secret passcode.",
         "206483"),
    ]
    ins = {}
    for p1, p2, s1, s2, _, _ in hops:
        ins[p1] = s1 + "\n"
        ins[p2] = s2 + "\n"
    doc = "".join(ins.get(i, f"[row {i:06d}] {filler}") for i in range(n_lines))
    return doc, [(q, ans) for _, _, _, _, q, ans in hops]


def run_phase_c_serve() -> dict[str, Any]:
    log("=== Phase C: ninfer-metal-serve (auto->resident, B=1/B=2, 32K/128K warm TTFT, 128K/256K Passkey) ===")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(BUILD_CAND / "serve" / "ninfer-metal-serve"),
        "--no-default-config",
        "--provider", "inproc",
        "--model-dir", MODEL_P3,
        "--model-id", "qwen38-flash-next",
        "--metallib-dir", str(BUILD_CAND / "miv" / "metallib"),
        "--ple-residency", "auto",
        "--kv-dtype", "affine4_g128",
        "--kv-accel-mode", "off",
        "--rope-scaling-mode", "dynamic_yarn",
        "--max-concurrency", "2",
        "--max-context", "262144",
        "--spec-backend", "mtp",
        "--draft-tokens", "0",
        "--sampling-contract", "position_coupled_v1",
        "--rolling-prefix-cache", "on",
        "--prefix-cache-gb", "16",
        # Exercise the shipping spill/persistence defaults, but never the production cache.
        "--kvmem-disk-path", str(RES / "kvmem"),
        "--prefill-linear-mode", "w4a8",
        "--prefill-attention-mode", "sage2",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    env = {k: v for k, v in os.environ.items() if k not in ("MIV_API_KEY", "NINFER_METAL_CONFIG")}
    vm0 = read_vm_stat()
    log_path = RES / "serve_phase_c.log"
    peak_res_bytes = 0

    def sample_mem() -> dict[str, Any]:
        nonlocal peak_res_bytes
        h = http_get_json(f"{base_url}/health")
        m = http_get_json(f"{base_url}/v1/models")
        p = parse_prom(http_get_text(f"{base_url}/metrics"))
        h0 = (h.get("models") or [{}])[0]
        d0 = (m.get("data") or [{}])[0]
        rb = int(h0.get("resident_memory_bytes") or d0.get("resident_memory_bytes") or 0)
        peak_res_bytes = max(peak_res_bytes, rb)
        return {
            "resident_memory_bytes": rb,
            "ple_residency_effective": d0.get("ple_residency_effective", h0.get("ple_residency_effective")),
            "ple_resident_bytes": d0.get("ple_resident_bytes", h0.get("ple_resident_bytes")),
            "ple_rows_read": d0.get("ple_rows_read", h0.get("ple_rows_read")),
            "kvmem_written_bytes_total": int(p["ninfer_metal_kvmem_written_bytes_total"]),
            "kvmem_offloaded_bytes": int(p["ninfer_metal_kvmem_offloaded_bytes"]),
            "kv_evicted_pages_total": int(p["ninfer_metal_kv_evicted_pages_total"]),
            "prefix_restored_tokens_total": int(p.get("ninfer_metal_prefix_cache_restored_tokens_total", 0)),
            "prefix_hits_total": int(p.get("ninfer_metal_prefix_cache_hits_total", 0)),
            "prefix_partial_hits_total": int(p.get("ninfer_metal_prefix_cache_partial_hits_total", 0)),
        }

    with log_path.open("w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=lf, text=True)
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(f"serve exited early rc={proc.returncode}")
                try:
                    h = http_get_json(f"{base_url}/health", timeout=2.0)
                    if h.get("status") == "ok" and h.get("models"):
                        break
                except Exception:
                    pass
                time.sleep(1.0)
            else:
                raise TimeoutError("serve did not become ready")

            mem_boot = sample_mem()
            ple_eff = mem_boot["ple_residency_effective"]
            res_gb = mem_boot["resident_memory_bytes"] / 1e9
            log(f"Serve ready: ple={ple_eff}, resident_mem={res_gb:.2f}GB")
            mid = "qwen38-flash-next"
            out: dict[str, Any] = {"mem_boot": mem_boot, "b1_temp": {}, "b2": {}, "warm_ttft_32k": {}, "passkey": {}}

            # 1) B=1 4-way temperature routes (omit temperature!)
            b1_cases = [
                ("T0.2_direct_tools", {
                    "model": mid,
                    "messages": [{"role": "user", "content": "Write a complete C++20 thread-safe ring buffer class with push, pop, size, and usage comments."}],
                    "tools": DUMMY_TOOLS,
                    "max_tokens": 256,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                }),
                ("T0.4_thinking_tools", {
                    "model": mid,
                    "messages": [{"role": "user", "content": "Diagnose why sparse attention top-k block overlap drops in deep layers and outline a verification plan."}],
                    "tools": DUMMY_TOOLS,
                    "max_tokens": 256,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": True},
                }),
                ("T0.6_thinking_chat", {
                    "model": mid,
                    "messages": [{"role": "user", "content": "Explain clearly how Gated DeltaNet layers and sparse full-attention layers complement each other at 256K context."}],
                    "max_tokens": 256,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": True},
                }),
                ("T0.7_direct_chat", {
                    "model": mid,
                    "messages": [{"role": "user", "content": "Explain how a thread-safe bounded queue works and give a complete implementation example."}],
                    "max_tokens": 256,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                }),
            ]
            for name, payload in b1_cases:
                mb = parse_prom(http_get_text(f"{base_url}/metrics"))
                r = stream_chat(base_url, payload)
                ma = parse_prom(http_get_text(f"{base_url}/metrics"))
                sd = spec_delta(mb, ma)
                out["b1_temp"][name] = {
                    **{k: r[k] for k in ("completion_tokens", "ttft_ms", "decode_tok_s", "reasoning_len")},
                    "spec": sd,
                }
                log(f"  B=1 {name}: {r['decode_tok_s']} tok/s, accept={sd['accept_rate']*100:.1f}%, mean_k={sd['mean_k']}")

            # 2) B=2 homogeneous dual-MTP
            homo_p = [
                {
                    "model": mid,
                    "messages": [{"role": "user", "content": f"Write a complete Python async LRU cache implementation (version {i}) with TTL and stats."}],
                    "tools": DUMMY_TOOLS,
                    "max_tokens": 256,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                for i in (1, 2)
            ]
            mb = parse_prom(http_get_text(f"{base_url}/metrics"))
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                hr = list(ex.map(lambda p: stream_chat(base_url, p), homo_p))
            wall = time.perf_counter() - t0
            ma = parse_prom(http_get_text(f"{base_url}/metrics"))
            tot = sum(x["completion_tokens"] for x in hr)
            out["b2"]["homogeneous"] = {
                "wall_s": round(wall, 3),
                "total_tokens": tot,
                "aggregate_tok_s": round(tot / wall, 2),
                "per_slot_decode_tok_s": [x["decode_tok_s"] for x in hr],
                "spec": spec_delta(mb, ma),
            }
            agg_h = out["b2"]["homogeneous"]["aggregate_tok_s"]
            slots_h = out["b2"]["homogeneous"]["per_slot_decode_tok_s"]
            log(f"  B=2 homo: agg={agg_h} tok/s, slots={slots_h}")

            # 3) B=2 heterogeneous (Slot 0 main agent MTP + Slot 1 StructuredClassifier non-spec T=1)
            s0_p = {
                "model": mid,
                "messages": [{"role": "user", "content": "Implement a complete C++20 B-tree insertion algorithm with node splitting and clear comments."}],
                "tools": DUMMY_TOOLS,
                "max_tokens": 256,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False},
            }
            s1_p = {
                "model": mid,
                "messages": [
                    {"role": "system", "content": "Summarize the action in a JSON object with a summary and six observations."},
                    {"role": "user", "content": "Action: run ninja build and ctest for qwen4 sparse attention verification on local workspace."},
                ],
                "max_tokens": 128,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            mb = parse_prom(http_get_text(f"{base_url}/metrics"))
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f0 = ex.submit(stream_chat, base_url, s0_p)
                time.sleep(0.05)
                f1 = ex.submit(stream_chat, base_url, s1_p)
                r0, r1 = f0.result(), f1.result()
            wall = time.perf_counter() - t0
            ma = parse_prom(http_get_text(f"{base_url}/metrics"))
            tot = r0["completion_tokens"] + r1["completion_tokens"]
            out["b2"]["heterogeneous_http"] = {
                "wall_s": round(wall, 3),
                "total_tokens": tot,
                "aggregate_tok_s": round(tot / wall, 2),
                "slot0_mtp_tok_s": r0["decode_tok_s"],
                "slot1_aux_tok_s": r1["decode_tok_s"],
                "packed_mtp_classifier_calls": int(ma["ninfer_metal_packed_mtp_classifier_calls_total"] - mb["ninfer_metal_packed_mtp_classifier_calls_total"]),
                "slot0_tokens": r0["completion_tokens"],
                "slot1_tokens": r1["completion_tokens"],
                "spec": spec_delta(mb, ma),
            }
            agg_het = out["b2"]["heterogeneous_http"]["aggregate_tok_s"]
            log(f"  B=2 het (HTTP): agg={agg_het} tok/s (s0={r0['decode_tok_s']}, s1={r1['decode_tok_s']})")

            # 4) 32K warm SharedPinned prefix-cache TTFT
            doc32, _ = build_passkey_doc(32768, "WARM32K")
            sys32 = {"role": "system", "content": f"Context archive:\n\n{doc32}"}
            mb = parse_prom(http_get_text(f"{base_url}/metrics"))
            r_cold32 = stream_chat(base_url, {
                "model": mid,
                "messages": [sys32, {"role": "user", "content": "Acknowledge with OK."}],
                "max_tokens": 8, "temperature": 0.0, "stream": True,
                "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
            })
            r_warm32 = stream_chat(base_url, {
                "model": mid,
                "messages": [sys32, {"role": "user", "content": "What is the passcode for Project ORION? Digits only."}],
                "max_tokens": 16, "temperature": 0.0, "stream": True,
                "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
            })
            ma = parse_prom(http_get_text(f"{base_url}/metrics"))
            out["warm_ttft_32k"] = {
                "cold_prompt_tokens": r_cold32["prompt_tokens"],
                "cold_ttft_ms": r_cold32["ttft_ms"],
                "warm_prompt_tokens": r_warm32["prompt_tokens"],
                "warm_cached_tokens": r_warm32["cached_tokens"],
                "warm_ttft_ms": r_warm32["ttft_ms"],
                "warm_reply": r_warm32["content"].strip(),
                "prefix_restored_delta": int(
                    ma.get("ninfer_metal_prefix_cache_restored_tokens_total", 0)
                    - mb.get("ninfer_metal_prefix_cache_restored_tokens_total", 0)
                ),
            }
            log(f"  32K TTFT: cold={r_cold32['ttft_ms']}ms -> warm={r_warm32['ttft_ms']}ms (cached={r_warm32['cached_tokens']}/{r_warm32['prompt_tokens']})")
            sample_mem()

            # 5) 128K & 256K 3-hop Passkey + warm SharedPinned TTFT
            for label, target in (("128k", 131072), ("256k", 262144)):
                doc, queries = build_passkey_doc(target, label.upper())
                sys_m = {"role": "system", "content": f"Read the archive carefully.\n\n{doc}"}
                trials = []
                hits = 0
                mb = parse_prom(http_get_text(f"{base_url}/metrics"))
                for idx, (q, expected) in enumerate(queries):
                    r = stream_chat(base_url, {
                        "model": mid,
                        "messages": [sys_m, {"role": "user", "content": q}],
                        "max_tokens": 24, "temperature": 0.0, "stream": True,
                        "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
                    }, timeout=1800.0)
                    ok = r["content"].strip() == expected
                    if ok:
                        hits += 1
                    trials.append({
                        "hop": idx + 1,
                        "prompt_tokens": r["prompt_tokens"],
                        "cached_tokens": r["cached_tokens"],
                        "ttft_ms": r["ttft_ms"],
                        "expected": expected,
                        "reply": r["content"].strip(),
                        "exact_match": ok,
                    })
                    rep_str = r["content"].strip()
                    log(f"  Passkey {label} hop {idx+1}: ptok={r['prompt_tokens']}, cached={r['cached_tokens']}, ttft={r['ttft_ms']}ms, reply={rep_str!r} (ok={ok})")
                    sample_mem()
                ma = parse_prom(http_get_text(f"{base_url}/metrics"))
                out["passkey"][label] = {
                    "exact_recall": f"{hits}/{len(queries)}",
                    "passed": hits == len(queries),
                    "cold_ttft_ms": trials[0]["ttft_ms"],
                    "warm_ttft_ms": [t["ttft_ms"] for t in trials[1:]],
                    "prefix_restored_delta": int(
                        ma.get("ninfer_metal_prefix_cache_restored_tokens_total", 0)
                        - mb.get("ninfer_metal_prefix_cache_restored_tokens_total", 0)
                    ),
                    "trials": trials,
                }

            mem_end = sample_mem()
            vm1 = read_vm_stat()
            vmd = vm_delta(vm0, vm1)
            out["memory_safety"] = {
                "boot": mem_boot,
                "end": mem_end,
                "peak_resident_memory_bytes": peak_res_bytes,
                "vm_delta": vmd,
                "zero_swap_pageout_pass": (vmd["pageouts"] == 0 and vmd["swapouts"] == 0),
                "zero_kvmem_write_pass": (
                    mem_end["kvmem_written_bytes_total"] == 0
                    and mem_end["kvmem_offloaded_bytes"] == 0
                    and mem_end["kv_evicted_pages_total"] == 0
                ),
            }
            save_json("phase_c_serve.json", out)
            return out
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


# ---------------- Phase D: Engine-Internal Telemetry via mseries_backendd ----------------

class UdsClient:
    def __init__(self, sock_path: str):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.settimeout(180.0)
        self.s.connect(sock_path)
        self.f = self.s.makefile("rwb", buffering=0)
        self.rid = 0

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.rid += 1
        msg = json.dumps({"id": self.rid, "method": method, "params": params or {}}) + "\n"
        self.f.write(msg.encode("utf-8"))
        line = self.f.readline()
        if not line:
            raise RuntimeError(f"EOF on UDS {method}")
        resp = json.loads(line.decode("utf-8"))
        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            raise RuntimeError(f"RPC {method} error: {err}")
        return resp["result"]

    def close(self) -> None:
        self.f.close()
        self.s.close()


def run_uds_requests(cli: UdsClient, reqs: list[dict[str, Any]]) -> tuple[dict[int, list[int]], float]:
    t0 = time.perf_counter()
    ids = []
    for r in reqs:
        res = cli.call("submit", r)
        ids.append(int(res["request_id"]))
    tokens: dict[int, list[int]] = {i: [] for i in ids}
    done: set[int] = set()
    while len(done) < len(ids):
        if time.perf_counter() - t0 > 180.0:
            raise TimeoutError(f"UDS requests did not complete: {sorted(done)}/{ids}")
        ev = cli.call("poll", {"max_wait_us": 50000})["events"]
        for e in ev:
            rid = int(e["request_id"])
            if rid not in tokens:
                continue
            k = e.get("kind")
            if k == "tokens":
                tokens[rid].extend(e.get("tokens", []))
            elif k in ("finished", "failed", "aborted"):
                if k != "finished":
                    raise RuntimeError(f"Request {rid} ended with {k}: {e}")
                done.add(rid)
    return tokens, time.perf_counter() - t0


def stats_diff(s0: dict[str, Any], s1: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "emitted_tokens", "batch_submissions", "batched_ar_steps", "batched_verify_rounds",
        "packed_batch_calls", "packed_mixed_batch_calls", "packed_mixed_batch_tokens", "packed_mtp_classifier_calls",
        "spec_rounds", "spec_proposal_tokens", "spec_accepted_tokens",
    ]
    out: dict[str, Any] = {k: int(s1.get(k, 0)) - int(s0.get(k, 0)) for k in keys}
    for ak in ("spec_accept_hist", "spec_cost_depth_rounds"):
        a0 = s0.get(ak) or [0] * 8
        a1 = s1.get(ak) or [0] * 8
        out[ak] = [int(a1[i]) - int(a0[i]) for i in range(min(len(a0), len(a1)))]
    out["accept_rate"] = round(out["spec_accepted_tokens"] / out["spec_proposal_tokens"], 4) if out["spec_proposal_tokens"] > 0 else 0.0
    out["ple_residency_effective"] = s1.get("ple_residency_effective")
    out["ple_resident_bytes"] = s1.get("ple_resident_bytes")
    out["ple_rows_read_delta"] = int(s1.get("ple_rows_read", 0)) - int(s0.get("ple_rows_read", 0))
    return out


def run_phase_d_uds() -> dict[str, Any]:
    log("=== Phase D: mseries_backendd UDS telemetry (depth_rounds, packed_mixed_batch_calls, resident & mmap) ===")
    # A fixed seed selects verify-parity T=1 and intentionally disables packed decode.
    p_base = [760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369, 763, 345, 13, 198] * 4
    p_alt = [760, 6511, 314, 14898, 369, 21047, 13, 561, 6511, 314, 17163, 369, 23327, 13, 198, 760] * 4
    results: dict[str, Any] = {}

    for ple_mode in ("auto", "mmap"):
        sock_path = f"/tmp/qwen4_stage2_{ple_mode}_{os.getpid()}.sock"
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        dlog = RES / f"backendd_{ple_mode}.log"
        with dlog.open("w") as lf:
            proc = subprocess.Popen(
                [str(BUILD_CAND / "miv" / "mseries_backendd"), "--socket", sock_path],
                stdout=lf, stderr=lf, text=True,
            )
            try:
                for _ in range(50):
                    if os.path.exists(sock_path):
                        break
                    time.sleep(0.1)
                cli = UdsClient(sock_path)
                try:
                    log(f"Loading mseries_backendd ple_residency={ple_mode}...")
                    cli.call("load", {
                        "artifact_path": str(Path(MODEL_P3) / "model.miv"),
                        "model_dir": MODEL_P3,
                        "kernel_directory": str(BUILD_CAND / "miv" / "metallib"),
                        "max_concurrency": 2,
                        "max_context": 32768,
                        "kv_dtype": "affine4_g128",
                        "kv_accel_mode": "off",
                        "kvmem_disk_gb": 0,
                        "ple_residency": ple_mode,
                        "speculative_backend": "mtp",
                        "draft_tokens": 0,
                        "sampling_contract": "position_coupled_v1",
                    })
                    mode_res: dict[str, Any] = {}

                    if ple_mode == "auto":
                        for tlabel, temp in (("T0.2", 0.2), ("T0.4", 0.4), ("T0.6", 0.6), ("T0.7", 0.7)):
                            s0 = cli.call("stats")
                            toks, wall = run_uds_requests(cli, [{
                                "prompt_tokens": p_base,
                                "max_new_tokens": 128,
                                "sampling": {"temperature": temp, "top_k": 64},
                            }])
                            s1 = cli.call("stats")
                            diff = stats_diff(s0, s1)
                            n_tok = sum(len(v) for v in toks.values())
                            diff["tokens"] = n_tok
                            diff["wall_s"] = round(wall, 3)
                            diff["tok_s"] = round(n_tok / wall, 2)
                            mode_res[f"b1_{tlabel}"] = diff
                            log(f"  UDS {ple_mode} B=1 {tlabel}: {diff['tok_s']} tok/s, depth_rounds={diff['spec_cost_depth_rounds'][:6]}, accept={diff['accept_rate']*100:.1f}%")

                    s0 = cli.call("stats")
                    toks, wall = run_uds_requests(cli, [
                        {"prompt_tokens": p_base, "max_new_tokens": 128, "sampling": {"temperature": 0.2, "top_k": 64}},
                        {"prompt_tokens": p_alt, "max_new_tokens": 128, "sampling": {"temperature": 0.2, "top_k": 64}},
                    ])
                    s1 = cli.call("stats")
                    diff = stats_diff(s0, s1)
                    n_tok = sum(len(v) for v in toks.values())
                    diff["tokens"] = n_tok
                    diff["wall_s"] = round(wall, 3)
                    diff["aggregate_tok_s"] = round(n_tok / wall, 2)
                    mode_res["b2_homogeneous"] = diff
                    log(f"  UDS {ple_mode} B=2 homo: agg={diff['aggregate_tok_s']} tok/s, packed={diff['packed_batch_calls']}, verify_rounds={diff['batched_verify_rounds']}")

                    s0 = cli.call("stats")
                    toks, wall = run_uds_requests(cli, [
                        {"prompt_tokens": p_base, "max_new_tokens": 128, "sampling": {"temperature": 0.2, "top_k": 64}},
                        {"prompt_tokens": p_alt, "max_new_tokens": 128, "stream_role": 1, "sampling": {"temperature": 0.0, "top_k": 64}},
                    ])
                    s1 = cli.call("stats")
                    diff = stats_diff(s0, s1)
                    n_tok = sum(len(v) for v in toks.values())
                    diff["tokens"] = n_tok
                    diff["wall_s"] = round(wall, 3)
                    diff["aggregate_tok_s"] = round(n_tok / wall, 2)
                    packs = diff["packed_batch_calls"]
                    diff["mixed_batch_hit_rate"] = round(diff["packed_mtp_classifier_calls"] / packs, 4) if packs else 0.0
                    mode_res["b2_heterogeneous"] = diff
                    log(f"  UDS {ple_mode} B=2 het: agg={diff['aggregate_tok_s']} tok/s, MTP+classifier={diff['packed_mtp_classifier_calls']}/{diff['packed_batch_calls']} ({diff['mixed_batch_hit_rate']*100:.1f}%)")

                    results[ple_mode] = mode_res
                finally:
                    cli.close()
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                if os.path.exists(sock_path):
                    os.unlink(sock_path)
    save_json("phase_d_uds.json", results)
    return results


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Qwen3.8-Flash-Next M5 Ultra Sol Acceptance Suite")
    ap.add_argument(
        "--phases",
        default="a,b,c,d",
        help="Comma-separated phases to run (subset of a,b,c,d; default: a,b,c,d)",
    )
    ap.add_argument(
        "--no-pause-prod",
        action="store_true",
        help="Skip pausing/restoring :8080 (only for light single-slot checks when UMA fits)",
    )
    args = ap.parse_args()
    wanted = {p.strip().lower() for p in args.phases.split(",") if p.strip()}

    vm_all_0 = read_vm_stat()
    summary: dict[str, Any] = {"phases_requested": sorted(wanted)}
    pause_attempted = False

    def mark_pause_attempt() -> None:
        nonlocal pause_attempted
        pause_attempted = True

    try:
        if not args.no_pause_prod:
            summary["prod_snapshot"] = snapshot_and_pause_prod(mark_pause_attempt)["health"]
        if "a" in wanted:
            summary["phase_a_qsa"] = run_phase_a_qsa()
        if "b" in wanted:
            summary["phase_b_prefill"] = run_phase_b_prefill()
        if "c" in wanted:
            summary["phase_c_serve"] = run_phase_c_serve()
        if "d" in wanted:
            summary["phase_d_uds"] = run_phase_d_uds()
    except BaseException as e:
        summary["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        raise
    finally:
        try:
            summary["total_vm_delta"] = vm_delta(vm_all_0, read_vm_stat())
        finally:
            try:
                if pause_attempted:
                    summary["prod_restored"] = restore_prod()
            except Exception as e:
                summary["restore_error"] = f"{type(e).__name__}: {e}"
                raise
            finally:
                save_json("stage2_full_summary.json", summary)
                log("Saved stage2_full_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
