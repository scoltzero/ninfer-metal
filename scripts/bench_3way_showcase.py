#!/usr/bin/env python3
"""Unified 3-Way Apple M5 Ultra Benchmark Harness (oMLX vs Splash vs ninfer-metal miv).

Measures any local OpenAI/Anthropic-compatible server on 127.0.0.1:<port> with
identical client-side monotonic SSE timing, identical official tokenizer.json
token counting, coherent technical text corpus, and XNU proc_pid_rusage
phys_footprint memory tracking across the entire server process tree.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from datetime import datetime, timezone
import http.client
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
import uuid
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from bench_m5ultra_prefill_matrix import (  # noqa: E402
    deterministic_passkey,
    generate_deterministic_corpus_text,
)

# ---------------------------------------------------------------------------
# macOS XNU proc_pid_rusage (RUSAGE_INFO_V4) exact phys_footprint sampler
# ---------------------------------------------------------------------------

RUSAGE_INFO_V4 = 4


class _RusageInfoV4(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


_LIBSYSTEM = None
try:
    _LIBSYSTEM = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    _LIBSYSTEM.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    _LIBSYSTEM.proc_pid_rusage.restype = ctypes.c_int
except Exception:
    _LIBSYSTEM = None


def _pid_tree(root_pid: int) -> list[int]:
    pids = [root_pid]
    seen = {root_pid}
    queue = [root_pid]
    while queue:
        cur = queue.pop(0)
        try:
            out = subprocess.check_output(["pgrep", "-P", str(cur)], text=True, stderr=subprocess.DEVNULL)
            for tok in out.split():
                cp = int(tok)
                if cp not in seen:
                    seen.add(cp)
                    pids.append(cp)
                    queue.append(cp)
        except Exception:
            pass
    return pids


def sample_tree_phys_footprint_bytes(root_pid: int | None) -> int | None:
    if not root_pid or _LIBSYSTEM is None:
        return None
    total = 0
    ok = False
    for pid in _pid_tree(root_pid):
        info = _RusageInfoV4()
        if _LIBSYSTEM.proc_pid_rusage(pid, RUSAGE_INFO_V4, ctypes.byref(info)) == 0:
            total += int(info.ri_phys_footprint)
            ok = True
    return total if ok else None


class UmaMonitor:
    def __init__(self, pid: int | None, interval_s: float = 0.1) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self.peak_bytes = 0
        self.global_peak_bytes = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.pid:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def reset_window(self) -> None:
        cur = sample_tree_phys_footprint_bytes(self.pid) or 0
        with self._lock:
            self.peak_bytes = cur
            self.global_peak_bytes = max(self.global_peak_bytes, cur)

    def window_peak_gib(self) -> float | None:
        if not self.pid:
            return None
        cur = sample_tree_phys_footprint_bytes(self.pid) or 0
        with self._lock:
            self.peak_bytes = max(self.peak_bytes, cur)
            self.global_peak_bytes = max(self.global_peak_bytes, self.peak_bytes)
            return round(self.peak_bytes / (1024**3), 2) if self.peak_bytes > 0 else None

    def global_peak_gib(self) -> float | None:
        if not self.pid:
            return None
        with self._lock:
            return round(self.global_peak_bytes / (1024**3), 2) if self.global_peak_bytes > 0 else None

    def _loop(self) -> None:
        while not self._stop.is_set():
            val = sample_tree_phys_footprint_bytes(self.pid)
            if val is not None:
                with self._lock:
                    if val > self.peak_bytes:
                        self.peak_bytes = val
                    if val > self.global_peak_bytes:
                        self.global_peak_bytes = val
            self._stop.wait(self.interval_s)


# ---------------------------------------------------------------------------
# Tokenizer wrapper (official tokenizer.json, consistent across all 3 engines)
# ---------------------------------------------------------------------------

class TokenHelper:
    def __init__(self, tokenizer_dir: Path | None) -> None:
        self._tok = None
        if tokenizer_dir is not None:
            tj = tokenizer_dir / "tokenizer.json"
            if tj.is_file():
                try:
                    from tokenizers import Tokenizer  # type: ignore

                    self._tok = Tokenizer.from_file(str(tj))
                except Exception as exc:
                    print(f"[warn] tokenizers unavailable ({exc}); using char heuristic", file=sys.stderr)

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tok is not None:
            return len(self._tok.encode(text, add_special_tokens=False).ids)
        return max(1, int(round(len(text) / 3.2)))

    def slice_tokens(self, text: str, n_tokens: int) -> str:
        if self._tok is not None:
            ids = self._tok.encode(text, add_special_tokens=False).ids
            if len(ids) <= n_tokens:
                return text
            return self._tok.decode(ids[:n_tokens], skip_special_tokens=False)
        target_chars = int(n_tokens * 3.15)
        return text[:target_chars]


# ---------------------------------------------------------------------------
# Stats & SSE streaming client (OpenAI + Anthropic unified timing)
# ---------------------------------------------------------------------------

def _median(vals: list[float]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    return round(statistics.median(clean), 2) if clean else None


def _mean(vals: list[float]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    return round(statistics.mean(clean), 2) if clean else None


def _percentile(vals: list[float], pct: float) -> float | None:
    clean = sorted(v for v in vals if v is not None and math.isfinite(v))
    if not clean:
        return None
    idx = max(0, min(len(clean) - 1, math.ceil(pct * len(clean)) - 1))
    return round(clean[idx], 2)


def detect_model_id(base_url: str) -> str:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode("utf-8"))
    items = data.get("data") or []
    if not items:
        raise RuntimeError(f"No models listed at {base_url}/v1/models")
    return str(items[0]["id"])


_YIELD_FOR_MIV = False
_MIV_WATCH_RE = re.compile(
    r"(?:^|/)(?:ninfer-metal-serve|m5rt_runner|mseries_backendd|omlx_m5_[^/\s]+|ctest|cmake|ninja)(?:\s|$)"
)


def wait_if_miv_busy() -> None:
    """Yield cleanly whenever a miv core-fix build/test/serve process is active."""
    if not _YIELD_FOR_MIV:
        return
    announced = False
    while True:
        busy = []
        try:
            out = subprocess.check_output(["ps", "-axo", "pid=,comm=,args="], text=True, stderr=subprocess.DEVNULL)
            for line in out.splitlines():
                if _MIV_WATCH_RE.search(line) and "bench_3way_showcase.py" not in line:
                    busy.append(line.strip()[:120])
        except Exception:
            break
        if not busy:
            if announced:
                print("[yield] miv core process finished; cooling 10s before resuming benchmark...", flush=True)
                time.sleep(10.0)
            return
        if not announced:
            print(f"[yield] miv core-fix process detected ({busy[0]}); pausing benchmark requests until clear...", flush=True)
            announced = True
        time.sleep(5.0)


def _parse_dsml_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse DeepSeek-V4.1 DSML tool invocation blocks if OpenAI tool_calls was empty."""
    if not text or "DSML" not in text:
        return []
    calls_pat = re.compile(
        r"<[｜|]DSML[｜|]\s*(?:function_)?calls>([\s\S]*?)</[｜|]DSML[｜|]\s*(?:function_)?calls>"
    )
    invoke_pat = re.compile(
        r'<[｜|]DSML[｜|]\s*invoke\s+name="([^"]+)">([\s\S]*?)</[｜|]DSML[｜|]\s*invoke>'
    )
    param_pat = re.compile(
        r'<[｜|]DSML[｜|]\s*parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?>([\s\S]*?)</[｜|]DSML[｜|]\s*parameter>'
    )
    results: list[dict[str, Any]] = []
    idx = 0
    for c_match in calls_pat.finditer(text):
        block = c_match.group(1)
        for inv in invoke_pat.finditer(block):
            name = inv.group(1).strip()
            body = inv.group(2)
            args_dict: dict[str, Any] = {}
            valid_json = True
            for pm in param_pat.finditer(body):
                pname = pm.group(1).strip()
                is_str = pm.group(2)
                raw_val = pm.group(3)
                if is_str == "true":
                    args_dict[pname] = raw_val
                elif is_str == "false":
                    try:
                        args_dict[pname] = json.loads(raw_val.strip())
                    except Exception:
                        args_dict[pname] = raw_val
                        valid_json = False
                else:
                    sval = raw_val.strip()
                    try:
                        args_dict[pname] = json.loads(sval)
                    except Exception:
                        args_dict[pname] = raw_val
            results.append({
                "id": f"dsml_call_{idx}",
                "name": name,
                "input_str": json.dumps(args_dict, ensure_ascii=False),
                "parsed_input": args_dict,
                "valid_json": valid_json,
            })
            idx += 1
    return results


def _read_miv_spec_counters(base_url: str) -> tuple[float, float] | None:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=3.0) as r:
            body = r.read().decode("utf-8", errors="replace")
        acc = None
        prop = None
        for line in body.splitlines():
            if line.startswith("ninfer_metal_spec_accepted_tokens_total "):
                acc = float(line.split()[1])
            elif line.startswith("ninfer_metal_spec_proposal_tokens_total "):
                prop = float(line.split()[1])
        if acc is not None and prop is not None:
            return (acc, prop)
    except Exception:
        pass
    return None


def _parse_omlx_log_accept_rate(log_path: Path | None, start_off: int) -> float | None:
    if not log_path or not log_path.is_file():
        return None
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            f.seek(start_off)
            chunk = f.read()
        matches = list(re.finditer(r"accept(?:ed)?[:=\s]+(\d+)\s*/\s*(\d+)", chunk, flags=re.IGNORECASE))
        if matches:
            tot_a = sum(int(m.group(1)) for m in matches)
            tot_p = sum(int(m.group(2)) for m in matches)
            if tot_p > 0:
                return round(tot_a / tot_p, 4)
        rm = list(re.finditer(r"accept(?:ance)?[_\s-]*rate[:=\s]+([\d.]+)%?", chunk, flags=re.IGNORECASE))
        if rm:
            v = float(rm[-1].group(1))
            return round(v / 100.0 if v > 1.0 else v, 4)
    except Exception:
        pass
    return None


def stream_request(
    base_url: str,
    protocol: str,
    model_id: str,
    messages: list[dict[str, Any]],
    *,
    system: Any = None,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    max_tokens: int = 256,
    thinking: bool = False,
    thinking_budget: int = 1400,
    engine: str = "miv",
    model_key: str = "",
    tok: TokenHelper | None = None,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    wait_if_miv_busy()
    u = urlsplit(base_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme == "https" else 80)

    if protocol == "anthropic":
        path = "/v1/messages"
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if system is not None:
            payload["system"] = system
        if tools:
            payload["tools"] = tools
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k
        if thinking:
            budget = max(1024, min(thinking_budget, max(1024, max_tokens - 256)))
            payload["max_tokens"] = max(max_tokens, budget + 256)
            payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
        else:
            payload["thinking"] = {"type": "disabled"}
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "anthropic-version": "2023-06-01",
            "x-api-key": "bench-key",
        }
    else:
        path = "/v1/chat/completions"
        oa_msgs: list[dict[str, Any]] = []
        if system is not None:
            if isinstance(system, list):
                sys_txt = "\n".join(b.get("text", "") for b in system if isinstance(b, dict))
            else:
                sys_txt = str(system)
            oa_msgs.append({"role": "system", "content": sys_txt})
        oa_msgs.extend(messages)
        payload = {
            "model": model_id,
            "messages": oa_msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k
        # Explicit thinking toggle compatible with oMLX / Splash / SMG / DeepSeek-V4.1 OpenAI endpoint.
        if model_key == "dsv41-flash-1214":
            payload["chat_template_kwargs"] = {
                "enable_thinking": bool(thinking),
                "thinking": bool(thinking),
                "thinking_mode": "thinking" if thinking else "chat",
            }
            payload["reasoning_effort"] = "high" if thinking else "none"
            if engine == "miv":
                payload["enable_thinking"] = bool(thinking)
        elif model_key == "muse-glimmer-1.5-30b":
            payload["reasoning_effort"] = "high" if thinking else "low"
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
            if engine == "miv":
                payload["enable_thinking"] = bool(thinking)
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": "Bearer bench-key",
        }

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    t_start = time.monotonic()
    t_first: float | None = None
    t_last: float | None = None
    chunk_times: list[float] = []

    think_parts: list[str] = []
    answer_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    think_t_first: float | None = None
    think_t_last: float | None = None
    ans_t_first: float | None = None
    ans_t_last: float | None = None

    usage: dict[str, Any] = {}
    in_inline_think = False
    http_status = 0
    error_text = ""

    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        http_status = resp.status
        if http_status != 200:
            error_text = resp.read().decode("utf-8", errors="replace")[:600]
            return {
                "ok": False,
                "http_status": http_status,
                "error": error_text,
                "wall_s": round(time.monotonic() - t_start, 3),
            }

        cur_block_idx = -1
        cur_block_type = ""
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            now = time.monotonic()
            got_think = ""
            got_ans = ""

            if protocol == "anthropic":
                etype = ev.get("type", "")
                if etype == "message_start":
                    uobj = (ev.get("message") or {}).get("usage") or {}
                    usage.update(uobj)
                elif etype == "message_delta":
                    uobj = ev.get("usage") or {}
                    usage.update(uobj)
                elif etype == "content_block_start":
                    cur_block_idx = int(ev.get("index", cur_block_idx + 1))
                    cb = ev.get("content_block") or {}
                    cur_block_type = cb.get("type", "")
                    if cur_block_type == "tool_use":
                        tool_calls_acc[cur_block_idx] = {
                            "id": cb.get("id", f"toolu_{cur_block_idx}"),
                            "name": cb.get("name", ""),
                            "input_str": "",
                        }
                elif etype == "content_block_delta":
                    delta = ev.get("delta") or {}
                    dtype = delta.get("type", "")
                    if dtype == "thinking_delta":
                        got_think = delta.get("thinking", "")
                    elif dtype == "text_delta":
                        got_ans = delta.get("text", "")
                    elif dtype == "input_json_delta":
                        part = delta.get("partial_json", "")
                        got_ans = part
                        idx = int(ev.get("index", cur_block_idx))
                        if idx in tool_calls_acc:
                            tool_calls_acc[idx]["input_str"] += part
                elif etype == "error":
                    error_text = json.dumps(ev, ensure_ascii=False)[:400]
            else:
                if ev.get("usage"):
                    usage.update(ev["usage"])
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    ct = delta.get("content") or ""
                    if rc:
                        got_think += rc
                    if ct:
                        # Handle inline <think>...</think> fallback if server didn't split reasoning_content
                        if "<think>" in ct:
                            in_inline_think = True
                            before, _, after = ct.partition("<think>")
                            if before:
                                got_ans += before
                            ct = after
                        if in_inline_think:
                            if "</think>" in ct:
                                tpart, _, apart = ct.partition("</think>")
                                got_think += tpart
                                in_inline_think = False
                                got_ans += apart
                            else:
                                got_think += ct
                        else:
                            got_ans += ct
                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        slot = tool_calls_acc.setdefault(idx, {"id": tc.get("id") or f"call_{idx}", "name": "", "input_str": ""})
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["input_str"] += fn["arguments"]
                            got_ans += fn["arguments"]

            if got_think or got_ans:
                if t_first is None:
                    t_first = now
                t_last = now
                chunk_times.append(now)
                if got_think:
                    think_parts.append(got_think)
                    if think_t_first is None:
                        think_t_first = now
                    think_t_last = now
                if got_ans:
                    answer_parts.append(got_ans)
                    if ans_t_first is None:
                        ans_t_first = now
                    ans_t_last = now
    except Exception as exc:
        return {
            "ok": False,
            "http_status": http_status,
            "error": f"{type(exc).__name__}: {exc}",
            "wall_s": round(time.monotonic() - t_start, 3),
        }
    finally:
        conn.close()

    t_end = time.monotonic()
    think_text = "".join(think_parts)
    answer_text = "".join(answer_parts)
    think_toks = tok.count(think_text) if tok else max(0, len(think_text) // 3)
    ans_toks = tok.count(answer_text) if tok else max(0, len(answer_text) // 3)

    usage_in = usage.get("input_tokens") or usage.get("prompt_tokens") or 0
    cache_read = (
        usage.get("cache_read_input_tokens")
        or ((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        or 0
    )
    usage_out = usage.get("output_tokens") or usage.get("completion_tokens") or 0
    # Prefer local official tokenizer count when output text is non-empty for strict cross-engine fairness;
    # fall back to API usage_out if text is empty.
    has_exact_tok = (tok is not None and tok._tok is not None)
    local_out = think_toks + ans_toks
    if has_exact_tok and local_out > 0:
        out_toks = local_out
    elif int(usage_out) > 0:
        out_toks = int(usage_out)
    else:
        out_toks = local_out

    ttft_ms = round((t_first - t_start) * 1000.0, 2) if t_first is not None else None
    gen_s = (t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else None
    decode_tps = round(max(1, out_toks - 1) / gen_s, 2) if (gen_s and out_toks >= 2) else None

    think_s = (think_t_last - think_t_first) if (think_t_first and think_t_last and think_t_last > think_t_first) else None
    ans_s = (ans_t_last - ans_t_first) if (ans_t_first and ans_t_last and ans_t_last > ans_t_first) else None
    think_tps = round(max(1, think_toks - 1) / think_s, 2) if (think_s and think_toks >= 8) else None
    ans_tps = round(max(1, ans_toks - 1) / ans_s, 2) if (ans_s and ans_toks >= 8) else None

    gaps_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    max_gap_ms = round(max(gaps_ms), 2) if gaps_ms else None
    tpot_p95_ms = _percentile(gaps_ms, 0.95)

    parsed_tools = []
    for idx in sorted(tool_calls_acc):
        tc = tool_calls_acc[idx]
        parsed_input = None
        valid_json = False
        try:
            parsed_input = json.loads(tc["input_str"]) if tc["input_str"].strip() else {}
            valid_json = isinstance(parsed_input, dict)
        except Exception:
            valid_json = False
        parsed_tools.append({
            "id": tc["id"],
            "name": tc["name"],
            "input_str": tc["input_str"],
            "parsed_input": parsed_input,
            "valid_json": valid_json,
        })
    if not parsed_tools and model_key == "dsv41-flash-1214":
        parsed_tools = _parse_dsml_tool_calls(answer_text)

    return {
        "ok": error_text == "" and t_first is not None,
        "http_status": http_status,
        "error": error_text,
        "t_start": t_start,
        "t_first": t_first,
        "t_last": t_last,
        "wall_s": round(t_end - t_start, 3),
        "ttft_ms": ttft_ms,
        "decode_tps": decode_tps,
        "think_tps": think_tps,
        "answer_tps": ans_tps,
        "think_tokens": think_toks,
        "answer_tokens": ans_toks,
        "out_tokens": out_toks,
        "usage_in_tokens": int(usage_in),
        "usage_out_tokens": int(usage_out),
        "cache_read_tokens": int(cache_read),
        "max_gap_ms": max_gap_ms,
        "tpot_p95_ms": tpot_p95_ms,
        "answer_text": answer_text,
        "think_text": think_text,
        "tool_calls": parsed_tools,
    }


# ---------------------------------------------------------------------------
# Fixed benchmark workloads (W1, W2, W3, W4, Prefill, Concurrency, Passkey)
# ---------------------------------------------------------------------------

W1_PROMPTS = [
    (
        "coding_rust_ringbuf",
        "Using the repository conventions above, implement a complete, production-ready single-producer single-consumer (SPSC) lock-free ring buffer in Rust using `std::sync::atomic` with explicit Acquire/Release memory ordering, cache-line padding (`#[repr(align(128))]`), bounded `try_push`/`try_pop`/`try_push_slice`, and unit tests. Output clean code and brief complexity notes.",
    ),
    (
        "coding_py_lru",
        "Implement a complete thread-safe async Python 3.12 LRU+TTL cache with O(1) get/put/evict, single-flight coalescing for concurrent misses on the same key, background expiration, structured metrics (`hits`, `misses`, `evictions`), and `asyncio` self-tests.",
    ),
    (
        "math_cauchy_jensen",
        "Give a rigorous multi-step LaTeX proof of Hölder's inequality from Young's inequality, then derive Cauchy-Schwarz and the generalized power-mean monotonicity theorem $M_p(x) \\le M_q(x)$ for $0 < p < q$, explicitly verifying all equality conditions.",
    ),
    (
        "math_damped_ode",
        "Derive in full LaTeX the exact state-space solution, eigenvalue stability regimes (underdamped, critically damped, overdamped), and Lyapunov energy decay bound for the coupled 2-DOF damped oscillator $M\\ddot{x} + C\\dot{x} + Kx = 0$, including the closed-form impulse response.",
    ),
]

W2_PROMPTS = [
    (
        "think_raft_proof",
        "Analyze carefully why a Raft leader must never commit log entries from a previous term merely by counting replicas (the Figure 8 safety hazard). Construct a concrete 5-node step-by-step counterexample trace, prove why committing an entry from the current term resolves it, and give the minimal invariant check in pseudocode.",
    ),
    (
        "think_dp_schedule",
        "You have $n$ inference jobs with prefill length $p_i$, decode length $d_i$, and UMA footprint $m_i$ on a GPU with fixed memory cap $M$. Prove whether minimizing makespan under continuous batching is strongly NP-hard (give a reduction from 3-Partition), then design a $(1+\\epsilon)$-approximation or greedy admission algorithm with formal worst-case ratio analysis.",
    ),
    (
        "think_memory_order",
        "Examine a dual-die GPU ring queue where Producer writes payload to shared memory, performs a relaxed atomic increment on `tail`, and Consumer spins on `tail` before reading payload. Explain every hardware reordering failure on ARM64 / Apple Silicon GPU memory models, prove why `acq_rel` fence placement matters across dies, and provide the exact corrected Metal Shading Language code.",
    ),
]

W4_PROMPTS = [
    ("w4_4k", 4096),
    ("w4_16k", 16384),
]


def _make_tools(protocol: str) -> list[dict[str, Any]]:
    specs = [
        ("read_file", "Read a slice of a source file.", {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, ["path"]),
        ("grep_search", "Search repository files for a regex pattern.", {"pattern": {"type": "string"}, "directory": {"type": "string"}}, ["pattern"]),
        ("edit_file", "Replace a target block in a source file.", {"path": {"type": "string"}, "target": {"type": "string"}, "replacement": {"type": "string"}}, ["path", "target", "replacement"]),
        ("run_tests", "Execute a targeted unit test command.", {"command": {"type": "string"}}, ["command"]),
    ]
    if protocol == "anthropic":
        return [
            {"name": n, "description": d, "input_schema": {"type": "object", "properties": props, "required": req}}
            for n, d, props, req in specs
        ]
    return [
        {"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": props, "required": req}}}
        for n, d, props, req in specs
    ]


def _make_w3_turns(protocol: str, tok: TokenHelper, corpus: str) -> tuple[Any, list[dict[str, Any]], list[tuple[str, str]]]:
    """Build a realistic 12-turn Claude Code tool-call session with growing codebase history."""
    base_doc = tok.slice_tokens(corpus, 10000)
    sys_text = (
        "You are Claude Code running inside an engineering repository. "
        "Always inspect files via tools before editing, keep tool arguments strictly valid JSON, "
        "and emit exactly one tool call per investigative step until all 12 steps complete.\n\n"
        f"<repository_index>\n{base_doc}\n</repository_index>"
    )
    if protocol == "anthropic":
        system: Any = [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}]
    else:
        system = sys_text

    # 12 sequential investigative/editing prompts simulating a real Claude Code bugfix workflow
    step_prompts = [
        ("grep_search", "Step 1/12: Search `miv/src` for `qwen4_hc_projection` dispatch sites using `grep_search`."),
        ("read_file", "Step 2/12: Read `miv/src/qwen4_forward_ops.h` lines 1 to 120 using `read_file`."),
        ("read_file", "Step 3/12: Read `miv/src/moe_nax.h` lines 100 to 220 using `read_file`."),
        ("grep_search", "Step 4/12: Search `serve/src/serve` for `normalize_single_message_ordered` using `grep_search`."),
        ("read_file", "Step 5/12: Read `serve/src/serve/prompt_prep_cache.cpp` lines 1 to 140 using `read_file`."),
        ("read_file", "Step 6/12: Read `serve/src/serve/c_bridge.cpp` lines 400 to 520 using `read_file`."),
        ("grep_search", "Step 7/12: Search `miv/kernels` for `qwen4_hc_projection_h2048` using `grep_search`."),
        ("read_file", "Step 8/12: Read `miv/src/spec_controller.h` lines 80 to 180 using `read_file`."),
        ("edit_file", "Step 9/12: Propose a minimal edit via `edit_file` on `miv/src/spec_controller.h` adding a comment noting smooth routed_share."),
        ("run_tests", "Step 10/12: Run `ctest --test-dir build/release -R serve_e2e` using `run_tests`."),
        ("run_tests", "Step 11/12: Run `ctest --test-dir build/release -R qwen4_concurrency` using `run_tests`."),
        ("summary", "Step 12/12: All tests passed. Do not call any tools; provide a concise 4-bullet engineering summary of what was verified."),
    ]
    return system, _make_tools(protocol), step_prompts


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"
    summary_path = out_dir / "summary.json"

    summary: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    model_id = args.model_id or detect_model_id(args.base_url)
    tok = TokenHelper(Path(args.tokenizer_dir) if args.tokenizer_dir else None)

    protocol = args.protocol
    if protocol == "auto":
        if args.model_key == "dsv41-flash-1214":
            protocol = "openai"
            warm = stream_request(
                args.base_url, protocol, model_id,
                [{"role": "user", "content": "Reply with OK."}],
                temperature=0.0, max_tokens=8, thinking=False,
                engine=args.engine, model_key=args.model_key, tok=tok, timeout_s=240.0,
            )
            if not warm.get("ok"):
                print(f"[bench] warmup request warning: {warm.get('error', '')[:200]}", flush=True)
        else:
            probe = stream_request(
                args.base_url, "anthropic", model_id,
                [{"role": "user", "content": "Reply with OK."}],
                temperature=0.0, max_tokens=8, thinking=False,
                engine=args.engine, model_key=args.model_key, tok=tok, timeout_s=180.0,
            )
            protocol = "anthropic" if probe.get("ok") else "openai"
    else:
        # Always run one tiny warmup request so lazy-loading engines (e.g. oMLX) finish
        # weight loading & Metal shader compilation before timed suites begin.
        warm = stream_request(
            args.base_url, protocol, model_id,
            [{"role": "user", "content": "Reply with OK."}],
            temperature=0.0, max_tokens=8, thinking=False,
            engine=args.engine, model_key=args.model_key, tok=tok, timeout_s=240.0,
        )
        if not warm.get("ok"):
            print(f"[bench] warmup request warning: {warm.get('error', '')[:200]}", flush=True)
    print(f"[bench] engine={args.engine} model_key={args.model_key} model_id={model_id} protocol={protocol}", flush=True)

    suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    monitor = UmaMonitor(args.server_pid)
    monitor.start()

    max_needed_tokens = 280000
    if "prefill" in suites:
        pts = [int(x) for x in args.prefill_points.split(",") if x.strip()]
        max_needed_tokens = max(max_needed_tokens, max(pts) + 2048)
    corpus_chars = min(max_needed_tokens * 4 + 32768, 4_800_000)
    print(f"[bench] preparing coherent deterministic corpus ({corpus_chars/1e6:.2f}M chars)...", flush=True)
    corpus = generate_deterministic_corpus_text(corpus_chars, seed_tag="ninfer_3way_v020")

    def log_raw(rec: dict[str, Any]) -> None:
        rec["ts_utc"] = datetime.now(timezone.utc).isoformat()
        rec["engine"] = args.engine
        rec["model_key"] = args.model_key
        rec["protocol"] = protocol
        with raw_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary.setdefault("meta", {}).update({
        "engine": args.engine,
        "engine_version": args.engine_version,
        "model_key": args.model_key,
        "model_id": model_id,
        "format_tag": args.format_tag,
        "protocol": protocol,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    })

    try:
        # ------------------------------------------------------------------
        # Suite 1: Prefill Ladder
        # ------------------------------------------------------------------
        if "prefill" in suites:
            points = [int(x) for x in args.prefill_points.split(",") if x.strip()]
            label_map = {
                512: "≤512", 2048: "2K", 4096: "4K", 8192: "8K", 16384: "16K",
                32768: "32K", 65536: "64K", 71680: "70K", 131072: "128K",
                262144: "256K", 524288: "512K", 1000000: "1M", 1048576: "1M",
            }
            prefill_by_pt: dict[int, dict[str, Any]] = {
                int(e["target_tokens"]): e for e in (summary.get("prefill") or []) if "target_tokens" in e
            }
            for pt in points:
                lbl = label_map.get(pt, str(pt))
                margin = 256 if pt >= 4096 else 32
                body_text = tok.slice_tokens(corpus, max(64, pt - margin))
                if pt >= 524288:
                    warmup, repeats = 0, 1
                elif pt >= 131072:
                    warmup, repeats = 0, 2
                elif args.model_key == "dsv41-flash-1214":
                    warmup, repeats = 1, 3
                else:
                    warmup, repeats = 1, 2
                ttfts: list[float] = []
                tpss: list[float] = []
                umas: list[float] = []
                cached_max = 0
                status = "ok"
                last_err = ""
                for run_idx in range(warmup + repeats):
                    nonce = f"bench-nonce-{uuid.uuid4().hex[:8]}"
                    prompt = f"# {nonce}\n{body_text}\n\nSummarize the system above in one short sentence."
                    est_in = tok.count(prompt)
                    monitor.reset_window()
                    res = stream_request(
                        args.base_url, protocol, model_id,
                        [{"role": "user", "content": prompt}],
                        temperature=0.0, max_tokens=16, thinking=False,
                        engine=args.engine, model_key=args.model_key, tok=tok, timeout_s=1800.0,
                    )
                    uma = monitor.window_peak_gib()
                    is_warmup = run_idx < warmup
                    actual_in = res.get("usage_in_tokens") or est_in
                    cached_tok = int(res.get("cache_read_tokens") or 0)
                    ptps = round(actual_in / (res["ttft_ms"] / 1000.0), 1) if (res.get("ok") and res.get("ttft_ms")) else None
                    log_raw({
                        "suite": "prefill", "point": lbl, "target_tokens": pt, "run_idx": run_idx,
                        "warmup": is_warmup, "actual_in": actual_in, "cached_tokens": cached_tok,
                        "ttft_ms": res.get("ttft_ms"),
                        "prefill_tps": ptps, "peak_uma_gib": uma, "ok": res.get("ok"), "error": res.get("error", ""),
                    })
                    if not res.get("ok"):
                        status = "oom_or_exceeded"
                        last_err = res.get("error", "request failed")
                        print(f"  [prefill {lbl}] FAILED: {last_err[:120]}", flush=True)
                        break
                    if not is_warmup:
                        cached_max = max(cached_max, cached_tok)
                        if args.model_key == "dsv41-flash-1214" and cached_tok > 0:
                            status = "cache_polluted"
                            last_err = f"Expected cached_tokens==0 on cold prefill, got {cached_tok}"
                            print(f"  [prefill {lbl}] FAILED: {last_err}", flush=True)
                            break
                        ttfts.append(res["ttft_ms"])
                        if ptps is not None:
                            tpss.append(ptps)
                        if uma is not None:
                            umas.append(uma)
                entry = {
                    "len": lbl,
                    "target_tokens": pt,
                    "status": status,
                    "ttft_ms": _median(ttfts),
                    "ttft_min_ms": round(min(ttfts), 2) if ttfts else None,
                    "ttft_max_ms": round(max(ttfts), 2) if ttfts else None,
                    "prefill_tps": _median(tpss),
                    "peak_uma_gib": max(umas) if umas else None,
                    "cached_tokens_max": cached_max,
                    "error": last_err if status != "ok" else "",
                }
                prefill_by_pt[pt] = entry
                summary["prefill"] = [prefill_by_pt[k] for k in sorted(prefill_by_pt)]
                summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(f"  [prefill {lbl:>4}] status={status} prefill_tps={entry['prefill_tps']} ttft_ms={entry['ttft_ms']} (min={entry['ttft_min_ms']} max={entry['ttft_max_ms']}) uma={entry['peak_uma_gib']}", flush=True)

        # ------------------------------------------------------------------
        # Suite 2: W1 Coding & Math
        # ------------------------------------------------------------------
        if "w1" in suites:
            ctx_8k = tok.slice_tokens(corpus, 7600)
            decs, ttfts = [], []
            per_prompt_decs: dict[str, list[float]] = {}
            for pid, q in W1_PROMPTS:
                for rep in range(2):
                    nonce = f"w1-{pid}-{rep}-{uuid.uuid4().hex[:6]}"
                    prompt = f"# {nonce}\n{ctx_8k}\n\nTask:\n{q}"
                    monitor.reset_window()
                    res = stream_request(
                        args.base_url, protocol, model_id,
                        [{"role": "user", "content": prompt}],
                        temperature=0.2, top_p=0.95, max_tokens=1024, thinking=False,
                        engine=args.engine, model_key=args.model_key, tok=tok, timeout_s=600.0,
                    )
                    log_raw({
                        "suite": "w1", "prompt_id": pid, "rep": rep, "ok": res.get("ok"),
                        "decode_tps": res.get("decode_tps"), "ttft_ms": res.get("ttft_ms"),
                        "out_tokens": res.get("out_tokens"), "peak_uma_gib": monitor.window_peak_gib(),
                        "error": res.get("error", ""),
                    })
                    if res.get("ok") and res.get("decode_tps"):
                        decs.append(res["decode_tps"])
                        per_prompt_decs.setdefault(pid, []).append(res["decode_tps"])
                        if res.get("ttft_ms") is not None:
                            ttfts.append(res["ttft_ms"])
            prompt_medians = {
                pid: m for pid, vals in per_prompt_decs.items()
                if (m := _median(vals)) is not None
            }
            macro_mean_tps = _mean(list(prompt_medians.values()))
            raw_median_tps = _median(decs)
            summary["w1_coding_math"] = {
                "decode_tps": macro_mean_tps,
                "median_decode_tps": raw_median_tps,
                "per_prompt_decode_tps": prompt_medians,
                "aggregation": "macro_mean_of_prompt_medians",
                "ttft_ms": _median(ttfts),
                "al": None,
                "format_tag": args.format_tag,
                "samples": len(decs),
            }
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"  [W1 coding/math] decode_tps={macro_mean_tps} (median={raw_median_tps}) ttft_ms={summary['w1_coding_math']['ttft_ms']} n={len(decs)}", flush=True)

        # ------------------------------------------------------------------
        # Suite 3: W2 Deep Thinking Chain (Thinking ON, temp=0.6)
        # ------------------------------------------------------------------
        if "w2" in suites:
            ctx_16k = tok.slice_tokens(corpus, 15500)
            think_rates, ans_rates, overall_rates, gaps = [], [], [], []
            miv_spec_0 = _read_miv_spec_counters(args.base_url) if args.engine == "miv" else None
            log_p = Path(args.server_log) if args.server_log else None
            omlx_off_0 = log_p.stat().st_size if (log_p and log_p.is_file()) else 0
            for pid, q in W2_PROMPTS:
                for rep in range(2):
                    nonce = f"w2-{pid}-{rep}-{uuid.uuid4().hex[:6]}"
                    prompt = f"# {nonce}\n{ctx_16k}\n\nProblem:\n{q}"
                    monitor.reset_window()
                    res = stream_request(
                        args.base_url, protocol, model_id,
                        [{"role": "user", "content": prompt}],
                        temperature=0.6, top_p=0.95, top_k=20, max_tokens=2048, thinking=True,
                        engine=args.engine, model_key=args.model_key, tok=tok, timeout_s=900.0,
                    )
                    log_raw({
                        "suite": "w2", "prompt_id": pid, "rep": rep, "ok": res.get("ok"),
                        "think_tps": res.get("think_tps"), "answer_tps": res.get("answer_tps"),
                        "decode_tps": res.get("decode_tps"), "think_tokens": res.get("think_tokens"),
                        "answer_tokens": res.get("answer_tokens"), "max_gap_ms": res.get("max_gap_ms"),
                        "peak_uma_gib": monitor.window_peak_gib(), "error": res.get("error", ""),
                    })
                    if res.get("ok"):
                        if res.get("think_tps"):
                            think_rates.append(res["think_tps"])
                        if res.get("answer_tps"):
                            ans_rates.append(res["answer_tps"])
                        if res.get("decode_tps"):
                            overall_rates.append(res["decode_tps"])
                        if res.get("max_gap_ms") is not None:
                            gaps.append(res["max_gap_ms"])
            w2_acc = None
            if miv_spec_0 is not None:
                miv_spec_1 = _read_miv_spec_counters(args.base_url)
                if miv_spec_1 is not None and miv_spec_1[1] > miv_spec_0[1]:
                    w2_acc = round((miv_spec_1[0] - miv_spec_0[0]) / (miv_spec_1[1] - miv_spec_0[1]), 4)
            elif args.engine == "omlx":
                w2_acc = _parse_omlx_log_accept_rate(log_p, omlx_off_0)
            summary["w2_thinking"] = {
                "think_tps": _median(think_rates) or _median(overall_rates),
                "answer_tps": _median(ans_rates) or _median(overall_rates),
                "overall_tps": _median(overall_rates),
                "max_gap_ms": max(gaps) if gaps else None,
                "al": None,
                "accept_rate": w2_acc,
                "format_tag": args.format_tag,
                "samples": len(overall_rates),
            }
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"  [W2 thinking] think_tps={summary['w2_thinking']['think_tps']} answer_tps={summary['w2_thinking']['answer_tps']} max_gap={summary['w2_thinking']['max_gap_ms']} acc={w2_acc}", flush=True)

        # ------------------------------------------------------------------
        # Suite 4: W3 Claude Code Multi-Turn Tool Calling + Thinking (12 turns)
        # ------------------------------------------------------------------
        if "w3" in suites:
            system, tools, steps = _make_w3_turns(protocol, tok, corpus)
            history: list[dict[str, Any]] = []
            followup_ttfts: list[float] = []
            max_gaps: list[float] = []
            tpots: list[float] = []
            cache_hits = 0
            followup_count = 0
            recomputed_list: list[float] = []
            tool_expected = 0
            tool_passed = 0
            t_sess_start = time.monotonic()
            pending_tool_result: dict[str, Any] | None = None
            approx_history_toks = 10200

            for turn_idx, (expected_tool, user_prompt) in enumerate(steps, 1):
                reminder = f"<system-reminder>Workspace clean; turn {turn_idx}/12.</system-reminder>\n"
                if protocol == "anthropic":
                    u_blocks: list[dict[str, Any]] = []
                    if pending_tool_result is not None:
                        u_blocks.append(pending_tool_result)
                        pending_tool_result = None
                    u_blocks.append({"type": "text", "text": reminder + user_prompt, "cache_control": {"type": "ephemeral"}})
                    history.append({"role": "user", "content": u_blocks})
                else:
                    if pending_tool_result is not None:
                        history.append(pending_tool_result)
                        pending_tool_result = None
                    history.append({"role": "user", "content": reminder + user_prompt})
                approx_history_toks += 60

                monitor.reset_window()
                res = stream_request(
                    args.base_url, protocol, model_id, history,
                    system=system, tools=tools if expected_tool != "summary" else None,
                    temperature=0.6, top_p=0.95, top_k=20, max_tokens=1536, thinking=True, thinking_budget=1024,
                    engine=args.engine, model_key=args.model_key, tok=tok, timeout_s=600.0,
                )
                tcs = res.get("tool_calls") or []
                valid_tool = False
                if expected_tool != "summary":
                    tool_expected += 1
                    if tcs and tcs[0]["valid_json"] and tcs[0]["name"]:
                        valid_tool = True
                        tool_passed += 1

                if turn_idx >= 2 and res.get("ok"):
                    followup_count += 1
                    if res.get("ttft_ms") is not None:
                        followup_ttfts.append(res["ttft_ms"])
                    in_t = res.get("usage_in_tokens") or 0
                    cr_t = res.get("cache_read_tokens") or 0
                    if cr_t > 0:
                        # Handle both strict Anthropic (input_tokens = uncached) and total-inclusive conventions
                        if cr_t > in_t or (in_t < approx_history_toks * 0.55 and (in_t + cr_t) >= approx_history_toks * 0.70):
                            total_in = in_t + cr_t
                            recomputed = in_t
                        else:
                            total_in = in_t
                            recomputed = max(0, in_t - cr_t)
                        recomputed_list.append(recomputed)
                        if total_in > 0 and cr_t >= 0.70 * total_in:
                            cache_hits += 1
                    elif res.get("ttft_ms") is not None and res["ttft_ms"] < 800.0:
                        # Fallback hit heuristic for servers that omit cache_read_input_tokens
                        cache_hits += 1

                if res.get("max_gap_ms") is not None:
                    max_gaps.append(res["max_gap_ms"])
                if res.get("tpot_p95_ms") is not None:
                    tpots.append(res["tpot_p95_ms"])

                log_raw({
                    "suite": "w3", "turn": turn_idx, "expected_tool": expected_tool,
                    "ok": res.get("ok"), "ttft_ms": res.get("ttft_ms"), "decode_tps": res.get("decode_tps"),
                    "usage_in": res.get("usage_in_tokens"), "cache_read": res.get("cache_read_tokens"),
                    "max_gap_ms": res.get("max_gap_ms"), "tpot_p95_ms": res.get("tpot_p95_ms"),
                    "valid_tool": valid_tool, "peak_uma_gib": monitor.window_peak_gib(),
                    "error": res.get("error", ""),
                })

                # Append realistic assistant turn + queue synthetic tool_result for next turn (strict role alternation)
                fake_result_body = tok.slice_tokens(corpus[turn_idx * 4000:], 850)
                if expected_tool != "summary":
                    call_id = tcs[0]["id"] if tcs else f"toolu_turn_{turn_idx}"
                    call_name = (tcs[0]["name"] if tcs and tcs[0]["name"] else expected_tool)
                    raw_args = (tcs[0]["parsed_input"] if tcs and isinstance(tcs[0]["parsed_input"], dict) else {"path": f"miv/src/step_{turn_idx}.cpp", "start_line": 1, "end_line": 120})
                    # Permute keys on odd turns to stress L3 canonical key-order matching
                    if turn_idx % 2 == 1 and len(raw_args) > 1:
                        raw_args = dict(reversed(list(raw_args.items())))
                    if protocol == "anthropic":
                        asst_blocks: list[dict[str, Any]] = []
                        if res.get("answer_text") and not tcs:
                            asst_blocks.append({"type": "text", "text": res["answer_text"][:200]})
                        asst_blocks.append({"type": "tool_use", "id": call_id, "name": call_name, "input": raw_args})
                        history.append({"role": "assistant", "content": asst_blocks})
                        pending_tool_result = {"type": "tool_result", "tool_use_id": call_id, "content": f"Tool `{call_name}` output (turn {turn_idx}):\n{fake_result_body}"}
                    else:
                        history.append({
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": call_id, "type": "function", "function": {"name": call_name, "arguments": json.dumps(raw_args, ensure_ascii=False)}}],
                        })
                        pending_tool_result = {"role": "tool", "tool_call_id": call_id, "content": f"Tool `{call_name}` output (turn {turn_idx}):\n{fake_result_body}"}
                    approx_history_toks += 900
                else:
                    history.append({"role": "assistant", "content": res.get("answer_text") or "Done."})

            wall_time_s = round(time.monotonic() - t_sess_start, 1)
            hit_pct = round(100.0 * cache_hits / followup_count, 1) if followup_count > 0 else None
            tool_pass_str = f"{tool_passed}/{tool_expected}" if tool_expected > 0 else None
            summary["w3_claudecode"] = {
                "followup_ttft_p50_ms": _median(followup_ttfts),
                "followup_ttft_p95_ms": _percentile(followup_ttfts, 0.95),
                "l3_hit_pct": hit_pct,
                "recomputed_tok_turn": round(statistics.mean(recomputed_list), 0) if recomputed_list else None,
                "max_gap_ms": max(max_gaps) if max_gaps else None,
                "tpot_p95_ms": _percentile(tpots, 0.95),
                "wall_time_s": wall_time_s,
                "tool_json_pass": tool_pass_str,
                "format_tag": args.format_tag,
            }
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"  [W3 claudecode] p50={summary['w3_claudecode']['followup_ttft_p50_ms']}ms hit={hit_pct}% wall={wall_time_s}s tools={tool_pass_str}", flush=True)

        # ------------------------------------------------------------------
        # Suite 5: W4 Deterministic Baseline (temp=0.0, Thinking OFF)
        # ------------------------------------------------------------------
        if "w4" in suites:
            rates = []
            per_prompt_rates: dict[str, list[float]] = {}
            for pid, ctx_len in W4_PROMPTS:
                ctx = tok.slice_tokens(corpus, ctx_len - 48)
                for rep in range(2):
                    nonce = f"w4-{args.w4_kind}-{pid}-{rep}-{uuid.uuid4().hex[:6]}"
                    prompt = f"# {nonce}\n{ctx}\n\nContinue the technical architecture documentation concisely with code examples."
                    monitor.reset_window()
                    res = stream_request(
                        args.base_url, protocol, model_id,
                        [{"role": "user", "content": prompt}],
                        temperature=0.0, max_tokens=512, thinking=False,
                        engine=args.engine, model_key=args.model_key, tok=tok, timeout_s=600.0,
                    )
                    log_raw({
                        "suite": "w4", "kind": args.w4_kind, "prompt_id": pid, "rep": rep,
                        "ok": res.get("ok"), "decode_tps": res.get("decode_tps"), "ttft_ms": res.get("ttft_ms"),
                        "out_tokens": res.get("out_tokens"), "peak_uma_gib": monitor.window_peak_gib(),
                        "error": res.get("error", ""),
                    })
                    if res.get("ok") and res.get("decode_tps"):
                        rates.append(res["decode_tps"])
                        per_prompt_rates.setdefault(pid, []).append(res["decode_tps"])
            w4_obj = summary.setdefault("w4_temp0_nothink", {"ar_tps": None, "spec_tps": None, "format_tag": args.format_tag})
            pp_med = {pid: _median(vs) for pid, vs in per_prompt_rates.items()}
            if args.w4_kind == "ar":
                w4_obj["ar_tps"] = _median(rates)
                w4_obj["per_prompt_ar_tps"] = pp_med
            else:
                w4_obj["spec_tps"] = _median(rates)
                w4_obj["per_prompt_spec_tps"] = pp_med
            w4_obj["format_tag"] = args.format_tag
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"  [W4 temp=0 {args.w4_kind}] tps={_median(rates)} per_prompt={pp_med} (ar={w4_obj['ar_tps']}, spec={w4_obj['spec_tps']})", flush=True)

        # ------------------------------------------------------------------
        # Suite 6: Recommended Concurrency (strictly decoupled pure decode)
        # ------------------------------------------------------------------
        if "conc" in suites:
            ctx_8k = tok.slice_tokens(corpus, 8000)
            if args.conc_kind == "ar" and args.rec_b == 1:
                batches = [1]
            else:
                batches = [1, args.rec_b]
                if args.extra_b and args.extra_b not in batches:
                    batches.append(args.extra_b)
            cu = summary.setdefault("concurrency_uma", {})
            if args.conc_kind == "spec":
                cu["rec_b"] = args.rec_b
            for b in batches:
                monitor.reset_window()
                t_batch_start = time.monotonic()

                def _lane(idx: int) -> dict[str, Any]:
                    nonce = f"conc-b{b}-l{idx}-{uuid.uuid4().hex[:6]}"
                    prompt = f"# {nonce}\n{ctx_8k}\n\nWrite a detailed technical analysis and C++20 implementation sketch for lane {idx}."
                    return stream_request(
                        args.base_url, protocol, model_id,
                        [{"role": "user", "content": prompt}],
                        temperature=0.6, top_p=0.95, max_tokens=256, thinking=False,
                        engine=args.engine, model_key=args.model_key, tok=tok, timeout_s=600.0,
                    )

                with ThreadPoolExecutor(max_workers=b) as ex:
                    results = list(ex.map(_lane, range(b)))
                t_batch_end = time.monotonic()
                uma = monitor.window_peak_gib()
                ok_res = [r for r in results if r.get("ok") and r.get("t_first") and r.get("t_last")]
                per_stream = _median([r["decode_tps"] for r in ok_res if r.get("decode_tps")])
                tot_out = sum(r["out_tokens"] for r in ok_res)
                if ok_res:
                    dec_window = max(r["t_last"] for r in ok_res) - min(r["t_first"] for r in ok_res)
                    agg_pure_decode = round(max(1, tot_out - len(ok_res)) / max(dec_window, 1e-6), 2)
                    e2e_tps = round(tot_out / max(t_batch_end - t_batch_start, 1e-6), 2)
                else:
                    agg_pure_decode = None
                    e2e_tps = None
                log_raw({
                    "suite": "conc", "mode": "distinct", "kind": args.conc_kind, "batch": b, "ok_lanes": len(ok_res),
                    "per_stream_tps": per_stream, "agg_pure_decode_tps": agg_pure_decode,
                    "e2e_tps": e2e_tps, "peak_uma_gib": uma,
                })
                if b == 1:
                    if args.conc_kind == "ar":
                        cu["b1_ar_decode_tps"] = per_stream
                    else:
                        cu["b1_decode_tps"] = per_stream
                        cu["b1_peak_uma_gib"] = uma
                elif b == args.rec_b:
                    cu["rec_b_per_stream_tps"] = per_stream
                    cu["rec_b_agg_decode_tps"] = agg_pure_decode
                    cu["rec_b_e2e_tps"] = e2e_tps
                    cu["rec_b_peak_uma_gib"] = uma
                else:
                    cu[f"b{b}_per_stream_tps"] = per_stream
                    cu[f"b{b}_agg_decode_tps"] = agg_pure_decode
                    cu[f"b{b}_e2e_tps"] = e2e_tps
                    cu[f"b{b}_peak_uma_gib"] = uma
                print(f"  [conc distinct {args.conc_kind} B={b}] per_stream={per_stream} agg_pure_decode={agg_pure_decode} e2e={e2e_tps} uma={uma}", flush=True)

            if args.conc_include_same:
                same_obj = cu.setdefault("same_prompt", {})
                for b in [x for x in batches if x >= 2]:
                    shared_nonce = f"conc-same-b{b}-{uuid.uuid4().hex[:6]}"
                    shared_prompt = f"# {shared_nonce}\n{ctx_8k}\n\nWrite a detailed technical analysis and C++20 implementation sketch."
                    monitor.reset_window()
                    t_batch_start = time.monotonic()

                    def _lane_same(_idx: int) -> dict[str, Any]:
                        return stream_request(
                            args.base_url, protocol, model_id,
                            [{"role": "user", "content": shared_prompt}],
                            temperature=0.6, top_p=0.95, max_tokens=256, thinking=False,
                            engine=args.engine, model_key=args.model_key, tok=tok, timeout_s=600.0,
                        )

                    with ThreadPoolExecutor(max_workers=b) as ex:
                        results = list(ex.map(_lane_same, range(b)))
                    t_batch_end = time.monotonic()
                    uma = monitor.window_peak_gib()
                    ok_res = [r for r in results if r.get("ok") and r.get("t_first") and r.get("t_last")]
                    per_stream = _median([r["decode_tps"] for r in ok_res if r.get("decode_tps")])
                    tot_out = sum(r["out_tokens"] for r in ok_res)
                    if ok_res:
                        dec_window = max(r["t_last"] for r in ok_res) - min(r["t_first"] for r in ok_res)
                        agg_pure_decode = round(max(1, tot_out - len(ok_res)) / max(dec_window, 1e-6), 2)
                        e2e_tps = round(tot_out / max(t_batch_end - t_batch_start, 1e-6), 2)
                    else:
                        agg_pure_decode = None
                        e2e_tps = None
                    log_raw({
                        "suite": "conc", "mode": "same", "kind": args.conc_kind, "batch": b, "ok_lanes": len(ok_res),
                        "per_stream_tps": per_stream, "agg_pure_decode_tps": agg_pure_decode,
                        "e2e_tps": e2e_tps, "peak_uma_gib": uma,
                    })
                    same_obj[f"b{b}_per_stream_tps"] = per_stream
                    same_obj[f"b{b}_agg_decode_tps"] = agg_pure_decode
                    same_obj[f"b{b}_e2e_tps"] = e2e_tps
                    same_obj[f"b{b}_peak_uma_gib"] = uma
                    print(f"  [conc same {args.conc_kind} B={b}] per_stream={per_stream} agg_pure_decode={agg_pure_decode} e2e={e2e_tps} uma={uma}", flush=True)

        # ------------------------------------------------------------------
        # Suite 7: Passkey Recall Guardrail (32K / 70K / 128K x 10%/50%/90%)
        # ------------------------------------------------------------------
        if "passkey" in suites:
            passed = 0
            total = 0
            for depth in (32768, 71680, 131072):
                for frac in (0.1, 0.5, 0.9):
                    total += 1
                    key = deterministic_passkey(depth, int(frac * 100), 1)
                    needle = f"\n\n[CRITICAL VERIFICATION PASSKEY: {key}]\n\n"
                    prefix_toks = max(256, int((depth - 128) * frac))
                    suffix_toks = max(256, (depth - 128) - prefix_toks)
                    p1 = tok.slice_tokens(corpus, prefix_toks)
                    p2 = tok.slice_tokens(corpus[len(p1):], suffix_toks)
                    nonce = f"pk-{depth}-{int(frac*100)}-{uuid.uuid4().hex[:6]}"
                    prompt = f"# {nonce}\n{p1}{needle}{p2}\n\nWhat is the exact CRITICAL VERIFICATION PASSKEY mentioned above? Reply with ONLY the passkey string."
                    pk_max_tokens = 256 if args.model_key == "muse-glimmer-1.5-30b" else 64
                    res = stream_request(
                        args.base_url, protocol, model_id,
                        [{"role": "user", "content": prompt}],
                        temperature=0.0, max_tokens=pk_max_tokens, thinking=False,
                        engine=args.engine, model_key=args.model_key, tok=tok, timeout_s=900.0,
                    )
                    ans = (res.get("answer_text") or "") + " " + (res.get("think_text") or "")
                    hit = res.get("ok") and (key in ans)
                    if hit:
                        passed += 1
                    log_raw({"suite": "passkey", "depth": depth, "frac": frac, "key": key, "hit": hit, "ok": res.get("ok"), "reply": ans[:120]})
            cu = summary.setdefault("concurrency_uma", {})
            cu["niah"] = f"{passed}/{total}"
            print(f"  [passkey] {passed}/{total}", flush=True)

        # Aggregate Peak UMA across all suites
        cu = summary.setdefault("concurrency_uma", {})
        gpeak = monitor.global_peak_gib()
        prev_peak = cu.get("peak_uma_gib")
        if gpeak is not None:
            cu["peak_uma_gib"] = max(gpeak, prev_peak) if prev_peak is not None else gpeak
        if "w3_claudecode" in summary and summary["w3_claudecode"].get("tool_json_pass"):
            cu["tool_json_pass"] = summary["w3_claudecode"]["tool_json_pass"]

    finally:
        monitor.stop()

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[bench] saved {summary_path}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--engine", choices=("miv", "splash", "omlx"), required=True)
    ap.add_argument("--engine-version", default="")
    ap.add_argument("--model-key", choices=("qwen38-27b", "qwen38-flash-next", "qwen4-35b-a3b", "dsv41-flash-1214", "muse-glimmer-1.5-30b"), required=True)
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--format-tag", default="")
    ap.add_argument("--tokenizer-dir", default=None)
    ap.add_argument("--server-pid", type=int, default=None)
    ap.add_argument("--server-log", default=None)
    ap.add_argument("--protocol", choices=("auto", "anthropic", "openai"), default="auto")
    ap.add_argument("--suites", default="prefill,w1,w2,w3,w4,conc,passkey")
    ap.add_argument("--prefill-points", default=None)
    ap.add_argument("--w4-kind", choices=("spec", "ar"), default="spec")
    ap.add_argument("--conc-kind", choices=("spec", "ar"), default="spec")
    ap.add_argument("--conc-include-same", action="store_true", default=None)
    ap.add_argument("--no-conc-same", action="store_true")
    ap.add_argument("--rec-b", type=int, default=4)
    ap.add_argument("--extra-b", type=int, default=None)
    ap.add_argument("--yield-for-miv", action="store_true", help="Pause before each request if any miv core build/test/serve process is running")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    if args.base_url is None:
        if args.model_key == "dsv41-flash-1214":
            args.base_url = "http://127.0.0.1:18091" if args.engine == "omlx" else "http://127.0.0.1:18089"
        else:
            args.base_url = "http://127.0.0.1:18080"
    if args.model_key == "muse-glimmer-1.5-30b":
        u_chk = urlsplit(args.base_url)
        if u_chk.port == 8080:
            raise SystemExit("ERROR: Refusing to target production port :8080 for muse-glimmer-1.5-30b benchmark")
        if args.tokenizer_dir is None:
            cand = Path("/Volumes/p44pro/models/Muse-Glimmer-1.5-30B-MIVFP4e")
            if cand.is_dir():
                args.tokenizer_dir = str(cand)
        if args.prefill_points is None:
            args.prefill_points = "512,2048,4096,8192,16384,32768,65536,131072"
        if args.conc_include_same is None:
            args.conc_include_same = False
    elif args.model_key == "dsv41-flash-1214":
        u_chk = urlsplit(args.base_url)
        if u_chk.port == 8080:
            raise SystemExit("ERROR: Refusing to target production port :8080 for dsv41-flash-1214 benchmark")
        if args.tokenizer_dir is None:
            cand = Path("/Users/scoltc/repo/models/DeepSeek-V4.1-Flash-1214-MIVT2.5e")
            if cand.is_dir():
                args.tokenizer_dir = str(cand)
        if args.prefill_points is None:
            args.prefill_points = "512,2048,4096,8192,16384,32768,65536,131072,262144"
        if args.extra_b is None:
            args.extra_b = 2
        if args.conc_include_same is None:
            args.conc_include_same = not args.no_conc_same
    else:
        if args.prefill_points is None:
            args.prefill_points = "512,4096,16384,32768,65536,71680,131072,262144"
        if args.conc_include_same is None:
            args.conc_include_same = False
    if args.no_conc_same:
        args.conc_include_same = False
    global _YIELD_FOR_MIV
    _YIELD_FOR_MIV = bool(args.yield_for_miv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
