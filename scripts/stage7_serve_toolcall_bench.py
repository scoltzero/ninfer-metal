#!/usr/bin/env python3
"""Stage 7 Real `ninfer-metal-serve` HTTP SSE Multi-Turn Parallel DSML Tool-Call Bench/Smoke."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _write_tiny_tokenizer_assets(out_dir: Path) -> None:
    """Write a valid 256-vocab GPT-2 ByteLevel tokenizer + DeepSeek DSML chat_template."""
    b2u = _gpt2_bytes_to_unicode()
    vocab: dict[str, int] = {}
    for b in range(252):
        vocab[b2u[b]] = b
    specials = [
        ("<｜begin▁of▁sentence｜>", 252),
        ("<｜end▁of▁sentence｜>", 253),
        ("<｜User｜>", 254),
        ("<｜Assistant｜>", 255),
    ]
    added = []
    for content, tid in specials:
        added.append(
            {
                "id": tid,
                "content": content,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )

    tok_json = {
        "version": "1.0",
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": (
                            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
                            r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                        )
                    },
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "decoder": {"type": "ByteLevel"},
        "post_processor": None,
        "added_tokens": added,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<｜begin▁of▁sentence｜>",
                "eos_token": "<｜end▁of▁sentence｜>",
            }
        ),
        encoding="utf-8",
    )
    chat_template = (
        "{%- set DSML = \"｜DSML｜\" -%}\n"
        "{%- if reasoning_effort is not defined or reasoning_effort is none -%}"
        "{%- set reasoning_effort = \"high\" -%}{%- endif -%}\n"
        "{%- set thinking = true -%}\n"
        "{{- \"<｜begin▁of▁sentence｜>\" -}}\n"
        "{%- for m in messages -%}\n"
        "{%- if m.role == \"system\" -%}"
        "{{- \"<｜System｜>\" ~ (m.content or \"\") -}}"
        "{%- if loop.first and tools -%}"
        "{{- \"\\n<｜\" ~ \"DSML\" ~ \"｜ calls>\" ~ (tools[0].function.name if tools[0].function is defined else \"\") ~ \"</｜DSML｜ calls>\" -}}"
        "{%- endif -%}"
        "{%- elif m.role == \"user\" -%}"
        "{{- \"<｜User｜>\" ~ (m.content or \"\") -}}\n"
        "{%- elif m.role == \"assistant\" -%}"
        "{{- ((m.reasoning_content or \"\") ~ \"</think>\") ~ (m.content or \"\") ~ \"<｜end▁of▁sentence｜>\" -}}\n"
        "{%- elif m.role == \"tool\" -%}"
        "{{- \"<｜User｜><tool_result>\" ~ (m.content or \"\") ~ \"</tool_result>\" -}}\n"
        "{%- endif -%}\n"
        "{%- if loop.last and add_generation_prompt -%}"
        "{{- \"<｜Assistant｜><think>\" -}}"
        "{%- elif not loop.last and messages[loop.index0 + 1].role == \"assistant\" -%}"
        "{{- \"<｜Assistant｜><think>\" -}}"
        "{%- endif -%}\n"
        "{%- endfor -%}\n"
    )
    (out_dir / "chat_template.jinja").write_text(chat_template, encoding="utf-8")


def _http_get_text(url: str, timeout: float = 5.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 30.0) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def _parse_metric(metrics_text: str, metric_name: str, label_substr: str = "") -> float:
    pat = re.compile(rf"^{re.escape(metric_name)}(\{{[^}}]*\}})?\s+([0-9eE.+\-]+)", re.MULTILINE)
    total = 0.0
    for m in pat.finditer(metrics_text):
        labels = m.group(1) or ""
        if label_substr and label_substr not in labels:
            continue
        total += float(m.group(2))
    return total


def _sample_proc_and_swap(pid: int) -> dict[str, Any]:
    out: dict[str, Any] = {"pid": pid, "rss_mib": 0.0, "swap_used_mib": 0.0, "compressor_pages": 0}
    try:
        r = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            out["rss_mib"] = round(int(r.stdout.strip()) / 1024.0, 2)
    except Exception:
        pass
    try:
        r2 = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5)
        if r2.returncode == 0:
            m = re.search(r"used\s*=\s*([0-9.]+)M", r2.stdout)
            if m:
                out["swap_used_mib"] = float(m.group(1))
    except Exception:
        pass
    try:
        r3 = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5)
        if r3.returncode == 0:
            m = re.search(r"Pages occupied by compressor:\s*([0-9]+)", r3.stdout)
            if m:
                out["compressor_pages"] = int(m.group(1))
    except Exception:
        pass
    return out


def _post_sse_chat(
    base_url: str, payload: dict[str, Any], timeout: float = 180.0
) -> dict[str, Any]:
    req_payload = dict(payload)
    if req_payload.get("stream", False):
        req_payload.setdefault("stream_options", {"include_usage": True})
    data = json.dumps(req_payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_s: float | None = None
    chunks: list[dict[str, Any]] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    saw_done = False
    finish_reason: str | None = None
    usage_obj: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        if status != 200:
            raise RuntimeError(f"Expected HTTP 200, got {status}")
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                saw_done = True
                break
            obj = json.loads(body)
            chunks.append(obj)
            if isinstance(obj.get("usage"), dict) and obj["usage"]:
                usage_obj = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c_piece = delta.get("content")
                if isinstance(c_piece, str) and c_piece:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    content_parts.append(c_piece)
                r_piece = delta.get("reasoning_content")
                if isinstance(r_piece, str) and r_piece:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    reasoning_parts.append(r_piece)
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    ent = tool_calls_by_idx.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        ent["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        ent["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        ent["function"]["arguments"] += str(fn["arguments"])
                if choices[0].get("finish_reason") is not None:
                    finish_reason = str(choices[0]["finish_reason"])

    total_s = time.perf_counter() - t0
    if not chunks:
        raise RuntimeError("Received 0 SSE data chunks")
    if not saw_done:
        raise RuntimeError("SSE stream ended without data: [DONE]")
    prompt_tokens = int(usage_obj.get("prompt_tokens") or 0)
    completion_tokens = int(usage_obj.get("completion_tokens") or 0)
    details = usage_obj.get("prompt_tokens_details") or {}
    cached_tokens = int(details.get("cached_tokens") or 0)
    assembled_tcs: list[dict[str, Any]] = []
    for idx in sorted(tool_calls_by_idx.keys()):
        tc = tool_calls_by_idx[idx]
        raw_args = tc["function"]["arguments"]
        parsed_args: Any = {}
        if isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError:
                parsed_args = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        assembled_tcs.append(
            {
                "id": tc["id"] or f"call_{idx}",
                "type": "function",
                "function": {"name": tc["function"]["name"], "arguments": parsed_args},
            }
        )
    return {
        "http_status": status,
        "chunk_count": len(chunks),
        "saw_done": saw_done,
        "finish_reason": finish_reason,
        "ttft_ms": round((ttft_s or total_s) * 1000.0, 2),
        "total_ms": round(total_s * 1000.0, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "hit_ratio": round(cached_tokens / prompt_tokens, 4) if prompt_tokens > 0 else 0.0,
        "text": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": assembled_tcs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true", help="Auto-generate Tiny 4L fixture & run local serve smoke.")
    parser.add_argument("--model-dir", type=Path, default=None, help="Path to encoded model directory (e.g. 763B MIV dir).")
    parser.add_argument("--metallib-dir", type=Path, default=REPO_ROOT / "build" / "release" / "miv" / "metallib")
    parser.add_argument("--serve-bin", type=Path, default=REPO_ROOT / "build" / "release" / "serve" / "ninfer-metal-serve")
    parser.add_argument("--stage7-bin", type=Path, default=REPO_ROOT / "build" / "release" / "miv" / "omlx_m5_dsv41_stage7_tests")
    parser.add_argument("--max-context", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--kvmem-dir", type=Path, default=None)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not args.tiny and args.model_dir is None:
        parser.error("Specify --tiny or --model-dir <path>")
    if not args.serve_bin.is_file():
        raise FileNotFoundError(f"Missing ninfer-metal-serve binary: {args.serve_bin}")
    if not args.metallib_dir.is_dir():
        raise FileNotFoundError(f"Missing metallib directory: {args.metallib_dir}")

    max_ctx = args.max_context if args.max_context > 0 else (2048 if args.tiny else 32768)
    conc = max(1, min(8, args.concurrency))

    with tempfile.TemporaryDirectory(prefix="dsv41_serve_bench_") as tmp:
        tmp_path = Path(tmp)
        if args.tiny:
            if not args.stage7_bin.is_file():
                raise FileNotFoundError(f"Missing stage7 binary: {args.stage7_bin}")
            model_dir = tmp_path / "tiny_dsv41"
            subprocess.run(
                [
                    str(args.stage7_bin),
                    str(args.metallib_dir),
                    "--mode",
                    "emit-tiny",
                    "--out-dir",
                    str(model_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            _write_tiny_tokenizer_assets(model_dir)
        else:
            model_dir = args.model_dir.resolve()

        port = args.port if (args.port > 0 and args.port != 8080) else _pick_free_port()
        if port == 8080:
            port = _pick_free_port()
        base_url = f"http://127.0.0.1:{port}"
        log_path = tmp_path / "serve.log"

        cmd = [
            str(args.serve_bin),
            "--no-default-config",
            "--model-dir",
            str(model_dir),
            "--metallib-dir",
            str(args.metallib_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--kv-dtype",
            "fp4",
            "--spec-backend",
            "mtp",
            "--draft-tokens",
            "5",
            "--max-concurrency",
            str(conc),
            "--max-context",
            str(max_ctx),
            "--provider",
            "inproc",
        ]
        if args.kvmem_dir is not None:
            args.kvmem_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend([
                "--kv-accel-mode", "kvmem",
                "--kvmem-disk-path", str(args.kvmem_dir.resolve()),
                "--kvmem-disk-gb", "16",
            ])

        env = os.environ.copy()
        if args.tiny:
            # Tiny 4L uses a synthetic offline tokenizer & dummy hash table dimensions (64)
            env.setdefault("OMLX_M5_ALLOW_SYNTHETIC_ENGRAM_HASH_TABLE", "1")

        t_start = time.perf_counter()
        log_fh = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
        )
        try:
            deadline = time.monotonic() + (180.0 if args.tiny else 900.0)
            model_id: str | None = None
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    log_fh.flush()
                    raise RuntimeError(
                        f"ninfer-metal-serve exited early rc={proc.returncode}:\n"
                        + log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                    )
                try:
                    st, _ = _http_get_text(f"{base_url}/health", timeout=2.0)
                    if st == 200:
                        mst, mbody = _http_get_text(f"{base_url}/v1/models", timeout=2.0)
                        if mst == 200:
                            models_obj = json.loads(mbody)
                            data_list = models_obj.get("data") or []
                            if data_list:
                                model_id = str(data_list[0]["id"])
                                break
                except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
                    pass
                time.sleep(0.25)

            if not model_id:
                raise RuntimeError("Timed out waiting for ninfer-metal-serve /health + /v1/models")
            startup_s = round(time.perf_counter() - t_start, 3)
            vm_after_load = _sample_proc_and_swap(proc.pid)

            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "read_sensor",
                        "description": "Read a sensor telemetry value from a specified hardware channel with calibrated units and timestamp.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "Sensor channel identifier."},
                                "unit": {"type": "string", "description": "Requested physical unit."},
                            },
                            "required": ["name"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "compute_sum",
                        "description": "Add two integer counters and return the exact accumulated total.",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                            "required": ["a", "b"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "inspect_log",
                        "description": "Read recent diagnostic log lines matching a component filter.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "component": {"type": "string"},
                                "limit": {"type": "integer"},
                            },
                            "required": ["component"],
                        },
                    },
                },
            ]

            shared_sys_prompt = (
                "You are a concise hardware systems engineer running automated multi-turn "
                "diagnostics on an Apple M5 Ultra workstation. Always follow tool schemas "
                "strictly, report exact numeric readings, and preserve context across turns. "
                "When inspecting subsystems, query sensors systematically and summarize deltas "
                "between consecutive rounds without repeating boilerplate text.\n"
                + ("Diagnostic policy clause: verify telemetry bounds, thermal headroom, memory "
                   "bandwidth, wired GPU limits, NVMe queue depth, and cache hit counters.\n" * 8)
            )

            # (a) N-round multi-turn SSE conversation with growing shared history
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": shared_sys_prompt},
                {"role": "user", "content": "Round 1: check sensor alpha and report baseline status."},
            ]
            turn_results: list[dict[str, Any]] = []
            for turn_idx in range(max(1, args.rounds)):
                _, m_before = _http_get_text(f"{base_url}/metrics", timeout=5.0)
                hits_before = _parse_metric(m_before, "ninfer_metal_prefix_cache_hits_total")
                res = _post_sse_chat(
                    base_url,
                    {
                        "model": model_id,
                        "messages": messages,
                        "tools": tools,
                        "stream": True,
                        "temperature": 0.0,
                        "max_tokens": args.max_tokens,
                    },
                )
                _, m_after = _http_get_text(f"{base_url}/metrics", timeout=5.0)
                hits_after = _parse_metric(m_after, "ninfer_metal_prefix_cache_hits_total")
                res["turn"] = turn_idx + 1
                res["prefix_hits_before"] = hits_before
                res["prefix_hits_after"] = hits_after
                turn_results.append(res)

                asst_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": res["text"],
                }
                if res["reasoning"]:
                    asst_msg["reasoning_content"] = res["reasoning"]
                if res["tool_calls"]:
                    asst_msg["tool_calls"] = res["tool_calls"]
                elif not res["text"]:
                    asst_msg["content"] = "ok"
                messages.append(asst_msg)
                if res["tool_calls"]:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": res["tool_calls"][0]["id"],
                            "content": f'{{"round": {turn_idx + 2}, "value": {100 + turn_idx}}}',
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Round {turn_idx + 2}: follow up on sensor reading {100 + turn_idx}.",
                        }
                    )

            total_prompt_all = sum(r["prompt_tokens"] for r in turn_results)
            total_cached_all = sum(r["cached_tokens"] for r in turn_results)
            total_prompt_t2 = sum(r["prompt_tokens"] for r in turn_results[1:])
            total_cached_t2 = sum(r["cached_tokens"] for r in turn_results[1:])

            # Exact-prefix replay test (extend turn 1 history with a different followup)
            _, m_rep_before = _http_get_text(f"{base_url}/metrics", timeout=5.0)
            rep_hits_before = _parse_metric(m_rep_before, "ninfer_metal_prefix_cache_hits_total")
            replay_res = _post_sse_chat(
                base_url,
                {
                    "model": model_id,
                    "messages": [
                        {"role": "system", "content": shared_sys_prompt},
                        {"role": "user", "content": "Round 1: check sensor alpha and report baseline status."},
                        {"role": "user", "content": "Exact prefix extension check."},
                    ],
                    "tools": tools,
                    "stream": True,
                    "temperature": 0.0,
                    "max_tokens": args.max_tokens,
                },
            )
            _, m_rep_after = _http_get_text(f"{base_url}/metrics", timeout=5.0)
            rep_hits_after = _parse_metric(m_rep_after, "ninfer_metal_prefix_cache_hits_total")

            # (b) Parallel B=conc concurrent SSE requests sharing system+tools (SharedPinned)
            par_payloads = [
                {
                    "model": model_id,
                    "messages": [
                        {"role": "system", "content": shared_sys_prompt},
                        {"role": "user", "content": f"Parallel task {i}: inspect channel s{i} and summarize."},
                    ],
                    "tools": tools,
                    "stream": True,
                    "temperature": 0.0,
                    "max_tokens": args.max_tokens,
                }
                for i in range(conc)
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [pool.submit(_post_sse_chat, base_url, p) for p in par_payloads]
                par_results = [f.result() for f in futs]

            # (c) Overflow sessions (conc+1, conc+2) + replay session 0 to exercise NvmeKvTier suspend/resume
            overflow_results: list[dict[str, Any]] = []
            for ov in range(2):
                ov_res = _post_sse_chat(
                    base_url,
                    {
                        "model": model_id,
                        "messages": [
                            {"role": "system", "content": f"Distinct overflow session {ov}. " + shared_sys_prompt},
                            {"role": "user", "content": f"Overflow check {ov}: compute 7 + {ov}."},
                        ],
                        "tools": tools,
                        "stream": True,
                        "temperature": 0.0,
                        "max_tokens": args.max_tokens,
                    },
                )
                overflow_results.append(ov_res)
            ov_replay = _post_sse_chat(
                base_url,
                {
                    "model": model_id,
                    "messages": [
                        {"role": "system", "content": shared_sys_prompt},
                        {"role": "user", "content": "Parallel task 0: inspect channel s0 and summarize."},
                        {"role": "user", "content": "Post-overflow replay verification."},
                    ],
                    "tools": tools,
                    "stream": True,
                    "temperature": 0.0,
                    "max_tokens": args.max_tokens,
                },
            )

            # (d) NvmeKvTier hot-clear + NVMe restore check (extend 24-turn conversation > SharedPinned)
            nvme_restore_check: dict[str, Any] | None = None
            if args.kvmem_dir is not None and len(messages) >= 4:
                clear_st, clear_body = _http_post_json(
                    f"{base_url}/v1/cache/clear",
                    {"scope": "hot", "include_pinned": False},
                    timeout=30.0,
                )
                restore_msgs = list(messages) + [
                    {"role": "user", "content": "Post-hot-clear NVMe restore verification."}
                ]
                _, m_nv_before = _http_get_text(f"{base_url}/metrics", timeout=5.0)
                nv_before = _parse_metric(m_nv_before, "ninfer_metal_kvmem_session_restores_total")
                nv_res = _post_sse_chat(
                    base_url,
                    {
                        "model": model_id,
                        "messages": restore_msgs,
                        "tools": tools,
                        "stream": True,
                        "temperature": 0.0,
                        "max_tokens": args.max_tokens,
                    },
                )
                _, m_nv_after = _http_get_text(f"{base_url}/metrics", timeout=5.0)
                nv_after = _parse_metric(m_nv_after, "ninfer_metal_kvmem_session_restores_total")
                nvme_restore_check = {
                    **nv_res,
                    "clear_http_status": clear_st,
                    "clear_body": clear_body[:300],
                    "kvmem_restores_before": nv_before,
                    "kvmem_restores_after": nv_after,
                }

            vm_peak = _sample_proc_and_swap(proc.pid)
            _, m_final = _http_get_text(f"{base_url}/metrics", timeout=5.0)
            _, h_final = _http_get_text(f"{base_url}/health", timeout=5.0)
            report = {
                "mode": "tiny" if args.tiny else "real",
                "model_id": model_id,
                "port": port,
                "startup_s": startup_s,
                "concurrency": conc,
                "rounds": args.rounds,
                "kv_dtype": "fp4",
                "spec_backend": "mtp",
                "draft_tokens": 5,
                "kvmem_enabled": args.kvmem_dir is not None,
                "vm_after_load": vm_after_load,
                "vm_final": vm_peak,
                "prefix_hit_ratio_all": round(total_cached_all / total_prompt_all, 4) if total_prompt_all > 0 else 0.0,
                "prefix_hit_ratio_t2_plus": round(total_cached_t2 / total_prompt_t2, 4) if total_prompt_t2 > 0 else 0.0,
                "total_prompt_tokens_all": total_prompt_all,
                "total_cached_tokens_all": total_cached_all,
                "total_prompt_tokens_t2_plus": total_prompt_t2,
                "total_cached_tokens_t2_plus": total_cached_t2,
                "multi_turn_turns": turn_results,
                "prefix_replay": {
                    **replay_res,
                    "prefix_hits_before": rep_hits_before,
                    "prefix_hits_after": rep_hits_after,
                },
                "parallel_wave": par_results,
                "overflow_wave": overflow_results,
                "overflow_replay": ov_replay,
                "nvme_restore_check": nvme_restore_check,
                "metrics": {
                    "prefix_cache_hits_total": _parse_metric(m_final, "ninfer_metal_prefix_cache_hits_total"),
                    "prefix_cache_restored_tokens_total": _parse_metric(m_final, "ninfer_metal_prefix_cache_restored_tokens_total"),
                    "l2_delta_hits": _parse_metric(m_final, "ninfer_metal_prompt_prep_cache_hits_total", 'level="l2_delta"'),
                    "l3_turn_splice_hits": _parse_metric(m_final, "ninfer_metal_prompt_prep_cache_hits_total", 'level="l3_turn_splice"'),
                    "kvmem_offloaded_bytes": _parse_metric(m_final, "ninfer_metal_kvmem_offloaded_bytes"),
                    "kvmem_session_restores_total": _parse_metric(m_final, "ninfer_metal_kvmem_session_restores_total"),
                },
                "health_raw": h_final[:2000],
                "passed": True,
            }
            out_str = json.dumps(report, indent=2)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(out_str + "\n", encoding="utf-8")
            print(out_str)
            return 0
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
            log_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
