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
        "{{- \"<｜begin▁of▁sentence｜>\" -}}\n"
        "{%- for m in messages -%}\n"
        "{%- if m.role == \"system\" -%}"
        "{{- (m.content or \"\") ~ \"\\n\" -}}\n"
        "{%- elif m.role == \"user\" -%}"
        "{{- \"<｜User｜>\" ~ (m.content or \"\") -}}\n"
        "{%- elif m.role == \"assistant\" -%}"
        "{{- \"<｜Assistant｜>\" ~ (m.content or \"\") ~ \"<｜end▁of▁sentence｜>\" -}}\n"
        "{%- elif m.role == \"tool\" -%}"
        "{{- \"<｜User｜>\" ~ (m.content or \"\") -}}\n"
        "{%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if tools -%}"
        "{{- \"<｜\" ~ \"DSML\" ~ \"｜ calls>\" ~ (tools[0].function.name if tools[0].function is defined else \"\") ~ \"</｜DSML｜ calls>\" -}}"
        "{%- endif -%}\n"
        "{%- if add_generation_prompt -%}{{- \"<｜Assistant｜>\" -}}{%- endif -%}\n"
    )
    (out_dir / "chat_template.jinja").write_text(chat_template, encoding="utf-8")


def _http_get_text(url: str, timeout: float = 5.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def _parse_metric(metrics_text: str, metric_name: str) -> float:
    pat = re.compile(rf"^{re.escape(metric_name)}(?:\{{[^}}]*\}})?\s+([0-9eE.+\-]+)", re.MULTILINE)
    m = pat.search(metrics_text)
    return float(m.group(1)) if m else 0.0


def _post_sse_chat(
    base_url: str, payload: dict[str, Any], timeout: float = 120.0
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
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
    saw_done = False
    finish_reason: str | None = None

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
            if ttft_s is None:
                ttft_s = time.perf_counter() - t0
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                for key in ("content", "reasoning_content"):
                    piece = delta.get(key)
                    if isinstance(piece, str) and piece:
                        content_parts.append(piece)
                if choices[0].get("finish_reason") is not None:
                    finish_reason = str(choices[0]["finish_reason"])

    total_s = time.perf_counter() - t0
    if not chunks:
        raise RuntimeError("Received 0 SSE data chunks")
    if not saw_done:
        raise RuntimeError("SSE stream ended without data: [DONE]")
    return {
        "http_status": status,
        "chunk_count": len(chunks),
        "saw_done": saw_done,
        "finish_reason": finish_reason,
        "ttft_ms": round((ttft_s or total_s) * 1000.0, 2),
        "total_ms": round(total_s * 1000.0, 2),
        "text": "".join(content_parts),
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
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not args.tiny and args.model_dir is None:
        parser.error("Specify --tiny or --model-dir <path>")
    if not args.serve_bin.is_file():
        raise FileNotFoundError(f"Missing ninfer-metal-serve binary: {args.serve_bin}")
    if not args.metallib_dir.is_dir():
        raise FileNotFoundError(f"Missing metallib directory: {args.metallib_dir}")

    max_ctx = args.max_context if args.max_context > 0 else (512 if args.tiny else 32768)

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

        port = _pick_free_port()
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
            "2",
            "--max-context",
            str(max_ctx),
            "--provider",
            "inproc",
        ]

        env = os.environ.copy()
        if args.tiny:
            # Tiny 4L uses a synthetic offline tokenizer & dummy hash table dimensions (64)
            env.setdefault("OMLX_M5_ALLOW_SYNTHETIC_ENGRAM_HASH_TABLE", "1")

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

            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "read_sensor",
                        "description": "Read a sensor value.",
                        "parameters": {
                            "type": "object",
                            "properties": {"name": {"type": "string"}},
                            "required": ["name"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "compute_sum",
                        "description": "Add two numbers.",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                            "required": ["a", "b"],
                        },
                    },
                },
            ]

            # (a) 3-turn multi-turn SSE conversation with growing shared history
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": "Be concise and call tools when helpful."},
                {"role": "user", "content": "Check sensor alpha."},
            ]
            turn_results: list[dict[str, Any]] = []
            for turn_idx in range(3):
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
                res["prefix_hits_before"] = hits_before
                res["prefix_hits_after"] = hits_after
                turn_results.append(res)

                assistant_reply = res["text"] or "ok"
                messages.append({"role": "assistant", "content": assistant_reply})
                messages.append({"role": "user", "content": f"Followup step {turn_idx + 2}."})

            # Exact-prefix replay test (re-send Turn 0 payload to force prefix reuse)
            _, m_rep_before = _http_get_text(f"{base_url}/metrics", timeout=5.0)
            rep_hits_before = _parse_metric(m_rep_before, "ninfer_metal_prefix_cache_hits_total")
            replay_res = _post_sse_chat(
                base_url,
                {
                    "model": model_id,
                    "messages": [
                        {"role": "system", "content": "Be concise and call tools when helpful."},
                        {"role": "user", "content": "Check sensor alpha."},
                        {"role": "assistant", "content": turn_results[0]["text"] or "ok"},
                        {"role": "user", "content": "Followup step 2."},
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

            # (b) Parallel B=2 concurrent SSE tool-call requests
            p1 = {
                "model": model_id,
                "messages": [{"role": "user", "content": "Parallel task A: read beta sensor."}],
                "tools": tools,
                "stream": True,
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
            }
            p2 = {
                "model": model_id,
                "messages": [{"role": "user", "content": "Parallel task B: compute sum 3 + 4."}],
                "tools": tools,
                "stream": True,
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
            }
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_post_sse_chat, base_url, p1)
                f2 = pool.submit(_post_sse_chat, base_url, p2)
                par_results = [f1.result(), f2.result()]

            _, m_final = _http_get_text(f"{base_url}/metrics", timeout=5.0)
            report = {
                "mode": "tiny" if args.tiny else "real",
                "model_id": model_id,
                "port": port,
                "kv_dtype": "fp4",
                "spec_backend": "mtp",
                "draft_tokens": 5,
                "multi_turn_turns": turn_results,
                "prefix_replay": {
                    **replay_res,
                    "prefix_hits_before": rep_hits_before,
                    "prefix_hits_after": rep_hits_after,
                },
                "parallel_b2": par_results,
                "final_prefix_cache_hits_total": _parse_metric(
                    m_final, "ninfer_metal_prefix_cache_hits_total"
                ),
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
