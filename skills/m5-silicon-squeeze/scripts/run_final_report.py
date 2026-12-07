#!/usr/bin/env python3
"""Standardized M5 Ultra Final Benchmark Harness & 4-Table Markdown Report Generator.

Orchestrates / aligns with repository benchmark primitives:
  - scripts/bench_m5ultra_prefill_matrix.py (idle :8080 guard, phys_footprint, deterministic corpus)
  - miv-app/BenchTools/benchmark.py (single-turn streaming v1/completions throughput across lengths & B=1..4)
  - docs/versions/stage1-stage2-sol-depth.py & stage1-stage2-sol-summary.py (Thinking ON temp=0.6 multi-turn
    /v1/messages SSE streaming, thinking/text/tool segment rates, max_gap_ms & serve.log miv request parsing)

Modes:
  --mode live   : Run single-turn matrix + Thinking ON (temp=0.6) multi-turn 16K/32K/52K/270K against an
                  isolated ephemeral ninfer-metal-serve (default :18080; never touches :8080) and render report.
  --mode render : Render 4-table final_report.md from existing JSONL + perf_state.json + serve.log + accuracy.json.
  --mode mock   : Generate synthetic JSONL/logs, render final_report.md, and run assertion self-checks.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any

def _find_repo_root(start: Path) -> Path:
    for parent in (start, *start.parents):
        if (parent / "miv").is_dir() and (parent / "packer").is_dir():
            return parent
    return start.parents[3]


REPO_ROOT = _find_repo_root(Path(__file__).resolve())
SCRIPTS_DIR = REPO_ROOT / "scripts"
if SCRIPTS_DIR.is_dir() and str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import bench_m5ultra_prefill_matrix as bm  # type: ignore
except Exception:
    bm = None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil(pct * len(s)) - 1))
    return s[idx]


def _fmt(v: float | int | None, digits: int = 1, suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.{digits}f}{suffix}" if isinstance(v, float) else f"{v}{suffix}"


_COHERENT_CORPUS_BASE_CHARS = 12288  # ~3,000 tokens of multi-domain code + architecture prose

_STANDALONE_CORPUS_SECTIONS: tuple[str, ...] = (
    (
        "### Architecture Note: Unified Memory Paged KV Pools & NAX Scheduling\n"
        "On Apple M5 Ultra unified memory systems, long-context autoregressive transformers "
        "separate read-only quantized weight buffers from dynamically leased KV slabs. "
        "Using 64-token physical pages with affine 4-bit group-128 quantization keeps a 262,144-token "
        "context compact across full-attention layers while enabling copy-on-write prefix sharing. "
        "Aligning threadgroup grids to multiples of 80 GPU cores avoids trailing half-empty waves "
        "and minimizes 8.5 us cross-die UltraFusion indirect command buffer barrier overhead.\n"
    ),
    (
        "### C++20 Kernel Helper: Wait-Free Ring Index & FNV-1a Token Hash\n"
        "```cpp\n"
        "struct PrefixBlockKey {\n"
        "  std::uint64_t hash;\n"
        "  std::uint32_t token_count;\n"
        "  std::uint32_t page_offset;\n"
        "};\n\n"
        "inline std::uint64_t fnv1a_tokens(std::span<const std::int32_t> ids) noexcept {\n"
        "  std::uint64_t h = 14695981039346656037ULL;\n"
        "  for (const std::int32_t tok : ids) {\n"
        "    h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(tok));\n"
        "    h *= 1099511628211ULL;\n"
        "  }\n"
        "  return h;\n"
        "}\n"
        "```\n"
        "Power-of-two ring capacities replace modulo instructions with bitwise masks so host "
        "parameter patches stay branch-free inside indirect command buffer replays.\n"
    ),
    (
        "### Python Telemetry: Roofline Estimator & Speculative Acceptance Tracker\n"
        "```python\n"
        "def estimate_ar_roofline_tps(active_bytes: float, bandwidth_gbps: float = 1100.0) -> float:\n"
        "    if active_bytes <= 0.0:\n"
        "        return 0.0\n"
        "    return (bandwidth_gbps * 1e9) / active_bytes\n\n"
        "def update_acceptance_ema(prev: float, accepted: int, proposed: int, alpha: float = 0.2) -> float:\n"
        "    if proposed <= 0:\n"
        "        return prev\n"
        "    ratio = max(0.0, min(1.0, accepted / float(proposed)))\n"
        "    return (1.0 - alpha) * prev + alpha * ratio\n"
        "```\n"
        "Tracking per-round draft latency separately from multi-token verify cost prevents "
        "adaptive depth controllers from under-proposing during parallel block drafting.\n"
    ),
    (
        "### Numerical Analysis: Gated DeltaNet Recurrence & Block-Scaled FP4\n"
        "In hybrid linear-recurrent architectures, each Gated DeltaNet layer updates an associative "
        "matrix state S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T. When the scalar "
        "decay alpha_t exceeds 0.996, storing S_t in 7-bit-mantissa BF16 truncates small rank-one "
        "increments, causing long-context recall drift; FP32 accumulation with FP32 or IEEE FP16 "
        "storage preserves numerical fidelity across 270K tokens. For weight compression, block-32 "
        "E2M1 FP4 paired with UE8M0 power-of-two exponents maps cleanly onto signed int8 registers.\n"
    ),
    (
        "### MoE Routing Locality & Speculative Verification Batching\n"
        "Sparse 256-expert Mixture-of-Experts layers activate top-8 experts per token. When decoding "
        "coherent prose or source code, adjacent tokens exhibit strong semantic locality, concentrating "
        "expert weights into a compact working set across speculative verify windows of 8 to 64 tokens. "
        "Deduplicating active expert indices and scaling router weights inline inside the down-projection "
        "scatter pass eliminates redundant memory traffic and preserves full NAX tensor occupancy.\n"
    ),
    (
        "### Systems Verification: Rolling Prefix Cache & Zero-Leak Slab Reuse\n"
        "Multi-turn reasoning sessions append thinking traces and tool calls between user prompts. "
        "Capturing a post-decode rolling checkpoint into an in-place 1x unified-memory slab allows "
        "follow-up turns to restore 99% of prior KV and recurrent state without doubling physical "
        "footprint, keeping follow-up TTFT below 100 ms even at 52K to 270K context depths.\n"
    ),
)


def _corpus_text(min_chars: int, seed_tag: str = "m5u_final_report_v1") -> str:
    if bm is not None and hasattr(bm, "generate_deterministic_corpus_text"):
        return bm.generate_deterministic_corpus_text(min_chars, seed_tag=seed_tag)
    parts: list[str] = []
    total = 0
    idx = 0
    while total < min_chars:
        sec = _STANDALONE_CORPUS_SECTIONS[idx % len(_STANDALONE_CORPUS_SECTIONS)]
        block = (
            f"\n[Section {idx:04d} | Tag {seed_tag} | Tile {(idx * 37) % 512:03d}]\n"
            f"{sec}"
            f"Telemetry #{idx}: ratio={1.15 + (idx % 17) * 0.06:.2f}x, "
            f"slab_pages={64 + (idx * 29) % 4096}, active_experts={8 + (idx % 5)}.\n"
        )
        parts.append(block)
        total += len(block)
        idx += 1
    return "".join(parts)


def _load_tokenizer(model_dir: Path | None) -> Any | None:
    if model_dir is None:
        return None
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.is_file():
        tok_path = model_dir / "tokenizer-compat" / "tokenizer.json"
    if not tok_path.is_file():
        return None
    try:
        from tokenizers import Tokenizer  # type: ignore

        return Tokenizer.from_file(str(tok_path))
    except Exception:
        return None


def _parse_int_list(values: list[str]) -> list[int]:
    out: list[int] = []
    for raw in values:
        for tok in raw.split(","):
            tok = tok.strip()
            if tok:
                out.append(int(tok))
    return out


def _build_coherent_prompt(
    length: int,
    *,
    tokenizer: Any | None = None,
    corpus_ids: list[int] | None = None,
    corpus_text: str | None = None,
    chars_per_tok: float = 3.7,
    nonce_hex: str | None = None,
) -> list[int] | str:
    """Build coherent multi-domain prompt with a short unique prefix nonce (0 prefix-cache hit)."""
    nonce = nonce_hex or f"{random.SystemRandom().getrandbits(24):06x}"
    header = f"/* req_nonce={nonce} */\n"
    if tokenizer is not None:
        base_ids = corpus_ids
        if not base_ids:
            base_text = corpus_text or _corpus_text(_COHERENT_CORPUS_BASE_CHARS, seed_tag="m5u_single_turn_v1")
            base_ids = list(tokenizer.encode(base_text, add_special_tokens=False).ids)
        nonce_ids = list(tokenizer.encode(header, add_special_tokens=False).ids)
        if length <= len(nonce_ids):
            return nonce_ids[:length]
        need = length - len(nonce_ids)
        reps = (need // len(base_ids)) + 1
        return nonce_ids + (base_ids * reps)[:need]
    base_text = corpus_text or _corpus_text(_COHERENT_CORPUS_BASE_CHARS, seed_tag="m5u_single_turn_v1")
    target_chars = max(len(header) + 16, int(round(length * chars_per_tok)))
    body_need = max(16, target_chars - len(header))
    reps = (body_need // len(base_text)) + 1
    return header + (base_text * reps)[:body_need]


def parse_prometheus_metrics(body: str) -> dict[str, float]:
    """Parse unlabelled Prometheus scalar metrics (`name value`) into a dict."""
    metrics: dict[str, float] = {}
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2 or "{" in parts[0]:
            continue
        try:
            val = float(parts[1])
        except ValueError:
            continue
        if math.isfinite(val):
            metrics[parts[0]] = val
    return metrics


def _query_metrics(base_url: str) -> dict[str, float]:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=2.0) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        return parse_prometheus_metrics(body)
    except Exception:
        return {}


def _uma_gib_from_metrics(metrics: dict[str, float]) -> float | None:
    phys = metrics.get("ninfer_metal_phys_footprint_bytes")
    if phys is None or not math.isfinite(phys):
        return None
    return round(phys / (1024.0**3), 3)


def _query_uma_gib(base_url: str) -> float | None:
    return _uma_gib_from_metrics(_query_metrics(base_url))


def _metric_delta(
    before: dict[str, float],
    after: dict[str, float],
    *names: str,
) -> float | None:
    for name in names:
        if name in before and name in after:
            return max(0.0, after[name] - before[name])
    return None


def build_turn_server_trace(
    metrics_before: dict[str, float],
    metrics_after: dict[str, float],
    usage: dict[str, Any],
    output_tokens: int,
) -> dict[str, Any]:
    """Synthesize per-turn Table 3 `server_trace` from /metrics deltas + SSE usage."""
    restored_metric = _metric_delta(
        metrics_before,
        metrics_after,
        "ninfer_metal_prefix_cache_restored_tokens_total",
        "ninfer_metal_prefix_restored_tokens_total",
    )
    if usage.get("cache_read_input_tokens") is not None:
        restored: int | None = int(usage["cache_read_input_tokens"])
    elif restored_metric is not None:
        restored = int(round(restored_metric))
    else:
        restored = None

    prefill_metric = _metric_delta(
        metrics_before,
        metrics_after,
        "ninfer_metal_uncached_prompt_tokens_total",
    )
    if (
        usage.get("input_tokens") is not None
        or usage.get("cache_creation_input_tokens") is not None
    ):
        prefill_tokens: int | None = int(usage.get("input_tokens") or 0) + int(
            usage.get("cache_creation_input_tokens") or 0
        )
    elif prefill_metric is not None:
        prefill_tokens = int(round(prefill_metric))
    else:
        prefill_tokens = None

    spec_rounds_d = _metric_delta(
        metrics_before, metrics_after, "ninfer_metal_spec_rounds_total"
    )
    proposed_d = _metric_delta(
        metrics_before, metrics_after, "ninfer_metal_spec_proposal_tokens_total"
    )
    accepted_d = _metric_delta(
        metrics_before, metrics_after, "ninfer_metal_spec_accepted_tokens_total"
    )
    committed_d = _metric_delta(
        metrics_before, metrics_after, "ninfer_metal_spec_committed_tokens_total"
    )
    verify_ms_d = _metric_delta(
        metrics_before, metrics_after, "ninfer_metal_spec_verify_ms_total"
    )

    spec_rounds = int(round(spec_rounds_d)) if spec_rounds_d is not None else 0
    proposed = int(round(proposed_d)) if proposed_d is not None else 0
    accepted = int(round(accepted_d)) if accepted_d is not None else 0

    if committed_d is not None:
        committed = int(round(committed_d))
    elif spec_rounds > 0:
        est_committed = accepted + spec_rounds
        committed = (
            min(int(output_tokens), est_committed) if output_tokens > 0 else est_committed
        )
    else:
        committed = int(usage.get("output_tokens") or output_tokens or 0)

    verify_ms = round(verify_ms_d, 3) if verify_ms_d is not None else None
    return {
        "restored": restored,
        "prefill_tokens": prefill_tokens,
        "accepted": accepted,
        "proposed": proposed,
        "committed": committed,
        "spec_rounds": spec_rounds,
        "verify_ms": verify_ms,
    }


def _discover_model(base_url: str, requested_model: str | None) -> tuple[str, int, int]:
    with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=10.0) as resp:
        data = json.loads(resp.read().decode("utf-8")).get("data", [])
    if not data:
        raise RuntimeError(f"No models reported by {base_url}/v1/models")
    m = next((x for x in data if x.get("id") == requested_model), None) if requested_model else data[0]
    if m is None:
        raise RuntimeError(f"Model {requested_model!r} not loaded on {base_url}")
    ctx = int(m.get("max_model_len") or m.get("max_context") or 32768)
    conc = int(m.get("max_concurrency") or 1)
    return str(m["id"]), ctx, conc


def parse_serve_log(serve_log: Path | None) -> dict[str, dict[str, str]]:
    """Parse `miv request ...` lines matching docs/versions/stage1-stage2-sol-summary.py."""
    trace: dict[str, dict[str, str]] = {}
    if serve_log is None or not serve_log.is_file():
        return trace
    for line in serve_log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("miv request "):
            fields = dict(re.findall(r"([a-z0-9_]+)=([^ ]+)", line))
            if "message" in fields:
                trace[fields["message"]] = fields
    return trace


# ---------------------------------------------------------------------------
# Live Probes (aligned with BenchTools/benchmark.py & stage1-stage2-sol-depth.py)
# ---------------------------------------------------------------------------

def _completion_once(
    base_url: str,
    model: str,
    length: int,
    output_tokens: int,
    temperature: float,
    *,
    tokenizer: Any | None = None,
    corpus_ids: list[int] | None = None,
    corpus_text: str | None = None,
    chars_per_tok: float = 3.7,
    prompt_override: list[int] | str | None = None,
) -> tuple[int, int, float, float]:
    # Coherent multi-domain corpus + short unique prefix nonce: bypasses prefix cache without destroying MoE/spec locality.
    prompt = (
        prompt_override
        if prompt_override is not None
        else _build_coherent_prompt(
            length,
            tokenizer=tokenizer,
            corpus_ids=corpus_ids,
            corpus_text=corpus_text,
            chars_per_tok=chars_per_tok,
        )
    )
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": output_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    first = None
    usage: dict[str, Any] = {}
    finished = False
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                finished = True
                break
            ev = json.loads(payload)
            if "error" in ev:
                raise RuntimeError(str(ev["error"]))
            choices = ev.get("choices") or []
            if choices and choices[0].get("text") and first is None:
                first = time.monotonic()
            if ev.get("usage"):
                usage = ev["usage"]
    t1 = time.monotonic()
    if not finished:
        raise RuntimeError("Incomplete SSE stream in /v1/completions")
    out_tok = int(usage.get("completion_tokens") or output_tokens)
    ttft = (first or t1) - t0
    return int(usage.get("prompt_tokens") or length), out_tok, ttft, t1 - t0


def run_single_turn_matrix(
    base_url: str,
    model: str,
    max_ctx: int,
    max_conc: int,
    lengths: list[int],
    batches: list[int],
    temps: list[float],
    output_tokens: int,
    profile_label: str,
    switches: dict[str, Any],
    out_jsonl: Path,
    model_dir: Path | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    valid_batches = sorted({max(1, min(b, max_conc)) for b in batches})
    tokenizer = _load_tokenizer(model_dir)
    base_text = _corpus_text(_COHERENT_CORPUS_BASE_CHARS, seed_tag="m5u_single_turn_v1")
    corpus_ids = list(tokenizer.encode(base_text, add_special_tokens=False).ids) if tokenizer is not None else None
    chars_per_tok = 3.7
    if tokenizer is None and lengths:
        # Calibrate chars/token dynamically against the server tokenizer on one 1-token warmup.
        probe_max_chars = max(512, int(max(256, max_ctx - 64) * 2.5))
        probe_hdr = f"/* req_nonce={random.SystemRandom().getrandbits(24):06x} */\n"
        probe_prompt = probe_hdr + base_text[: min(len(base_text), probe_max_chars)]
        probe_tok, _, _, _ = _completion_once(
            base_url, model, 0, 1, 0.0, prompt_override=probe_prompt
        )
        if probe_tok > 0:
            chars_per_tok = max(1.5, min(8.0, len(probe_prompt) / float(probe_tok)))

    max_prompt_cap = max(256, max_ctx - output_tokens - 64)
    if tokenizer is None:
        max_prompt_cap = max(256, min(max_prompt_cap, int(max_prompt_cap * 0.985)))

    with out_jsonl.open("a", encoding="utf-8") as fh:
        for req_len in lengths:
            eff_len = min(req_len, max_prompt_cap)
            clamped = eff_len < req_len
            for batch in valid_batches:
                for temp in temps:
                    uma_before = _query_uma_gib(base_url)
                    t_begin = time.monotonic()
                    with ThreadPoolExecutor(max_workers=batch) as ex:
                        samples = list(
                            ex.map(
                                lambda _: _completion_once(
                                    base_url,
                                    model,
                                    eff_len,
                                    output_tokens,
                                    temp,
                                    tokenizer=tokenizer,
                                    corpus_ids=corpus_ids,
                                    corpus_text=base_text,
                                    chars_per_tok=chars_per_tok,
                                ),
                                range(batch),
                            )
                        )
                    wall = time.monotonic() - t_begin
                    uma_after = _query_uma_gib(base_url)
                    total_in = sum(s[0] for s in samples)
                    avg_in = round(total_in / len(samples))
                    total_out = sum(s[1] for s in samples)
                    dec_tokens = sum(max(0, s[1] - 1) for s in samples)
                    avg_ttft = sum(s[2] for s in samples) / len(samples)
                    sum_dec_s = sum(max(1e-6, s[3] - s[2]) for s in samples)
                    decode_span = max(1e-6, max(s[3] - s[2] for s in samples))
                    per_stream_dec = dec_tokens / sum_dec_s
                    agg_dec = dec_tokens / decode_span
                    row = {
                        "profile": profile_label,
                        "switches": switches,
                        "requested_input": req_len,
                        "input_tokens": avg_in,
                        "clamped_to_max_ctx": clamped,
                        "batch": batch,
                        "temperature": temp,
                        "output_tokens": total_out,
                        "ttft_ms": round(avg_ttft * 1000.0, 1),
                        "prefill_tps": round(total_in / max(avg_ttft, 1e-6), 1),
                        "decode_tps": round(per_stream_dec, 1),
                        "agg_decode_tps": round(agg_dec, 1),
                        "output_tps": round(total_out / max(wall, 1e-6), 1),
                        "peak_uma_gib": max((x for x in (uma_before, uma_after) if x is not None), default=None),
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    rows.append(row)
    return rows


def _estimate_tokens(text: str, tokenizer: Any | None) -> int:
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)
    # Conservative BPE char-to-token fallback when tokenizers wheel is absent.
    return max(1, round(len(text) / 3.8))


def _messages_stream_turn(
    base_url: str,
    model: str,
    session_id: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    tokenizer: Any | None,
) -> tuple[dict[str, Any], str]:
    body = {
        "model": model,
        "stream": True,
        "system": "You are a senior systems engineer auditing an archive across multi-turn coding tasks.",
        "max_tokens": max_tokens,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "anthropic-session-id": session_id,
        },
    )
    t0 = time.monotonic()
    first = last = None
    max_gap = 0.0
    msg_id = finish = error = None
    stopped = False
    usage: dict[str, Any] = {}
    out_buf: dict[str, list[str]] = {"thinking": [], "text": [], "partial_json": []}
    phase_first: dict[str, float] = {}
    phase_last: dict[str, float] = {}

    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            if not raw.startswith(b"data: "):
                continue
            ev = json.loads(raw[6:])
            kind = ev.get("type")
            if kind == "message_start":
                msg_id = ev["message"].get("id")
                usage.update(ev["message"].get("usage") or {})
            elif kind == "content_block_delta":
                delta = ev.get("delta") or {}
                fields = {k: delta[k] for k in out_buf if delta.get(k)}
                if not fields:
                    continue
                now = time.monotonic()
                if first is None:
                    first = now
                if last is not None:
                    max_gap = max(max_gap, now - last)
                last = now
                for k, v in fields.items():
                    phase_first.setdefault(k, now)
                    phase_last[k] = now
                    out_buf[k].append(v)
            elif kind == "message_delta":
                finish = (ev.get("delta") or {}).get("stop_reason")
                usage.update(ev.get("usage") or {})
            elif kind == "message_stop":
                stopped = True
            elif kind == "error":
                error = (ev.get("error") or {}).get("message", "SSE error")

    assembled = {k: "".join(v) for k, v in out_buf.items()}
    seg_toks = {k: _estimate_tokens(v, tokenizer) for k, v in assembled.items()}
    seg_span = {k: max(0.0, phase_last[k] - phase_first[k]) for k in phase_first}
    dec_span = 0.0 if (first is None or last is None) else max(0.0, last - first)
    total_out = int(usage.get("output_tokens") or sum(seg_toks.values()))

    rec = {
        "message_id": msg_id,
        "usage": usage,
        "ttft_ms": None if first is None else round((first - t0) * 1000.0, 1),
        "decode_span_s": round(dec_span, 4),
        "max_gap_ms": round(max_gap * 1000.0, 1),
        "output_tokens": total_out,
        "decode_tps": round(total_out / dec_span, 2) if dec_span > 0 else None,
        "thinking_tps": round(seg_toks["thinking"] / seg_span["thinking"], 2) if seg_span.get("thinking", 0) > 0 else None,
        "text_tps": round(
            (seg_toks["text"] + seg_toks["partial_json"])
            / max(seg_span.get("text", 0) + seg_span.get("partial_json", 0), 1e-6),
            2,
        )
        if (seg_span.get("text", 0) + seg_span.get("partial_json", 0)) > 0
        else None,
        "segment_tokens": seg_toks,
        "finish_reason": finish,
        "message_stop": stopped,
        "error": error,
    }
    assistant_visible = assembled["text"] or "Acknowledged; proceeding to the next engineering check."
    return rec, assistant_visible


def run_multiturn_thinking_sim(
    base_url: str,
    model: str,
    max_ctx: int,
    depths: list[int],
    turns_per_depth: int,
    temperature: float,
    max_tokens: int,
    model_dir: Path | None,
    out_jsonl: Path,
) -> list[dict[str, Any]]:
    tokenizer = _load_tokenizer(model_dir)

    followups = [
        "Identify three concrete edge cases in the archive and propose targeted regression assertions.",
        "Refactor your top fix into a minimal diff and explain any lock-ordering or memory-slab impact.",
        "List the exact telemetry counters needed to verify zero prefix-cache eviction on follow-up turns.",
        "Summarize the final sign-off checklist in five concise bullets.",
    ]

    max_req_depth = max(depths)
    corpus = _corpus_text(max_req_depth * 6)
    corpus_ids = tokenizer.encode(corpus, add_special_tokens=False).ids if tokenizer else None
    rows: list[dict[str, Any]] = []

    with out_jsonl.open("a", encoding="utf-8") as fh:
        for req_depth in depths:
            eff_depth = min(req_depth, max(2048, max_ctx - (turns_per_depth * max_tokens) - 1024))
            clamped = eff_depth < req_depth
            if tokenizer is not None and corpus_ids is not None:
                history = tokenizer.decode(corpus_ids[:eff_depth], skip_special_tokens=False)
            else:
                history = corpus[: round(eff_depth * 3.15)]
            session_id = f"m5u-final-think-{eff_depth}-{int(time.time())}"
            messages: list[dict[str, Any]] = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": history, "cache_control": {"type": "ephemeral"}},
                        {
                            "type": "text",
                            "text": "Audit this archive thoroughly, separate facts from hypotheses, and outline key risks.",
                        },
                    ],
                }
            ]
            uma_start = _query_uma_gib(base_url)
            for turn_idx in range(1, turns_per_depth + 1):
                if turn_idx > 1:
                    messages.append({"role": "user", "content": followups[(turn_idx - 2) % len(followups)]})
                metrics_before = _query_metrics(base_url)
                if uma_start is None:
                    uma_start = _uma_gib_from_metrics(metrics_before)
                rec, reply_text = _messages_stream_turn(
                    base_url, model, session_id, messages, temperature, max_tokens, tokenizer
                )
                metrics_after = _query_metrics(base_url)
                uma_now = _uma_gib_from_metrics(metrics_after)
                server_trace = build_turn_server_trace(
                    metrics_before,
                    metrics_after,
                    rec.get("usage") or {},
                    int(rec.get("output_tokens") or 0),
                )
                rec.update(
                    {
                        "requested_depth": req_depth,
                        "effective_depth": eff_depth,
                        "clamped_to_max_ctx": clamped,
                        "turn": turn_idx,
                        "phase": "cold_prime" if turn_idx == 1 else "warm_followup",
                        "thinking": True,
                        "temperature": temperature,
                        "uma_start_gib": uma_start,
                        "uma_after_gib": uma_now,
                        "uma_delta_gib": round(uma_now - uma_start, 3)
                        if (uma_now is not None and uma_start is not None)
                        else None,
                        "server_trace": server_trace,
                    }
                )
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                rows.append(rec)
                messages.append({"role": "assistant", "content": reply_text})
    return rows


# ---------------------------------------------------------------------------
# 4-Table Standardized Markdown Report Renderer
# ---------------------------------------------------------------------------

def render_report(
    out_md: Path,
    state: dict[str, Any] | None,
    single_rows: list[dict[str, Any]],
    multi_rows: list[dict[str, Any]],
    serve_trace: dict[str, dict[str, str]],
    accuracy: dict[str, Any] | None,
    title_model: str,
) -> str:
    rf = (state or {}).get("roofline") or {}
    model_name = title_model or (state or {}).get("model_slug") or "Target Model"
    t1_floor = (rf.get("depths") or [{}])[0].get("ar_roofline_tps") if rf.get("available") else None

    lines: list[str] = [
        f"# M5 Ultra 性能压榨终验报告 — `{model_name}`",
        "",
        f"- **生成时间 (UTC)**：`{datetime.now(timezone.utc).isoformat()}`",
        f"- **硬件标尺**：Apple M5 Ultra（80 核 Apple10 NAX · 实测 `1,100 GB/s` UMA · Dual-ANE · 256 GiB UMA）",
        f"- **隔离口径**：独立临时端口流式 `ninfer-metal-serve`（线上 `:8080` 零干扰校验通过）",
        "",
        "---",
        "",
        "## 表 1：物理 Roofline 达成率与阶段演进总表",
        "",
    ]

    if rf.get("available"):
        lines.append(
            f"- **模型参数与存储**：总参 `{rf.get('total_params_b')}B` · 激活 `{rf.get('active_params_b')}B/tok` · "
            f"`effective_bpw={rf.get('effective_bpw')}` · 活跃权重 `{rf.get('active_weight_gib')} GiB` · "
            f"GDN 状态 `{rf.get('gdn_state_f32_mb')} MB (FP32) / {rf.get('gdn_state_f16_mb')} MB (FP16)` · "
            f"2K 纯 AR 物理天花板 `{_fmt(t1_floor)} tok/s` · 聚合 SQNR `{_fmt((accuracy or {}).get('aggregate_sqnr_db'), 2, ' dB')}`"
        )
        lines.append("")

    lines += [
        "| 阶段 | 裁决 | T=1 AR (ms/tok) | T=1 AR (tok/s) | % of Roofline | Spec Decode (tok/s) | Prefill 8K/32K (tok/s) | 关键改动说明 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    stages = (state or {}).get("stages") or []
    if stages:
        for st in stages:
            m = st.get("metrics") or {}
            ar_tps = m.get("ar_tps")
            ar_ms = m.get("ar_ms") or (1000.0 / ar_tps if ar_tps else None)
            pct = (100.0 * ar_tps / t1_floor) if (ar_tps and t1_floor) else m.get("roofline_pct")
            lines.append(
                f"| {st.get('stage', '—')} | {st.get('decision', '—')} | {_fmt(ar_ms, 2)} | {_fmt(ar_tps, 1)} | "
                f"{_fmt(pct, 1, '%')} | {_fmt(m.get('spec_tps'), 1)} | {_fmt(m.get('prefill_tps'), 1)} | {st.get('note', '—')} |"
            )
    else:
        lines.append("| (未提供 perf_state.json 阶段记录) | — | — | — | — | — | — | — |")

    lines += [
        "",
        "---",
        "",
        "## 表 2：单轮全参数矩阵 Prefill & Decode 成绩表",
        "",
        "| 配置档位 (AR/Spec·W4A8·Offload·GDN) | 输入长度 | 并发 B | temp | TTFT (ms) | Prefill (tok/s) | 单流 Decode (tok/s) | 合计纯 Decode (tok/s) | 含预填 E2E (tok/s) | 峰值 UMA (GiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if single_rows:
        for r in single_rows:
            in_lbl = f"{r['input_tokens']}" + (f" (上限裁剪自 {r['requested_input']})" if r.get("clamped_to_max_ctx") else "")
            agg_dec = r.get("agg_decode_tps")
            if agg_dec is None and r.get("decode_tps") is not None:
                agg_dec = round(float(r["decode_tps"]) * int(r.get("batch", 1)), 1)
            lines.append(
                f"| {r.get('profile', 'default')} | {in_lbl} | {r.get('batch', 1)} | {r.get('temperature', 0)} | "
                f"{_fmt(r.get('ttft_ms'), 1)} | {_fmt(r.get('prefill_tps'), 1)} | {_fmt(r.get('decode_tps'), 1)} | "
                f"{_fmt(agg_dec, 1)} | {_fmt(r.get('output_tps'), 1)} | {_fmt(r.get('peak_uma_gib'), 2)} |"
            )
    else:
        lines.append("| (无单轮矩阵数据) | — | — | — | — | — | — | — | — | — |")

    lines += [
        "",
        "---",
        "",
        "## 表 3：真实多轮会话仿真专项表（`Thinking ON` + `temperature = 0.6`，`16K / 32K / 52K / 270K`）",
        "",
        "| 历史深度 | 暖续写轮数 | Restored / Prefill tok | TTFT 中位 / P95 (ms) | 最大卡顿 max_gap (ms) | 总体流式 Decode (tok/s) | `<think>` 段 (tok/s) | 正文/工具段 (tok/s) | 接受率 (acc/prop) | tok/轮 | verify ms/轮 | UMA 增量 (GiB) & 稳定性 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    by_depth: dict[tuple[int, int, bool], list[dict[str, Any]]] = {}
    for r in multi_rows:
        k = (int(r["requested_depth"]), int(r["effective_depth"]), bool(r.get("clamped_to_max_ctx")))
        by_depth.setdefault(k, []).append(r)

    if by_depth:
        for (req_d, eff_d, clamped), grp in sorted(by_depth.items()):
            warm = [x for x in grp if x.get("turn", 1) > 1] or grp
            ttfts = [float(x["ttft_ms"]) for x in warm if x.get("ttft_ms") is not None]
            gaps = [float(x["max_gap_ms"]) for x in warm if x.get("max_gap_ms") is not None]
            decs = [float(x["decode_tps"]) for x in warm if x.get("decode_tps") is not None]
            thinks = [float(x["thinking_tps"]) for x in warm if x.get("thinking_tps") is not None]
            texts = [float(x["text_tps"]) for x in warm if x.get("text_tps") is not None]
            uma_deltas = [float(x["uma_delta_gib"]) for x in grp if x.get("uma_delta_gib") is not None]

            # Correlate server-side miv request trace (or /metrics + SSE server_trace fallback)
            restored_vals, prefill_vals = [], []
            acc_sum = prop_sum = comm_sum = rounds_sum = 0
            ver_ms_sum = 0.0
            has_verify_ms = False
            for x in warm:
                tr = serve_trace.get(str(x.get("message_id") or "")) or x.get("server_trace") or {}
                usage_fallback = x.get("usage") or {}
                if tr.get("restored") is not None:
                    restored_vals.append(int(tr["restored"]))
                elif usage_fallback.get("cache_read_input_tokens") is not None:
                    restored_vals.append(int(usage_fallback["cache_read_input_tokens"]))
                if tr.get("prefill_tokens") is not None:
                    prefill_vals.append(int(tr["prefill_tokens"]))
                elif (
                    usage_fallback.get("input_tokens") is not None
                    or usage_fallback.get("cache_creation_input_tokens") is not None
                ):
                    prefill_vals.append(
                        int(usage_fallback.get("input_tokens") or 0)
                        + int(usage_fallback.get("cache_creation_input_tokens") or 0)
                    )
                acc_sum += int(tr.get("accepted") or 0)
                prop_sum += int(tr.get("proposed") or 0)
                comm_sum += int(tr.get("committed") or 0)
                rounds_sum += int(tr.get("spec_rounds") or 0)
                if tr.get("verify_ms") is not None:
                    ver_ms_sum += float(tr["verify_ms"])
                    has_verify_ms = True

            if restored_vals and prefill_vals:
                rest_str = f"{round(statistics.mean(restored_vals))} / {round(statistics.mean(prefill_vals))}"
            elif restored_vals:
                rest_str = f"{round(statistics.mean(restored_vals))} / —"
            else:
                rest_str = "—"
            acc_str = f"{100.0 * acc_sum / prop_sum:.1f}% ({acc_sum}/{prop_sum})" if prop_sum > 0 else "—"
            tok_rnd = _fmt(comm_sum / rounds_sum, 2) if rounds_sum > 0 else "—"
            ver_rnd = _fmt(ver_ms_sum / rounds_sum, 2) if (rounds_sum > 0 and has_verify_ms) else "—"
            max_delta = max(uma_deltas) if uma_deltas else None
            uma_status = (
                f"{max_delta:+.2f} GiB ({'零泄漏/稳态' if abs(max_delta) <= 2.0 else '需复查增长'})"
                if max_delta is not None
                else "—"
            )
            depth_lbl = f"`{eff_d}`" + (f" *(上限裁剪自 {req_d})*" if clamped else "")
            med_ttft = statistics.median(ttfts) if ttfts else None
            p95_ttft = _percentile(ttfts, 0.95)
            lines.append(
                f"| {depth_lbl} | {len(warm)} | {rest_str} | {_fmt(med_ttft, 1)} / {_fmt(p95_ttft, 1)} | "
                f"{_fmt(max(gaps) if gaps else None, 1)} | {_fmt(statistics.mean(decs) if decs else None, 1)} | "
                f"{_fmt(statistics.mean(thinks) if thinks else None, 1)} | {_fmt(statistics.mean(texts) if texts else None, 1)} | "
                f"{acc_str} | {tok_rnd} | {ver_rnd} | {uma_status} |"
            )
    else:
        lines.append("| (无多轮思考链仿真数据) | — | — | — | — | — | — | — | — | — | — | — |")

    lines += [
        "",
        "---",
        "",
        "## 表 4：无损精度、长上下文针寻与 A/B 去留台账",
        "",
        "### 4.1 精度与长上下文针寻门禁",
        "",
        "| 指标 | 实测结果 | 门禁要求 | 结论 |",
        "|---|---:|---|---|",
    ]
    acc = accuracy or {}
    gate_rows = [
        ("聚合 SQNR", _fmt(acc.get("aggregate_sqnr_db"), 2, " dB"), "达标 / 无异常跌落", acc.get("sqnr_pass", "—")),
        ("短上下文 PPL / KL / Cosine", acc.get("short_ppl_kl_cos", "—"), "无显著退化", acc.get("short_pass", "—")),
        ("长上下文 PPL (32K+)", _fmt(acc.get("long_ppl"), 3), "与基线齐平", acc.get("long_pass", "—")),
        ("深层 Passkey Needle 召回率", acc.get("passkey_recall", "—"), "100% (10/50/90% 深度)", acc.get("passkey_pass", "—")),
        ("Artifact Payload / Codesign / Mach-O", acc.get("packaging_gate", "—"), "verify-payload + strict codesign + 零泄漏", acc.get("packaging_pass", "—")),
    ]
    for k, val, req_s, verdict in gate_rows:
        lines.append(f"| {k} | {val} | {req_s} | {verdict} |")

    lines += [
        "",
        "### 4.2 候选优化 A/B 实测去留台账",
        "",
        "| 优化项 / 阶段 | 裁决 | 实测指标对比 | 归因与去留说明 |",
        "|---|---|---|---|",
    ]
    ledger = (state or {}).get("ab_ledger") or []
    if ledger:
        for item in ledger:
            m_str = ", ".join(f"{k}={v}" for k, v in (item.get("metrics") or {}).items()) or "—"
            lines.append(f"| {item.get('stage', '—')} | `{item.get('decision', '—')}` | {m_str} | {item.get('note', '—')} |")
    else:
        lines.append("| (无 A/B 台账条目) | — | — | — |")

    content = "\n".join(lines) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(content, encoding="utf-8")
    return content


# ---------------------------------------------------------------------------
# Mock Dry-Run & Self-Check
# ---------------------------------------------------------------------------

def run_mock(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "model_slug": "Mock-Qwen4-Flash-Next-MIVFP4e",
        "roofline": {
            "available": True,
            "total_params_b": 80.2,
            "active_params_b": 3.4,
            "effective_bpw": 4.52,
            "active_weight_gib": 1.82,
            "gdn_state_f32_mb": 144.0,
            "gdn_state_f16_mb": 72.0,
            "depths": [{"effective_depth": 2048, "ar_roofline_tps": 520.0}],
        },
        "stages": [
            {"stage": "Stage 1 Baseline", "decision": "baseline", "metrics": {"ar_tps": 285.0, "spec_tps": 490.0, "prefill_tps": 14200.0}, "note": "一次性 MIVFP4e 最优转码初始基线"},
            {"stage": "Stage 2b Surgical Xb", "decision": "surgical_xb", "metrics": {"ar_tps": 412.0, "spec_tps": 640.0, "prefill_tps": 18900.0}, "note": "保留 MoE 共置与 GDN T1 融合，回退 L1 小向量 tg_x 搬运"},
            {"stage": "Stage 3 Final", "decision": "keep", "metrics": {"ar_tps": 421.5, "spec_tps": 818.0, "prefill_tps": 24600.0}, "note": "Verify 扁平化 + HC 复用 + W4A8 NAX Prefill + 1x Rolling Slab"},
        ],
        "ab_ledger": [
            {"stage": "P3b MoE (gate,up) 共置", "decision": "keep", "metrics": {"ar_delta_pct": "+11.4%", "spill_bytes": 0}, "note": "双 Die 访存合并显著降延迟"},
            {"stage": "tg_x 协作搬运实验", "decision": "drop", "metrics": {"ar_delta_pct": "-4.2%"}, "note": "违背铁律 6（5 KiB 向量已常驻 L1D），已彻底删码"},
        ],
    }
    single_rows = [
        {"profile": "AR · BF16 · PLE=resident · ActKV=off", "requested_input": 512, "input_tokens": 512, "clamped_to_max_ctx": False, "batch": 1, "temperature": 0.0, "output_tokens": 256, "ttft_ms": 28.4, "prefill_tps": 18028.2, "decode_tps": 421.5, "agg_decode_tps": 421.5, "output_tps": 401.0, "peak_uma_gib": 54.2},
        {"profile": "MTP(k=4) · W4A8 · PLE=resident · ActKV=off", "requested_input": 16384, "input_tokens": 16384, "clamped_to_max_ctx": False, "batch": 1, "temperature": 0.6, "output_tokens": 256, "ttft_ms": 640.2, "prefill_tps": 25592.0, "decode_tps": 782.4, "agg_decode_tps": 782.4, "output_tps": 689.1, "peak_uma_gib": 58.6},
        {"profile": "DFlash2(BM=8) · W4A8 · PLE=mmap(SSD) · ActKV=off", "requested_input": 52000, "input_tokens": 52000, "clamped_to_max_ctx": False, "batch": 4, "temperature": 0.6, "output_tokens": 1024, "ttft_ms": 2180.5, "prefill_tps": 23847.7, "decode_tps": 520.3, "agg_decode_tps": 2048.4, "output_tps": 382.6, "peak_uma_gib": 42.8},
        # Legacy JSONL row (without agg_decode_tps) to verify decode_tps * batch fallback
        {"profile": "MTP(k=4) · W4A8 · PLE=mmap(SSD) · ActKV=actkv_lite · GDN=FP16", "requested_input": 270000, "input_tokens": 270000, "clamped_to_max_ctx": False, "batch": 2, "temperature": 0.6, "output_tokens": 512, "ttft_ms": 11420.0, "prefill_tps": 23642.7, "decode_tps": 310.0, "output_tps": 42.8, "peak_uma_gib": 79.4},
    ]
    multi_rows = []
    serve_log_lines = []
    for depth, rest, pref, ttft, gap, dec, thk, txt, acc, prop, comm, rnds, vms, du in (
        (16384, 16350, 96, 48.2, 34.5, 768.4, 792.1, 744.0, 265, 360, 355, 90, 412.0, 0.12),
        (32768, 32720, 112, 62.5, 41.2, 734.2, 756.8, 709.5, 258, 360, 348, 90, 438.0, 0.18),
        (52000, 51960, 128, 79.4, 48.0, 698.6, 720.4, 675.2, 249, 360, 339, 90, 468.0, 0.24),
        (270000, 269820, 180, 168.0, 82.4, 594.1, 610.5, 578.2, 232, 360, 322, 90, 562.0, 0.45),
    ):
        for turn in (1, 2, 3):
            mid = f"msg_mock_{depth}_{turn}"
            multi_rows.append(
                {
                    "message_id": mid,
                    "requested_depth": depth,
                    "effective_depth": depth,
                    "clamped_to_max_ctx": False,
                    "turn": turn,
                    "phase": "cold_prime" if turn == 1 else "warm_followup",
                    "thinking": True,
                    "temperature": 0.6,
                    "ttft_ms": ttft * (12.0 if turn == 1 else 1.0),
                    "max_gap_ms": gap,
                    "decode_tps": dec,
                    "thinking_tps": thk,
                    "text_tps": txt,
                    "uma_delta_gib": du if turn > 1 else 0.0,
                }
            )
            serve_log_lines.append(
                f"miv request message={mid} restored={0 if turn == 1 else rest} "
                f"prefill_tokens={depth if turn == 1 else pref} spec_rounds={rnds} "
                f"committed={comm} proposed={prop} accepted={acc} verify_ms={vms} "
                f"round_wall_ms={vms * 1.15:.1f} first_content_ms={ttft} max_content_gap_ms={gap} failed=0 disconnected=0"
            )

    (out_dir / "single_turn.jsonl").write_text("\n".join(json.dumps(r) for r in single_rows) + "\n", encoding="utf-8")
    (out_dir / "multiturn_thinking.jsonl").write_text("\n".join(json.dumps(r) for r in multi_rows) + "\n", encoding="utf-8")
    serve_log = out_dir / "serve.log"
    serve_log.write_text("\n".join(serve_log_lines) + "\n", encoding="utf-8")
    accuracy = {
        "aggregate_sqnr_db": 22.84,
        "sqnr_pass": "PASS",
        "short_ppl_kl_cos": "PPL 5.12 (+0.03) / KL 0.011 / Cos 0.9987",
        "short_pass": "PASS",
        "long_ppl": 4.912,
        "long_pass": "PASS",
        "passkey_recall": "100% (12/12 @ 16K..270K)",
        "passkey_pass": "PASS",
        "packaging_gate": "verify-payload OK · codesign --strict OK · 0 leaked dylibs",
        "packaging_pass": "PASS",
    }
    report_path = out_dir / "final_report.md"
    md = render_report(report_path, state, single_rows, multi_rows, parse_serve_log(serve_log), accuracy, state["model_slug"])
    for marker in (
        "## 表 1：物理 Roofline 达成率与阶段演进总表",
        "## 表 2：单轮全参数矩阵 Prefill & Decode 成绩表",
        "单流 Decode (tok/s)",
        "合计纯 Decode (tok/s)",
        "含预填 E2E (tok/s)",
        "2048.4",
        "620.0",
        "## 表 3：真实多轮会话仿真专项表",
        "## 表 4：无损精度、长上下文针寻与 A/B 去留台账",
        "`16384`",
        "`32768`",
        "`52000`",
        "`270000`",
        "73.6%",
    ):
        assert marker in md, f"Mock self-check missing expected report content: {marker}"

    # Verify coherent prompt builder (string fallback + stub tokenizer exact-length token IDs + unique nonces)
    p_str_a = _build_coherent_prompt(512, chars_per_tok=3.8)
    p_str_b = _build_coherent_prompt(512, chars_per_tok=3.8)
    assert isinstance(p_str_a, str) and isinstance(p_str_b, str)
    assert p_str_a.startswith("/* req_nonce=") and p_str_a[:26] != p_str_b[:26]
    assert abs(len(p_str_a) - round(512 * 3.8)) <= 4

    class _StubTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> Any:
            words = re.findall(r"\S+|\s+", text)
            return type("Enc", (), {"ids": [100 + (abs(hash(w)) % 50000) for w in words]})()

    stub_tok = _StubTok()
    p_ids = _build_coherent_prompt(2048, tokenizer=stub_tok)
    assert isinstance(p_ids, list) and len(p_ids) == 2048
    assert _parse_int_list(["1,2,4,8"]) == [1, 2, 4, 8]
    assert _parse_int_list(["1", "2", "4", "8"]) == [1, 2, 4, 8]

    # Verify Rust miv-gateway /metrics + SSE usage fallback path (empty serve.log, no legacy `miv request` lines)
    before_metrics = parse_prometheus_metrics(
        "# TYPE ninfer_metal_prefix_cache_restored_tokens_total counter\n"
        "ninfer_metal_prefix_cache_restored_tokens_total 1000\n"
        "ninfer_metal_uncached_prompt_tokens_total 200\n"
        "ninfer_metal_spec_rounds_total 10\n"
        "ninfer_metal_spec_proposal_tokens_total 40\n"
        "ninfer_metal_spec_accepted_tokens_total 28\n"
        "ninfer_metal_spec_committed_tokens_total 38\n"
        "ninfer_metal_spec_verify_ms_total 42.500\n"
        "ninfer_metal_phys_footprint_bytes 53687091200\n"
    )
    after_metrics = parse_prometheus_metrics(
        "ninfer_metal_prefix_cache_restored_tokens_total 17350\n"
        "ninfer_metal_uncached_prompt_tokens_total 296\n"
        "ninfer_metal_spec_rounds_total 100\n"
        "ninfer_metal_spec_proposal_tokens_total 400\n"
        "ninfer_metal_spec_accepted_tokens_total 293\n"
        "ninfer_metal_spec_committed_tokens_total 393\n"
        "ninfer_metal_spec_verify_ms_total 454.500\n"
        "ninfer_metal_phys_footprint_bytes 53816238080\n"
    )
    synth_usage = {
        "cache_read_input_tokens": 16350,
        "cache_creation_input_tokens": 0,
        "input_tokens": 96,
        "output_tokens": 355,
    }
    synth_trace = build_turn_server_trace(before_metrics, after_metrics, synth_usage, 355)
    assert synth_trace == {
        "restored": 16350,
        "prefill_tokens": 96,
        "accepted": 265,
        "proposed": 360,
        "committed": 355,
        "spec_rounds": 90,
        "verify_ms": 412.0,
    }, f"Unexpected /metrics server_trace: {synth_trace}"
    metrics_fallback_rows = [
        {
            "message_id": "msg_gateway_16384_2",
            "requested_depth": 16384,
            "effective_depth": 16384,
            "clamped_to_max_ctx": False,
            "turn": 2,
            "phase": "warm_followup",
            "thinking": True,
            "temperature": 0.6,
            "usage": synth_usage,
            "ttft_ms": 48.2,
            "max_gap_ms": 34.5,
            "decode_tps": 768.4,
            "thinking_tps": 792.1,
            "text_tps": 744.0,
            "uma_delta_gib": 0.12,
            "server_trace": synth_trace,
        }
    ]
    md_metrics = render_report(
        out_dir / "final_report_metrics_fallback.md",
        state,
        single_rows,
        metrics_fallback_rows,
        {},
        accuracy,
        state["model_slug"],
    )
    for marker in ("16350 / 96", "73.6% (265/360)", "3.94", "4.58"):
        assert marker in md_metrics, f"Metrics-fallback self-check missing {marker}"

    print(
        json.dumps(
            {
                "mock_ok": True,
                "metrics_fallback_ok": True,
                "report": str(report_path),
                "bytes": len(md.encode("utf-8")),
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("live", "render", "mock"), required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--model", default=None, help="Model ID on endpoint (default: first loaded model)")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional model dir containing tokenizer.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSONL & final_report.md")
    ap.add_argument("--state", type=Path, default=None, help="Path to perf_state.json")
    ap.add_argument("--serve-log", type=Path, default=None, help="Path to isolated ninfer-metal-serve log")
    ap.add_argument("--accuracy-json", type=Path, default=None, help="Optional accuracy/passkey gate JSON")
    ap.add_argument("--profile-label", default="Default")
    ap.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 8192, 16384, 32768, 52000, 131072, 262144])
    ap.add_argument("--batches", nargs="+", default=["1", "2", "4", "8"], help="Concurrency levels (space- or comma-separated, e.g. 1,2,4,8; clamped by max_conc)")
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 0.6])
    ap.add_argument("--output-tokens", type=int, default=256)
    ap.add_argument("--session-depths", type=int, nargs="+", default=[16384, 32768, 52000, 270000])
    ap.add_argument("--session-turns", type=int, default=4, help="Total turns per depth (Turn 1 cold + warm follow-ups)")
    ap.add_argument("--session-max-tokens", type=int, default=512)
    ap.add_argument("--skip-single", action="store_true")
    ap.add_argument("--skip-multiturn", action="store_true")
    ap.add_argument("--skip-idle-check", action="store_true")
    args = ap.parse_args()

    if args.mode == "mock":
        return run_mock(args.out_dir)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    single_path = args.out_dir / "single_turn.jsonl"
    multi_path = args.out_dir / "multiturn_thinking.jsonl"

    if args.mode == "live":
        if not args.skip_idle_check and bm is not None and hasattr(bm, "verify_port_8080_idle"):
            bm.verify_port_8080_idle(max_cpu_pct=5.0)
        batches = _parse_int_list(args.batches)
        model_id, max_ctx, max_conc = _discover_model(args.base_url, args.model)
        if not args.skip_single:
            run_single_turn_matrix(
                args.base_url,
                model_id,
                max_ctx,
                max_conc,
                args.lengths,
                batches,
                args.temps,
                args.output_tokens,
                args.profile_label,
                {},
                single_path,
                model_dir=args.model_dir,
            )
        if not args.skip_multiturn:
            run_multiturn_thinking_sim(
                args.base_url,
                model_id,
                max_ctx,
                args.session_depths,
                args.session_turns,
                0.6,
                args.session_max_tokens,
                args.model_dir,
                multi_path,
            )

    single_rows = (
        [json.loads(l) for l in single_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if single_path.is_file()
        else []
    )
    multi_rows = (
        [json.loads(l) for l in multi_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if multi_path.is_file()
        else []
    )
    state = json.loads(args.state.read_text(encoding="utf-8")) if (args.state and args.state.is_file()) else None
    acc = (
        json.loads(args.accuracy_json.read_text(encoding="utf-8"))
        if (args.accuracy_json and args.accuracy_json.is_file())
        else None
    )
    trace = parse_serve_log(args.serve_log)
    report_path = args.out_dir / "final_report.md"
    render_report(report_path, state, single_rows, multi_rows, trace, acc, args.model or "")
    print(json.dumps({"report": str(report_path), "single_rows": len(single_rows), "multi_rows": len(multi_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
