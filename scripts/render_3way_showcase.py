#!/usr/bin/env python3
"""Render measured 3-way M5 Ultra benchmark results into dashboard.html, static SVGs, and JSON."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import escape
import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    (
        "qwen38-27b",
        "Qwen3.8-27B",
        "Arch-2 · 3:1 GDN + GQA Dense (27B · 512K Config)",
        "Arch-2 · 3:1 GDN + GQA 稠密 (27B · 512K 基础配置)",
        "B = 1–4",
        4,
        ["≤512", "4K", "16K", "32K", "64K", "70K", "128K", "256K", "512K"],
    ),
    (
        "qwen38-flash-next",
        "Qwen3.8-Flash-Next",
        "Arch-3a · GDN + QSA + 4-Stream HC + PLE (180B-A6B, 512×10, H=2560)",
        "Arch-3a · GDN + QSA + 4-Stream HC + PLE (180B-A6B, 512×10, H=2560)",
        "B = 1–4",
        4,
        ["≤512", "4K", "16K", "32K", "64K", "70K", "128K", "256K"],
    ),
    (
        "qwen4-35b-a3b",
        "Qwen4-35B-A3B",
        "Arch-3b · GDN + QSA + 4-Stream HC + PLE (35B-A3B, 256×8, H=2048)",
        "Arch-3b · GDN + QSA + 4-Stream HC + PLE (35B-A3B, 256×8, H=2048)",
        "B = 1–4 (Batch 8)",
        4,
        ["≤512", "4K", "16K", "32K", "64K", "70K", "128K", "256K"],
    ),
]

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', 'Helvetica Neue', Arial, sans-serif"
FONT_MONO = "'SF Mono', ui-monospace, SFMono-Regular, Menlo, monospace"
C_BG = "#ffffff"
C_PANEL = "#ffffff"
C_BORDER = "#cbd5e1"
C_GRID = "#e2e8f0"
C_INK = "#0f172a"
C_SUB = "#334155"
C_MUTE = "#64748b"
C_MIV = "#059669"
C_MIV_TXT = "#047857"
C_SPL = "#2563eb"
C_SPL_TXT = "#1d4ed8"
C_SPL182 = "#38bdf8"
C_SPL182_STROKE = "#0284c7"
C_SPL182_TXT = "#0284c7"
C_OML = "#ea580c"
C_OML_STROKE = "#c2410c"
C_OML_TXT = "#c2410c"


def _load_summary(results_root: Path, model_key: str, engine: str) -> dict[str, Any]:
    p = results_root / model_key / engine / "summary.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _align_prefill(raw_list: list[dict[str, Any]], points: list[str]) -> list[dict[str, Any]]:
    by_len = {item.get("len"): item for item in raw_list}
    out = []
    for pt in points:
        item = by_len.get(pt, {})
        out.append({
            "len": pt,
            "ttft_ms": item.get("ttft_ms"),
            "prefill_tps": item.get("prefill_tps"),
            "peak_uma_gib": item.get("peak_uma_gib"),
            "status": item.get("status", "pending"),
        })
    return out


def build_dashboard_payload(results_root: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": "ninfer-metal-3way-v0.2.0",
        "measured_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "hardware": "Apple M5 Ultra (80-GPU Apple10 NAX · 1,100 GB/s UMA · 256 GiB)",
        "engines": [
            {"key": "miv", "color": "--pine", "en": "ninfer-metal (miv) · MIVFP4e", "zh": "ninfer-metal (miv) · MIVFP4e"},
            {"key": "splash", "color": "--slate", "en": "Splash 1.7.7 · MLX (GGUF Prefill +8% est.)", "zh": "Splash 1.7.7 · MLX（冷预填附 GGUF +8% 估算）"},
            {"key": "omlx", "color": "--taupe", "en": "oMLX v0.8.5 · oQ4e", "zh": "oMLX v0.8.5 · oQ4e"},
        ],
        "models": {},
    }

    for mkey, mname, arch_en, arch_zh, rec_conc, rec_b, points in MODELS:
        s_miv = _load_summary(results_root, mkey, "miv")
        s_spl = _load_summary(results_root, mkey, "splash")
        s_oml = _load_summary(results_root, mkey, "omlx")

        def _w(src: dict[str, Any], key: str, default: dict[str, Any]) -> dict[str, Any]:
            d = dict(default)
            d.update(src.get(key) or {})
            return d

        w1_def = {"decode_tps": None, "al": None, "ttft_ms": None, "format_tag": None}
        w2_def = {"think_tps": None, "answer_tps": None, "overall_tps": None, "al": None, "max_gap_ms": None, "format_tag": None}
        w3_def = {
            "followup_ttft_p50_ms": None, "followup_ttft_p95_ms": None, "l3_hit_pct": None,
            "recomputed_tok_turn": None, "max_gap_ms": None, "tpot_p95_ms": None,
            "wall_time_s": None, "tool_json_pass": None, "format_tag": None,
        }
        w4_def = {"ar_tps": None, "spec_tps": None, "format_tag": None}
        cu_def = {
            "peak_uma_gib": None, "b1_decode_tps": None, "rec_b_per_stream_tps": None,
            "rec_b_agg_decode_tps": None, "rec_b_e2e_tps": None, "ppl_delta": "0-ULP",
            "niah": None, "tool_json_pass": None,
        }
        cu_def_ext = dict(cu_def, ppl_delta="—")

        payload["models"][mkey] = {
            "name": mname,
            "arch_en": arch_en,
            "arch_zh": arch_zh,
            "rec_conc": rec_conc,
            "miv_spec": (s_miv.get("meta") or {}).get("format_tag") or "MIVFP4e",
            "splash_format_label": (s_spl.get("meta") or {}).get("format_tag") or "Splash MLX",
            "splash_version": (s_spl.get("meta") or {}).get("engine_version") or "1.7.7",
            "prefill_points": points,
            "prefill": {
                "miv": _align_prefill(s_miv.get("prefill") or [], points),
                "splash": _align_prefill(s_spl.get("prefill") or [], points),
                "omlx": _align_prefill(s_oml.get("prefill") or [], points),
            },
            "workloads": {
                "w1_coding_math": {"miv": _w(s_miv, "w1_coding_math", w1_def), "splash": _w(s_spl, "w1_coding_math", w1_def), "omlx": _w(s_oml, "w1_coding_math", w1_def)},
                "w2_thinking": {"miv": _w(s_miv, "w2_thinking", w2_def), "splash": _w(s_spl, "w2_thinking", w2_def), "omlx": _w(s_oml, "w2_thinking", w2_def)},
                "w3_claudecode": {"miv": _w(s_miv, "w3_claudecode", w3_def), "splash": _w(s_spl, "w3_claudecode", w3_def), "omlx": _w(s_oml, "w3_claudecode", w3_def)},
                "w4_temp0_nothink": {"miv": _w(s_miv, "w4_temp0_nothink", w4_def), "splash": _w(s_spl, "w4_temp0_nothink", w4_def), "omlx": _w(s_oml, "w4_temp0_nothink", w4_def)},
            },
            "concurrency_uma": {
                "rec_b": rec_b,
                "miv": _w(s_miv, "concurrency_uma", cu_def),
                "splash": _w(s_spl, "concurrency_uma", cu_def_ext),
                "omlx": _w(s_oml, "concurrency_uma", cu_def_ext),
            },
        }
    return payload


def _nice_ceil(val: float) -> float:
    if val <= 0:
        return 100.0
    exp = 10 ** math.floor(math.log10(val))
    for mult in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        cand = mult * exp
        if cand >= val * 1.12:
            return cand
    return 10.0 * exp


def _rounded_top_bar(x: float, y: float, w: float, h: float, r: float = 3.0) -> str:
    if h <= 0.5:
        return ""
    rr = min(r, w / 2.0, h)
    y0 = y
    y1 = y + h
    return (
        f"M {x:.1f} {y1:.1f} L {x:.1f} {y0 + rr:.1f} "
        f"Q {x:.1f} {y0:.1f} {x + rr:.1f} {y0:.1f} "
        f"L {x + w - rr:.1f} {y0:.1f} "
        f"Q {x + w:.1f} {y0:.1f} {x + w:.1f} {y0 + rr:.1f} "
        f"L {x + w:.1f} {y1:.1f} Z"
    )


def render_prefill_ladder_svg(payload: dict[str, Any]) -> str:
    W, H = 960, 390
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="3-Way Cold Prefill Context Ladder on Apple M5 Ultra">',
        f'  <rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="10" fill="{C_BG}" stroke="{C_BORDER}" stroke-width="1"/>',
        f'  <text x="24" y="32" font-family="{FONT_SANS}" font-size="15.5" font-weight="600" fill="{C_INK}">3-Way Cold Prefill Ladder (≤512 → 256K / 512K)</text>',
        f'  <text x="24" y="50" font-family="{FONT_SANS}" font-size="11" fill="{C_SUB}">Apple M5 Ultra (80-GPU Apple10 NAX · 256 GiB) · Coherent corpus + unique nonce · Dashed line: Splash GGUF +8% ref. est.</text>',
        f'  <line x1="24" y1="62" x2="{W-24}" y2="62" stroke="{C_BORDER}" stroke-width="1"/>',
        # Legend
        f'  <rect x="24" y="72" width="11" height="11" rx="2.5" fill="{C_MIV}"/>',
        f'  <text x="40" y="81.5" font-family="{FONT_SANS}" font-size="10.0" font-weight="600" fill="{C_INK}">ninfer-metal (miv) · MIVFP4e</text>',
        f'  <rect x="200" y="72" width="11" height="11" rx="2.5" fill="{C_SPL}"/>',
        f'  <text x="216" y="81.5" font-family="{FONT_SANS}" font-size="10.0" font-weight="600" fill="{C_INK}">Splash 1.7.7 · MLX</text>',
        f'  <rect x="326" y="72" width="11" height="11" rx="2.5" fill="{C_SPL182}" stroke="{C_SPL182_STROKE}" stroke-width="0.9"/>',
        f'  <text x="342" y="81.5" font-family="{FONT_SANS}" font-size="10.0" font-weight="600" fill="{C_INK}">Splash 1.8.2 · af4g64 INT8KV (Q4)</text>',
        f'  <line x1="544" y1="77.5" x2="564" y2="77.5" stroke="{C_SPL}" stroke-width="1.8" stroke-dasharray="4 3"/>',
        f'  <text x="570" y="81.5" font-family="{FONT_SANS}" font-size="9.8" fill="{C_MUTE}">Splash 1.7.7 GGUF (+8% est.)</text>',
        f'  <rect x="738" y="72" width="11" height="11" rx="2.5" fill="{C_OML}" stroke="{C_OML_STROKE}" stroke-width="0.8"/>',
        f'  <text x="754" y="81.5" font-family="{FONT_SANS}" font-size="10.0" font-weight="600" fill="{C_INK}">oMLX v0.8.5 · oQ4e</text>',
    ]

    model_order = [("qwen38-27b", "Qwen3.8-27B (512K)"), ("qwen38-flash-next", "Qwen3.8-Flash-Next"), ("qwen4-35b-a3b", "Qwen4-35B-A3B")]
    panel_w = 294
    gap = 15
    top_y = 98
    panel_h = 268
    for idx, (mkey, title) in enumerate(model_order):
        m = payload["models"][mkey]
        px = 24 + idx * (panel_w + gap)
        parts.append(f'  <rect x="{px}" y="{top_y}" width="{panel_w}" height="{panel_h}" rx="8" fill="{C_PANEL}" stroke="{C_BORDER}" stroke-width="1"/>')
        parts.append(f'  <text x="{px + 12}" y="{top_y + 20}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{C_INK}">{escape(title)}</text>')

        points = m["prefill_points"]
        vals = [d["prefill_tps"] for k in ("miv", "splash", "omlx") for d in m["prefill"][k] if d.get("prefill_tps")]
        max_y = _nice_ceil(max(vals) * 1.08) if vals else 10000.0

        gl = px + 44
        gr = px + panel_w - 12
        gt = top_y + 34
        gb = top_y + panel_h - 30
        gw = gr - gl
        gh = gb - gt

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = gb - frac * gh
            v_lbl = int(round(max_y * frac))
            v_txt = f"{v_lbl/1000:.1f}K" if v_lbl >= 1000 else str(v_lbl)
            dash = '' if frac == 0.0 else ' stroke-dasharray="2.5 3.5"'
            parts.append(f'  <line x1="{gl}" y1="{yy:.1f}" x2="{gr}" y2="{yy:.1f}" stroke="{C_GRID if frac > 0.0 else C_BORDER}" stroke-width="0.9"{dash}/>')
            parts.append(f'  <text x="{gl - 5}" y="{yy + 3:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.5" fill="{C_MUTE}">{v_txt}</text>')

        n_pts = max(1, len(points) - 1)
        for i, pt in enumerate(points):
            xx = gl + (i / n_pts) * gw
            if len(points) >= 9 and i in (1, 3, 5, 7) and pt != "70K":
                # Keep crowded 10-point axis clean while preserving key anchors
                show = pt in ("≤512", "16K", "70K", "256K", "512K")
            else:
                show = True
            if show:
                hi = pt in ("70K", "512K")
                parts.append(f'  <text x="{xx:.1f}" y="{gb + 14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.2" font-weight="{"700" if hi else "500"}" fill="{C_MIV_TXT if hi else C_MUTE}">{escape(pt)}</text>')

        is_spl182 = m.get("splash_version") == "1.8.2"
        spl_color = C_SPL182 if is_spl182 else C_SPL
        spl_circle_stroke = C_SPL182_STROKE if is_spl182 else "#ffffff"

        # Plot Splash 1.7.7 GGUF +8% dashed reference only for 1.7.7 panels
        if not is_spl182:
            sp_gguf = [
                f"{gl + (i / n_pts) * gw:.1f},{gb - (d['prefill_tps'] * 1.08 / max_y) * gh:.1f}"
                for i, d in enumerate(m["prefill"]["splash"])
                if d.get("prefill_tps")
            ]
            if len(sp_gguf) > 1:
                parts.append(f'  <polyline fill="none" stroke="{C_SPL}" stroke-opacity="0.55" stroke-width="1.4" stroke-dasharray="3.5 3" points="{" ".join(sp_gguf)}"/>')

        for eng_key, color, sw, c_stroke in (("omlx", C_OML, 2.1, "#ffffff"), ("splash", spl_color, 2.2, spl_circle_stroke), ("miv", C_MIV, 2.6, "#ffffff")):
            coords = []
            for i, d in enumerate(m["prefill"][eng_key]):
                if d.get("prefill_tps"):
                    xx = gl + (i / n_pts) * gw
                    yy = gb - (d["prefill_tps"] / max_y) * gh
                    coords.append((xx, yy, d["prefill_tps"]))
            if len(coords) > 1:
                pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in coords)
                parts.append(f'  <polyline fill="none" stroke="{color}" stroke-width="{sw}" points="{pts_str}"/>')
            for xx, yy, _ in coords:
                parts.append(f'  <circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.2" fill="{color}" stroke="{c_stroke}" stroke-width="1.1"/>')

        # Annotate peak miv tok/s
        miv_vals = [d["prefill_tps"] for d in m["prefill"]["miv"] if d.get("prefill_tps")]
        if miv_vals:
            pk = max(miv_vals)
            parts.append(f'  <text x="{px + panel_w - 12}" y="{top_y + 20}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{C_MIV_TXT}">Peak {pk:,.0f} tok/s</text>')

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_harness_decode_svg(payload: dict[str, Any]) -> str:
    W, H = 960, 390
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="3-Way Harness Decode Workloads on Apple M5 Ultra">',
        f'  <rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="10" fill="{C_BG}" stroke="{C_BORDER}" stroke-width="1"/>',
        f'  <text x="24" y="32" font-family="{FONT_SANS}" font-size="15.5" font-weight="600" fill="{C_INK}">3-Way Real-World Decode Workloads (W1 Coding/Math · W2 &lt;think&gt; · W2 Overall)</text>',
        f'  <text x="24" y="50" font-family="{FONT_SANS}" font-size="11" fill="{C_SUB}">Apple M5 Ultra (80-GPU Apple10 NAX) · Identical client SSE timing &amp; official tokenizer · tok/s (higher = better)</text>',
        f'  <line x1="24" y1="62" x2="{W-24}" y2="62" stroke="{C_BORDER}" stroke-width="1"/>',
        f'  <rect x="24" y="72" width="11" height="11" rx="2.5" fill="{C_MIV}"/>',
        f'  <text x="40" y="81.5" font-family="{FONT_SANS}" font-size="10.0" font-weight="600" fill="{C_INK}">ninfer-metal (miv) · DF2 (Q4: v1/v2)</text>',
        f'  <rect x="268" y="72" width="11" height="11" rx="2.5" fill="{C_SPL}"/>',
        f'  <text x="284" y="81.5" font-family="{FONT_SANS}" font-size="10.0" font-weight="600" fill="{C_INK}">Splash 1.7.7 · MLX + DF2</text>',
        f'  <rect x="434" y="72" width="11" height="11" rx="2.5" fill="{C_SPL182}" stroke="{C_SPL182_STROKE}" stroke-width="0.9"/>',
        f'  <text x="450" y="81.5" font-family="{FONT_SANS}" font-size="10.0" font-weight="600" fill="{C_INK}">Splash 1.8.2 · af4g64 INT8KV (Q4)</text>',
        f'  <rect x="664" y="72" width="11" height="11" rx="2.5" fill="{C_OML}" stroke="{C_OML_STROKE}" stroke-width="0.8"/>',
        f'  <text x="680" y="81.5" font-family="{FONT_SANS}" font-size="10.0" font-weight="600" fill="{C_INK}">oMLX v0.8.5 · oQ4e (MTP / DF2)</text>',
    ]

    model_order = [("qwen38-27b", "Qwen3.8-27B"), ("qwen38-flash-next", "Qwen3.8-Flash-Next"), ("qwen4-35b-a3b", "Qwen4-35B-A3B")]
    panel_w = 294
    gap = 15
    top_y = 98
    panel_h = 268
    for idx, (mkey, title) in enumerate(model_order):
        m = payload["models"][mkey]
        px = 24 + idx * (panel_w + gap)
        parts.append(f'  <rect x="{px}" y="{top_y}" width="{panel_w}" height="{panel_h}" rx="8" fill="{C_PANEL}" stroke="{C_BORDER}" stroke-width="1"/>')
        parts.append(f'  <text x="{px + 12}" y="{top_y + 20}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{C_INK}">{escape(title)}</text>')
        if mkey == "qwen38-flash-next":
            parts.append(f'  <text x="{px + panel_w - 10}" y="{top_y + 20}" text-anchor="end" font-family="{FONT_SANS}" font-size="8.6" fill="{C_MUTE}">Splash oQ4e (MLX +8% est.)</text>')
        elif m.get("splash_version") == "1.8.2":
            parts.append(f'  <text x="{px + panel_w - 10}" y="{top_y + 20}" text-anchor="end" font-family="{FONT_SANS}" font-size="7.9" fill="{C_SPL182_TXT}">v1(W1)/v2(W2) · Spl af4g64 (9/9)</text>')

        w1 = m["workloads"]["w1_coding_math"]
        w2 = m["workloads"]["w2_thinking"]
        groups = [
            ("W1 Code/Math", w1["miv"].get("decode_tps"), w1["splash"].get("decode_tps"), w1["omlx"].get("decode_tps")),
            ("W2 <think>", w2["miv"].get("think_tps"), w2["splash"].get("think_tps"), w2["omlx"].get("think_tps")),
            ("W2 Overall", w2["miv"].get("overall_tps"), w2["splash"].get("overall_tps"), w2["omlx"].get("overall_tps")),
        ]
        all_v = [v for _, a, b, c in groups for v in (a, b, c) if v]
        max_y = _nice_ceil(max(all_v)) if all_v else 400.0

        gl = px + 38
        gr = px + panel_w - 10
        gt = top_y + 38
        gb = top_y + panel_h - 32
        gw = gr - gl
        gh = gb - gt

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = gb - frac * gh
            v_lbl = int(round(max_y * frac))
            dash = '' if frac == 0.0 else ' stroke-dasharray="2.5 3.5"'
            parts.append(f'  <line x1="{gl}" y1="{yy:.1f}" x2="{gr}" y2="{yy:.1f}" stroke="{C_GRID if frac > 0.0 else C_BORDER}" stroke-width="0.9"{dash}/>')
            parts.append(f'  <text x="{gl - 5}" y="{yy + 3:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.5" fill="{C_MUTE}">{v_lbl}</text>')

        grp_w = gw / 3.0
        bar_w = 21.0
        bar_gap = 4.0
        for gi, (glabel, vm, vs, vo) in enumerate(groups):
            gx_center = gl + (gi + 0.5) * grp_w
            start_x = gx_center - (3 * bar_w + 2 * bar_gap) / 2.0
            parts.append(f'  <text x="{gx_center:.1f}" y="{gb + 15}" text-anchor="middle" font-family="{FONT_SANS}" font-size="9.5" font-weight="600" fill="{C_SUB}">{escape(glabel)}</text>')
            spl_bar_style = (C_SPL182, C_SPL182_STROKE, C_SPL182_TXT) if m.get("splash_version") == "1.8.2" else (C_SPL, C_SPL, C_SPL_TXT)
            for bi, (val, fill, stroke, txt_c) in enumerate([
                (vm, C_MIV, C_MIV, C_MIV_TXT),
                (vs, spl_bar_style[0], spl_bar_style[1], spl_bar_style[2]),
                (vo, C_OML, C_OML_STROKE, C_OML_TXT),
            ]):
                bx = start_x + bi * (bar_w + bar_gap)
                if val is not None and val > 0:
                    bh = (val / max_y) * gh
                    by = gb - bh
                    parts.append(f'  <path d="{_rounded_top_bar(bx, by, bar_w, bh)}" fill="{fill}" stroke="{stroke}" stroke-width="0.6"/>')
                    parts.append(f'  <text x="{bx + bar_w/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.3" font-weight="600" fill="{txt_c}">{val:.0f}</text>')

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_claudecode_concurrency_svg(payload: dict[str, Any]) -> str:
    W, H = 960, 360
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Claude Code Multi-Turn Latency and Recommended Concurrency Throughput">',
        f'  <rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="10" fill="{C_BG}" stroke="{C_BORDER}" stroke-width="1"/>',
        f'  <text x="24" y="32" font-family="{FONT_SANS}" font-size="15.5" font-weight="600" fill="{C_INK}">Claude Code Multi-Turn TTFT &amp; Recommended Concurrency Pure Decode</text>',
        f'  <text x="24" y="50" font-family="{FONT_SANS}" font-size="11" fill="{C_SUB}">Left: W3 12-turn follow-up TTFT p50 (ms, lower = better) · Right: Aggregate Pure Decode at Rec. B (tok/s, higher = better)</text>',
        f'  <line x1="24" y1="62" x2="{W-24}" y2="62" stroke="{C_BORDER}" stroke-width="1"/>',
        f'  <rect x="24" y="72" width="11" height="11" rx="2.5" fill="{C_MIV}"/>',
        f'  <text x="40" y="81.5" font-family="{FONT_SANS}" font-size="10.1" font-weight="600" fill="{C_INK}">ninfer-metal (miv) · Q4: v2(W3) / v1(B=4)</text>',
        f'  <rect x="294" y="72" width="11" height="11" rx="2.5" fill="{C_SPL}"/>',
        f'  <text x="310" y="81.5" font-family="{FONT_SANS}" font-size="10.1" font-weight="600" fill="{C_INK}">Splash 1.7.7</text>',
        f'  <rect x="400" y="72" width="11" height="11" rx="2.5" fill="{C_SPL182}" stroke="{C_SPL182_STROKE}" stroke-width="0.9"/>',
        f'  <text x="416" y="81.5" font-family="{FONT_SANS}" font-size="10.1" font-weight="600" fill="{C_INK}">Splash 1.8.2 · af4g64 INT8KV (Q4)</text>',
        f'  <rect x="646" y="72" width="11" height="11" rx="2.5" fill="{C_OML}" stroke="{C_OML_STROKE}" stroke-width="0.8"/>',
        f'  <text x="662" y="81.5" font-family="{FONT_SANS}" font-size="10.1" font-weight="600" fill="{C_INK}">oMLX v0.8.5</text>',
    ]

    model_order = [("qwen38-27b", "27B (B=4)"), ("qwen38-flash-next", "Flash-Next (B=4)"), ("qwen4-35b-a3b", "35B-A3B (B=4)")]
    panels = [
        ("W3 Claude Code Follow-Up TTFT p50 (ms ↓)", "ms", False),
        ("Aggregate Pure Decode @ Rec. Concurrency (tok/s ↑)", "tok/s", True),
    ]
    pw = 448
    top_y = 96
    ph = 242
    for pidx, (ptitle, unit, is_conc) in enumerate(panels):
        px = 24 + pidx * (pw + 16)
        parts.append(f'  <rect x="{px}" y="{top_y}" width="{pw}" height="{ph}" rx="8" fill="{C_PANEL}" stroke="{C_BORDER}" stroke-width="1"/>')
        parts.append(f'  <text x="{px + 14}" y="{top_y + 22}" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{C_INK}">{escape(ptitle)}</text>')

        groups = []
        for mkey, mlbl in model_order:
            m = payload["models"][mkey]
            is_spl182 = m.get("splash_version") == "1.8.2"
            if is_conc:
                cu = m["concurrency_uma"]
                groups.append((mlbl, cu["miv"].get("rec_b_agg_decode_tps"), cu["splash"].get("rec_b_agg_decode_tps"), cu["omlx"].get("rec_b_agg_decode_tps"), is_spl182))
            else:
                w3 = m["workloads"]["w3_claudecode"]
                groups.append((mlbl.split(" ")[0], w3["miv"].get("followup_ttft_p50_ms"), w3["splash"].get("followup_ttft_p50_ms"), w3["omlx"].get("followup_ttft_p50_ms"), is_spl182))

        vals = [v for _, a, b, c, _ in groups for v in (a, b, c) if v]
        max_y = _nice_ceil(max(vals)) if vals else 500.0
        gl = px + 46
        gr = px + pw - 14
        gt = top_y + 40
        gb = top_y + ph - 32
        gw = gr - gl
        gh = gb - gt

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = gb - frac * gh
            v_lbl = int(round(max_y * frac))
            dash = '' if frac == 0.0 else ' stroke-dasharray="2.5 3.5"'
            parts.append(f'  <line x1="{gl}" y1="{yy:.1f}" x2="{gr}" y2="{yy:.1f}" stroke="{C_GRID if frac > 0.0 else C_BORDER}" stroke-width="0.9"{dash}/>')
            parts.append(f'  <text x="{gl - 6}" y="{yy + 3:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.8" fill="{C_MUTE}">{v_lbl}</text>')

        grp_w = gw / 3.0
        bar_w = 28.0
        bar_gap = 6.0
        for gi, (glabel, vm, vs, vo, is_spl182) in enumerate(groups):
            gx_center = gl + (gi + 0.5) * grp_w
            start_x = gx_center - (3 * bar_w + 2 * bar_gap) / 2.0
            parts.append(f'  <text x="{gx_center:.1f}" y="{gb + 16}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.2" font-weight="600" fill="{C_SUB}">{escape(glabel)}</text>')
            spl_bar_style = (C_SPL182, C_SPL182_STROKE, C_SPL182_TXT) if is_spl182 else (C_SPL, C_SPL, C_SPL_TXT)
            for bi, (val, fill, stroke, txt_c) in enumerate([
                (vm, C_MIV, C_MIV, C_MIV_TXT),
                (vs, spl_bar_style[0], spl_bar_style[1], spl_bar_style[2]),
                (vo, C_OML, C_OML_STROKE, C_OML_TXT),
            ]):
                bx = start_x + bi * (bar_w + bar_gap)
                if val is not None and val > 0:
                    bh = (val / max_y) * gh
                    by = gb - bh
                    parts.append(f'  <path d="{_rounded_top_bar(bx, by, bar_w, bh)}" fill="{fill}" stroke="{stroke}" stroke-width="0.6"/>')
                    parts.append(f'  <text x="{bx + bar_w/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.8" font-weight="600" fill="{txt_c}">{val:.0f}</text>')

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def inject_into_dashboard(dashboard_path: Path, payload: dict[str, Any]) -> None:
    html = dashboard_path.read_text(encoding="utf-8")
    start_marker = "const BENCHMARK_DATA = {"
    end_marker = "\n    const I18N = {"
    i0 = html.index(start_marker)
    i1 = html.index(end_marker, i0)
    pretty = json.dumps(payload, indent=2, ensure_ascii=False)
    indented = "\n".join("    " + line if idx > 0 else line for idx, line in enumerate(pretty.splitlines()))
    updated = html[:i0] + f"const BENCHMARK_DATA = {indented};\n" + html[i1:]
    dashboard_path.write_text(updated, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--dashboard", type=Path, default=REPO_ROOT / "docs/benchmarks/dashboard.html")
    ap.add_argument("--charts-dir", type=Path, default=REPO_ROOT / "docs/assets/charts")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    payload = build_dashboard_payload(args.results_dir)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    inject_into_dashboard(args.dashboard, payload)
    print(f"Updated {args.dashboard}")

    if args.charts_dir:
        args.charts_dir.mkdir(parents=True, exist_ok=True)
        (args.charts_dir / "3way-prefill-ladder.svg").write_text(render_prefill_ladder_svg(payload), encoding="utf-8")
        (args.charts_dir / "3way-harness-decode.svg").write_text(render_harness_decode_svg(payload), encoding="utf-8")
        (args.charts_dir / "3way-claudecode-concurrency.svg").write_text(render_claudecode_concurrency_svg(payload), encoding="utf-8")
        print(f"Generated 3 static SVG charts in {args.charts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
