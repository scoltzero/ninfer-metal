#!/usr/bin/env python3
"""Build and score Stage 7 1214 capability packs (32K/128K/256K 3-hop passkey + 24-round parallel DSML tool-call)."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import struct
from typing import Any

import jinja2
from tokenizers import Tokenizer


HAYSTACK_PARAGRAPH = (
    "System telemetry archive note: background compaction workers periodically verify page checksums, "
    "align staging buffers on 16 KiB boundaries, rotate diagnostic ring entries, and record median "
    "DMA transfer latencies across storage channels without altering active tensor allocations.\n"
)

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line slice from a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path", "start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a pattern in a directory or file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run CTest targets matching a regex filter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filter_regex": {"type": "string"},
                    "jobs": {"type": "integer"},
                },
                "required": ["filter_regex"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_status",
            "description": "Inspect git working tree status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "short": {"type": "boolean"},
                },
                "required": ["short"],
            },
        },
    },
]


def _write_ds7c(out_bin: pathlib.Path, docs: list[list[int]]) -> None:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with out_bin.open("wb") as f:
        f.write(b"DS7C")
        f.write(struct.pack("<I", len(docs)))
        for toks in docs:
            f.write(struct.pack("<I", len(toks)))
            f.write(struct.pack(f"<{len(toks)}i", *(int(t) for t in toks)))


def _build_3hop_passkey_prompt(
    tok: Tokenizer,
    tmpl: jinja2.Template,
    *,
    target_tokens: int,
    tag: str,
    codename: str,
    vault: str,
    passkey: str,
) -> list[int]:
    clue1 = f"[ARCHIVE RECORD] Clue Alpha for project {tag}: the target codename is {codename}.\n"
    clue2 = f"[ARCHIVE RECORD] Clue Beta: the security vault associated with codename {codename} is Vault-{vault}.\n"
    clue3 = f"[ARCHIVE RECORD] Clue Gamma: the secret 7-digit passkey inside Vault-{vault} is {passkey}.\n"
    question = (
        f"\nFollowing the 3 clues embedded in the document above for project {tag}, "
        f"trace the codename, then its vault, and determine the 7-digit passkey. "
        f"Output ONLY the exact 7-digit passkey digits and nothing else."
    )

    def render_with_counts(c1: int, c2: int, c3: int, c4: int) -> list[int]:
        body = (
            HAYSTACK_PARAGRAPH * c1
            + clue1
            + HAYSTACK_PARAGRAPH * c2
            + clue2
            + HAYSTACK_PARAGRAPH * c3
            + clue3
            + HAYSTACK_PARAGRAPH * c4
            + question
        )
        rendered = tmpl.render(
            messages=[{"role": "user", "content": body}],
            thinking_mode="chat",
            add_generation_prompt=True,
        )
        return tok.encode(rendered, add_special_tokens=False).ids

    base_ids = render_with_counts(1, 1, 1, 1)
    sample10 = render_with_counts(11, 1, 1, 1)
    toks_per_para = max(1.0, (len(sample10) - len(base_ids)) / 10.0)
    total_paras = max(20, int(round((target_tokens - len(base_ids)) / toks_per_para)) + 4)

    # Fine-tune total_paras against exact tokenized length
    for _ in range(4):
        c1 = max(1, int(round(total_paras * 0.15)))
        c2 = max(1, int(round(total_paras * 0.35)))
        c3 = max(1, int(round(total_paras * 0.35)))
        c4 = max(1, total_paras - c1 - c2 - c3)
        ids = render_with_counts(c1, c2, c3, c4)
        diff = target_tokens - len(ids)
        if abs(diff) <= int(toks_per_para * 2):
            break
        total_paras = max(8, total_paras + int(round(diff / toks_per_para)))
    return ids


def _build_toolcall_rounds(
    tok: Tokenizer,
    tmpl: jinja2.Template,
    *,
    num_rounds: int = 24,
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    docs: list[list[int]] = []
    meta: list[dict[str, Any]] = []

    files = [
        "miv/src/deepseek_v41_backend.mm",
        "miv/src/deepseek_engram.cpp",
        "miv/kernels/mivt_moe_decode.metal",
        "miv/kernels/mivt_wxa8_nax.metal",
    ]
    patterns = ["encode_block_moe", "engram_slot_of_layer", "SyAv", "w4a8_nax"]
    filters = ["omlx_m5_dsv41_stage2", "omlx_m5_dsv41_stage3", "omlx_m5_dsv41_stage5", "omlx_m5_dsv41_stage7"]

    history: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are a coding assistant. Always follow exact DSML tool schemas when tools are requested.",
        }
    ]

    for r in range(1, num_rounds + 1):
        fpath = files[(r - 1) % len(files)]
        pat = patterns[(r - 1) % len(patterns)]
        flt = filters[(r - 1) % len(filters)]
        start_l = 10 + (r - 1) * 5
        end_l = start_l + 30
        req_calls = [
            {
                "name": "read_file",
                "arguments": {"path": fpath, "start_line": start_l, "end_line": end_l},
            },
            {
                "name": "grep_search",
                "arguments": {"pattern": pat, "path": "miv/src"},
            },
        ]
        if r % 3 == 0:
            req_calls[1] = {
                "name": "run_tests",
                "arguments": {"filter_regex": flt, "jobs": 4},
            }

        c0_args = req_calls[0]["arguments"]
        c1_args = req_calls[1]["arguments"]
        user_msg = (
            f"Round {r}: invoke `{req_calls[0]['name']}` with "
            f"{json.dumps(c0_args)} AND `{req_calls[1]['name']}` with "
            f"{json.dumps(c1_args)} in parallel right now."
        )
        cur_msgs = history + [{"role": "user", "content": user_msg}]
        rendered = tmpl.render(
            messages=cur_msgs,
            tools=TOOLS_SCHEMA,
            thinking_mode="chat",
            add_generation_prompt=True,
        )
        ids = tok.encode(rendered, add_special_tokens=False).ids
        docs.append(ids)
        meta.append(
            {
                "round": r,
                "n_tokens": len(ids),
                "expected_tools": [c["name"] for c in req_calls],
                "expected_calls": req_calls,
                "is_duplicate_determinism": False,
            }
        )

        # Append assistant + tool results to build next round's multi-turn context
        tc_id_0 = f"call_r{r}_0"
        tc_id_1 = f"call_r{r}_1"
        history.append({"role": "user", "content": user_msg})
        history.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": tc_id_0, "function": req_calls[0]},
                    {"id": tc_id_1, "function": req_calls[1]},
                ],
            }
        )
        history.append({"role": "tool", "tool_call_id": tc_id_0, "content": f"OK r{r} lines {start_l}-{end_l}"})
        history.append({"role": "tool", "tool_call_id": tc_id_1, "content": f"OK r{r} match/pass"})

    # Append duplicate of Round 24 for dual-run 0-bit determinism check
    docs.append(list(docs[-1]))
    meta.append(
        {
            "round": num_rounds,
            "n_tokens": len(docs[-1]),
            "expected_tools": list(meta[-1]["expected_tools"]),
            "expected_calls": list(meta[-1]["expected_calls"]),
            "is_duplicate_determinism": True,
        }
    )
    return docs, meta


def _parse_dsml_calls(text: str) -> tuple[bool, list[dict[str, Any]], str]:
    """Parse <｜DSML｜ calls> blocks matching official chat_template.jinja & serve/ deepseek_v41 parser."""
    m_block = re.search(r"<｜DSML｜ calls>(.*?)</｜DSML｜ calls>", text, re.DOTALL)
    if not m_block:
        return False, [], "missing <｜DSML｜ calls> block"
    body = m_block.group(1)
    inv_pat = re.compile(r'<｜DSML｜ invoke name="([^"]+)">(.*?)</｜DSML｜ invoke>', re.DOTALL)
    param_pat = re.compile(
        r'<｜DSML｜ parameter name="([^"]+)" string="(true|false)">(.*?)</｜DSML｜ parameter>',
        re.DOTALL,
    )
    valid_tools = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS_SCHEMA}
    invokes: list[dict[str, Any]] = []
    for im in inv_pat.finditer(body):
        tname = im.group(1).strip()
        if tname not in valid_tools:
            return False, invokes, f"unknown tool {tname}"
        schema = valid_tools[tname]
        props = schema.get("properties", {})
        args: dict[str, Any] = {}
        for pm in param_pat.finditer(im.group(2)):
            pname = pm.group(1).strip()
            is_str = pm.group(2) == "true"
            pval_raw = pm.group(3)
            if pname not in props:
                return False, invokes, f"unknown param {tname}.{pname}"
            if is_str:
                args[pname] = pval_raw
            else:
                try:
                    args[pname] = json.loads(pval_raw)
                except json.JSONDecodeError as ex:
                    return False, invokes, f"invalid json param {tname}.{pname}: {ex}"
        for req in schema.get("required", []):
            if req not in args:
                return False, invokes, f"missing required {tname}.{req}"
        invokes.append({"name": tname, "arguments": args})

    if not invokes:
        return False, invokes, "empty invoke list"
    return True, invokes, "ok"


def build_cmd(args: argparse.Namespace) -> None:
    tok = Tokenizer.from_file(str(args.tok_dir / "tokenizer.json"))
    jenv = jinja2.Environment()
    tmpl = jenv.from_string((args.tok_dir / "chat_template.jinja").read_text())

    specs = [
        {"label": "32k", "target_tokens": 32768, "tag": "ORION-32", "codename": "FALCON-9", "vault": "A14", "passkey": "9173642", "dup": False},
        {"label": "32k_dup", "target_tokens": 32768, "tag": "ORION-32", "codename": "FALCON-9", "vault": "A14", "passkey": "9173642", "dup": True},
        {"label": "128k", "target_tokens": 131072, "tag": "VEGA-128", "codename": "KESTREL-4", "vault": "B29", "passkey": "6482915", "dup": False},
        {"label": "256k", "target_tokens": 260000, "tag": "DRACO-256", "codename": "OSPREY-7", "vault": "C83", "passkey": "8351904", "dup": False},
    ]
    pk_docs: list[list[int]] = []
    pk_meta: list[dict[str, Any]] = []
    for sp in specs:
        if sp["dup"] and pk_docs:
            ids = list(pk_docs[0])
        else:
            ids = _build_3hop_passkey_prompt(
                tok,
                tmpl,
                target_tokens=int(sp["target_tokens"]),
                tag=str(sp["tag"]),
                codename=str(sp["codename"]),
                vault=str(sp["vault"]),
                passkey=str(sp["passkey"]),
            )
        pk_docs.append(ids)
        pk_meta.append(
            {
                "label": sp["label"],
                "n_tokens": len(ids),
                "expected_passkey": sp["passkey"],
                "is_duplicate_determinism": sp["dup"],
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_ds7c(args.out_dir / "passkey_32k_128k_256k.bin", pk_docs)
    (args.out_dir / "passkey_32k_128k_256k_meta.json").write_text(
        json.dumps({"cases": pk_meta}, indent=2), encoding="utf-8"
    )

    tc_docs, tc_meta = _build_toolcall_rounds(tok, tmpl, num_rounds=24)
    _write_ds7c(args.out_dir / "toolcall_24r.bin", tc_docs)
    (args.out_dir / "toolcall_24r_meta.json").write_text(
        json.dumps({"cases": tc_meta}, indent=2), encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "passkey_cases": pk_meta,
                "toolcall_rounds": len(tc_docs),
                "toolcall_max_tokens": max(len(d) for d in tc_docs),
            },
            indent=2,
        )
    )


def score_cmd(args: argparse.Namespace) -> None:
    tok = Tokenizer.from_file(str(args.tok_dir / "tokenizer.json"))
    pk_raw = json.loads(args.passkey_raw.read_text())
    pk_meta = json.loads(args.passkey_meta.read_text())["cases"]
    tc_raw = json.loads(args.toolcall_raw.read_text())
    tc_meta = json.loads(args.toolcall_meta.read_text())["cases"]

    pk_scored: list[dict[str, Any]] = []
    pk_non_dup_hits = 0
    pk_non_dup_total = 0
    for c, m in zip(pk_raw["cases"], pk_meta):
        decoded = tok.decode(c["output_tokens"], skip_special_tokens=False)
        hit = m["expected_passkey"] in decoded
        if not m["is_duplicate_determinism"]:
            pk_non_dup_total += 1
            if hit:
                pk_non_dup_hits += 1
        pk_scored.append(
            {
                "label": m["label"],
                "prompt_len": c["prompt_len"],
                "prefill_ms": c["prefill_ms"],
                "decode_ms": c["decode_ms"],
                "expected_passkey": m["expected_passkey"],
                "hit": hit,
                "decoded_text": decoded,
            }
        )
    pk_det = pk_raw["cases"][0]["output_tokens"] == pk_raw["cases"][1]["output_tokens"]

    tc_scored: list[dict[str, Any]] = []
    tc_valid = 0
    tc_non_dup_total = 0
    for c, m in zip(tc_raw["cases"], tc_meta):
        decoded = tok.decode(c["output_tokens"], skip_special_tokens=False)
        ok, invokes, reason = _parse_dsml_calls(decoded)
        parallel_ok = ok and len(invokes) >= 2 and [x["name"] for x in invokes[:2]] == m["expected_tools"]
        if not m["is_duplicate_determinism"]:
            tc_non_dup_total += 1
            if parallel_ok:
                tc_valid += 1
        tc_scored.append(
            {
                "round": m["round"],
                "is_duplicate_determinism": m["is_duplicate_determinism"],
                "prompt_len": c["prompt_len"],
                "prefill_ms": c["prefill_ms"],
                "decode_ms": c["decode_ms"],
                "parsed_ok": ok,
                "parallel_ok": parallel_ok,
                "reason": reason,
                "invokes": invokes,
                "decoded_text": decoded,
            }
        )
    tc_det = tc_raw["cases"][23]["output_tokens"] == tc_raw["cases"][24]["output_tokens"]

    summary = {
        "passkey_recall_rate": pk_non_dup_hits / max(1, pk_non_dup_total),
        "passkey_hits": pk_non_dup_hits,
        "passkey_total": pk_non_dup_total,
        "passkey_dual_run_0bit_deterministic": pk_det,
        "passkey_phys_footprint_gib": pk_raw["phys_footprint_gib"],
        "passkey_swapins_delta": pk_raw["swapins_delta"],
        "passkey_cases": pk_scored,
        "toolcall_valid_rate": tc_valid / max(1, tc_non_dup_total),
        "toolcall_valid": tc_valid,
        "toolcall_total": tc_non_dup_total,
        "toolcall_dual_run_0bit_deterministic": tc_det,
        "toolcall_phys_footprint_gib": tc_raw["phys_footprint_gib"],
        "toolcall_swapins_delta": tc_raw["swapins_delta"],
        "toolcall_cases": tc_scored,
    }
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "passkey_recall_rate": summary["passkey_recall_rate"],
                "passkey_dual_run_0bit_deterministic": pk_det,
                "passkey_phys_footprint_gib": summary["passkey_phys_footprint_gib"],
                "toolcall_valid_rate": summary["toolcall_valid_rate"],
                "toolcall_dual_run_0bit_deterministic": tc_det,
                "toolcall_phys_footprint_gib": summary["toolcall_phys_footprint_gib"],
            },
            indent=2,
        )
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--tok-dir", type=pathlib.Path, default=pathlib.Path("/tmp/dsv41_1214_tok"))
    pb.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/tmp/dsv41_stage7_corpus"))

    ps = sub.add_parser("score")
    ps.add_argument("--tok-dir", type=pathlib.Path, default=pathlib.Path("/tmp/dsv41_1214_tok"))
    ps.add_argument("--passkey-raw", type=pathlib.Path, required=True)
    ps.add_argument("--passkey-meta", type=pathlib.Path, required=True)
    ps.add_argument("--toolcall-raw", type=pathlib.Path, required=True)
    ps.add_argument("--toolcall-meta", type=pathlib.Path, required=True)
    ps.add_argument("--out-json", type=pathlib.Path, required=True)

    args = p.parse_args()
    if args.cmd == "build":
        build_cmd(args)
    else:
        score_cmd(args)


if __name__ == "__main__":
    main()
