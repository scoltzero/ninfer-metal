#!/usr/bin/env python3
"""Build Option A Stage 7 KL corpus (Aya 304 + jundot/omlx Python Code 64) for DeepSeek-V4.1-Flash-1214."""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import struct
import urllib.request
from typing import Any

import jinja2
import pyarrow.parquet as pq
from tokenizers import Tokenizer

AYA_TRAIN_PARQUET = (
    "https://huggingface.co/datasets/CohereLabs/aya_dataset/resolve/"
    "refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
CODE_PYTHON_URL = (
    "https://raw.githubusercontent.com/jundot/omlx/main/"
    "omlx/admin/bench_corpora/code_python.txt"
)
AYA_LANGS = ("eng", "zho", "jpn", "kor", "deu", "fra", "spa")


def _fetch_cached(url: str, cache_path: pathlib.Path) -> bytes:
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        return cache_path.read_bytes()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "omlx-m5-stage7/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    cache_path.write_bytes(data)
    return data


def _write_ds7c(out_bin: pathlib.Path, docs: list[dict[str, Any]]) -> int:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    with out_bin.open("wb") as f:
        f.write(b"DS7C")
        f.write(struct.pack("<I", len(docs)))
        for d in docs:
            toks = [int(t) for t in d["tokens"]]
            f.write(struct.pack("<I", len(toks)))
            f.write(struct.pack(f"<{len(toks)}i", *toks))
            total_tokens += len(toks)
    return total_tokens


def _build_aya_docs(
    parquet_bytes: bytes,
    tok: Tokenizer,
    tmpl: jinja2.Template,
    *,
    total_docs: int,
    min_tokens: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    table = pq.read_table(
        io.BytesIO(parquet_bytes),
        columns=["inputs", "targets", "language_code"],
    )
    quotas: dict[str, int] = {}
    base_q, rem = divmod(total_docs, len(AYA_LANGS))
    for i, lc in enumerate(AYA_LANGS):
        quotas[lc] = base_q + (1 if i < rem else 0)

    by_lang: dict[str, list[dict[str, Any]]] = {lc: [] for lc in AYA_LANGS}
    lang_col = table["language_code"].to_pylist()
    in_col = table["inputs"].to_pylist()
    tgt_col = table["targets"].to_pylist()

    for lc, inp, tgt in zip(lang_col, in_col, tgt_col):
        if lc not in quotas or len(by_lang[lc]) >= quotas[lc]:
            continue
        inp_s = (inp or "").strip()
        tgt_s = (tgt or "").strip()
        if not inp_s or not tgt_s:
            continue
        rendered = tmpl.render(
            messages=[
                {"role": "user", "content": inp_s},
                {"role": "assistant", "content": tgt_s},
            ],
            thinking_mode="chat",
            add_generation_prompt=False,
        )
        ids = tok.encode(rendered, add_special_tokens=False).ids
        if len(ids) < min_tokens:
            continue
        if len(ids) > max_tokens:
            ids = ids[:max_tokens]
        by_lang[lc].append(
            {
                "subset": "aya",
                "lang": lc,
                "text": rendered,
                "tokens": ids,
            }
        )
        if all(len(by_lang[k]) >= quotas[k] for k in AYA_LANGS):
            break

    for lc in AYA_LANGS:
        if len(by_lang[lc]) != quotas[lc]:
            raise RuntimeError(
                f"Insufficient Aya docs for {lc}: got {len(by_lang[lc])}, expected {quotas[lc]}"
            )

    docs: list[dict[str, Any]] = []
    for lc in AYA_LANGS:
        docs.extend(by_lang[lc])
    return docs


def _build_code_docs(
    code_text: str,
    tok: Tokenizer,
    *,
    num_docs: int,
    min_tokens: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    bos_id = tok.token_to_id("<｜begin▁of▁sentence｜>")
    if bos_id is None:
        bos_id = 0

    sections = code_text.split("\n# ===== FILE:")
    docs: list[dict[str, Any]] = []
    for idx, sec in enumerate(sections):
        if len(docs) >= num_docs:
            break
        txt = sec if idx == 0 else ("# ===== FILE:" + sec)
        txt = txt.strip()
        if not txt:
            continue
        ids = [int(bos_id)] + tok.encode(txt, add_special_tokens=False).ids
        if len(ids) < min_tokens:
            continue
        if len(ids) > max_tokens:
            ids = ids[:max_tokens]
        docs.append(
            {
                "subset": "code",
                "lang": "python",
                "text": txt,
                "tokens": ids,
            }
        )

    if len(docs) < num_docs:
        # Fill remaining from sliding non-overlapping windows of full text
        all_ids = tok.encode(code_text, add_special_tokens=False).ids
        stride = max_tokens - 1
        pos = 0
        while len(docs) < num_docs and pos + min_tokens <= len(all_ids):
            chunk = [int(bos_id)] + all_ids[pos : pos + stride]
            docs.append(
                {
                    "subset": "code",
                    "lang": "python",
                    "text": tok.decode(chunk[1:]),
                    "tokens": chunk,
                }
            )
            pos += stride

    if len(docs) != num_docs:
        raise RuntimeError(f"Expected {num_docs} code docs, got {len(docs)}")
    return docs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tok-dir",
        type=pathlib.Path,
        default=pathlib.Path("/tmp/dsv41_1214_tok"),
        help="Directory containing tokenizer.json and chat_template.jinja",
    )
    p.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=pathlib.Path("/tmp/dsv41_stage7_cache"),
    )
    p.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("/tmp/dsv41_stage7_corpus"),
    )
    p.add_argument("--aya-docs", type=int, default=304)
    p.add_argument("--code-docs", type=int, default=64)
    p.add_argument("--min-tokens", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument(
        "--sanity-2doc",
        action="store_true",
        help="Also emit 2-doc sanity pack (1 Aya eng + 1 Code python)",
    )
    args = p.parse_args()

    tok = Tokenizer.from_file(str(args.tok_dir / "tokenizer.json"))
    jenv = jinja2.Environment()
    tmpl = jenv.from_string((args.tok_dir / "chat_template.jinja").read_text())

    aya_parquet = _fetch_cached(AYA_TRAIN_PARQUET, args.cache_dir / "aya_train_0000.parquet")
    code_txt = _fetch_cached(CODE_PYTHON_URL, args.cache_dir / "code_python.txt").decode("utf-8")

    aya_docs = _build_aya_docs(
        aya_parquet,
        tok,
        tmpl,
        total_docs=args.aya_docs,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
    )
    code_docs = _build_code_docs(
        code_txt,
        tok,
        num_docs=args.code_docs,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
    )
    all_docs = aya_docs + code_docs

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / "aya304_code64_1214.jsonl"
    meta_path = args.out_dir / "aya304_code64_1214_meta.json"
    bin_path = args.out_dir / "aya304_code64_1214.bin"

    with jsonl_path.open("w", encoding="utf-8") as jf:
        for i, d in enumerate(all_docs):
            jf.write(
                json.dumps(
                    {
                        "id": i,
                        "subset": d["subset"],
                        "lang": d["lang"],
                        "n_tokens": len(d["tokens"]),
                        "tokens": d["tokens"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    meta_obj = {
        "docs": [
            {"subset": d["subset"], "lang": d["lang"], "n_tokens": len(d["tokens"])}
            for d in all_docs
        ]
    }
    meta_path.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
    total_tokens = _write_ds7c(bin_path, all_docs)

    vocab_size = tok.get_vocab_size()
    fp16_bytes = total_tokens * vocab_size * 2
    print(
        json.dumps(
            {
                "aya_docs": len(aya_docs),
                "code_docs": len(code_docs),
                "total_docs": len(all_docs),
                "total_tokens": total_tokens,
                "vocab_size": vocab_size,
                "expected_teacher_fp16_gb": fp16_bytes / 1e9,
                "bin_path": str(bin_path),
                "meta_path": str(meta_path),
            },
            indent=2,
        )
    )

    if args.sanity_2doc:
        sanity_docs = [aya_docs[0], code_docs[0]]
        s_meta = {
            "docs": [
                {"subset": d["subset"], "lang": d["lang"], "n_tokens": len(d["tokens"])}
                for d in sanity_docs
            ]
        }
        (args.out_dir / "sanity_2doc_meta.json").write_text(
            json.dumps(s_meta, indent=2), encoding="utf-8"
        )
        s_toks = _write_ds7c(args.out_dir / "sanity_2doc.bin", sanity_docs)
        print(
            json.dumps(
                {
                    "sanity_docs": 2,
                    "sanity_tokens": s_toks,
                    "sanity_fp16_gb": (s_toks * vocab_size * 2) / 1e9,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
