#!/usr/bin/env python3
"""
[MODEL:DeepSeek-V4.1-Flash] Export exact Engram hash table (`engram_hash_table.json`)
matching official `deepseek-ai/DeepSeek-V4.1-Flash-1214/inference/engram.py`.

Uses `tokenizers` + `numpy` (PCG64 `default_rng(10007 * layer_id)`) directly from
`tokenizer.json` and `config.json` without requiring `transformers` or `sympy`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Regex, Tokenizer, normalizers


def _is_prime_u64(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    # Deterministic Miller-Rabin bases for all n < 2^64.
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while candidate in seen_primes or not _is_prime_u64(candidate):
        candidate += 1
    return candidate


def build_compressed_token_map(
    backend_tokenizer: Tokenizer, vocab_size: int | None = None
) -> tuple[list[int], int]:
    """Exact replica of official `inference/engram.py::build_compressed_token_map`."""
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    tok_vocab = backend_tokenizer.get_vocab_size(with_added_tokens=True)
    n_tokens = vocab_size if vocab_size is not None else tok_vocab
    key_to_new: dict[str, int] = {}
    lookup = [0] * n_tokens
    for token_id in range(n_tokens):
        if token_id < tok_vocab:
            text = backend_tokenizer.decode([token_id], skip_special_tokens=False)
            if "\ufffd" in text:
                tok_str = backend_tokenizer.id_to_token(token_id)
                key = tok_str if tok_str is not None else f"<unk:{token_id}>"
            else:
                normalized = normalizer.normalize_str(text)
                key = normalized if normalized else text
        else:
            # Padding beyond tokenizer vocab (if vocab_size > len(tokenizer))
            key = f"<unused_token_{token_id}>"
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: list[int], max_ngram_size: int, compressed_vocab_size: int
) -> list[list[int]]:
    """Exact replica of official `inference/engram.py::compute_hash_multipliers`."""
    max_long = int(np.iinfo(np.int64).max)
    multiplier_bound = max(1, (max_long // compressed_vocab_size) // 2)
    rows: list[list[int]] = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * int(layer_id))
        values = generator.integers(
            low=0,
            high=multiplier_bound,
            size=(max_ngram_size,),
            dtype=np.int64,
        )
        rows.append([int(v * 2 + 1) for v in values.tolist()])
    return rows


def export_engram_hash_table(model_dir: Path, output_path: Path | None = None) -> dict[str, Any]:
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw.get("text_config", cfg_raw)

    layer_ids = [int(x) for x in tcfg["engram_layer_ids"]]
    max_ngram_size = int(tcfg["engram_max_ngram_size"])
    n_heads = int(tcfg["engram_n_heads"])
    engram_vocab_size = int(tcfg["engram_vocab_size"])
    expected_compressed = int(tcfg["engram_compressed_vocab_size"])
    raw_pad_id = int(tcfg.get("engram_pad_token_id", cfg_raw.get("pad_token_id", 2)))
    vocab_size = int(tcfg["vocab_size"])

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok_len = tok.get_vocab_size(with_added_tokens=True)
    token_map, compressed_vocab = build_compressed_token_map(tok, tok_len)
    if compressed_vocab != expected_compressed:
        raise RuntimeError(
            f"Compressed vocab size mismatch: got {compressed_vocab}, expected {expected_compressed}"
        )
    if len(token_map) < vocab_size:
        token_map.extend([compressed_vocab - 1] * (vocab_size - len(token_map)))

    primes_flat: list[list[int]] = []
    offsets_flat: list[list[int]] = []
    seen: set[int] = set()
    for _ in layer_ids:
        layer_primes: list[int] = []
        for _ in range(max_ngram_size - 1):
            cur = engram_vocab_size - 1
            for _ in range(n_heads):
                cur = find_next_prime(cur, seen)
                seen.add(cur)
                layer_primes.append(cur)
        layer_offsets = [0]
        for p in layer_primes[:-1]:
            layer_offsets.append(layer_offsets[-1] + p)
        primes_flat.append(layer_primes)
        offsets_flat.append(layer_offsets)

    multipliers = compute_hash_multipliers(layer_ids, max_ngram_size, compressed_vocab)
    payload: dict[str, Any] = {
        "schema": "dsv41-engram-hash-table-v1",
        "vocab_size": len(token_map),
        "tokenizer_vocab_size": tok_len,
        "compressed_vocab_size": compressed_vocab,
        "raw_pad_token_id": raw_pad_id,
        "pad_id": int(token_map[raw_pad_id]),
        "max_ngram_size": max_ngram_size,
        "n_heads": n_heads,
        "n_hash_cols": (max_ngram_size - 1) * n_heads,
        "engram_vocab_size": engram_vocab_size,
        "layer_ids": layer_ids,
        "multipliers": multipliers,
        "primes": primes_flat,
        "offsets": offsets_flat,
        "token_map": token_map,
    }
    if output_path is not None:
        output_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Export exact DeepSeek-V4.1 Engram hash table JSON")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    out = args.output if args.output is not None else (args.model_dir / "engram_hash_table.json")
    payload = export_engram_hash_table(args.model_dir, out)
    print(
        json.dumps(
            {
                "output": str(out),
                "compressed_vocab_size": payload["compressed_vocab_size"],
                "pad_id": payload["pad_id"],
                "layer_ids": payload["layer_ids"],
                "n_hash_cols": payload["n_hash_cols"],
                "bytes": out.stat().st_size,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
