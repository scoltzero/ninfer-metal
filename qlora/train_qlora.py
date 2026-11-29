#!/usr/bin/env python3
"""Minimal runnable CLI for `mivfp4` / `mivfp4e` QLoRA fine-tuning on Apple Silicon MLX.

Example:
  ./omlx/.venv/bin/python qlora/train_qlora.py \
      --miv-model /path/to/model-mivfp4e \
      --data /path/to/tokens.jsonl \
      --output /path/to/lora-native \
      --export-standard-output /path/to/lora-hf-standard \
      --rank 8 --alpha 16 --steps 50 --lr 5e-4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qlora.export_adapter import (
    export_native_miv_adapter,
    export_unrotated_standard_adapter,
)
from qlora.mivfp4_qlora import (
    DEFAULT_QLORA_TARGET_SUFFIXES,
    load_miv_qlora_model,
)


def _load_token_sequences(data_path: Path, vocab_size: int, seq_len: int) -> np.ndarray:
    """Load token ID sequences from JSONL (`{"input_ids": [...]}` or `{"tokens": [...]}`) or JSON."""
    rows: list[list[int]] = []
    text = data_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty training data file: {data_path}")
    if text.startswith("["):
        parsed = json.loads(text)
        items = parsed if isinstance(parsed, list) else []
    else:
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    for item in items:
        seq = item.get("input_ids") or item.get("tokens") if isinstance(item, dict) else item
        if isinstance(seq, list) and len(seq) >= 2:
            clamped = [int(t) % vocab_size for t in seq[:seq_len]]
            if len(clamped) < seq_len:
                clamped = clamped + [0] * (seq_len - len(clamped))
            rows.append(clamped)
    if not rows:
        raise ValueError(f"No valid token sequences found in {data_path}")
    return np.asarray(rows, dtype=np.int32)


def train_mivfp4_qlora(
    *,
    miv_model: Path,
    sequences: np.ndarray,
    output_dir: Path,
    export_standard_dir: Path | None = None,
    rank: int = 8,
    alpha: float = 16.0,
    steps: int = 30,
    lr: float = 1e-3,
    batch_size: int = 2,
    target_modules: tuple[str, ...] = DEFAULT_QLORA_TARGET_SUFFIXES,
    seed: int = 42,
    export_dtype: str = "BF16",
) -> dict[str, Any]:
    mx.random.seed(seed)
    model, reader = load_miv_qlora_model(
        miv_model, rank=rank, alpha=alpha, target_modules=target_modules
    )
    try:
        mem = model.memory_report()
        optimizer = optim.AdamW(learning_rate=lr)

        def _loss_fn(m: nn.Module, inp: mx.array, tgt: mx.array) -> mx.array:
            logits = m(inp).astype(mx.float32)
            return nn.losses.cross_entropy(logits, tgt, reduction="mean")

        loss_and_grad = nn.value_and_grad(model, _loss_fn)
        n_rows = int(sequences.shape[0])
        losses: list[float] = []
        for step in range(steps):
            start = (step * batch_size) % n_rows
            idx = [(start + i) % n_rows for i in range(min(batch_size, n_rows))]
            batch = mx.array(sequences[idx], dtype=mx.int32)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
            loss, grads = loss_and_grad(model, inp, tgt)
            optimizer.update(model, grads)
            mx.eval(loss, model.parameters(), optimizer.state)
            losses.append(float(loss.item()))

        native_path = export_native_miv_adapter(model, reader, output_dir, dtype=export_dtype)
        standard_path: Path | None = None
        if export_standard_dir is not None:
            standard_path = export_unrotated_standard_adapter(
                model, reader, export_standard_dir, dtype=export_dtype
            )

        return {
            "miv_model": str(reader.artifact_path),
            "native_adapter_dir": str(native_path),
            "standard_adapter_dir": str(standard_path) if standard_path is not None else None,
            "rotation_basis_sha256": reader.rotation_basis_sha256,
            "memory_report": mem,
            "steps": steps,
            "initial_loss": round(losses[0], 6) if losses else None,
            "final_loss": round(losses[-1], 6) if losses else None,
            "losses": [round(x, 6) for x in losses],
        }
    finally:
        reader.close()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train BF16 QLoRA adapters directly on frozen 4.50 bpw .miv (mivfp4/mivfp4e) weights"
    )
    p.add_argument("--miv-model", type=Path, required=True, help="Path to .miv file or model dir")
    p.add_argument("--data", type=Path, required=True, help="JSON/JSONL file of token ID sequences")
    p.add_argument("--output", type=Path, required=True, help="Output directory for native hot-swap LoRA")
    p.add_argument(
        "--export-standard-output",
        type=Path,
        default=None,
        help="Optional output directory for inverse-rotated standard HF PEFT LoRA",
    )
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--export-dtype", choices=("BF16", "F32"), default="BF16")
    p.add_argument(
        "--target-modules",
        default=",".join(DEFAULT_QLORA_TARGET_SUFFIXES),
        help="Comma-separated projection leaf names to adapt",
    )
    return p


def main() -> None:
    args = _build_parser().parse_args()
    with_reader_vocab = 0
    from qlora.miv_loader import MivArtifactReader

    with MivArtifactReader(args.miv_model) as r:
        with_reader_vocab = int(r.text_config.get("vocab_size") or 32000)
    seqs = _load_token_sequences(args.data, with_reader_vocab, int(args.seq_len))
    targets = tuple(s.strip() for s in args.target_modules.split(",") if s.strip())
    rep = train_mivfp4_qlora(
        miv_model=args.miv_model,
        sequences=seqs,
        output_dir=args.output,
        export_standard_dir=args.export_standard_output,
        rank=int(args.rank),
        alpha=float(args.alpha),
        steps=int(args.steps),
        lr=float(args.lr),
        batch_size=int(args.batch_size),
        target_modules=targets,
        seed=int(args.seed),
        export_dtype=args.export_dtype,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
