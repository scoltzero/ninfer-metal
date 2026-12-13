"""Regression tests for MIV Auxiliary Service (P0-2 FD-1 isolation, P1-9 embeddings & pure-MLX rerank)."""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import mlx.core as mx
from mlx_embeddings.models import bert, xlm_roberta
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

import aux_service


def _build_tiny_tokenizer(model_dir: Path) -> None:
    vocab = {
        "[UNK]": 0,
        "[PAD]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "hello": 4,
        "world": 5,
        "apple": 6,
        "silicon": 7,
        "query": 8,
        "relevant": 9,
        "irrelevant": 10,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    fast.save_pretrained(str(model_dir))


def _create_tiny_xlm_reranker(model_dir: Path, num_labels: int = 1) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    _build_tiny_tokenizer(model_dir)
    cfg = {
        "architectures": ["XLMRobertaForSequenceClassification"],
        "model_type": "xlm-roberta",
        "vocab_size": 16,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "max_position_embeddings": 32,
        "type_vocab_size": 2,
        "pad_token_id": 1,
        "layer_norm_eps": 1e-5,
        "num_labels": num_labels,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    args = xlm_roberta.ModelArgs.from_dict({**cfg, "add_pooling_layer": False})
    backbone = xlm_roberta.Model(args)
    weights: dict[str, mx.array] = {}
    for k, v in backbone.parameters().items():
        # Flatten nested dict
        pass

    def _flatten(prefix: str, node: object) -> None:
        if isinstance(node, dict):
            for k2, v2 in node.items():
                _flatten(f"{prefix}.{k2}" if prefix else k2, v2)
        elif isinstance(node, list):
            for idx, v2 in enumerate(node):
                _flatten(f"{prefix}.{idx}", v2)
        else:
            weights[f"roberta.{prefix}"] = node

    _flatten("", backbone.parameters())
    weights["classifier.dense.weight"] = mx.eye(16, dtype=mx.float32)
    weights["classifier.dense.bias"] = mx.zeros((16,), dtype=mx.float32)
    weights["classifier.out_proj.weight"] = mx.ones((num_labels, 16), dtype=mx.float32) * 0.1
    weights["classifier.out_proj.bias"] = mx.zeros((num_labels,), dtype=mx.float32)
    mx.save_safetensors(str(model_dir / "model.safetensors"), weights)


def _create_tiny_bert_reranker(model_dir: Path, num_labels: int = 2) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    _build_tiny_tokenizer(model_dir)
    cfg = {
        "architectures": ["BertForSequenceClassification"],
        "model_type": "bert",
        "vocab_size": 16,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "max_position_embeddings": 32,
        "type_vocab_size": 2,
        "pad_token_id": 1,
        "layer_norm_eps": 1e-5,
        "num_labels": num_labels,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    args = bert.ModelArgs.from_dict(cfg)
    backbone = bert.Model(args)
    weights: dict[str, mx.array] = {}

    def _flatten(prefix: str, node: object) -> None:
        if isinstance(node, dict):
            for k2, v2 in node.items():
                _flatten(f"{prefix}.{k2}" if prefix else k2, v2)
        elif isinstance(node, list):
            for idx, v2 in enumerate(node):
                _flatten(f"{prefix}.{idx}", v2)
        else:
            weights[f"bert.{prefix}"] = node

    _flatten("", backbone.parameters())
    weights["classifier.weight"] = mx.ones((num_labels, 16), dtype=mx.float32) * 0.1
    weights["classifier.bias"] = mx.zeros((num_labels,), dtype=mx.float32)
    mx.save_safetensors(str(model_dir / "model.safetensors"), weights)


def _create_tiny_bert_embedder(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    _build_tiny_tokenizer(model_dir)
    cfg = {
        "architectures": ["BertModel"],
        "model_type": "bert",
        "vocab_size": 16,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "max_position_embeddings": 32,
        "type_vocab_size": 2,
        "pad_token_id": 1,
        "layer_norm_eps": 1e-5,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    args = bert.ModelArgs.from_dict(cfg)
    backbone = bert.Model(args)
    weights: dict[str, mx.array] = {}

    def _flatten(prefix: str, node: object) -> None:
        if isinstance(node, dict):
            for k2, v2 in node.items():
                _flatten(f"{prefix}.{k2}" if prefix else k2, v2)
        elif isinstance(node, list):
            for idx, v2 in enumerate(node):
                _flatten(f"{prefix}.{idx}", v2)
        else:
            weights[prefix] = node

    _flatten("", backbone.parameters())
    mx.save_safetensors(str(model_dir / "model.safetensors"), weights)


class AuxServiceTests(unittest.TestCase):
    def test_stdout_fd_isolation_keeps_handshake_clean(self) -> None:
        script = (
            "import json, os, sys, aux_service\n"
            "hfd = aux_service._isolate_stdout_for_handshake()\n"
            "print('NOISY_BANNER_STDOUT', flush=True)\n"
            "os.write(1, b'NOISY_RAW_FD1\\n')\n"
            "os.write(hfd, (json.dumps({'port': 42424}) + '\\n').encode('utf-8'))\n"
            "os.close(hfd)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), '{"port": 42424}')

    def test_embeddings_and_rerank_routes(self) -> None:
        async def _run_async() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                emb_dir = root / "tiny-bert-emb"
                xlm_dir = root / "tiny-xlm-rerank"
                bert_cls_dir = root / "tiny-bert-rerank"
                _create_tiny_bert_embedder(emb_dir)
                _create_tiny_xlm_reranker(xlm_dir, num_labels=1)
                _create_tiny_bert_reranker(bert_cls_dir, num_labels=2)

                srv = aux_service.AuxServer(token="tok-test", config_file=None)
                srv.config["model_dirs"] = [str(root)]
                app = web.Application()
                app.router.add_post("/v1/embeddings", srv.handle_embeddings)
                app.router.add_post("/v1/rerank", srv.handle_rerank)
                app.router.add_post("/rerank", srv.handle_rerank)

                headers = {"X-MIV-Aux-Token": "tok-test"}
                async with TestClient(TestServer(app)) as client:
                    # 1. Embeddings: float + dimensions + L2 normalization
                    resp = await client.post(
                        "/v1/embeddings",
                        headers=headers,
                        json={"model": "tiny-bert-emb", "input": ["hello world", "apple"], "dimensions": 8},
                    )
                    self.assertEqual(resp.status, 200, await resp.text())
                    body = await resp.json()
                    self.assertEqual(len(body["data"]), 2)
                    vec0 = body["data"][0]["embedding"]
                    self.assertEqual(len(vec0), 8)
                    norm0 = math.sqrt(sum(v * v for v in vec0))
                    self.assertAlmostEqual(norm0, 1.0, places=4)

                    # 2. Embeddings: base64 + token-ID arrays
                    resp_b64 = await client.post(
                        "/v1/embeddings",
                        headers=headers,
                        json={
                            "model": "tiny-bert-emb",
                            "input": [[4, 5], [6, 7, 8]],
                            "encoding_format": "base64",
                            "dimensions": 4,
                        },
                    )
                    self.assertEqual(resp_b64.status, 200, await resp_b64.text())
                    body_b64 = await resp_b64.json()
                    raw = base64.b64decode(body_b64["data"][0]["embedding"])
                    floats = struct.unpack("<4f", raw)
                    self.assertAlmostEqual(math.sqrt(sum(x * x for x in floats)), 1.0, places=4)

                    # 3. Rerank: XLM-RoBERTa SequenceClassification (pure MLX)
                    resp_xlm = await client.post(
                        "/v1/rerank",
                        headers=headers,
                        json={
                            "model": "tiny-xlm-rerank",
                            "query": "apple silicon",
                            "documents": ["irrelevant text", {"text": "relevant apple"}],
                            "top_n": 1,
                            "return_documents": True,
                        },
                    )
                    self.assertEqual(resp_xlm.status, 200, await resp_xlm.text())
                    xlm_json = await resp_xlm.json()
                    self.assertEqual(len(xlm_json["results"]), 1)
                    self.assertIn("document", xlm_json["results"][0])
                    self.assertTrue(0.0 <= xlm_json["results"][0]["relevance_score"] <= 1.0)

                    # 4. Rerank: BERT 2-label SequenceClassification via /rerank alias
                    resp_bert = await client.post(
                        "/rerank",
                        headers=headers,
                        json={
                            "model": "tiny-bert-rerank",
                            "query": "apple",
                            "documents": ["apple", "world"],
                        },
                    )
                    self.assertEqual(resp_bert.status, 200, await resp_bert.text())
                    bert_json = await resp_bert.json()
                    self.assertEqual(len(bert_json["results"]), 2)
                    self.assertGreaterEqual(
                        bert_json["results"][0]["relevance_score"],
                        bert_json["results"][1]["relevance_score"],
                    )

                    # 5. Rerank: embedding cosine fallback
                    resp_cos = await client.post(
                        "/v1/rerank",
                        headers=headers,
                        json={
                            "model": "tiny-bert-emb",
                            "query": "apple",
                            "documents": ["apple", "hello world"],
                        },
                    )
                    self.assertEqual(resp_cos.status, 200, await resp_cos.text())
                    cos_json = await resp_cos.json()
                    self.assertEqual(cos_json["results"][0]["index"], 0)

        asyncio.run(_run_async())


if __name__ == "__main__":
    unittest.main()
