"""Apple Silicon MLX `Mivfp4QLoRALinear` and lightweight `.miv` CausalLM for QLoRA fine-tuning.

Base `.miv` weights stay permanently frozen in compact 4.50 bpw `mivfp4` (or Q8 protected) planes;
only `BF16` `lora_a` and `lora_b` matrices receive gradients and AdamW optimizer state.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .miv_loader import (
    MivArtifactReader,
    MivWeightObject,
    dequantize_packed_weight_bf16,
    fwht64_mlx,
)

DEFAULT_QLORA_TARGET_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _rms_norm_mlx(x: mx.array, weight: mx.array, eps: float, offset: float = 0.0) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    g = weight.astype(mx.float32) + offset
    return (xf * inv * g).astype(x.dtype)


def _apply_rope_mlx(
    x: mx.array,
    rotary_dim: int,
    theta: float,
    *,
    interleaved: bool = False,
) -> mx.array:
    """Apply RoPE to `[B, S, H, D]` on leading `rotary_dim` channels."""
    if rotary_dim <= 0:
        return x
    seq = int(x.shape[1])
    half = rotary_dim // 2
    pos = mx.arange(seq, dtype=mx.float32)[:, None]
    exps = mx.arange(0, rotary_dim, 2, dtype=mx.float32) / float(rotary_dim)
    angles = pos / mx.power(mx.array(theta, dtype=mx.float32), exps)[None, :]
    cos = mx.cos(angles)[None, :, None, :]
    sin = mx.sin(angles)[None, :, None, :]

    x_rot = x[..., :rotary_dim].astype(mx.float32)
    if interleaved:
        x_pair = x_rot.reshape(*x.shape[:-1], half, 2)
        x0 = x_pair[..., 0]
        x1 = x_pair[..., 1]
        y = mx.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], axis=-1).reshape(
            *x.shape[:-1], rotary_dim
        )
    else:
        x0 = x_rot[..., :half]
        x1 = x_rot[..., half:]
        y = mx.concatenate([x0 * cos - x1 * sin, x0 * sin + x1 * cos], axis=-1)
    y_bf = y.astype(x.dtype)
    if rotary_dim == int(x.shape[-1]):
        return y_bf
    return mx.concatenate([y_bf, x[..., rotary_dim:]], axis=-1)


class Mivfp4QLoRALinear(nn.Module):
    """Linear layer holding frozen packed `.miv` planes (~4.50 bpw) + optional trainable BF16 LoRA."""

    def __init__(
        self,
        module_name: str,
        weight_obj: MivWeightObject,
        packed_planes: dict[str, mx.array],
        *,
        rank: int = 0,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.module_name = module_name
        self._weight_obj = weight_obj
        self._packed_planes = packed_planes
        self.out_features = int(weight_obj.shape[0])
        self.in_features = int(weight_obj.shape[1])
        self.has_fwht64 = weight_obj.input_transform == "fwht64"
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = (self.alpha / float(self.rank)) if self.rank > 0 else 0.0

        if self.rank > 0:
            bound = 1.0 / math.sqrt(float(self.in_features))
            self.lora_a = mx.random.uniform(
                low=-bound,
                high=bound,
                shape=(self.rank, self.in_features),
                dtype=mx.bfloat16,
            )
            self.lora_b = mx.zeros((self.out_features, self.rank), dtype=mx.bfloat16)

    @property
    def packed_bytes(self) -> int:
        return sum(int(arr.nbytes) for arr in self._packed_planes.values())

    @property
    def trainable_lora_bytes(self) -> int:
        if self.rank <= 0:
            return 0
        return int(self.lora_a.nbytes + self.lora_b.nbytes)

    def __call__(self, x: mx.array) -> mx.array:
        # On-the-fly BF16 dequantization of frozen packed planes (never materialized permanently).
        w_bf16 = mx.stop_gradient(
            dequantize_packed_weight_bf16(self._weight_obj, self._packed_planes)
        )
        x_base = fwht64_mlx(x) if self.has_fwht64 else x
        y = mx.matmul(x_base, w_bf16.T)
        if self.rank > 0:
            h = mx.matmul(x, self.lora_a.T)
            y = y + mx.matmul(h, self.lora_b.T) * mx.array(self.scale, dtype=x.dtype)
        return y


class _MivFullAttentionBlock(nn.Module):
    def __init__(
        self,
        reader: MivArtifactReader,
        layer_prefix: str,
        *,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        rotary_dim: int,
        rope_theta: float,
        eps: float,
        norm_offset: float,
        has_attn_output_gate: bool,
        target_suffixes: set[str],
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.rope_theta = rope_theta
        self.eps = eps
        self.norm_offset = norm_offset
        self.has_attn_output_gate = has_attn_output_gate

        ap = layer_prefix + ".self_attn."

        def _lin(leaf: str) -> Mivfp4QLoRALinear:
            mod = ap + leaf
            obj = reader.resolve_object(mod)
            r = rank if leaf in target_suffixes else 0
            return Mivfp4QLoRALinear(mod, obj, reader.load_packed_planes_mlx(obj), rank=r, alpha=alpha)

        self.q_proj = _lin("q_proj")
        self.k_proj = _lin("k_proj")
        self.v_proj = _lin("v_proj")
        self.o_proj = _lin("o_proj")
        self._q_norm = (
            reader.load_direct_mlx(ap + "q_norm.weight") if reader.has_object(ap + "q_norm.weight") else None
        )
        self._k_norm = (
            reader.load_direct_mlx(ap + "k_norm.weight") if reader.has_object(ap + "k_norm.weight") else None
        )

    def __call__(self, x: mx.array) -> mx.array:
        bsz, seq, _ = x.shape
        q_raw = self.q_proj(x)
        if self.has_attn_output_gate:
            qg = q_raw.reshape(bsz, seq, self.q_heads, 2, self.head_dim)
            q = qg[:, :, :, 0, :]
            gate = qg[:, :, :, 1, :]
        else:
            q = q_raw.reshape(bsz, seq, self.q_heads, self.head_dim)
            gate = None
        k = self.k_proj(x).reshape(bsz, seq, self.kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(bsz, seq, self.kv_heads, self.head_dim)

        if self._q_norm is not None and self._k_norm is not None:
            q = _rms_norm_mlx(q, self._q_norm, self.eps, self.norm_offset)
            k = _rms_norm_mlx(k, self._k_norm, self.eps, self.norm_offset)

        q = _apply_rope_mlx(q, self.rotary_dim, self.rope_theta, interleaved=False)
        k = _apply_rope_mlx(k, self.rotary_dim, self.rope_theta, interleaved=False)

        if self.kv_heads != self.q_heads:
            rep = self.q_heads // self.kv_heads
            k = mx.repeat(k, rep, axis=2)
            v = mx.repeat(v, rep, axis=2)

        qh = mx.transpose(q, (0, 2, 1, 3)).astype(mx.float32)
        kh = mx.transpose(k, (0, 2, 1, 3)).astype(mx.float32)
        vh = mx.transpose(v, (0, 2, 1, 3)).astype(mx.float32)
        scores = mx.matmul(qh, mx.transpose(kh, (0, 1, 3, 2))) * (1.0 / math.sqrt(float(self.head_dim)))
        mask = mx.triu(mx.full((seq, seq), -1e9, dtype=mx.float32), k=1)
        probs = mx.softmax(scores + mask[None, None, :, :], axis=-1)
        ctx = mx.transpose(mx.matmul(probs, vh), (0, 2, 1, 3)).astype(x.dtype)
        if gate is not None:
            ctx = ctx * mx.sigmoid(gate.astype(mx.float32)).astype(x.dtype)
        return self.o_proj(ctx.reshape(bsz, seq, self.q_heads * self.head_dim))


class _MivMlaAttentionBlock(nn.Module):
    def __init__(
        self,
        reader: MivArtifactReader,
        layer_prefix: str,
        *,
        num_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_dim: int,
        qk_rope_dim: int,
        v_head_dim: int,
        rope_theta: float,
        rope_interleaved: bool,
        eps: float,
        norm_offset: float,
        target_suffixes: set[str],
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_dim = qk_nope_dim
        self.qk_rope_dim = qk_rope_dim
        self.v_head_dim = v_head_dim
        self.rope_theta = rope_theta
        self.rope_interleaved = rope_interleaved
        self.eps = eps
        self.norm_offset = norm_offset

        ap = layer_prefix + ".self_attn."

        def _lin(leaf: str) -> Mivfp4QLoRALinear:
            mod = ap + leaf
            obj = reader.resolve_object(mod)
            r = rank if leaf in target_suffixes else 0
            return Mivfp4QLoRALinear(mod, obj, reader.load_packed_planes_mlx(obj), rank=r, alpha=alpha)

        if q_lora_rank > 0 and reader.has_object(ap + "q_a_proj"):
            self.q_a_proj = _lin("q_a_proj")
            self._q_a_norm = reader.load_direct_mlx(ap + "q_a_layernorm.weight")
            self.q_b_proj = _lin("q_b_proj")
            self.q_proj = None
        else:
            self.q_a_proj = None
            self._q_a_norm = None
            self.q_b_proj = None
            self.q_proj = _lin("q_proj")

        self.kv_a_proj_with_mqa = _lin("kv_a_proj_with_mqa")
        self._kv_a_norm = reader.load_direct_mlx(ap + "kv_a_layernorm.weight")
        self.kv_b_proj = _lin("kv_b_proj")
        self.o_proj = _lin("o_proj")

    def __call__(self, x: mx.array) -> mx.array:
        bsz, seq, _ = x.shape
        if self.q_a_proj is not None and self.q_b_proj is not None and self._q_a_norm is not None:
            ql = _rms_norm_mlx(self.q_a_proj(x), self._q_a_norm, self.eps, self.norm_offset)
            q_full = self.q_b_proj(ql)
        else:
            assert self.q_proj is not None
            q_full = self.q_proj(x)
        q_full = q_full.reshape(bsz, seq, self.num_heads, self.qk_nope_dim + self.qk_rope_dim)
        q_nope = q_full[..., : self.qk_nope_dim]
        q_pe = _apply_rope_mlx(
            q_full[..., self.qk_nope_dim :],
            self.qk_rope_dim,
            self.rope_theta,
            interleaved=self.rope_interleaved,
        )

        kv_a = self.kv_a_proj_with_mqa(x)
        c_kv = _rms_norm_mlx(
            kv_a[..., : self.kv_lora_rank], self._kv_a_norm, self.eps, self.norm_offset
        )
        k_pe = _apply_rope_mlx(
            kv_a[..., self.kv_lora_rank :].reshape(bsz, seq, 1, self.qk_rope_dim),
            self.qk_rope_dim,
            self.rope_theta,
            interleaved=self.rope_interleaved,
        )
        kv_b = self.kv_b_proj(c_kv).reshape(
            bsz, seq, self.num_heads, self.qk_nope_dim + self.v_head_dim
        )
        k_nope = kv_b[..., : self.qk_nope_dim]
        v = kv_b[..., self.qk_nope_dim :]
        k_pe_rep = mx.broadcast_to(k_pe, (bsz, seq, self.num_heads, self.qk_rope_dim))

        q_cat = mx.transpose(mx.concatenate([q_nope, q_pe], axis=-1), (0, 2, 1, 3)).astype(mx.float32)
        k_cat = mx.transpose(mx.concatenate([k_nope, k_pe_rep], axis=-1), (0, 2, 1, 3)).astype(mx.float32)
        vh = mx.transpose(v, (0, 2, 1, 3)).astype(mx.float32)
        scale = 1.0 / math.sqrt(float(self.qk_nope_dim + self.qk_rope_dim))
        scores = mx.matmul(q_cat, mx.transpose(k_cat, (0, 1, 3, 2))) * scale
        mask = mx.triu(mx.full((seq, seq), -1e9, dtype=mx.float32), k=1)
        probs = mx.softmax(scores + mask[None, None, :, :], axis=-1)
        ctx = mx.transpose(mx.matmul(probs, vh), (0, 2, 1, 3)).astype(x.dtype)
        return self.o_proj(ctx.reshape(bsz, seq, self.num_heads * self.v_head_dim))


class _MivDenseMlpBlock(nn.Module):
    def __init__(
        self,
        reader: MivArtifactReader,
        layer_prefix: str,
        *,
        target_suffixes: set[str],
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        mp = layer_prefix + ".mlp."

        def _lin(leaf: str) -> Mivfp4QLoRALinear:
            mod = mp + leaf
            obj = reader.resolve_object(mod)
            r = rank if leaf in target_suffixes else 0
            return Mivfp4QLoRALinear(mod, obj, reader.load_packed_planes_mlx(obj), rank=r, alpha=alpha)

        self.gate_proj = _lin("gate_proj")
        self.up_proj = _lin("up_proj")
        self.down_proj = _lin("down_proj")

    def __call__(self, x: mx.array) -> mx.array:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        gf = g.astype(mx.float32)
        prod = ((gf * mx.sigmoid(gf)) * u.astype(mx.float32)).astype(x.dtype)
        return self.down_proj(prod)


class _MivMoEMlpBlock(nn.Module):
    """Frozen 3D MoE experts + DeepSeek/Qwen router + optional trainable QLoRA shared experts."""

    def __init__(
        self,
        reader: MivArtifactReader,
        layer_prefix: str,
        *,
        text_config: dict[str, Any],
        target_suffixes: set[str],
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        mp = layer_prefix + ".mlp."
        gate_obj = reader.resolve_object(mp + "gate")
        self.gate = Mivfp4QLoRALinear(
            mp + "gate", gate_obj, reader.load_packed_planes_mlx(gate_obj), rank=0, alpha=alpha
        )
        bias_key = mp + "gate.e_score_correction_bias"
        self._router_bias = (
            reader.load_direct_mlx(bias_key, as_bf16=False) if reader.has_object(bias_key) else None
        )
        self.scoring_func = str(text_config.get("scoring_func") or "softmax").lower()
        self.top_k = int(text_config.get("num_experts_per_tok") or 2)
        self.n_group = int(text_config.get("n_group") or 1)
        self.topk_group = int(text_config.get("topk_group") or 1)
        self.routed_scaling = float(text_config.get("routed_scaling_factor") or 1.0)
        self.norm_topk_prob = bool(text_config.get("norm_topk_prob", True))

        self._exp_gate_obj = reader.resolve_object(mp + "switch_mlp.gate_proj")
        self._exp_up_obj = reader.resolve_object(mp + "switch_mlp.up_proj")
        self._exp_down_obj = reader.resolve_object(mp + "switch_mlp.down_proj")
        self._exp_gate_planes = reader.load_packed_planes_mlx(self._exp_gate_obj)
        self._exp_up_planes = reader.load_packed_planes_mlx(self._exp_up_obj)
        self._exp_down_planes = reader.load_packed_planes_mlx(self._exp_down_obj)

        shared_pfx: str | None = None
        for cand in (mp + "shared_experts.", mp + "shared_expert."):
            if reader.has_object(cand + "gate_proj"):
                shared_pfx = cand
                break
        if shared_pfx is not None:
            def _slin(leaf: str) -> Mivfp4QLoRALinear:
                mod = shared_pfx + leaf
                obj = reader.resolve_object(mod)
                r = rank if leaf in target_suffixes else 0
                return Mivfp4QLoRALinear(mod, obj, reader.load_packed_planes_mlx(obj), rank=r, alpha=alpha)

            self.shared_gate_proj: Mivfp4QLoRALinear | None = _slin("gate_proj")
            self.shared_up_proj: Mivfp4QLoRALinear | None = _slin("up_proj")
            self.shared_down_proj: Mivfp4QLoRALinear | None = _slin("down_proj")
        else:
            self.shared_gate_proj = None
            self.shared_up_proj = None
            self.shared_down_proj = None

    @property
    def expert_packed_bytes(self) -> int:
        total = 0
        for pl in (self._exp_gate_planes, self._exp_up_planes, self._exp_down_planes):
            total += sum(int(arr.nbytes) for arr in pl.values())
        return total

    @property
    def expert_weight_count(self) -> int:
        total = 0
        for obj in (self._exp_gate_obj, self._exp_up_obj, self._exp_down_obj):
            c = 1
            for d in obj.shape:
                c *= int(d)
            total += c
        return total

    def __call__(self, x: mx.array) -> mx.array:
        bsz, seq, h = x.shape
        x_flat = x.reshape(bsz * seq, h)
        logits = self.gate(x_flat).astype(mx.float32)  # [T, E]
        num_e = int(logits.shape[-1])
        if self.scoring_func == "sigmoid":
            scores = mx.sigmoid(logits)
            sel = scores + self._router_bias[None, :] if self._router_bias is not None else scores
        else:
            scores = mx.softmax(logits, axis=-1)
            sel = scores

        # Exact top-k mask per token (stop_gradient on discrete router indices for MLX VJP)
        if self.scoring_func == "sigmoid" and self.n_group > 1 and (num_e % self.n_group) == 0:
            epg = num_e // self.n_group
            sel_g = sel.reshape(-1, self.n_group, epg)
            top2_per_g = mx.sort(sel_g, axis=-1)[..., -min(2, epg) :]
            g_scores = mx.sum(top2_per_g, axis=-1)  # [T, n_group]
            g_order = mx.stop_gradient(mx.argsort(-g_scores, axis=-1)[:, : self.topk_group])
            g_mask = mx.zeros_like(g_scores)
            for gi in range(self.n_group):
                hit = mx.any(g_order == gi, axis=-1, keepdims=True).astype(mx.float32)
                g_mask = mx.where(mx.arange(self.n_group)[None, :] == gi, hit, g_mask)
            e_mask = mx.repeat(g_mask, epg, axis=-1)
            sel_eff = mx.where(e_mask > 0.5, sel, mx.array(-1e9, dtype=mx.float32))
            order = mx.stop_gradient(mx.argsort(-sel_eff, axis=-1)[:, : self.top_k])
        else:
            order = mx.stop_gradient(mx.argsort(-sel, axis=-1)[:, : self.top_k])
        top_w = mx.take_along_axis(scores, order, axis=-1)  # [T, K]
        if self.norm_topk_prob:
            top_w = top_w / (mx.sum(top_w, axis=-1, keepdims=True) + 1e-20)
        top_w = top_w * self.routed_scaling

        wg = mx.stop_gradient(dequantize_packed_weight_bf16(self._exp_gate_obj, self._exp_gate_planes))
        wu = mx.stop_gradient(dequantize_packed_weight_bf16(self._exp_up_obj, self._exp_up_planes))
        wd = mx.stop_gradient(dequantize_packed_weight_bf16(self._exp_down_obj, self._exp_down_planes))

        x_in = fwht64_mlx(x_flat) if self._exp_gate_obj.input_transform == "fwht64" else x_flat
        # Compute per-expert outputs for active experts (compact & differentiable wrt x)
        y_routed = mx.zeros_like(x_flat, dtype=mx.float32)
        for e in range(num_e):
            # Weight of expert e for each token [T, 1]
            mask_e = (order == e).astype(mx.float32)
            w_e = mx.sum(top_w * mask_e, axis=-1, keepdims=True)  # [T, 1]
            g_e = mx.matmul(x_in, wg[e].T).astype(mx.float32)
            u_e = mx.matmul(x_in, wu[e].T).astype(mx.float32)
            act_e = ((g_e * mx.sigmoid(g_e)) * u_e).astype(x.dtype)
            act_in = fwht64_mlx(act_e) if self._exp_down_obj.input_transform == "fwht64" else act_e
            d_e = mx.matmul(act_in, wd[e].T).astype(mx.float32)
            y_routed = y_routed + w_e * d_e

        y = y_routed.reshape(bsz, seq, h).astype(x.dtype)
        if self.shared_gate_proj is not None and self.shared_up_proj is not None and self.shared_down_proj is not None:
            sg = self.shared_gate_proj(x).astype(mx.float32)
            su = self.shared_up_proj(x).astype(mx.float32)
            y = y + self.shared_down_proj(((sg * mx.sigmoid(sg)) * su).astype(x.dtype))
        return y


class _MivTransformerLayer(nn.Module):
    def __init__(
        self,
        reader: MivArtifactReader,
        layer_prefix: str,
        *,
        attn: nn.Module,
        mlp: nn.Module,
        eps: float,
        norm_offset: float,
    ) -> None:
        super().__init__()
        self._input_norm = reader.load_direct_mlx(layer_prefix + ".input_layernorm.weight")
        self._post_norm = reader.load_direct_mlx(layer_prefix + ".post_attention_layernorm.weight")
        self.self_attn = attn
        self.mlp = mlp
        self.eps = eps
        self.norm_offset = norm_offset

    def __call__(self, x: mx.array) -> mx.array:
        h = x + self.self_attn(_rms_norm_mlx(x, self._input_norm, self.eps, self.norm_offset))
        return h + self.mlp(_rms_norm_mlx(h, self._post_norm, self.eps, self.norm_offset))


class Mivfp4CausalLM(nn.Module):
    """Frozen `.miv` CausalLM with trainable BF16 QLoRA adapters."""

    def __init__(
        self,
        reader: MivArtifactReader,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: tuple[str, ...] = DEFAULT_QLORA_TARGET_SUFFIXES,
    ) -> None:
        super().__init__()
        self.reader = reader
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.target_modules = tuple(target_modules)
        tc = reader.text_config
        self.hidden_size = int(tc["hidden_size"])
        self.num_layers = int(tc["num_hidden_layers"])
        self.vocab_size = int(tc["vocab_size"])
        self.eps = float(tc.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(
            (tc.get("rope_parameters") or {}).get("rope_theta")
            or tc.get("rope_theta", 10000.0)
        )
        partial_rot = float(
            (tc.get("rope_parameters") or {}).get("partial_rotary_factor")
            or tc.get("partial_rotary_factor", 1.0)
        )
        model_type = str(tc.get("model_type") or reader.config.get("model_type") or "").lower()
        self.norm_offset = (
            1.0
            if model_type.startswith(("qwen3_5", "qwen3_6", "qwen3_8", "qwen3.5", "qwen3.6", "qwen3.8"))
            else 0.0
        )

        # Detect text layer prefix
        prefix = "model."
        for cand in ("model.language_model.", "language_model.model.", "model."):
            if reader.has_object(cand + "embed_tokens.weight") or reader.has_object(
                cand + "layers.0.input_layernorm.weight"
            ):
                prefix = cand
                break
        self.model_prefix = prefix

        self._embed_tokens = reader.load_direct_mlx(prefix + "embed_tokens.weight")
        self._final_norm = reader.load_direct_mlx(prefix + "norm.weight")
        lm_name = "lm_head.weight" if reader.has_object("lm_head.weight") else (prefix + "embed_tokens.weight")
        lm_obj = reader.resolve_object(lm_name)
        self.lm_head = Mivfp4QLoRALinear(
            lm_name,
            lm_obj,
            reader.load_packed_planes_mlx(lm_obj),
            rank=0,
            alpha=alpha,
        )

        is_mla = bool(tc.get("kv_lora_rank")) or reader.has_object(
            prefix + "layers.0.self_attn.kv_a_proj_with_mqa"
        )
        n_heads = int(tc["num_attention_heads"])
        kv_heads = int(tc.get("num_key_value_heads", n_heads))
        head_dim = int(tc.get("head_dim") or (self.hidden_size // n_heads))
        rotary_dim = int(round(head_dim * partial_rot))
        target_set = set(target_modules)

        self.layers: list[_MivTransformerLayer] = []
        for li in range(self.num_layers):
            lp = f"{prefix}layers.{li}"
            if is_mla and reader.has_object(lp + ".self_attn.kv_a_proj_with_mqa"):
                attn: nn.Module = _MivMlaAttentionBlock(
                    reader,
                    lp,
                    num_heads=n_heads,
                    q_lora_rank=int(tc.get("q_lora_rank") or 0),
                    kv_lora_rank=int(tc["kv_lora_rank"]),
                    qk_nope_dim=int(tc["qk_nope_head_dim"]),
                    qk_rope_dim=int(tc["qk_rope_head_dim"]),
                    v_head_dim=int(tc["v_head_dim"]),
                    rope_theta=self.rope_theta,
                    rope_interleaved=bool(tc.get("rope_interleaved", True)),
                    eps=self.eps,
                    norm_offset=self.norm_offset,
                    target_suffixes=target_set,
                    rank=rank,
                    alpha=alpha,
                )
            else:
                q_obj = reader.resolve_object(lp + ".self_attn.q_proj")
                has_gate = int(q_obj.shape[0]) == 2 * n_heads * head_dim
                attn = _MivFullAttentionBlock(
                    reader,
                    lp,
                    q_heads=n_heads,
                    kv_heads=kv_heads,
                    head_dim=head_dim,
                    rotary_dim=rotary_dim,
                    rope_theta=self.rope_theta,
                    eps=self.eps,
                    norm_offset=self.norm_offset,
                    has_attn_output_gate=has_gate,
                    target_suffixes=target_set,
                    rank=rank,
                    alpha=alpha,
                )
            if reader.has_object(lp + ".mlp.switch_mlp.gate_proj"):
                mlp: nn.Module = _MivMoEMlpBlock(
                    reader,
                    lp,
                    text_config=tc,
                    target_suffixes=target_set,
                    rank=rank,
                    alpha=alpha,
                )
            else:
                mlp = _MivDenseMlpBlock(
                    reader,
                    lp,
                    target_suffixes=target_set,
                    rank=rank,
                    alpha=alpha,
                )
            self.layers.append(
                _MivTransformerLayer(
                    reader,
                    lp,
                    attn=attn,
                    mlp=mlp,
                    eps=self.eps,
                    norm_offset=self.norm_offset,
                )
            )

        # Freeze everything except BF16 lora_a and lora_b!
        self.freeze()
        for mod in self.qlora_linear_modules():
            if mod.rank > 0:
                mod.unfreeze(keys=["lora_a", "lora_b"], recurse=False)

    def qlora_linear_modules(self) -> list[Mivfp4QLoRALinear]:
        out: list[Mivfp4QLoRALinear] = []
        for _, mod in self.named_modules():
            if isinstance(mod, Mivfp4QLoRALinear):
                out.append(mod)
        return out

    def memory_report(self) -> dict[str, Any]:
        packed_b = 0
        lora_b = 0
        total_weights = 0
        adapter_count = 0
        for mod in self.qlora_linear_modules():
            packed_b += mod.packed_bytes
            total_weights += mod.out_features * mod.in_features
            if mod.rank > 0:
                lora_b += mod.trainable_lora_bytes
                adapter_count += 1
        for _, mod in self.named_modules():
            if isinstance(mod, _MivMoEMlpBlock):
                packed_b += mod.expert_packed_bytes
                total_weights += mod.expert_weight_count
        return {
            "frozen_packed_bytes": packed_b,
            "trainable_lora_bytes": lora_b,
            "effective_base_bpw": round((packed_b * 8.0 / total_weights), 4) if total_weights else 0.0,
            "lora_module_count": adapter_count,
            "rank": self.rank,
            "alpha": self.alpha,
        }

    def __call__(self, token_ids: mx.array) -> mx.array:
        x = self._embed_tokens[token_ids]
        for layer in self.layers:
            x = layer(x)
        x = _rms_norm_mlx(x, self._final_norm, self.eps, self.norm_offset)
        return self.lm_head(x)


def load_miv_qlora_model(
    model_path: Path | str,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    target_modules: tuple[str, ...] = DEFAULT_QLORA_TARGET_SUFFIXES,
) -> tuple[Mivfp4CausalLM, MivArtifactReader]:
    reader = MivArtifactReader(model_path)
    model = Mivfp4CausalLM(reader, rank=rank, alpha=alpha, target_modules=target_modules)
    return model, reader
