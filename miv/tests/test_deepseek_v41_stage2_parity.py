"""Stage 2 Tiny-Config PyTorch Parity & Negative Controls for DeepSeek-V4.1-Flash-1214.

[MODEL:DeepSeek-V4.1-Flash] Faithful pure-PyTorch CPU oracle matching official
inference/{model,engram,vision,kernel}.py against the isolated C++ forward skeleton
(omlx_m5_dsv41_stage2_runner). Covers:
  - Stage 0 regression check (compress_ratios >= 0 accepted in packer/m5_artifact.py)
  - FP32 numerical parity (< 1e-5) for every layer hidden, Engram output,
    Prefill, Chunked Prefill, Cached Decode, DSpark MTP (seed + draft),
    and Vision + Multimodal prompt (image_mask, bias_vl, engram_mask)
  - BF16 Quant-Sim numerical parity (< 1e-3) + identical greedy argmax
  - 5 negative controls (each > 1e-2 max abs diff when flipped)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from packer import m5_artifact  # noqa: E402


# ---------------------------------------------------------------------------
# Pure-PyTorch CPU Reference Oracle (official model.py / engram.py / vision.py)
# ---------------------------------------------------------------------------

def maybe_bf16(x: torch.Tensor, bf16_sim: bool) -> torch.Tensor:
    if not bf16_sim:
        return x
    return x.to(torch.bfloat16).to(torch.float32)


def linear_sim(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    bf16_sim: bool,
    force_fp32: bool = False,
) -> torch.Tensor:
    if bf16_sim and not force_fp32:
        xb = x.to(torch.bfloat16).to(torch.float32)
        wb = w.to(torch.bfloat16).to(torch.float32)
        bb = bias.to(torch.bfloat16).to(torch.float32) if bias is not None else None
        return F.linear(xb, wb, bb).to(torch.bfloat16).to(torch.float32)
    return F.linear(x.float(), w.float(), bias.float() if bias is not None else None)


def rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float, bf16_sim: bool) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * r * weight.float()
    return maybe_bf16(y, bf16_sim)


def precompute_freqs_cos_sin_ref(
    dim: int,
    seqlen: int,
    orig_seqlen: int,
    theta: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    def find_correction_dim(num_rotations: float, d: int, base: float, max_pos: int) -> float:
        return d * math.log(max_pos / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot: float, high_rot: float, d: int, base: float, max_pos: int) -> tuple[int, int]:
        low = math.floor(find_correction_dim(low_rot, d, base, max_pos))
        high = math.ceil(find_correction_dim(high_rot, d, base, max_pos))
        return max(low, 0), min(high, d - 1)

    def linear_ramp(min_v: int, max_v: int, d: int) -> torch.Tensor:
        max_v_f = (min_v + 0.001) if min_v == max_v else float(max_v)
        linear_func = (torch.arange(d, dtype=torch.float32) - min_v) / (max_v_f - min_v)
        return torch.clamp(linear_func, 0.0, 1.0)

    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if orig_seqlen > 0 and factor != 1.0 and seqlen > orig_seqlen:
        low, high = find_correction_range(beta_fast, beta_slow, dim, theta, orig_seqlen)
        smooth = 1.0 - linear_ramp(low, high, dim // 2)
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    t = torch.arange(seqlen, dtype=torch.float32)
    freqs_mat = torch.outer(t, freqs)
    return torch.cos(freqs_mat), torch.sin(freqs_mat)


def apply_rotary_interleaved_ref(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    # x: [..., S, ..., D_rope] where axis 1 is seqlen
    x_even = x[..., 0::2].float()
    x_odd = x[..., 1::2].float()
    shape = [1] * x_even.ndim
    shape[1] = cos.shape[0]
    shape[-1] = cos.shape[1]
    c = cos.view(*shape)
    s = (-sin if inverse else sin).view(*shape)
    y0 = x_even * c - x_odd * s
    y1 = x_odd * c + x_even * s
    return torch.stack([y0, y1], dim=-1).flatten(-2).to(x.dtype)


def _exact_pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    bits = x.contiguous().view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return torch.ldexp(torch.ones_like(x), exp)


def fp8_block32_quant_dequant_ref(x: torch.Tensor, round_ue8m0: bool = True) -> torch.Tensor:
    shape = x.shape
    if shape[-1] < 32:
        return x
    rem = shape[-1] % 32
    head = x.float().reshape(-1, shape[-1])
    usable = head[:, : shape[-1] - rem].reshape(-1, (shape[-1] - rem) // 32, 32)
    amax = usable.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
    sc = _exact_pow2_ceil(amax * (1.0 / 448.0)) if round_ue8m0 else (amax * (1.0 / 448.0))
    q = (usable * (1.0 / sc)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
    deq = (q * sc).to(torch.bfloat16).to(torch.float32).reshape(head.shape[0], shape[-1] - rem)
    if rem > 0:
        deq = torch.cat([deq, head[:, shape[-1] - rem :]], dim=-1)
    return deq.view(shape)


def fp4_act_quant_dequant_ref(x: torch.Tensor, block_size: int, e4m3_scale: bool) -> torch.Tensor:
    shape = x.shape
    assert shape[-1] % block_size == 0
    xb = x.float().view(-1, shape[-1] // block_size, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    if e4m3_scale:
        amax = torch.clamp(amax, min=6.0 * (2.0 ** -9))
        s = (amax / 6.0).to(torch.float8_e4m3fn).to(torch.float32)
    else:
        amax = torch.clamp(amax, min=6.0 * (2.0 ** -126))
        s = _exact_pow2_ceil(amax / 6.0)
    u = (xb * (1.0 / s)).clamp(-6.0, 6.0)
    au = u.abs()
    q = torch.where(
        au > 5.0,
        6.0,
        torch.where(
            au >= 3.5,
            4.0,
            torch.where(
                au > 2.5,
                3.0,
                torch.where(
                    au >= 1.75,
                    2.0,
                    torch.where(
                        au > 1.25,
                        1.5,
                        torch.where(
                            au >= 0.75,
                            1.0,
                            torch.where(au > 0.25, 0.5, 0.0),
                        ),
                    ),
                ),
            ),
        ),
    )
    q = torch.where(u < 0.0, -q, q)
    return (q * s).view(shape).to(torch.bfloat16).to(torch.float32)


def _deterministic_topk_indices(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k descending by value, breaking exact float ties ascending by index (matches C++ std::partial_sort)."""
    width = scores.shape[-1]
    flat = scores.reshape(-1, width)
    idx_out = torch.empty((flat.shape[0], k), dtype=torch.long)
    val_out = torch.empty((flat.shape[0], k), dtype=torch.float32)
    for row_i in range(flat.shape[0]):
        row = flat[row_i].tolist()
        order = sorted(range(width), key=lambda idx: (-row[idx], idx))[:k]
        idx_out[row_i] = torch.tensor(order, dtype=torch.long)
        val_out[row_i] = torch.tensor([row[i] for i in order], dtype=torch.float32)
    out_shape = (*scores.shape[:-1], k)
    return val_out.view(out_shape), idx_out.view(out_shape)


def select_candidate_blocks_ref(
    logits: torch.Tensor,  # [B, S, width]
    compress_lens: int | torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    width = logits.size(-1)
    pad_n = (-width) % block_size
    scores = F.pad(logits, (0, pad_n), value=float("-inf"))
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    blk_idx = torch.arange(num_blocks, dtype=torch.long).view(1, 1, num_blocks)
    if isinstance(last, torch.Tensor):
        scores = scores.masked_fill(blk_idx == last.unsqueeze(-1), float("inf"))
    else:
        scores = scores.masked_fill(blk_idx == last, float("inf"))
    top_vals, top_idxs = _deterministic_topk_indices(scores, min(topk_blocks, num_blocks))
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top_idxs, top_vals > float("-inf"))
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


class DSV41ReferenceOracle:
    """Line-for-line PyTorch reference matching DeepSeek-V4.1-Flash-1214 inference/."""

    DEAD = -1

    def __init__(self, cfg: dict[str, Any], weights: dict[str, Any], hash_table: dict[str, Any]) -> None:
        self.cfg = cfg
        self.w = weights
        self.ht = hash_table
        self.freqs_by_layer: list[tuple[torch.Tensor, torch.Tensor]] = []
        for l in range(cfg["num_hidden_layers"]):
            r = cfg["compress_ratios"][l]
            if r > 0:
                orig_len = cfg["rope_original_max_position_embeddings"]
                theta = cfg["compress_rope_theta"]
            else:
                orig_len = 0
                theta = cfg["rope_theta"]
            self.freqs_by_layer.append(
                precompute_freqs_cos_sin_ref(
                    cfg["qk_rope_head_dim"],
                    cfg["max_seq_len"] + 16,
                    orig_len,
                    theta,
                    cfg["rope_scaling_factor"],
                    cfg["rope_yarn_beta_fast"],
                    cfg["rope_yarn_beta_slow"],
                )
            )
        self.mtp_freqs = precompute_freqs_cos_sin_ref(
            cfg["qk_rope_head_dim"],
            cfg["max_seq_len"] + cfg["dspark_block_size"] + 16,
            0,
            cfg["rope_theta"],
            cfg["rope_scaling_factor"],
            cfg["rope_yarn_beta_fast"],
            cfg["rope_yarn_beta_slow"],
        )
        self._build_owner_maps()
        self.reset()

    def _build_owner_maps(self) -> None:
        n_layers = self.cfg["num_hidden_layers"]
        kv_srcs = sorted(self.cfg["kv_source_layer_ids"])
        idx_srcs = sorted(self.cfg["index_source_layer_ids"])
        self.kv_owner = []
        self.idx_owner = []
        for l in range(n_layers):
            owners_le = [s for s in kv_srcs if s <= l]
            self.kv_owner.append(owners_le[-1] if owners_le else l)
            iowners_le = [s for s in idx_srcs if s <= l]
            self.idx_owner.append(iowners_le[-1] if iowners_le else -1)

    def reset(self, batch_size: int = 1) -> None:
        c = self.cfg
        n_layers = c["num_hidden_layers"]
        self.window_kv: list[torch.Tensor] = [
            torch.zeros(batch_size, c["sliding_window"], c["head_dim"], dtype=torch.float32)
            for _ in range(n_layers)
        ]
        self.compress_kv: dict[int, torch.Tensor] = {}
        self.comp_kv_state: dict[int, torch.Tensor] = {}
        self.comp_score_state: dict[int, torch.Tensor] = {}
        for l in c["kv_source_layer_ids"]:
            r = c["compress_ratios"][l]
            clen = c["max_seq_len"] // r
            self.compress_kv[l] = torch.zeros(batch_size, clen, c["head_dim"], dtype=torch.float32)
            if r > 1:
                self.comp_kv_state[l] = torch.zeros(batch_size, r, c["head_dim"], dtype=torch.float32)
                self.comp_score_state[l] = torch.full((batch_size, r, c["head_dim"]), float("-inf"), dtype=torch.float32)
        self.index_k: dict[int, torch.Tensor] = {}
        for l in c["kv_source_layer_ids"]:
            if l in c["index_source_layer_ids"]:
                r = c["compress_ratios"][l]
                clen = c["max_seq_len"] // r
                self.index_k[l] = torch.zeros(batch_size, clen, c["index_head_dim"], dtype=torch.float32)
        self.engram_tokens = torch.full((batch_size, c["max_seq_len"]), self.DEAD, dtype=torch.long)
        self.mtp_window_kv: list[torch.Tensor] = [
            torch.zeros(batch_size, c["sliding_window"], c["head_dim"], dtype=torch.float32)
            for _ in range(c["num_nextn_predict_layers"])
        ]
        self.shared_candidates: torch.Tensor | None = None
        self.shared_topk_idxs: dict[int, torch.Tensor] = {}

    def hc_mixes(
        self, x_hc: torch.Tensor, fn: torch.Tensor, base: torch.Tensor, scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.cfg
        hc = c["hc_mult"]
        b, s, _, d = x_hc.shape
        x_flat = x_hc.reshape(b * s, hc * d).float()
        rsqrt = torch.rsqrt(x_flat.square().mean(dim=-1, keepdim=True) + c["rms_norm_eps"])
        mixes = F.linear(x_flat, fn.float()) * rsqrt
        pre = torch.sigmoid(mixes[:, :hc] * scale[0].float() + base[:hc].float()) + c["hc_eps"]
        post = 2.0 * torch.sigmoid(mixes[:, hc : 2 * hc] * scale[1].float() + base[hc : 2 * hc].float())
        comb = torch.exp(
            mixes[:, 2 * hc :].reshape(-1, hc, hc) * scale[2].float()
            + base[2 * hc :].float().reshape(1, hc, hc)
        )
        eps = c["hc_eps"]
        comb = comb / (comb.sum(dim=1, keepdim=True) + eps)
        for _ in range(1, c["hc_sinkhorn_iters"]):
            comb = comb / (comb.sum(dim=2, keepdim=True) + eps)
            comb = comb / (comb.sum(dim=1, keepdim=True) + eps)
        return pre.view(b, s, hc), post.view(b, s, hc), comb.view(b, s, hc, hc)

    def hc_pre(self, x: torch.Tensor, pre_mix: torch.Tensor, bf16_sim: bool) -> torch.Tensor:
        y = torch.sum(pre_mix.unsqueeze(-1).float() * x.float(), dim=2)
        return maybe_bf16(y, bf16_sim)

    def hc_post(
        self, x_sub: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor, bf16_sim: bool
    ) -> torch.Tensor:
        # comb[c_in, c_out]
        y = post.unsqueeze(-1).float() * x_sub.unsqueeze(-2).float() + torch.sum(
            comb.unsqueeze(-1).float() * residual.unsqueeze(-2).float(), dim=2
        )
        return maybe_bf16(y, bf16_sim)

    def _run_layer(
        self,
        l: int,
        lw: dict[str, Any],
        x: torch.Tensor,
        start_pos: int,
        pre_mix: torch.Tensor,
        image_mask: torch.Tensor | None,
        bf16_sim: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        bsz, seqlen, hc, dim = x.shape

        # 1. Attention sub-block
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, lw["hc_attn_fn"], lw["hc_attn_base"], lw["hc_attn_scale"])
        x_in = self.hc_pre(x, pre_mix, bf16_sim)
        x_norm = rms_norm_ref(x_in, lw["attn_norm"], c["rms_norm_eps"], bf16_sim)

        h_q = c["num_attention_heads"]
        hd = c["head_dim"]
        rd = c["qk_rope_head_dim"]
        end_pos = start_pos + seqlen
        win = c["sliding_window"]
        cos_all, sin_all = self.freqs_by_layer[l]
        cos_chunk, sin_chunk = cos_all[start_pos:end_pos], sin_all[start_pos:end_pos]

        qr = rms_norm_ref(linear_sim(x_norm, lw["wq_a"], None, bf16_sim), lw["q_norm"], c["rms_norm_eps"], bf16_sim)
        q = linear_sim(qr, lw["wq_b"], None, bf16_sim).view(bsz, seqlen, h_q, hd)
        q_pe = apply_rotary_interleaved_ref(q[..., -rd:], cos_chunk, sin_chunk, inverse=False)
        q = torch.cat([q[..., :-rd], q_pe], dim=-1)

        # Every layer builds its own causal window KV ring [start_pos .. end_pos)
        kv_now = rms_norm_ref(linear_sim(x_norm, lw["wkv"], None, bf16_sim), lw["kv_norm"], c["rms_norm_eps"], bf16_sim)
        k_pe = apply_rotary_interleaved_ref(kv_now[..., -rd:].unsqueeze(2), cos_chunk, sin_chunk, inverse=False).squeeze(2)
        kv_now = torch.cat([kv_now[..., :-rd], k_pe], dim=-1)
        if bf16_sim:
            kv_now = fp8_block32_quant_dequant_ref(kv_now, True)

        # Chronological causal window KV buffer [prev_tail + seqlen] matching sparse_attn
        prev_tail = 0 if start_pos == 0 else min(start_pos, win)
        win_buf_list = []
        for b in range(bsz):
            prev_slices = [self.window_kv[l][b, (start_pos - prev_tail + i) % win] for i in range(prev_tail)]
            cur_slices = [kv_now[b, s_i] for s_i in range(seqlen)]
            win_buf_list.append(torch.stack(prev_slices + cur_slices, dim=0))
            for s_i in range(seqlen):
                p = start_pos + s_i
                self.window_kv[l][b, p % win] = kv_now[b, s_i].float()
        kv_all = torch.stack(win_buf_list, dim=0)  # [B, prev_tail + seqlen, hd]

        # Window topk indices per query token
        win_topk = min(end_pos, win)
        win_idxs = torch.full((bsz, seqlen, win_topk), -1, dtype=torch.long)
        for s_i in range(seqlen):
            p = start_pos + s_i
            w_start = max(0, p - win + 1)
            for k in range(win_topk):
                kp = w_start + k
                if kp <= p:
                    win_idxs[:, s_i, k] = kp - (start_pos - prev_tail)

        topk_all = win_idxs
        ratio = c["compress_ratios"][l]
        if ratio > 0:
            total_comp_len = end_pos // ratio
            prev_comp_len = start_pos // ratio
            new_latents = total_comp_len - prev_comp_len
            is_kv_src = l in c["kv_source_layer_ids"]
            is_idx_src = l in c["index_source_layer_ids"]
            kv_owner = self.kv_owner[l]
            idx_owner = self.idx_owner[l]

            # 1. Compressor yields unrotated pre-RoPE latents
            latents = None
            if is_kv_src:
                cp = lw["compressor"]
                if ratio == 1:
                    latents = rms_norm_ref(linear_sim(x_norm, cp["wkv"], None, bf16_sim), cp["norm"], c["rms_norm_eps"], bf16_sim)
                else:
                    ckv = linear_sim(x_norm, cp["wkv"], None, bf16_sim, force_fp32=True).float()
                    csc = linear_sim(x_norm, cp["wgate"], None, bf16_sim, force_fp32=True).float()
                    pooled_rows = [[[] for _ in range(0)] for _ in range(bsz)]
                    for b in range(bsz):
                        out_b = []
                        for s_i in range(seqlen):
                            p = start_pos + s_i
                            slot = p % ratio
                            self.comp_kv_state[l][b, slot] = ckv[b, s_i]
                            self.comp_score_state[l][b, slot] = csc[b, s_i]
                            if (p + 1) % ratio == 0:
                                w_pool = torch.softmax(self.comp_score_state[l][b, :ratio], dim=0)
                                pvec = (w_pool * self.comp_kv_state[l][b, :ratio]).sum(dim=0)
                                out_b.append(maybe_bf16(pvec, bf16_sim))
                        if out_b:
                            pooled_rows[b] = torch.stack(out_b, dim=0)
                    if new_latents > 0:
                        pre_norm = torch.stack(pooled_rows, dim=0)
                        latents = rms_norm_ref(pre_norm, cp["norm"], c["rms_norm_eps"], bf16_sim)

            # 2. Indexer BEFORE rotating latent & writing compress_kv_cache
            if is_idx_src:
                if total_comp_len == 0:
                    comp_idxs = torch.empty(bsz, seqlen, 0, dtype=torch.long)
                else:
                    ix = lw["indexer"]
                    if is_kv_src and latents is not None and new_latents > 0:
                        ik = rms_norm_ref(linear_sim(latents, ix["wk"], None, bf16_sim), ix["k_norm"], c["rms_norm_eps"], bf16_sim)
                        pos_lat = [(prev_comp_len + j) * ratio for j in range(new_latents)]
                        lc = cos_all[pos_lat]
                        ls = sin_all[pos_lat]
                        ik_rot_tail = apply_rotary_interleaved_ref(ik[..., -rd:].unsqueeze(2), lc, ls, inverse=False).squeeze(2)
                        ik = torch.cat([ik[..., :-rd], ik_rot_tail], dim=-1)
                        if bf16_sim:
                            ik = fp4_act_quant_dequant_ref(ik, 32, False)
                        self.index_k[l][:, prev_comp_len:total_comp_len] = ik.float()
                    iq = linear_sim(qr, ix["wq_b"], None, bf16_sim).view(bsz, seqlen, c["index_n_heads"], c["index_head_dim"])
                    iq_tail = apply_rotary_interleaved_ref(iq[..., -rd:], cos_chunk, sin_chunk, inverse=False)
                    iq = torch.cat([iq[..., :-rd], iq_tail], dim=-1)
                    if bf16_sim:
                        iq = fp4_act_quant_dequant_ref(iq, 32, False)
                    w_proj = linear_sim(x_norm, ix["weights_proj"], None, bf16_sim).float()
                    w_proj = w_proj * ((c["index_head_dim"] ** -0.5) * (c["index_n_heads"] ** -0.5))
                    k_buf = self.index_k[kv_owner][:, :total_comp_len]
                    raw_scores = F.relu(torch.einsum("bshd,btd->bsht", iq.float(), k_buf.float()))
                    idx_scores = (raw_scores * w_proj.unsqueeze(-1)).sum(dim=2)  # [B, S, total_comp_len]

                    clens = torch.tensor([(start_pos + s_i + 1) // ratio for s_i in range(seqlen)], dtype=torch.long).view(1, seqlen, 1)
                    k_positions = torch.arange(total_comp_len, dtype=torch.long).view(1, 1, total_comp_len)
                    idx_scores = idx_scores.masked_fill(k_positions >= clens, float("-inf"))

                    if l == c["candidate_source_layer_id"]:
                        self.shared_candidates = select_candidate_blocks_ref(
                            idx_scores, clens.squeeze(-1), c["candidate_topk_blocks"], c["candidate_block_size"]
                        )
                    elif 0 <= c["candidate_source_layer_id"] < l and self.shared_candidates is not None:
                        idx_scores = idx_scores.masked_fill(~self.shared_candidates, float("-inf"))

                    tk = min(c["index_topk"], total_comp_len)
                    _, raw_picked = _deterministic_topk_indices(idx_scores, tk)
                    picked = raw_picked.sort(dim=-1).values
                    comp_idxs = torch.where(picked < clens, picked, -1)
                self.shared_topk_idxs[l] = comp_idxs
            else:
                comp_idxs = self.shared_topk_idxs[idx_owner]

            # 3. Rotate latent & write compress_kv_cache AFTER indexer
            if is_kv_src and latents is not None and new_latents > 0:
                pos_lat = [(prev_comp_len + j) * ratio for j in range(new_latents)]
                lc = cos_all[pos_lat]
                ls = sin_all[pos_lat]
                lat_tail = apply_rotary_interleaved_ref(latents[..., -rd:].unsqueeze(2), lc, ls, inverse=False).squeeze(2)
                latents = torch.cat([latents[..., :-rd], lat_tail], dim=-1)
                if bf16_sim:
                    latents = fp4_act_quant_dequant_ref(latents, 16, True)
                self.compress_kv[l][:, prev_comp_len:total_comp_len] = latents.float()

            if total_comp_len > 0:
                kv_all = torch.cat([kv_all, self.compress_kv[kv_owner][:, :total_comp_len]], dim=1)
                if comp_idxs.shape[-1] > 0:
                    shifted_comp = torch.where(comp_idxs >= 0, comp_idxs + (prev_tail + seqlen), -1)
                    topk_all = torch.cat([topk_all, shifted_comp], dim=-1)

        o = self._sparse_attn(q, kv_all, lw["attn_sink"], topk_all, hd ** -0.5, bf16_sim)
        o_tail = apply_rotary_interleaved_ref(o[..., -rd:], cos_chunk, sin_chunk, inverse=True)
        o = torch.cat([o[..., :-rd], o_tail], dim=-1)
        if bf16_sim:
            o = fp8_block32_quant_dequant_ref(o, True)

        og = c["o_groups"]
        gin = (h_q * hd) // og
        o_grp = o.reshape(bsz, seqlen, og, gin)
        woa = lw["wo_a"].reshape(og, c["o_lora_rank"], gin)
        if bf16_sim:
            o_proj = torch.einsum("bsgk,grk->bsgr", maybe_bf16(o_grp, True), maybe_bf16(woa, True)).to(torch.bfloat16).to(torch.float32)
        else:
            o_proj = torch.einsum("bsgk,grk->bsgr", o_grp.float(), woa.float())
        attn_out = linear_sim(o_proj.reshape(bsz, seqlen, og * c["o_lora_rank"]), lw["wo_b"], None, bf16_sim)
        x = self.hc_post(attn_out, x, attn_post, attn_comb, bf16_sim)

        # 2. FFN sub-block (uses attn_pre)
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, lw["hc_ffn_fn"], lw["hc_ffn_base"], lw["hc_ffn_scale"])
        xf_in = self.hc_pre(x, attn_pre, bf16_sim)
        xf_norm = rms_norm_ref(xf_in, lw["ffn_norm"], c["rms_norm_eps"], bf16_sim)
        ffn_out = self._run_moe(lw, xf_norm, image_mask, False, bf16_sim)
        x = self.hc_post(ffn_out, x, ffn_post, ffn_comb, bf16_sim)
        return x, ffn_pre

    def _sparse_attn(
        self, q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, scale: float, bf16_sim: bool = False
    ) -> torch.Tensor:
        bsz, seqlen, h_q, hd = q.shape
        topk = topk_idxs.shape[-1]
        out = torch.zeros_like(q, dtype=torch.float32)
        for b in range(bsz):
            for s_i in range(seqlen):
                idxs = [int(topk_idxs[b, s_i, k].item()) for k in range(topk) if int(topk_idxs[b, s_i, k].item()) >= 0]
                if not idxs:
                    continue
                k_mat = kv[b, idxs]  # [M, hd]
                logits = torch.matmul(q[b, s_i].float(), k_mat.t().float()) * scale  # [H, M]
                mx = logits.max(dim=-1, keepdim=True).values
                exps = torch.exp(logits - mx)
                sink_exp = torch.exp(attn_sink.float().unsqueeze(-1) - mx)
                probs = exps / (exps.sum(dim=-1, keepdim=True) + sink_exp)
                out[b, s_i] = torch.matmul(probs, k_mat.float())
        return maybe_bf16(out, bf16_sim)

    def _run_moe(
        self, lw: dict[str, Any], x: torch.Tensor, image_mask: torch.Tensor | None, is_mtp: bool, bf16_sim: bool
    ) -> torch.Tensor:
        c = self.cfg
        bsz, seqlen, dim = x.shape
        x_flat = x.reshape(-1, dim)
        lim = c["swiglu_limit"]
        logits = linear_sim(x_flat, lw["gate_weight"], None, bf16_sim, force_fp32=True).float()
        if c["scoring_func"] == "softmax":
            scores = torch.softmax(logits / c["gate_temp"], dim=-1)
        elif c["scoring_func"] == "sigmoid":
            scores = torch.sigmoid(logits / c["gate_temp"])
        else:
            scores = torch.sqrt(F.softplus(logits / c["gate_temp"]))

        orig = scores
        if image_mask is not None and lw.get("gate_bias_vl") is not None:
            bias = torch.where(image_mask.reshape(-1, 1), lw["gate_bias_vl"].float().unsqueeze(0), lw["gate_bias"].float().unsqueeze(0))
        else:
            bias = lw["gate_bias"].float().unsqueeze(0)
        tk = c["dspark_num_experts_per_tok"] if is_mtp else c["num_experts_per_tok"]
        _, indices = _deterministic_topk_indices(scores + bias, tk)
        wts = orig.gather(1, indices)
        if c["norm_topk_prob"] and tk > 1:
            wts = wts / (wts.sum(dim=-1, keepdim=True) + 1e-20)
        wts = wts * c["routed_scaling_factor"]

        y = torch.zeros_like(x_flat, dtype=torch.float32)
        for e_idx, ex in enumerate(lw["experts"]):
            tok_idx, top_pos = torch.where(indices == e_idx)
            if tok_idx.numel() == 0:
                continue
            xe = x_flat[tok_idx]
            ge = linear_sim(xe, ex["w1"], None, bf16_sim).float().clamp(max=lim)
            ue = linear_sim(xe, ex["w3"], None, bf16_sim).float().clamp(-lim, lim)
            ae = maybe_bf16((F.silu(ge) * ue) * wts[tok_idx, top_pos, None], bf16_sim)
            y[tok_idx] += linear_sim(ae, ex["w2"], None, bf16_sim).float()

        sh = lw["shared_experts"]
        g_s = linear_sim(x_flat, sh["w1"], None, bf16_sim).float().clamp(max=lim)
        u_s = linear_sim(x_flat, sh["w3"], None, bf16_sim).float().clamp(-lim, lim)
        y += linear_sim(maybe_bf16(F.silu(g_s) * u_s, bf16_sim), sh["w2"], None, bf16_sim).float()
        return maybe_bf16(y.view(bsz, seqlen, dim), bf16_sim)

    def encode_image(self, patches: torch.Tensor, nh: int, nw: int, bf16_sim: bool) -> torch.Tensor:
        c = self.cfg
        vw = self.w["vision"]
        np_ = nh * nw
        vdim = c["vision_hidden_size"]
        vheads = c["vision_num_heads"]
        vhd = vdim // vheads
        h_ids = torch.arange(nh).repeat_interleave(nw)
        w_ids = torch.arange(nw).repeat(nh)
        half_r = vhd // 4
        inv_f = 1.0 / (c["vision_rope_theta"] ** (torch.arange(0, half_r * 2, 2, dtype=torch.float32) / (vhd // 2)))
        ang_h = torch.outer(h_ids.float(), inv_f)
        ang_w = torch.outer(w_ids.float(), inv_f)
        freqs = torch.cat([ang_h, ang_w], dim=-1)
        freqs2 = torch.cat([freqs, freqs], dim=-1)
        cos_2d = torch.cos(freqs2).unsqueeze(1)
        sin_2d = torch.sin(freqs2).unsqueeze(1)

        def rot_half(t: torch.Tensor) -> torch.Tensor:
            a, b = t.chunk(2, dim=-1)
            return torch.cat([-b, a], dim=-1)

        x = linear_sim(patches, vw["patch_proj"], vw["patch_bias"], bf16_sim)
        for vb in vw["blocks"]:
            h1 = rms_norm_ref(x, vb["norm1"], 1e-6, bf16_sim)
            qkv = linear_sim(h1, vb["wqkv"], vb["wqkv_bias"], bf16_sim).view(np_, 3, vheads, vhd)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            q = maybe_bf16(q.float() * cos_2d + rot_half(q.float()) * sin_2d, bf16_sim)
            k = maybe_bf16(k.float() * cos_2d + rot_half(k.float()) * sin_2d, bf16_sim)
            scores = torch.einsum("ihd,jhd->hij", q.float(), k.float()) * (vhd ** -0.5)
            probs = torch.softmax(scores, dim=-1)
            ao = torch.einsum("hij,jhd->ihd", probs, v.float()).reshape(np_, vdim)
            ao = linear_sim(maybe_bf16(ao, bf16_sim), vb["wo"], vb["wo_bias"], bf16_sim)
            x = maybe_bf16(x.float() + ao.float(), bf16_sim)
            h2 = rms_norm_ref(x, vb["norm2"], 1e-6, bf16_sim)
            gu = linear_sim(h2, vb["mlp_w1"], None, bf16_sim).float()
            gate, up = gu.chunk(2, dim=-1)
            act = maybe_bf16(F.silu(gate) * up, bf16_sim)
            mo = linear_sim(act, vb["mlp_w2"], None, bf16_sim)
            x = maybe_bf16(x.float() + mo.float(), bf16_sim)
        x = rms_norm_ref(x, vw["norm"], 1e-6, bf16_sim)
        r = c["vision_downsample_ratio"]
        xt = x.float().t().view(1, vdim, nh, nw)
        unf = F.unfold(xt, kernel_size=r, stride=r)
        x_aligned = maybe_bf16(unf.squeeze(0).t(), bf16_sim)
        h_a = maybe_bf16(F.gelu(linear_sim(x_aligned, vw["aligner_w1"], vw["aligner_w1_bias"], bf16_sim).float()), bf16_sim)
        return linear_sim(h_a, vw["aligner_w2"], vw["aligner_w2_bias"], bf16_sim)

    def _engram_hashes(
        self, layer_idx: int, input_ids: torch.Tensor, bsz: int, start_pos: int, seqlen: int, engram_mask: torch.Tensor | None
    ) -> torch.Tensor:
        c = self.cfg
        e_idx = c["engram_layer_ids"].index(layer_idx)
        max_ng = c["engram_max_ngram_size"]
        nh = c["engram_n_heads"]
        nhc = (max_ng - 1) * nh
        mults = self.ht["multipliers"][e_idx]
        primes = self.ht["primes"][e_idx]
        offsets = self.ht["offsets"][e_idx]
        pad_id = self.ht["pad_id"]
        out = torch.zeros(bsz, seqlen, nhc, dtype=torch.long)
        for b in range(bsz):
            for s_i in range(seqlen):
                p = start_pos + s_i
                shifted = []
                blocked = False
                for shift in range(max_ng):
                    src = int(self.engram_tokens[b, max(0, p - shift)].item())
                    if p < shift or src == self.DEAD:
                        blocked = True
                    shifted.append(pad_id if blocked else src)
                col = 0
                rolling = shifted[0] * mults[0]
                for i in range(1, max_ng):
                    rolling ^= shifted[i] * mults[i]
                    for _ in range(nh):
                        hval = (rolling % primes[col]) + offsets[col]
                        out[b, s_i, col] = hval
                        col += 1
        return out

    def forward_backbone(
        self,
        input_ids: torch.Tensor,
        start_pos: int,
        bf16_sim: bool = False,
        full_logits: bool = False,
        images: list[dict[str, Any]] | None = None,
        token_types: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        c = self.cfg
        bsz, seqlen = input_ids.shape
        image_mask = None if token_types is None else (token_types >= 0)
        engram_mask = None if image_mask is None else (~image_mask)

        tmap = self.ht["token_map"]
        for b in range(bsz):
            for s_i in range(seqlen):
                tid = int(input_ids[b, s_i].item())
                val = self.DEAD if (engram_mask is not None and not bool(engram_mask[b, s_i].item())) else tmap[tid]
                self.engram_tokens[b, start_pos + s_i] = val

        x_emb = maybe_bf16(self.w["embed"][input_ids], bf16_sim)
        if images and token_types is not None:
            vw = self.w["vision"]
            for im in images:
                feats = self.encode_image(im["patches"], im["n_vit_h"], im["n_vit_w"], bf16_sim)
                img_idx = 0
                for j, tp in enumerate(im["types"]):
                    pos = im["start"] + j
                    if tp == 0:
                        x_emb[0, pos] = maybe_bf16(vw["image_start"], bf16_sim)
                    elif tp == 2:
                        x_emb[0, pos] = maybe_bf16(vw["image_newline"], bf16_sim)
                    elif tp == 3:
                        x_emb[0, pos] = maybe_bf16(vw["image_end"], bf16_sim)
                    elif tp == 1:
                        x_emb[0, pos] = maybe_bf16(feats[img_idx], bf16_sim)
                        img_idx += 1

        hc = c["hc_mult"]
        h = x_emb.float().unsqueeze(2).repeat(1, 1, hc, 1)
        pre_mix = torch.zeros(bsz, seqlen, hc, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0

        main_hiddens = []
        layer_outputs = []
        engram_outputs = []
        target_set = set(c["dspark_target_layer_ids"])

        for l in range(c["num_hidden_layers"]):
            lw = self.w["layers"][l]
            if lw.get("engram") is not None:
                ew = lw["engram"]
                hashes = self._engram_hashes(l, input_ids, bsz, start_pos, seqlen, engram_mask)
                raw_e = maybe_bf16(ew["embed"][hashes].reshape(bsz, seqlen, -1), bf16_sim)
                kv_e = linear_sim(raw_e, ew["wkv"], None, bf16_sim)
                dim = c["hidden_size"]
                key_e = kv_e[..., : hc * dim].reshape(bsz, seqlen, hc, dim)
                val_e = kv_e[..., hc * dim :].reshape(bsz, seqlen, dim)
                dot = (
                    (h.float() * ew["q_weight"].float().view(1, 1, hc, dim) * ew["k_weight"].float().view(1, 1, hc, dim) * key_e.float()).sum(dim=-1, keepdim=True)
                    * torch.rsqrt(h.float().square().mean(dim=-1, keepdim=True) + c["rms_norm_eps"])
                    * torch.rsqrt(key_e.float().square().mean(dim=-1, keepdim=True) + c["rms_norm_eps"])
                    * (dim ** -0.5)
                )
                signed_sqrt = torch.sign(dot) * torch.sqrt(dot.abs().clamp_min(1e-6))
                alpha = torch.sigmoid(signed_sqrt)
                if engram_mask is not None:
                    alpha = torch.where(engram_mask.view(bsz, seqlen, 1, 1), alpha, torch.zeros_like(alpha))
                h = maybe_bf16(h.float() + alpha * val_e.float().unsqueeze(2), bf16_sim)
                engram_outputs.append(h.clone())

            if l in target_set:
                main_hiddens.append(maybe_bf16(h.float().mean(dim=2), bf16_sim))

            h, pre_mix = self._run_layer(l, lw, h, start_pos, pre_mix, image_mask, bf16_sim)
            layer_outputs.append(h.clone())

        h_col = self.hc_pre(h, pre_mix, bf16_sim)
        pre_norm = h_col.clone()
        h_normed = rms_norm_ref(h_col, self.w["norm"], c["rms_norm_eps"], bf16_sim)
        h_out = h_normed if full_logits else h_normed[:, -1:]
        logits = linear_sim(h_out, self.w["head"], None, bf16_sim, force_fp32=True).float()
        main_cat = torch.cat(main_hiddens, dim=-1) if main_hiddens else torch.empty(0)
        return {
            "logits": logits,
            "main_hidden": main_cat,
            "layer_outputs": layer_outputs,
            "engram_outputs": engram_outputs,
            "pre_norm_hidden": pre_norm,
        }

    def forward_dspark(
        self,
        input_ids: torch.Tensor,
        main_hidden: torch.Tensor,
        start_pos: int,
        bf16_sim: bool = False,
    ) -> dict[str, Any] | None:
        c = self.cfg
        bsz, seqlen = input_ids.shape
        n_mtp = c["num_nextn_predict_layers"]
        bs = c["dspark_block_size"]
        hc = c["hc_mult"]
        dim = c["hidden_size"]
        hd = c["head_dim"]
        rd = c["qk_rope_head_dim"]
        h_q = c["num_attention_heads"]
        win = c["sliding_window"]
        cos_all, sin_all = self.mtp_freqs

        m0 = self.w["mtp"][0]
        main_x = rms_norm_ref(linear_sim(main_hidden, m0["main_proj"], None, bf16_sim), m0["main_norm"], c["rms_norm_eps"], bf16_sim)
        main_cos, main_sin = cos_all[start_pos : start_pos + seqlen], sin_all[start_pos : start_pos + seqlen]

        if start_pos == 0:
            for m in range(n_mtp):
                mw = self.w["mtp"][m]["block"]
                m_kv = rms_norm_ref(linear_sim(main_x, mw["wkv"], None, bf16_sim), mw["kv_norm"], c["rms_norm_eps"], bf16_sim)
                k_pe = apply_rotary_interleaved_ref(m_kv[..., -rd:].unsqueeze(2), main_cos, main_sin, inverse=False).squeeze(2)
                m_kv = torch.cat([m_kv[..., :-rd], k_pe], dim=-1)
                if bf16_sim:
                    m_kv = fp8_block32_quant_dequant_ref(m_kv, True)
                for b in range(bsz):
                    for t in range(max(0, seqlen - win), seqlen):
                        self.mtp_window_kv[m][b, t % win] = m_kv[b, t].float()
            return None

        # Draft step: start_pos > 0, seqlen == 1
        assert seqlen == 1
        draft_ids = input_ids.new_full((bsz, bs), c["dspark_noise_token_id"])
        draft_ids[:, 0] = input_ids[:, 0]
        h = maybe_bf16(self.w["embed"][draft_ids], bf16_sim).float().unsqueeze(2).repeat(1, 1, hc, 1)
        pre_mix = torch.zeros(bsz, bs, hc, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0
        draft_cos = cos_all[start_pos + seqlen : start_pos + seqlen + bs]
        draft_sin = sin_all[start_pos + seqlen : start_pos + seqlen + bs]

        n_win_vis = min(win, start_pos + 1)
        topk_idxs = torch.cat(
            [torch.arange(n_win_vis, dtype=torch.long), win + torch.arange(bs, dtype=torch.long)]
        ).view(1, 1, -1).expand(bsz, bs, -1)

        for m in range(n_mtp):
            lw = self.w["mtp"][m]["block"]
            attn_pre, attn_post, attn_comb = self.hc_mixes(h, lw["hc_attn_fn"], lw["hc_attn_base"], lw["hc_attn_scale"])
            x_in = self.hc_pre(h, pre_mix, bf16_sim)
            x_norm = rms_norm_ref(x_in, lw["attn_norm"], c["rms_norm_eps"], bf16_sim)

            m_kv = rms_norm_ref(linear_sim(main_x, lw["wkv"], None, bf16_sim), lw["kv_norm"], c["rms_norm_eps"], bf16_sim)
            m_kpe = apply_rotary_interleaved_ref(m_kv[..., -rd:].unsqueeze(2), main_cos, main_sin, inverse=False).squeeze(2)
            m_kv = torch.cat([m_kv[..., :-rd], m_kpe], dim=-1)
            if bf16_sim:
                m_kv = fp8_block32_quant_dequant_ref(m_kv, True)
            self.mtp_window_kv[m][:, start_pos % win] = m_kv.squeeze(1).float()

            qr = rms_norm_ref(linear_sim(x_norm, lw["wq_a"], None, bf16_sim), lw["q_norm"], c["rms_norm_eps"], bf16_sim)
            q = linear_sim(qr, lw["wq_b"], None, bf16_sim).view(bsz, bs, h_q, hd)
            q_pe = apply_rotary_interleaved_ref(q[..., -rd:], draft_cos, draft_sin, inverse=False)
            q = torch.cat([q[..., :-rd], q_pe], dim=-1)

            kv_draft = rms_norm_ref(linear_sim(x_norm, lw["wkv"], None, bf16_sim), lw["kv_norm"], c["rms_norm_eps"], bf16_sim)
            kd_pe = apply_rotary_interleaved_ref(kv_draft[..., -rd:].unsqueeze(2), draft_cos, draft_sin, inverse=False).squeeze(2)
            kv_draft = torch.cat([kv_draft[..., :-rd], kd_pe], dim=-1)
            if bf16_sim:
                kv_draft = fp8_block32_quant_dequant_ref(kv_draft, True)

            kv_cat = torch.cat([self.mtp_window_kv[m], kv_draft.float()], dim=1)
            o = self._sparse_attn(q, kv_cat, lw["attn_sink"], topk_idxs, hd ** -0.5, bf16_sim)
            o_tail = apply_rotary_interleaved_ref(o[..., -rd:], draft_cos, draft_sin, inverse=True)
            o = torch.cat([o[..., :-rd], o_tail], dim=-1)
            if bf16_sim:
                o = fp8_block32_quant_dequant_ref(o, True)

            og = c["o_groups"]
            gin = (h_q * hd) // og
            o_grp = o.reshape(bsz, bs, og, gin)
            woa = lw["wo_a"].reshape(og, c["o_lora_rank"], gin)
            if bf16_sim:
                o_proj = torch.einsum("bsgk,grk->bsgr", maybe_bf16(o_grp, True), maybe_bf16(woa, True)).to(torch.bfloat16).to(torch.float32)
            else:
                o_proj = torch.einsum("bsgk,grk->bsgr", o_grp.float(), woa.float())
            x_attn = linear_sim(o_proj.reshape(bsz, bs, og * c["o_lora_rank"]), lw["wo_b"], None, bf16_sim)
            h = self.hc_post(x_attn, h, attn_post, attn_comb, bf16_sim)

            ffn_pre, ffn_post, ffn_comb = self.hc_mixes(h, lw["hc_ffn_fn"], lw["hc_ffn_base"], lw["hc_ffn_scale"])
            x_fin = self.hc_pre(h, attn_pre, bf16_sim)
            xf_norm = rms_norm_ref(x_fin, lw["ffn_norm"], c["rms_norm_eps"], bf16_sim)
            x_ffn = self._run_moe(lw, xf_norm, None, True, bf16_sim)
            h = self.hc_post(x_ffn, h, ffn_post, ffn_comb, bf16_sim)
            pre_mix = ffn_pre

        x_coll = self.hc_pre(h, pre_mix, bf16_sim)
        mlast = self.w["mtp"][n_mtp - 1]
        x_normed = rms_norm_ref(x_coll, mlast["norm"], c["rms_norm_eps"], bf16_sim)
        logits = linear_sim(x_normed, self.w["head"], None, bf16_sim, force_fp32=True).float()

        out_ids = torch.empty(bsz, bs + 1, dtype=torch.long)
        out_ids[:, 0] = input_ids[:, 0]
        m_embeds = []
        for i in range(bs):
            me = maybe_bf16(mlast["markov_embed"][out_ids[:, i]], bf16_sim)
            m_bias = linear_sim(me, mlast["markov_head"], None, bf16_sim, force_fp32=True).float()
            logits[:, i] = logits[:, i] + m_bias
            m_embeds.append(me)
            out_ids[:, i + 1] = logits[:, i].argmax(dim=-1)
        m_stack = torch.stack(m_embeds, dim=1)
        c_in = torch.cat([x_coll.float(), m_stack.float()], dim=-1)
        confidence = F.linear(c_in, mlast["confidence_proj"].float()).squeeze(-1)
        return {
            "output_ids": out_ids,
            "logits": logits,
            "confidence": confidence,
        }


# ---------------------------------------------------------------------------
# Serialization helpers (exact float32 bit preservation between Python & C++)
# ---------------------------------------------------------------------------

class BinPacker:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.offset = 0

    def pack(self, t: torch.Tensor) -> dict[str, int]:
        arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)
        raw = arr.tobytes()
        spec = {"offset": self.offset, "count": int(arr.size)}
        self.chunks.append(raw)
        self.offset += len(raw)
        return spec

    def bytes(self) -> bytes:
        return b"".join(self.chunks)


def _tiny_cfg() -> dict[str, Any]:
    return {
        "vocab_size": 64,
        "hidden_size": 16,
        "moe_intermediate_size": 24,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "qk_rope_head_dim": 8,
        "q_lora_rank": 8,
        "o_lora_rank": 6,
        "o_groups": 2,
        "rms_norm_eps": 1e-20,
        "swiglu_limit": 0.25,
        "sliding_window": 6,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus",
        "gate_temp": 1.0,
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "compress_ratios": [0, 2, 2, 1, 1, 1],
        "kv_source_layer_ids": [1, 3],
        "index_source_layer_ids": [1, 3, 4, 5],
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "rope_original_max_position_embeddings": 32,
        "rope_scaling_factor": 1.0,
        "rope_yarn_beta_fast": 32.0,
        "rope_yarn_beta_slow": 1.0,
        "index_n_heads": 2,
        "index_head_dim": 32,
        "index_topk": 4,
        "candidate_source_layer_id": 3,
        "candidate_topk_blocks": 2,
        "candidate_block_size": 2,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "engram_layer_ids": [1, 4],
        "engram_num_embeddings": [128, 128],
        "engram_max_ngram_size": 3,
        "engram_vocab_size": 64,
        "engram_n_heads": 2,
        "engram_head_dim": 8,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": 48,
        "num_nextn_predict_layers": 2,
        "dspark_block_size": 4,
        "dspark_noise_token_id": 1,
        "dspark_target_layer_ids": [4, 5],
        "dspark_markov_rank": 6,
        "dspark_n_routed_experts": 4,
        "dspark_num_experts_per_tok": 2,
        "vision_enabled": True,
        "vision_num_layers": 2,
        "vision_hidden_size": 16,
        "vision_num_heads": 2,
        "vision_intermediate_size": 24,
        "vision_patch_size": 2,
        "vision_rope_theta": 10000.0,
        "vision_downsample_ratio": 2,
        "image_token_id": 60,
        "max_batch_size": 2,
        "max_seq_len": 64,
    }


def _gen_weights(cfg: dict[str, Any], seed: int = 20261214) -> tuple[dict[str, Any], dict[str, Any]]:
    g = torch.Generator().manual_seed(seed)

    def r(*shape: int, std: float = 0.25) -> torch.Tensor:
        return (torch.randn(*shape, generator=g, dtype=torch.float32) * std).contiguous()

    def build_layer(l: int, is_mtp: bool) -> dict[str, Any]:
        dim = cfg["hidden_size"]
        hc = cfg["hc_mult"]
        hc_rows = (2 + hc) * hc
        inter = cfg["moe_intermediate_size"]
        ne = cfg["dspark_n_routed_experts"] if is_mtp else cfg["n_routed_experts"]
        lw: dict[str, Any] = {
            "attn_norm": r(dim, std=0.4).abs() + 0.5,
            "ffn_norm": r(dim, std=0.4).abs() + 0.5,
            "hc_attn_fn": r(hc_rows, hc * dim, std=0.15),
            "hc_attn_base": r(hc_rows, std=0.1),
            "hc_attn_scale": torch.tensor([0.2, 0.25, 0.15], dtype=torch.float32),
            "hc_ffn_fn": r(hc_rows, hc * dim, std=0.15),
            "hc_ffn_base": r(hc_rows, std=0.1),
            "hc_ffn_scale": torch.tensor([0.2, 0.25, 0.15], dtype=torch.float32),
            "wq_a": r(cfg["q_lora_rank"], dim),
            "q_norm": r(cfg["q_lora_rank"], std=0.3).abs() + 0.5,
            "wq_b": r(cfg["num_attention_heads"] * cfg["head_dim"], cfg["q_lora_rank"]),
            "wkv": r(cfg["head_dim"], dim),
            "kv_norm": r(cfg["head_dim"], std=0.3).abs() + 0.5,
            "wo_a": r(cfg["o_groups"] * cfg["o_lora_rank"], (cfg["num_attention_heads"] * cfg["head_dim"]) // cfg["o_groups"]),
            "wo_b": r(dim, cfg["o_groups"] * cfg["o_lora_rank"]),
            "attn_sink": r(cfg["num_attention_heads"], std=0.5),
            "gate_weight": r(ne, dim, std=0.4),
            "gate_bias": r(ne, std=0.2),
            "gate_bias_vl": r(ne, std=0.5),
            "experts": [
                {"w1": r(inter, dim, std=0.8), "w2": r(dim, inter, std=0.8), "w3": r(inter, dim, std=0.8)}
                for _ in range(ne)
            ],
            "shared_experts": {"w1": r(inter, dim, std=0.8), "w2": r(dim, inter, std=0.8), "w3": r(inter, dim, std=0.8)},
        }
        if not is_mtp:
            if l in cfg["kv_source_layer_ids"]:
                lw["compressor"] = {
                    "norm": r(cfg["head_dim"], std=0.3).abs() + 0.5,
                    "wkv": r(cfg["head_dim"], dim),
                    "wgate": r(cfg["head_dim"], dim) if cfg["compress_ratios"][l] > 1 else None,
                }
            is_kv_src = l in cfg["kv_source_layer_ids"]
            is_idx_src = l in cfg["index_source_layer_ids"]
            if is_kv_src or is_idx_src:
                ix: dict[str, Any] = {
                    "wq_b": r(cfg["index_n_heads"] * cfg["index_head_dim"], cfg["q_lora_rank"]),
                    "weights_proj": r(cfg["index_n_heads"], dim),
                }
                if is_kv_src:
                    ix["wk"] = r(cfg["index_head_dim"], cfg["head_dim"])
                    ix["k_norm"] = r(cfg["index_head_dim"], std=0.3).abs() + 0.5
                lw["indexer"] = ix
            if l in cfg["engram_layer_ids"]:
                e_idx = cfg["engram_layer_ids"].index(l)
                n_emb = cfg["engram_num_embeddings"][e_idx]
                nhc = (cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"]
                lw["engram"] = {
                    "num_embeddings": n_emb,
                    "embed": r(n_emb, cfg["engram_head_dim"], std=0.5),
                    "wkv": r(dim * (hc + 1), nhc * cfg["engram_head_dim"]),
                    "q_weight": r(hc, dim, std=0.5),
                    "k_weight": r(hc, dim, std=0.5),
                }
        return lw

    n_mtp = cfg["num_nextn_predict_layers"]
    mtp = []
    for s in range(n_mtp):
        ms: dict[str, Any] = {"block": build_layer(s, True)}
        if s == 0:
            ms["main_proj"] = r(cfg["hidden_size"], cfg["hidden_size"] * len(cfg["dspark_target_layer_ids"]))
            ms["main_norm"] = r(cfg["hidden_size"], std=0.3).abs() + 0.5
        if s == n_mtp - 1:
            ms["norm"] = r(cfg["hidden_size"], std=0.3).abs() + 0.5
            ms["markov_embed"] = r(cfg["vocab_size"], cfg["dspark_markov_rank"])
            ms["markov_head"] = r(cfg["vocab_size"], cfg["dspark_markov_rank"])
            ms["confidence_proj"] = r(1, cfg["hidden_size"] + cfg["dspark_markov_rank"])
        mtp.append(ms)

    vdim = cfg["vision_hidden_size"]
    vinter = cfg["vision_intermediate_size"]
    r_ds = cfg["vision_downsample_ratio"]
    vision = {
        "patch_proj": r(vdim, 3 * cfg["vision_patch_size"] * cfg["vision_patch_size"]),
        "patch_bias": r(vdim, std=0.1),
        "blocks": [
            {
                "norm1": r(vdim, std=0.3).abs() + 0.5,
                "wqkv": r(3 * vdim, vdim),
                "wqkv_bias": r(3 * vdim, std=0.1),
                "wo": r(vdim, vdim),
                "wo_bias": r(vdim, std=0.1),
                "norm2": r(vdim, std=0.3).abs() + 0.5,
                "mlp_w1": r(2 * vinter, vdim),
                "mlp_w2": r(vdim, vinter),
            }
            for _ in range(cfg["vision_num_layers"])
        ],
        "norm": r(vdim, std=0.3).abs() + 0.5,
        "aligner_w1": r(cfg["hidden_size"], vdim * r_ds * r_ds),
        "aligner_w1_bias": r(cfg["hidden_size"], std=0.1),
        "aligner_w2": r(cfg["hidden_size"], cfg["hidden_size"]),
        "aligner_w2_bias": r(cfg["hidden_size"], std=0.1),
        "image_start": r(cfg["hidden_size"], std=0.3),
        "image_end": r(cfg["hidden_size"], std=0.3),
        "image_newline": r(cfg["hidden_size"], std=0.3),
    }
    weights = {
        "embed": r(cfg["vocab_size"], cfg["hidden_size"], std=0.4),
        "norm": r(cfg["hidden_size"], std=0.3).abs() + 0.5,
        "head": r(cfg["vocab_size"], cfg["hidden_size"], std=0.3),
        "layers": [build_layer(l, False) for l in range(cfg["num_hidden_layers"])],
        "mtp": mtp,
        "vision": vision,
    }

    nhc = (cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"]
    tmap = [min(i, cfg["engram_compressed_vocab_size"] - 1) for i in range(cfg["vocab_size"])]
    ht = {
        "token_map": tmap,
        "compressed_vocab_size": cfg["engram_compressed_vocab_size"],
        "pad_id": tmap[cfg["engram_pad_token_id"]],
        "multipliers": [[3, 5, 7], [11, 13, 17]],
        "primes": [[109, 113, 127, 131], [107, 103, 101, 97]],
        "offsets": [[0, 0, 0, 0], [0, 0, 0, 0]],
        "n_hash_cols": nhc,
    }
    return weights, ht


def _serialize_weights(bp: BinPacker, weights: dict[str, Any]) -> dict[str, Any]:
    def lin(t: torch.Tensor) -> dict[str, Any]:
        return {"out": int(t.shape[0]), "in": int(t.shape[1]), "w": bp.pack(t)}

    def ser_layer(lw: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "attn_norm": bp.pack(lw["attn_norm"]),
            "ffn_norm": bp.pack(lw["ffn_norm"]),
            "hc_attn_fn": bp.pack(lw["hc_attn_fn"].reshape(-1)),
            "hc_attn_base": bp.pack(lw["hc_attn_base"]),
            "hc_attn_scale": bp.pack(lw["hc_attn_scale"]),
            "hc_ffn_fn": bp.pack(lw["hc_ffn_fn"].reshape(-1)),
            "hc_ffn_base": bp.pack(lw["hc_ffn_base"]),
            "hc_ffn_scale": bp.pack(lw["hc_ffn_scale"]),
            "wq_a": lin(lw["wq_a"]),
            "q_norm": bp.pack(lw["q_norm"]),
            "wq_b": lin(lw["wq_b"]),
            "wkv": lin(lw["wkv"]),
            "kv_norm": bp.pack(lw["kv_norm"]),
            "wo_a": lin(lw["wo_a"]),
            "wo_b": lin(lw["wo_b"]),
            "attn_sink": bp.pack(lw["attn_sink"]),
            "gate": {
                "weight": lin(lw["gate_weight"]),
                "bias": bp.pack(lw["gate_bias"]),
                "bias_vl": bp.pack(lw["gate_bias_vl"]) if lw.get("gate_bias_vl") is not None else None,
            },
            "experts": [
                {"w1": lin(e["w1"]), "w2": lin(e["w2"]), "w3": lin(e["w3"])}
                for e in lw["experts"]
            ],
            "shared_experts": {
                "w1": lin(lw["shared_experts"]["w1"]),
                "w2": lin(lw["shared_experts"]["w2"]),
                "w3": lin(lw["shared_experts"]["w3"]),
            },
        }
        if lw.get("compressor") is not None:
            cp = lw["compressor"]
            out["compressor"] = {
                "norm": bp.pack(cp["norm"]),
                "wkv": lin(cp["wkv"]),
                "wgate": lin(cp["wgate"]) if cp.get("wgate") is not None else None,
            }
        if lw.get("indexer") is not None:
            ix = lw["indexer"]
            out["indexer"] = {
                "wq_b": lin(ix["wq_b"]),
                "weights_proj": lin(ix["weights_proj"]),
                "wk": lin(ix["wk"]) if "wk" in ix else None,
                "k_norm": bp.pack(ix["k_norm"]) if "k_norm" in ix else None,
            }
        if lw.get("engram") is not None:
            ew = lw["engram"]
            out["engram"] = {
                "num_embeddings": int(ew["num_embeddings"]),
                "embed_f32": bp.pack(ew["embed"]),
                "wkv": lin(ew["wkv"]),
                "q_weight": bp.pack(ew["q_weight"]),
                "k_weight": bp.pack(ew["k_weight"]),
            }
        return out

    jw: dict[str, Any] = {
        "embed": lin(weights["embed"]),
        "norm": bp.pack(weights["norm"]),
        "head": lin(weights["head"]),
        "layers": [ser_layer(l) for l in weights["layers"]],
        "mtp": [],
    }
    for m in weights["mtp"]:
        jm: dict[str, Any] = {"block": ser_layer(m["block"])}
        if "main_proj" in m:
            jm["main_proj"] = lin(m["main_proj"])
            jm["main_norm"] = bp.pack(m["main_norm"])
        if "norm" in m:
            jm["norm"] = bp.pack(m["norm"])
            jm["markov_embed"] = lin(m["markov_embed"])
            jm["markov_head"] = lin(m["markov_head"])
            jm["confidence_proj"] = lin(m["confidence_proj"])
        jw["mtp"].append(jm)
    vw = weights["vision"]
    jw["vision"] = {
        "patch_proj": lin(vw["patch_proj"]),
        "patch_bias": bp.pack(vw["patch_bias"]),
        "blocks": [
            {
                "norm1": bp.pack(b["norm1"]),
                "wqkv": lin(b["wqkv"]),
                "wqkv_bias": bp.pack(b["wqkv_bias"]),
                "wo": lin(b["wo"]),
                "wo_bias": bp.pack(b["wo_bias"]),
                "norm2": bp.pack(b["norm2"]),
                "mlp_w1": lin(b["mlp_w1"]),
                "mlp_w2": lin(b["mlp_w2"]),
            }
            for b in vw["blocks"]
        ],
        "norm": bp.pack(vw["norm"]),
        "aligner_w1": lin(vw["aligner_w1"]),
        "aligner_w1_bias": bp.pack(vw["aligner_w1_bias"]),
        "aligner_w2": lin(vw["aligner_w2"]),
        "aligner_w2_bias": bp.pack(vw["aligner_w2_bias"]),
        "image_start": bp.pack(vw["image_start"]),
        "image_end": bp.pack(vw["image_end"]),
        "image_newline": bp.pack(vw["image_newline"]),
    }
    return jw


def _run_cpp_oracle(
    tmp_path: Path,
    cfg: dict[str, Any],
    weights: dict[str, Any],
    ht: dict[str, Any],
    commands: list[dict[str, Any]],
    bp: BinPacker,
) -> tuple[list[dict[str, Any]], bytes]:
    runner = os.environ.get("OMLX_M5_DSV41_STAGE2_RUNNER")
    if not runner:
        cand = REPO_ROOT / "build" / "stage2" / "miv" / "omlx_m5_dsv41_stage2_runner"
        if cand.exists():
            runner = str(cand)
    if not runner or not Path(runner).exists():
        pytest.skip("OMLX_M5_DSV41_STAGE2_RUNNER binary not built")

    req = {
        "cfg": cfg,
        "weights": _serialize_weights(bp, weights),
        "engram_hash_table": {
            "token_map": ht["token_map"],
            "compressed_vocab_size": ht["compressed_vocab_size"],
            "pad_id": ht["pad_id"],
            "multipliers": [v for row in ht["multipliers"] for v in row],
            "primes": [v for row in ht["primes"] for v in row],
            "offsets": [v for row in ht["offsets"] for v in row],
            "n_hash_cols": ht["n_hash_cols"],
        },
        "commands": commands,
    }
    in_json = tmp_path / "in.json"
    in_bin = tmp_path / "in.bin"
    out_json = tmp_path / "out.json"
    out_bin = tmp_path / "out.bin"
    in_json.write_text(json.dumps(req))
    in_bin.write_bytes(bp.bytes())
    subprocess.run([runner, str(in_json), str(in_bin), str(out_json), str(out_bin)], check=True)
    return json.loads(out_json.read_text())["results"], out_bin.read_bytes()


def _unpack_f32(out_bin: bytes, spec: dict[str, int]) -> torch.Tensor:
    off = spec["offset"]
    cnt = spec["count"]
    if cnt == 0:
        return torch.empty(0, dtype=torch.float32)
    arr = np.frombuffer(out_bin, dtype=np.float32, count=cnt, offset=off).copy()
    return torch.from_numpy(arr)


# ---------------------------------------------------------------------------
# Stage 0 Regression + Stage 2 Parity & Negative Control Tests
# ---------------------------------------------------------------------------

def test_stage0_compress_ratios_zero_accepted() -> None:
    """Verify Stage 0 packer graph capability fix allows compress_ratios >= 0 and rejects < 0."""
    cfg = _tiny_cfg()
    cfg["model_type"] = "deepseek_v41"
    cfg["hidden_size"] = 256
    cfg["moe_intermediate_size"] = 128
    cfg["head_dim"] = 64
    cfg["qk_rope_head_dim"] = 16
    cfg["compress_ratios"] = [0, 0, 2, 2, 1, 1, 0, 0]
    cfg["num_hidden_layers"] = 8
    cfg["kv_source_layer_ids"] = [2, 4]
    cfg["index_source_layer_ids"] = [2, 4, 6, 7]
    cfg["engram_layer_ids"] = [1, 4]
    cfg["hc_mult"] = 4

    t_names = ["embed.weight", "norm.weight", "head.weight"]
    for l_idx in range(8):
        lp = f"layers.{l_idx}."
        t_names.extend([
            f"{lp}attn_norm.weight",
            f"{lp}ffn_norm.weight",
            f"{lp}attn.q_norm.weight",
            f"{lp}attn.kv_norm.weight",
            f"{lp}attn.attn_sink",
            f"{lp}hc_attn_base",
            f"{lp}hc_attn_fn",
            f"{lp}hc_attn_scale",
            f"{lp}hc_ffn_base",
            f"{lp}hc_ffn_fn",
            f"{lp}hc_ffn_scale",
            f"{lp}attn.wq_a.weight",
            f"{lp}attn.wq_b.weight",
            f"{lp}attn.wkv.weight",
            f"{lp}attn.wo_a.weight",
            f"{lp}attn.wo_b.weight",
            f"{lp}ffn.gate.weight",
            f"{lp}ffn.shared_experts.w1.weight",
            f"{lp}ffn.shared_experts.w2.weight",
            f"{lp}ffn.shared_experts.w3.weight",
            f"{lp}ffn.experts.w1.weight",
            f"{lp}ffn.experts.w2.weight",
            f"{lp}ffn.experts.w3.weight",
        ])
        if l_idx in cfg["kv_source_layer_ids"]:
            t_names.extend([f"{lp}attn.compressor.norm.weight", f"{lp}attn.compressor.wkv.weight"])
            if cfg["compress_ratios"][l_idx] > 1:
                t_names.append(f"{lp}attn.compressor.wgate.weight")
        if l_idx in cfg["index_source_layer_ids"]:
            t_names.extend([f"{lp}attn.indexer.weights_proj.weight", f"{lp}attn.indexer.wq_b.weight"])
        if l_idx in cfg["engram_layer_ids"]:
            t_names.extend([
                f"{lp}engram.embed.weight",
                f"{lp}engram.wkv.weight",
                f"{lp}engram.q_weight",
                f"{lp}engram.k_weight",
            ])
    tensors = {
        name: m5_artifact.TensorInfo(
            name=name,
            dtype="BF16",
            shape=(1,),
            shard="model-00001-of-00001.safetensors",
            data_offset=0,
            nbytes=2,
        )
        for name in t_names
    }
    gate = m5_artifact._evaluate_graph_capability_gate(
        cfg, cfg, "top_level", tensors, require_complete_model=True
    )
    assert gate["eligible"] is True and gate["reason"] == "ok", f"Stage 0 compress_ratios>=0 gate failed: {gate}"

    bad_cfg = dict(cfg)
    bad_cfg["compress_ratios"] = [-1, 0, 2, 2, 1, 1, 0, 0]
    bad_gate = m5_artifact._evaluate_graph_capability_gate(
        bad_cfg, bad_cfg, "top_level", tensors, require_complete_model=True
    )
    assert bad_gate["eligible"] is False and bad_gate["blocker_code"] == "invalid_compress_ratios"


def test_tiny_config_fp32_oracle_parity(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    weights, ht = _gen_weights(cfg)
    oracle = DSV41ReferenceOracle(cfg, weights, ht)

    bp = BinPacker()
    prompt = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    dec_toks = [41, 43, 45]
    img_patches = torch.randn(4, 3 * 2 * 2, generator=torch.Generator().manual_seed(77), dtype=torch.float32) * 0.4
    img_patch_spec = bp.pack(img_patches.reshape(-1))
    mm_tokens = [4, 60, 60, 60, 60, 9]
    mm_types = [-1, 0, 1, 2, 3, -1]

    # A. Full prefill [0..10]
    pt_prefill = oracle.forward_backbone(torch.tensor([prompt], dtype=torch.long), 0, bf16_sim=False, full_logits=True)
    # B. Cached decode 10, 11, 12
    pt_dec = [
        oracle.forward_backbone(torch.tensor([[t]], dtype=torch.long), 10 + i, bf16_sim=False, full_logits=False)
        for i, t in enumerate(dec_toks)
    ]
    # C. Chunked prefill [0..5] + [5..10]
    oracle.reset(1)
    _ = oracle.forward_backbone(torch.tensor([prompt[:5]], dtype=torch.long), 0, bf16_sim=False, full_logits=False)
    pt_chunk2 = oracle.forward_backbone(torch.tensor([prompt[5:]], dtype=torch.long), 5, bf16_sim=False, full_logits=False)
    # D. DSpark seed + draft (start_pos=0 returns None; draft takes seq_len=1 main_hidden)
    oracle.reset(1)
    pt_pre_seed = oracle.forward_backbone(torch.tensor([prompt], dtype=torch.long), 0, bf16_sim=False, full_logits=False)
    pt_seed = oracle.forward_dspark(torch.tensor([prompt], dtype=torch.long), pt_pre_seed["main_hidden"], 0, bf16_sim=False)
    assert pt_seed is None
    last_mh = pt_pre_seed["main_hidden"][:, -1:]
    pt_draft = oracle.forward_dspark(torch.tensor([[prompt[-1]]], dtype=torch.long), last_mh, 10, bf16_sim=False)
    assert pt_draft is not None
    # E. Vision + Multimodal
    oracle.reset(1)
    pt_vis = oracle.encode_image(img_patches, 2, 2, bf16_sim=False)
    pt_mm = oracle.forward_backbone(
        torch.tensor([mm_tokens], dtype=torch.long),
        0,
        bf16_sim=False,
        full_logits=True,
        images=[{"start": 1, "n_vit_h": 2, "n_vit_w": 2, "types": mm_types[1:5], "patches": img_patches}],
        token_types=torch.tensor([mm_types], dtype=torch.long),
    )

    mh_seed_pack = bp.pack(pt_pre_seed["main_hidden"].reshape(-1))
    mh_last_pack = bp.pack(last_mh.reshape(-1))
    commands = [
        {"op": "reset", "batch_size": 1, "kv_mode": "fp32"},
        {"op": "backbone", "input_ids": prompt, "batch_size": 1, "seq_len": 10, "start_pos": 0, "mode": "fp32_reference", "full_logits": True, "collect_layer_trace": True},
        {"op": "backbone", "input_ids": [dec_toks[0]], "batch_size": 1, "seq_len": 1, "start_pos": 10, "mode": "fp32_reference"},
        {"op": "backbone", "input_ids": [dec_toks[1]], "batch_size": 1, "seq_len": 1, "start_pos": 11, "mode": "fp32_reference"},
        {"op": "backbone", "input_ids": [dec_toks[2]], "batch_size": 1, "seq_len": 1, "start_pos": 12, "mode": "fp32_reference"},
        {"op": "reset", "batch_size": 1, "kv_mode": "fp32"},
        {"op": "backbone", "input_ids": prompt[:5], "batch_size": 1, "seq_len": 5, "start_pos": 0, "mode": "fp32_reference"},
        {"op": "backbone", "input_ids": prompt[5:], "batch_size": 1, "seq_len": 5, "start_pos": 5, "mode": "fp32_reference"},
        {"op": "reset", "batch_size": 1, "kv_mode": "fp32"},
        {"op": "backbone", "input_ids": prompt, "batch_size": 1, "seq_len": 10, "start_pos": 0, "mode": "fp32_reference"},
        {"op": "dspark", "input_ids": prompt, "main_hidden": mh_seed_pack, "batch_size": 1, "seq_len": 10, "start_pos": 0, "mode": "fp32_reference"},
        {"op": "dspark", "input_ids": [prompt[-1]], "main_hidden": mh_last_pack, "batch_size": 1, "seq_len": 1, "start_pos": 10, "mode": "fp32_reference"},
        {"op": "reset", "batch_size": 1, "kv_mode": "fp32"},
        {"op": "vision_encode", "patches": img_patch_spec, "n_vit_h": 2, "n_vit_w": 2, "mode": "fp32_reference"},
        {
            "op": "backbone",
            "input_ids": mm_tokens,
            "batch_size": 1,
            "seq_len": 6,
            "start_pos": 0,
            "mode": "fp32_reference",
            "full_logits": True,
            "images": [{"start": 1, "n_vit_h": 2, "n_vit_w": 2, "types": mm_types[1:5], "patches": img_patch_spec}],
            "token_types": mm_types,
        },
    ]

    res, out_bin = _run_cpp_oracle(tmp_path, cfg, weights, ht, commands, bp)

    tol = 1e-5
    r_pre = res[1]
    assert (_unpack_f32(out_bin, r_pre["logits"]) - pt_prefill["logits"].reshape(-1)).abs().max().item() < tol
    assert (_unpack_f32(out_bin, r_pre["main_hidden"]) - pt_prefill["main_hidden"].reshape(-1)).abs().max().item() < tol
    assert (_unpack_f32(out_bin, r_pre["pre_norm_hidden"]) - pt_prefill["pre_norm_hidden"].reshape(-1)).abs().max().item() < tol
    assert len(r_pre["layer_outputs"]) == len(pt_prefill["layer_outputs"])
    for l_idx, (c_lo, p_lo) in enumerate(zip(r_pre["layer_outputs"], pt_prefill["layer_outputs"])):
        diff = (_unpack_f32(out_bin, c_lo) - p_lo.reshape(-1)).abs().max().item()
        assert diff < tol, f"layer {l_idx} output diff {diff}"
    for e_idx, (c_eo, p_eo) in enumerate(zip(r_pre["engram_outputs"], pt_prefill["engram_outputs"])):
        diff = (_unpack_f32(out_bin, c_eo) - p_eo.reshape(-1)).abs().max().item()
        assert diff < tol, f"engram {e_idx} output diff {diff}"

    for i in range(3):
        diff = (_unpack_f32(out_bin, res[2 + i]["logits"]) - pt_dec[i]["logits"].reshape(-1)).abs().max().item()
        assert diff < tol, f"cached decode step {i} diff {diff}"

    diff_chunk = (_unpack_f32(out_bin, res[7]["logits"]) - pt_chunk2["logits"].reshape(-1)).abs().max().item()
    assert diff_chunk < tol, f"chunked prefill diff {diff_chunk}"

    assert res[10]["has_value"] is False
    assert res[11]["has_value"] is True
    assert res[11]["output_ids"] == pt_draft["output_ids"].reshape(-1).tolist()
    assert (_unpack_f32(out_bin, res[11]["logits"]) - pt_draft["logits"].reshape(-1)).abs().max().item() < tol
    assert (_unpack_f32(out_bin, res[11]["confidence"]) - pt_draft["confidence"].reshape(-1)).abs().max().item() < tol

    assert (_unpack_f32(out_bin, res[13]["out"]) - pt_vis.reshape(-1)).abs().max().item() < tol
    assert (_unpack_f32(out_bin, res[14]["logits"]) - pt_mm["logits"].reshape(-1)).abs().max().item() < tol


def test_tiny_config_bf16_quant_sim_parity(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    weights, ht = _gen_weights(cfg, seed=12142026)
    for lw in weights["layers"]:
        for ex in lw["experts"]:
            for k in ("w1", "w2", "w3"):
                ex[k].mul_(0.25)
        for k in ("w1", "w2", "w3"):
            lw["shared_experts"][k].mul_(0.25)
    oracle = DSV41ReferenceOracle(cfg, weights, ht)

    prompt = [5, 8, 12, 17, 21, 29, 33, 37]
    pt_pre = oracle.forward_backbone(torch.tensor([prompt], dtype=torch.long), 0, bf16_sim=True, full_logits=True)
    pt_dec = oracle.forward_backbone(torch.tensor([[42]], dtype=torch.long), 8, bf16_sim=True, full_logits=False)

    bp = BinPacker()
    commands = [
        {"op": "reset", "batch_size": 1, "kv_mode": "fp32"},
        {"op": "backbone", "input_ids": prompt, "batch_size": 1, "seq_len": 8, "start_pos": 0, "mode": "bf16_quant_sim", "full_logits": True},
        {"op": "backbone", "input_ids": [42], "batch_size": 1, "seq_len": 1, "start_pos": 8, "mode": "bf16_quant_sim"},
    ]
    res, out_bin = _run_cpp_oracle(tmp_path, cfg, weights, ht, commands, bp)

    c_pre = _unpack_f32(out_bin, res[1]["logits"]).view(len(prompt), cfg["vocab_size"])
    p_pre = pt_pre["logits"].squeeze(0)
    assert (c_pre - p_pre).abs().max().item() < 1e-3
    assert c_pre[-1].argmax().item() == p_pre[-1].argmax().item()

    c_dec = _unpack_f32(out_bin, res[2]["logits"])
    p_dec = pt_dec["logits"].reshape(-1)
    assert (c_dec - p_dec).abs().max().item() < 1e-3
    assert c_dec.argmax().item() == p_dec.argmax().item()


def test_tiny_config_five_negative_controls(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    weights, ht = _gen_weights(cfg, seed=998877)
    oracle = DSV41ReferenceOracle(cfg, weights, ht)

    prompt = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    pt_gold = oracle.forward_backbone(torch.tensor([prompt], dtype=torch.long), 0, bf16_sim=False, full_logits=True)["logits"].reshape(-1)

    flags = [
        "disable_rope_inverse",
        "disable_attn_sink",
        "disable_shared_kv_owner",
        "disable_swiglu_limit",
        "disable_engram_signed_sqrt",
    ]
    bp = BinPacker()
    commands: list[dict[str, Any]] = []
    for f in flags:
        commands.append({"op": "reset", "batch_size": 1, "kv_mode": "fp32"})
        commands.append({
            "op": "backbone",
            "input_ids": prompt,
            "batch_size": 1,
            "seq_len": 10,
            "start_pos": 0,
            "mode": "fp32_reference",
            "full_logits": True,
            "overrides": {f: True},
        })
    res, out_bin = _run_cpp_oracle(tmp_path, cfg, weights, ht, commands, bp)
    for idx, f in enumerate(flags):
        c_log = _unpack_f32(out_bin, res[idx * 2 + 1]["logits"])
        diff = (c_log - pt_gold).abs().max().item()
        assert diff > 1e-2, f"negative control {f} failed to diverge (diff={diff})"
