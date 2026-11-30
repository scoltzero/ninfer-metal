#include "fp4_codec.h"
#include "fwht64.h"
#include "rope_yarn_common.h"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

inline float mla_decode_e8m0(uchar code) {
  if (code == 0xFFu) {
    return NAN;
  }
  if (code == 0u) {
    return ldexp(1.0f, -127);
  }
  return ldexp(1.0f, int(code) - 127);
}

inline float mla_bf16_bits_to_float(ushort bits) {
  return as_type<float>(uint(bits) << 16u);
}

struct MlaSplitNormRopeParams {
  uint num_heads;
  uint qk_nope_dim;
  uint qk_rope_dim;
  uint kv_lora_rank;
  uint tokens;           // word 4 (dynamic token patch)
  uint start_position;   // word 5 (dynamic position patch)
  uint rope_interleaved; // 0 = half-split, 1 = interleaved (DeepSeek default)
  float epsilon;
  float theta;
  float weight_offset;
};

struct MlaKvbWeightParams {
  uint num_heads;
  uint qk_nope_dim;
  uint qk_rope_dim;
  uint v_head_dim;
  uint kv_lora_rank;
  uint tokens;         // word 5 (dynamic token patch)
  uint start_position; // word 6 (dynamic position patch)
  uint only_if_pos_nz; // 1 = skip when start_position == 0
  uint n;              // H * (d_nope + d_v)
  uint k;              // kv_lora_rank
  uint src_padded_k;
  uint padded_n;
  uint bn;
  uint base_kind; // 0=bf16, 1=mxfp4_untiled, 2=mxfp4_tiled, 3=oq_untiled,
                  // 4=oq_tiled_v1, 5=oq_lane_v2, 6=mivfp4_rowsplit,
                  // 7=mivfp4_lane_v2, 8=f16
  uint base_bits;
  uint base_gs;
};

struct MlaAttentionParams {
  uint num_heads;
  uint qk_nope_dim;
  uint qk_rope_dim;
  uint v_head_dim;
  uint kv_lora_rank;
  uint tokens;         // word 5 (dynamic token patch)
  uint start_position; // word 6 (dynamic position patch)
  uint only_if_pos_nz; // 1 = skip when start_position == 0 (for absorbed path)
  float attn_scale;
};

inline float mla_unpack_kvb_elem(
    device const uchar *p0,
    device const uchar *p1,
    device const uchar *p2,
    device const uchar *p3,
    constant MlaKvbWeightParams &p,
    uint row,
    uint col) {
  if (p.base_kind == 0u) {
    const ulong stride = ulong(p.src_padded_k ? p.src_padded_k : p.k);
    device const bfloat *bf = reinterpret_cast<device const bfloat *>(p0);
    return float(bf[ulong(row) * stride + col]);
  }
  if (p.base_kind == 8u) {
    const ulong stride = ulong(p.src_padded_k ? p.src_padded_k : p.k);
    device const half *hf = reinterpret_cast<device const half *>(p0);
    return float(hf[ulong(row) * stride + col]);
  }
  if (p.base_kind == 1u) {
    const ulong d_row = ulong(p.src_padded_k / 2u);
    const ulong s_row = ulong(p.src_padded_k / 32u);
    const uchar packed = p0[ulong(row) * d_row + (col >> 1u)];
    const uint code = (uint(packed) >> ((col & 1u) * 4u)) & 0xFu;
    const uchar sc = p2[ulong(row) * s_row + (col >> 5u)];
    return omlx_m5_decode_fp4(code) * mla_decode_e8m0(sc);
  }
  if (p.base_kind == 2u) {
    const uint k_blocks = p.k / 128u;
    const uint blk = col / 128u;
    const uint col_in_blk = col % 128u;
    const uint rn = row % p.bn;
    const ulong tile_idx = ulong(row / p.bn) * k_blocks + blk;
    const uchar packed =
        p0[tile_idx * (ulong(p.bn) * 64ul) + ulong(rn) * 64ul + (col_in_blk >> 1u)];
    const uint code = (uint(packed) >> ((col_in_blk & 1u) * 4u)) & 0xFu;
    const uchar sc =
        p2[tile_idx * (ulong(p.bn) * 4ul) + ulong(rn) * 4ul + (col_in_blk >> 5u)];
    return omlx_m5_decode_fp4(code) * mla_decode_e8m0(sc);
  }
  if (p.base_kind == 3u) {
    uint code = 0u;
    if (p.base_bits == 8u) {
      code = uint(p0[ulong(row) * p.src_padded_k + col]);
    } else if (p.base_bits == 3u) {
      const uchar lb = p0[ulong(row) * (p.src_padded_k / 4u) + col / 4u];
      const uchar hb = p1[ulong(row) * (p.src_padded_k / 8u) + col / 8u];
      code = ((uint(lb) >> ((col & 3u) * 2u)) & 0x3u) |
             (((uint(hb) >> (col & 7u)) & 1u) << 2u);
    } else {
      const uchar bb = p0[ulong(row) * (p.src_padded_k / 2u) + col / 2u];
      code = (uint(bb) >> ((col & 1u) * 4u)) & 0xFu;
      if (p.base_bits == 5u) {
        const uchar hb = p1[ulong(row) * (p.src_padded_k / 8u) + col / 8u];
        code |= ((uint(hb) >> (col & 7u)) & 1u) << 4u;
      } else if (p.base_bits == 6u) {
        const uchar hb = p1[ulong(row) * (p.src_padded_k / 4u) + col / 4u];
        code |= ((uint(hb) >> ((col & 3u) * 2u)) & 3u) << 4u;
      }
    }
    const uint gs = (p.base_gs == 128u) ? 128u : 64u;
    const ulong grp_row = ulong(p.src_padded_k / gs);
    const ulong g_idx = ulong(row) * grp_row + ulong(col / gs);
    device const ushort *scales = reinterpret_cast<device const ushort *>(p2);
    device const ushort *biases = reinterpret_cast<device const ushort *>(p3);
    const float sc = mla_bf16_bits_to_float(scales[g_idx]);
    const float bi = mla_bf16_bits_to_float(biases[g_idx]);
    return fma(sc, float(code), bi);
  }
  if (p.base_kind == 6u) {
    const ulong c_row = ulong(p.src_padded_k / 2u);
    const ulong m_row = ulong(p.src_padded_k / 64u);
    const uchar packed = p0[ulong(row) * c_row + (col >> 1u)];
    const uint nib = (uint(packed) >> ((col & 1u) * 4u)) & 0xFu;
    device const uint *ms = reinterpret_cast<device const uint *>(p2);
    const uint ms_u = ms[ulong(row) * m_row + (col >> 6u)];
    return omlx_m5_mivfp4_dequant_dyn_f32(nib, ms_u, (col >> 4u) & 3u,
                                          p.base_bits);
  }
  if (p.base_kind == 7u) {
    const uint groups = p.src_padded_k / 64u;
    const uint g = col / 64u;
    const uint off = col % 64u;
    const uint slot = omlx_m5_pi64(off);
    const uint rn = row % p.bn;
    const ulong tile_idx = ulong(row / p.bn) * groups + g;
    const uchar cb =
        p0[tile_idx * (ulong(p.bn) * 32ul) + ulong(rn) * 32ul + slot / 2u];
    const uint nib = (uint(cb) >> ((slot & 1u) * 4u)) & 0xFu;
    device const uint *nax_ms = reinterpret_cast<device const uint *>(p2);
    const uint ms_u = nax_ms[ulong(g) * p.padded_n + row];
    return omlx_m5_mivfp4_dequant_dyn_f32(nib, ms_u, (off >> 4u) & 3u,
                                          p.base_bits);
  }
  // Tiled oq_nax_tiled_g{64,128}_v1 (4) or oq_nax_lane_g{64,128}_v2 (5)
  const uint phys_k = (p.src_padded_k >= p.k) ? p.src_padded_k : p.k;
  const uint groups = phys_k / 64u;
  const uint g = col / 64u;
  const uint off = col % 64u;
  const uint slot = (p.base_kind == 5u) ? omlx_m5_pi64(off) : off;
  const uint rn = row % p.bn;
  const ulong tile_idx = ulong(row / p.bn) * groups + g;
  uint code = 0u;
  if (p.base_bits == 3u) {
    const uchar lb =
        p0[tile_idx * (ulong(p.bn) * 16ul) + ulong(rn) * 16ul + slot / 4u];
    const uchar hb =
        p1[tile_idx * (ulong(p.bn) * 8ul) + ulong(rn) * 8ul + slot / 8u];
    code = ((uint(lb) >> ((slot & 3u) * 2u)) & 3u) |
           (((uint(hb) >> (slot & 7u)) & 1u) << 2u);
  } else if (p.base_bits == 8u) {
    code = uint(p0[tile_idx * (ulong(p.bn) * 64ul) + ulong(rn) * 64ul + slot]);
  } else {
    const uchar cb =
        p0[tile_idx * (ulong(p.bn) * 32ul) + ulong(rn) * 32ul + slot / 2u];
    code = (uint(cb) >> ((slot & 1u) * 4u)) & 0xFu;
    if (p.base_bits == 5u || p.base_bits == 6u) {
      const uchar hb =
          p1[tile_idx * (ulong(p.bn) * 16ul) + ulong(rn) * 16ul + slot / 4u];
      const uint h2 = (uint(hb) >> ((slot & 3u) * 2u)) & 3u;
      code |= (p.base_bits == 5u ? (h2 & 1u) : h2) << 4u;
    }
  }
  const uint sb_g = (p.base_gs == 128u) ? (g >> 1u) : g;
  device const uint *nax_sb = reinterpret_cast<device const uint *>(p2);
  const uint packed_sb = nax_sb[ulong(sb_g) * p.padded_n + row];
  const float sc = mla_bf16_bits_to_float(ushort(packed_sb & 0xFFFFu));
  const float bi = mla_bf16_bits_to_float(ushort(packed_sb >> 16u));
  return fma(sc, float(code), bi);
}

// 1) Split kv_a into c_kv (RMSNorm'd -> c_kv + latent_cache) and k_pe (RoPE'd -> latent_cache),
//    and apply RoPE in-place to query[..., qk_nope_dim : qk_nope_dim + qk_rope_dim].
//    Grid: width=32, height=tokens * (num_heads + 1), threads=32. 0 B SRAM.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_mla_split_norm_rope_cache(
    device bfloat *query [[buffer(0)]],
    device const bfloat *kv_a [[buffer(1)]],
    device const bfloat *kv_a_norm [[buffer(2)]],
    device bfloat *c_kv_out [[buffer(3)]],
    device bfloat *latent_cache [[buffer(4)]],
    constant MlaSplitNormRopeParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint slots_per_tok = p.num_heads + 1u;
  const uint row_idx = tg.y;
  const uint token = row_idx / slots_per_tok;
  if (token >= p.tokens) {
    return;
  }
  const uint slot = row_idx - token * slots_per_tok;
  const uint pos = p.start_position + token;
  const uint half_rope = p.qk_rope_dim / 2u;
  const float fpos = float(pos);

  if (slot == 0u) {
    const uint latent_stride = p.kv_lora_rank + p.qk_rope_dim;
    device const bfloat *src_row = kv_a + ulong(token) * latent_stride;
    device bfloat *c_dst = c_kv_out + ulong(token) * p.kv_lora_rank;
    device bfloat *cache_row = latent_cache + ulong(pos) * latent_stride;

    float sq_sum = 0.0f;
    for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
      const float v = float(src_row[c]);
      sq_sum = fma(v, v, sq_sum);
    }
    const float inv_rms =
        rsqrt(simd_sum(sq_sum) / float(p.kv_lora_rank) + p.epsilon);
    for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
      const bfloat val = bfloat(
          float(src_row[c]) * inv_rms * (float(kv_a_norm[c]) + p.weight_offset));
      c_dst[c] = val;
      cache_row[c] = val;
    }

    device const bfloat *k_pe_src = src_row + p.kv_lora_rank;
    device bfloat *k_pe_dst = cache_row + p.kv_lora_rank;
    for (uint pair = lane; pair < half_rope; pair += 32u) {
      const uint i0 = p.rope_interleaved ? (2u * pair) : pair;
      const uint i1 = p.rope_interleaved ? (2u * pair + 1u) : (pair + half_rope);
      const float x0 = float(k_pe_src[i0]);
      const float x1 = float(k_pe_src[i1]);
      const float exponent = float(2u * pair) / float(p.qk_rope_dim);
      const float angle = fpos / pow(p.theta, exponent);
      const float c_ang = cos(angle);
      const float s_ang = sin(angle);
      k_pe_dst[i0] = bfloat(fma(-x1, s_ang, x0 * c_ang));
      k_pe_dst[i1] = bfloat(fma(x0, s_ang, x1 * c_ang));
    }
    return;
  }

  const uint head = slot - 1u;
  const uint q_head_dim = p.qk_nope_dim + p.qk_rope_dim;
  device bfloat *q_pe =
      query + ulong(token * p.num_heads + head) * q_head_dim + p.qk_nope_dim;
  for (uint pair = lane; pair < half_rope; pair += 32u) {
    const uint i0 = p.rope_interleaved ? (2u * pair) : pair;
    const uint i1 = p.rope_interleaved ? (2u * pair + 1u) : (pair + half_rope);
    const float x0 = float(q_pe[i0]);
    const float x1 = float(q_pe[i1]);
    const float exponent = float(2u * pair) / float(p.qk_rope_dim);
    const float angle = fpos / pow(p.theta, exponent);
    const float c_ang = cos(angle);
    const float s_ang = sin(angle);
    q_pe[i0] = bfloat(fma(-x1, s_ang, x0 * c_ang));
    q_pe[i1] = bfloat(fma(x0, s_ang, x1 * c_ang));
  }
}

// Contiguous MLA YaRN + Exact 1M 2*pi Split/Norm/RoPE (0 B SRAM, 0 B spill).
// Uniformly scales query (`q_nope` + `q_pe`) by `attn_scale_multiplier = mscale^2`
// while leaving `c_kv` (shared with V!) and `k_pe` unscaled.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_mla_split_norm_rope_cache_yarn(
    device bfloat *query [[buffer(0)]],
    device const bfloat *kv_a [[buffer(1)]],
    device const bfloat *kv_a_norm [[buffer(2)]],
    device bfloat *c_kv_out [[buffer(3)]],
    device bfloat *latent_cache [[buffer(4)]],
    device const uchar *rope_yarn_table [[buffer(5)]],
    constant MlaSplitNormRopeParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint slots_per_tok = p.num_heads + 1u;
  const uint row_idx = tg.y;
  const uint token = row_idx / slots_per_tok;
  if (token >= p.tokens) {
    return;
  }
  const uint slot = row_idx - token * slots_per_tok;
  const uint pos = p.start_position + token;
  const uint half_rope = p.qk_rope_dim / 2u;

  if (slot == 0u) {
    const uint latent_stride = p.kv_lora_rank + p.qk_rope_dim;
    device const bfloat *src_row = kv_a + ulong(token) * latent_stride;
    device bfloat *c_dst = c_kv_out + ulong(token) * p.kv_lora_rank;
    device bfloat *cache_row = latent_cache + ulong(pos) * latent_stride;

    float sq_sum = 0.0f;
    for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
      const float v = float(src_row[c]);
      sq_sum = fma(v, v, sq_sum);
    }
    const float inv_rms =
        rsqrt(simd_sum(sq_sum) / float(p.kv_lora_rank) + p.epsilon);
    for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
      const bfloat val = bfloat(
          float(src_row[c]) * inv_rms * (float(kv_a_norm[c]) + p.weight_offset));
      c_dst[c] = val;
      cache_row[c] = val;
    }

    device const bfloat *k_pe_src = src_row + p.kv_lora_rank;
    device bfloat *k_pe_dst = cache_row + p.kv_lora_rank;
    for (uint pair = lane; pair < half_rope; pair += 32u) {
      const uint i0 = p.rope_interleaved ? (2u * pair) : pair;
      const uint i1 = p.rope_interleaved ? (2u * pair + 1u) : (pair + half_rope);
      const float x0 = float(k_pe_src[i0]);
      const float x1 = float(k_pe_src[i1]);
      float c_ang = 1.0f;
      float s_ang = 0.0f;
      rope_yarn_pair_sincos(rope_yarn_table, pos, pair, p.qk_rope_dim, p.theta,
                            /*use_precise_legacy=*/false, c_ang, s_ang);
      k_pe_dst[i0] = bfloat(fma(-x1, s_ang, x0 * c_ang));
      k_pe_dst[i1] = bfloat(fma(x0, s_ang, x1 * c_ang));
    }
    return;
  }

  const uint head = slot - 1u;
  const uint q_head_dim = p.qk_nope_dim + p.qk_rope_dim;
  const float q_scale = rope_yarn_query_scale(rope_yarn_table);
  device bfloat *q_row = query + ulong(token * p.num_heads + head) * q_head_dim;
  if (q_scale != 1.0f) {
    for (uint d = lane; d < p.qk_nope_dim; d += 32u) {
      q_row[d] = bfloat(float(q_row[d]) * q_scale);
    }
  }
  device bfloat *q_pe = q_row + p.qk_nope_dim;
  for (uint pair = lane; pair < half_rope; pair += 32u) {
    const uint i0 = p.rope_interleaved ? (2u * pair) : pair;
    const uint i1 = p.rope_interleaved ? (2u * pair + 1u) : (pair + half_rope);
    const float x0 = float(q_pe[i0]) * q_scale;
    const float x1 = float(q_pe[i1]) * q_scale;
    float c_ang = 1.0f;
    float s_ang = 0.0f;
    rope_yarn_pair_sincos(rope_yarn_table, pos, pair, p.qk_rope_dim, p.theta,
                          /*use_precise_legacy=*/false, c_ang, s_ang);
    q_pe[i0] = bfloat(fma(-x1, s_ang, x0 * c_ang));
    q_pe[i1] = bfloat(fma(x0, s_ang, x1 * c_ang));
  }
}

// 2) Decode Matrix Absorption Step 1:
//    q_abs[t, h, c] = sum_{d < d_nope} query[t, h, d] * W_kvb[h*(d_nope+d_v) + d, c]
//    Reads kv_b_proj directly from its materialized .miv planes (0 extra VRAM).
//    Grid: width=kv_lora_rank * 32, height=tokens * num_heads, threads=32. 0 B SRAM.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_mla_absorb_q_uk(
    device const bfloat *query [[buffer(0)]],
    device const uchar *kvb_p0 [[buffer(1)]],
    device const uchar *kvb_p1 [[buffer(2)]],
    device const uchar *kvb_p2 [[buffer(3)]],
    device const uchar *kvb_p3 [[buffer(4)]],
    device bfloat *q_abs [[buffer(5)]],
    constant MlaKvbWeightParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.only_if_pos_nz != 0u && p.start_position == 0u) {
    return;
  }
  const uint c = tg.x;
  const uint th = tg.y;
  const uint token = th / p.num_heads;
  if (c >= p.kv_lora_rank || token >= p.tokens) {
    return;
  }
  const uint head = th - token * p.num_heads;
  const uint q_head_dim = p.qk_nope_dim + p.qk_rope_dim;
  const uint row_base = head * (p.qk_nope_dim + p.v_head_dim);
  device const bfloat *q_nope = query + ulong(th) * q_head_dim;

  float acc = 0.0f;
  for (uint d = lane; d < p.qk_nope_dim; d += 32u) {
    const float qv = float(q_nope[d]);
    const float wv = mla_unpack_kvb_elem(kvb_p0, kvb_p1, kvb_p2, kvb_p3, p,
                                         row_base + d, c);
    acc = fma(qv, wv, acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    q_abs[ulong(th) * p.kv_lora_rank + c] = bfloat(acc);
  }
}

// 3) Compressed Latent Causal Attention (Decode M=1..16 & continuation chunks):
//    score(t, h, j) = (dot(q_abs[t,h], cache[j, 0..r_kv)) + dot(q_pe[t,h], cache[j, r_kv..r_kv+d_rope))) * attn_scale
//    ctx[t, h, c]   = sum_{j=0..start_pos+t} softmax_j(score) * cache[j, c]
//    Grid: width=32, height=tokens * num_heads, threads=32. 0 B SRAM.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_mla_latent_attention(
    device const bfloat *q_abs [[buffer(0)]],
    device const bfloat *query [[buffer(1)]],
    device const bfloat *latent_cache [[buffer(2)]],
    device bfloat *latent_ctx [[buffer(3)]],
    constant MlaAttentionParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.only_if_pos_nz != 0u && p.start_position == 0u) {
    return;
  }
  const uint th = tg.y;
  const uint token = th / p.num_heads;
  if (token >= p.tokens) {
    return;
  }
  const uint q_head_dim = p.qk_nope_dim + p.qk_rope_dim;
  const uint latent_stride = p.kv_lora_rank + p.qk_rope_dim;
  const uint ctx_len = p.start_position + token + 1u;

  device const bfloat *qa_row = q_abs + ulong(th) * p.kv_lora_rank;
  device const bfloat *qp_row = query + ulong(th) * q_head_dim + p.qk_nope_dim;
  device bfloat *out_row = latent_ctx + ulong(th) * p.kv_lora_rank;

  // Pass 1: exact causal max score over j in [0 .. ctx_len).
  float max_score = -INFINITY;
  for (uint j = 0u; j < ctx_len; ++j) {
    device const bfloat *k_row = latent_cache + ulong(j) * latent_stride;
    float dot = 0.0f;
    for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
      dot = fma(float(qa_row[c]), float(k_row[c]), dot);
    }
    for (uint r = lane; r < p.qk_rope_dim; r += 32u) {
      dot = fma(float(qp_row[r]), float(k_row[p.kv_lora_rank + r]), dot);
    }
    const float s = simd_sum(dot) * p.attn_scale;
    max_score = max(max_score, s);
  }

  // Pass 2: tiled c_block accumulation (16 FP32 regs/lane -> 512 cols per sweep, 0 B SRAM).
  for (uint c_base = 0u; c_base < p.kv_lora_rank; c_base += 512u) {
    float acc[16];
    for (uint bi = 0u; bi < 16u; ++bi) {
      acc[bi] = 0.0f;
    }
    float denom = 0.0f;
    for (uint j = 0u; j < ctx_len; ++j) {
      device const bfloat *k_row = latent_cache + ulong(j) * latent_stride;
      float dot = 0.0f;
      for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
        dot = fma(float(qa_row[c]), float(k_row[c]), dot);
      }
      for (uint r = lane; r < p.qk_rope_dim; r += 32u) {
        dot = fma(float(qp_row[r]), float(k_row[p.kv_lora_rank + r]), dot);
      }
      const float s = simd_sum(dot) * p.attn_scale;
      const float prob = (s == max_score) ? 1.0f : exp(s - max_score);
      denom += prob;
      for (uint bi = 0u; bi < 16u; ++bi) {
        const uint c = c_base + bi * 32u + lane;
        if (c < p.kv_lora_rank) {
          acc[bi] = fma(prob, float(k_row[c]), acc[bi]);
        }
      }
    }
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint bi = 0u; bi < 16u; ++bi) {
      const uint c = c_base + bi * 32u + lane;
      if (c < p.kv_lora_rank) {
        out_row[c] = bfloat(acc[bi] * inv_denom);
      }
    }
  }
}

// 4) Decode Matrix Absorption Step 2:
//    mixer[t, h, v] = sum_{c < kv_lora_rank} latent_ctx[t, h, c] * W_kvb[h*(d_nope+d_v) + d_nope + v, c]
//    Reads kv_b_proj directly from its materialized .miv planes (0 extra VRAM).
//    Grid: width=v_head_dim * 32, height=tokens * num_heads, threads=32. 0 B SRAM.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_mla_project_uv(
    device const bfloat *latent_ctx [[buffer(0)]],
    device const uchar *kvb_p0 [[buffer(1)]],
    device const uchar *kvb_p1 [[buffer(2)]],
    device const uchar *kvb_p2 [[buffer(3)]],
    device const uchar *kvb_p3 [[buffer(4)]],
    device bfloat *mixer [[buffer(5)]],
    constant MlaKvbWeightParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.only_if_pos_nz != 0u && p.start_position == 0u) {
    return;
  }
  const uint v = tg.x;
  const uint th = tg.y;
  const uint token = th / p.num_heads;
  if (v >= p.v_head_dim || token >= p.tokens) {
    return;
  }
  const uint head = th - token * p.num_heads;
  const uint w_row = head * (p.qk_nope_dim + p.v_head_dim) + p.qk_nope_dim + v;
  device const bfloat *ctx_row = latent_ctx + ulong(th) * p.kv_lora_rank;

  float acc = 0.0f;
  for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
    const float cv = float(ctx_row[c]);
    const float wv =
        mla_unpack_kvb_elem(kvb_p0, kvb_p1, kvb_p2, kvb_p3, p, w_row, c);
    acc = fma(cv, wv, acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    mixer[ulong(th) * p.v_head_dim + v] = bfloat(acc);
  }
}

// 5) Prefill (M >= 32, start_position == 0) Expanded Causal Attention:
//    Uses W4A8-expanded kv_b_out[j, h, 0..d_nope+d_v) + latent_cache[j, r_kv..r_kv+d_rope).
//    Skips immediately when start_position != 0 (continuation chunks use absorbed path).
//    Grid: width=32, height=tokens * num_heads, threads=32. 0 B SRAM.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_mla_prefill_expanded_attention(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *kv_b_out [[buffer(1)]],
    device const bfloat *latent_cache [[buffer(2)]],
    device bfloat *mixer [[buffer(3)]],
    constant MlaAttentionParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.start_position != 0u) {
    return;
  }
  const uint th = tg.y;
  const uint token = th / p.num_heads;
  if (token >= p.tokens) {
    return;
  }
  const uint head = th - token * p.num_heads;
  const uint q_head_dim = p.qk_nope_dim + p.qk_rope_dim;
  const uint kvb_head_dim = p.qk_nope_dim + p.v_head_dim;
  const uint kvb_tok_stride = p.num_heads * kvb_head_dim;
  const uint latent_stride = p.kv_lora_rank + p.qk_rope_dim;
  const uint ctx_len = token + 1u;

  device const bfloat *q_row = query + ulong(th) * q_head_dim;
  device bfloat *out_row = mixer + ulong(th) * p.v_head_dim;

  float max_score = -INFINITY;
  for (uint j = 0u; j < ctx_len; ++j) {
    device const bfloat *kn_row =
        kv_b_out + ulong(j) * kvb_tok_stride + ulong(head) * kvb_head_dim;
    device const bfloat *kp_row =
        latent_cache + ulong(j) * latent_stride + p.kv_lora_rank;
    float dot = 0.0f;
    for (uint d = lane; d < p.qk_nope_dim; d += 32u) {
      dot = fma(float(q_row[d]), float(kn_row[d]), dot);
    }
    for (uint r = lane; r < p.qk_rope_dim; r += 32u) {
      dot = fma(float(q_row[p.qk_nope_dim + r]), float(kp_row[r]), dot);
    }
    const float s = simd_sum(dot) * p.attn_scale;
    max_score = max(max_score, s);
  }

  for (uint v_base = 0u; v_base < p.v_head_dim; v_base += 256u) {
    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) {
      acc[bi] = 0.0f;
    }
    float denom = 0.0f;
    for (uint j = 0u; j < ctx_len; ++j) {
      device const bfloat *kvb_row =
          kv_b_out + ulong(j) * kvb_tok_stride + ulong(head) * kvb_head_dim;
      device const bfloat *kp_row =
          latent_cache + ulong(j) * latent_stride + p.kv_lora_rank;
      float dot = 0.0f;
      for (uint d = lane; d < p.qk_nope_dim; d += 32u) {
        dot = fma(float(q_row[d]), float(kvb_row[d]), dot);
      }
      for (uint r = lane; r < p.qk_rope_dim; r += 32u) {
        dot = fma(float(q_row[p.qk_nope_dim + r]), float(kp_row[r]), dot);
      }
      const float s = simd_sum(dot) * p.attn_scale;
      const float prob = (s == max_score) ? 1.0f : exp(s - max_score);
      denom += prob;
      device const bfloat *v_row = kvb_row + p.qk_nope_dim;
      for (uint bi = 0u; bi < 8u; ++bi) {
        const uint v = v_base + bi * 32u + lane;
        if (v < p.v_head_dim) {
          acc[bi] = fma(prob, float(v_row[v]), acc[bi]);
        }
      }
    }
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint bi = 0u; bi < 8u; ++bi) {
      const uint v = v_base + bi * 32u + lane;
      if (v < p.v_head_dim) {
        out_row[v] = bfloat(acc[bi] * inv_denom);
      }
    }
  }
}

// ============================================================================
// Paged + Decoupled MLA Latent Cache Kernels (64-token logical pages)
// Decouples `logical_rope_pos` (monotonic RoPE angle for q_pe & Post-RoPE k_pe)
// from `active_kv_start` (compacted active page-table offset & causal bound).
// All kernels: max_total_threads_per_threadgroup(32), 0 B TG SRAM, 0 B spill.
// ============================================================================

struct MlaPagedSplitNormRopeParams {
  uint num_heads;
  uint qk_nope_dim;
  uint qk_rope_dim;
  uint kv_lora_rank;
  uint tokens;           // word 4 (dynamic token patch)
  uint logical_rope_pos; // word 5 (dynamic monotonic logical RoPE start pos)
  uint active_kv_start;  // word 6 (dynamic compacted active KV start pos)
  uint page_tokens;      // word 7 (64)
  uint rope_interleaved; // 0 = half-split, 1 = interleaved (DeepSeek default)
  float epsilon;
  float theta;
  float weight_offset;
};

struct MlaPagedAttentionParams {
  uint num_heads;
  uint qk_nope_dim;
  uint qk_rope_dim;
  uint v_head_dim;
  uint kv_lora_rank;
  uint tokens;           // word 5 (dynamic token patch)
  uint logical_rope_pos; // word 6 (monotonic RoPE start; only_if_pos_nz gate)
  uint active_kv_start;  // word 7 (compacted active KV start before batch)
  uint page_tokens;      // word 8 (64)
  uint only_if_pos_nz;   // 1 = skip when logical_rope_pos == 0 && active_kv_start == 0
  float attn_scale;
  uint split_count;      // >= 1 (used by split partial/merge)
  uint split_tokens;     // multiple of page_tokens (e.g. 512)
};

inline ulong mla_paged_slot(uint kv_pos, device const uint *page_table,
                            uint page_tokens) {
  const uint lpage = kv_pos / page_tokens;
  const uint within = kv_pos - lpage * page_tokens;
  return ulong(page_table[lpage]) * ulong(page_tokens) + ulong(within);
}

// Paged 1) Split kv_a into c_kv (RMSNorm -> c_kv_out + paged latent_cache) and
//          Post-RoPE k_pe (RoPE at logical_rope_pos + token -> paged latent_cache
//          at active_kv_start + token), and apply RoPE in-place to query q_pe.
//          Grid: width=32, height=tokens * (num_heads + 1), threads=32. 0 B SRAM.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_mla_split_norm_rope_cache_paged(
    device bfloat *query [[buffer(0)]],
    device const bfloat *kv_a [[buffer(1)]],
    device const bfloat *kv_a_norm [[buffer(2)]],
    device bfloat *c_kv_out [[buffer(3)]],
    device bfloat *latent_cache [[buffer(4)]],
    device const uint *page_table [[buffer(5)]],
    constant MlaPagedSplitNormRopeParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint slots_per_tok = p.num_heads + 1u;
  const uint row_idx = tg.y;
  const uint token = row_idx / slots_per_tok;
  if (token >= p.tokens || p.page_tokens == 0u) {
    return;
  }
  const uint slot = row_idx - token * slots_per_tok;
  const uint rope_pos = p.logical_rope_pos + token;
  const uint half_rope = p.qk_rope_dim / 2u;
  const float fpos = float(rope_pos);

  if (slot == 0u) {
    const uint latent_stride = p.kv_lora_rank + p.qk_rope_dim;
    const uint kv_pos = p.active_kv_start + token;
    const ulong phys_row = mla_paged_slot(kv_pos, page_table, p.page_tokens);
    device const bfloat *src_row = kv_a + ulong(token) * latent_stride;
    device bfloat *c_dst = c_kv_out + ulong(token) * p.kv_lora_rank;
    device bfloat *cache_row = latent_cache + phys_row * latent_stride;

    float sq_sum = 0.0f;
    for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
      const float v = float(src_row[c]);
      sq_sum = fma(v, v, sq_sum);
    }
    const float inv_rms =
        rsqrt(simd_sum(sq_sum) / float(p.kv_lora_rank) + p.epsilon);
    for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
      const bfloat val = bfloat(
          float(src_row[c]) * inv_rms * (float(kv_a_norm[c]) + p.weight_offset));
      c_dst[c] = val;
      cache_row[c] = val;
    }

    device const bfloat *k_pe_src = src_row + p.kv_lora_rank;
    device bfloat *k_pe_dst = cache_row + p.kv_lora_rank;
    for (uint pair = lane; pair < half_rope; pair += 32u) {
      const uint i0 = p.rope_interleaved ? (2u * pair) : pair;
      const uint i1 = p.rope_interleaved ? (2u * pair + 1u) : (pair + half_rope);
      const float x0 = float(k_pe_src[i0]);
      const float x1 = float(k_pe_src[i1]);
      const float exponent = float(2u * pair) / float(p.qk_rope_dim);
      const float angle = fpos / pow(p.theta, exponent);
      const float c_ang = cos(angle);
      const float s_ang = sin(angle);
      k_pe_dst[i0] = bfloat(fma(-x1, s_ang, x0 * c_ang));
      k_pe_dst[i1] = bfloat(fma(x0, s_ang, x1 * c_ang));
    }
    return;
  }

  const uint head = slot - 1u;
  const uint q_head_dim = p.qk_nope_dim + p.qk_rope_dim;
  device bfloat *q_pe =
      query + ulong(token * p.num_heads + head) * q_head_dim + p.qk_nope_dim;
  for (uint pair = lane; pair < half_rope; pair += 32u) {
    const uint i0 = p.rope_interleaved ? (2u * pair) : pair;
    const uint i1 = p.rope_interleaved ? (2u * pair + 1u) : (pair + half_rope);
    const float x0 = float(q_pe[i0]);
    const float x1 = float(q_pe[i1]);
    const float exponent = float(2u * pair) / float(p.qk_rope_dim);
    const float angle = fpos / pow(p.theta, exponent);
    const float c_ang = cos(angle);
    const float s_ang = sin(angle);
    q_pe[i0] = bfloat(fma(-x1, s_ang, x0 * c_ang));
    q_pe[i1] = bfloat(fma(x0, s_ang, x1 * c_ang));
  }
}

// Paged 1-YaRN) Decoupled Paged MLA Split/Norm/RoPE with 48-bit 1M 2*pi YaRN.
// Uniformly scales `q_nope` and `q_pe` by `attn_scale_multiplier = mscale^2`
// while leaving `c_kv` and `k_pe` unscaled. 0 B SRAM, 0 B spill.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_mla_split_norm_rope_cache_paged_yarn(
    device bfloat *query [[buffer(0)]],
    device const bfloat *kv_a [[buffer(1)]],
    device const bfloat *kv_a_norm [[buffer(2)]],
    device bfloat *c_kv_out [[buffer(3)]],
    device bfloat *latent_cache [[buffer(4)]],
    device const uint *page_table [[buffer(5)]],
    device const uchar *rope_yarn_table [[buffer(6)]],
    constant MlaPagedSplitNormRopeParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint slots_per_tok = p.num_heads + 1u;
  const uint row_idx = tg.y;
  const uint token = row_idx / slots_per_tok;
  if (token >= p.tokens || p.page_tokens == 0u) {
    return;
  }
  const uint slot = row_idx - token * slots_per_tok;
  const uint rope_pos = p.logical_rope_pos + token;
  const uint half_rope = p.qk_rope_dim / 2u;

  if (slot == 0u) {
    const uint latent_stride = p.kv_lora_rank + p.qk_rope_dim;
    const uint kv_pos = p.active_kv_start + token;
    const ulong phys_row = mla_paged_slot(kv_pos, page_table, p.page_tokens);
    device const bfloat *src_row = kv_a + ulong(token) * latent_stride;
    device bfloat *c_dst = c_kv_out + ulong(token) * p.kv_lora_rank;
    device bfloat *cache_row = latent_cache + phys_row * latent_stride;

    float sq_sum = 0.0f;
    for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
      const float v = float(src_row[c]);
      sq_sum = fma(v, v, sq_sum);
    }
    const float inv_rms =
        rsqrt(simd_sum(sq_sum) / float(p.kv_lora_rank) + p.epsilon);
    for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
      const bfloat val = bfloat(
          float(src_row[c]) * inv_rms * (float(kv_a_norm[c]) + p.weight_offset));
      c_dst[c] = val;
      cache_row[c] = val;
    }

    device const bfloat *k_pe_src = src_row + p.kv_lora_rank;
    device bfloat *k_pe_dst = cache_row + p.kv_lora_rank;
    for (uint pair = lane; pair < half_rope; pair += 32u) {
      const uint i0 = p.rope_interleaved ? (2u * pair) : pair;
      const uint i1 = p.rope_interleaved ? (2u * pair + 1u) : (pair + half_rope);
      const float x0 = float(k_pe_src[i0]);
      const float x1 = float(k_pe_src[i1]);
      float c_ang = 1.0f;
      float s_ang = 0.0f;
      rope_yarn_pair_sincos(rope_yarn_table, rope_pos, pair, p.qk_rope_dim,
                            p.theta, /*use_precise_legacy=*/false, c_ang,
                            s_ang);
      k_pe_dst[i0] = bfloat(fma(-x1, s_ang, x0 * c_ang));
      k_pe_dst[i1] = bfloat(fma(x0, s_ang, x1 * c_ang));
    }
    return;
  }

  const uint head = slot - 1u;
  const uint q_head_dim = p.qk_nope_dim + p.qk_rope_dim;
  const float q_scale = rope_yarn_query_scale(rope_yarn_table);
  device bfloat *q_row = query + ulong(token * p.num_heads + head) * q_head_dim;
  if (q_scale != 1.0f) {
    for (uint d = lane; d < p.qk_nope_dim; d += 32u) {
      q_row[d] = bfloat(float(q_row[d]) * q_scale);
    }
  }
  device bfloat *q_pe = q_row + p.qk_nope_dim;
  for (uint pair = lane; pair < half_rope; pair += 32u) {
    const uint i0 = p.rope_interleaved ? (2u * pair) : pair;
    const uint i1 = p.rope_interleaved ? (2u * pair + 1u) : (pair + half_rope);
    const float x0 = float(q_pe[i0]) * q_scale;
    const float x1 = float(q_pe[i1]) * q_scale;
    float c_ang = 1.0f;
    float s_ang = 0.0f;
    rope_yarn_pair_sincos(rope_yarn_table, rope_pos, pair, p.qk_rope_dim,
                          p.theta, /*use_precise_legacy=*/false, c_ang, s_ang);
    q_pe[i0] = bfloat(fma(-x1, s_ang, x0 * c_ang));
    q_pe[i1] = bfloat(fma(x0, s_ang, x1 * c_ang));
  }
}

// Paged 2) Initial Prefill (logical_rope_pos == 0 && active_kv_start == 0)
//          Expanded Causal Attention reading k_pe via 64-token page_table.
//          Grid: width=32, height=tokens * num_heads, threads=32. 0 B SRAM.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_mla_prefill_expanded_attention_paged(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *kv_b_out [[buffer(1)]],
    device const bfloat *latent_cache [[buffer(2)]],
    device bfloat *mixer [[buffer(3)]],
    device const uint *page_table [[buffer(4)]],
    constant MlaPagedAttentionParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.logical_rope_pos != 0u || p.active_kv_start != 0u ||
      p.page_tokens == 0u) {
    return;
  }
  const uint th = tg.y;
  const uint token = th / p.num_heads;
  if (token >= p.tokens) {
    return;
  }
  const uint head = th - token * p.num_heads;
  const uint q_head_dim = p.qk_nope_dim + p.qk_rope_dim;
  const uint kvb_head_dim = p.qk_nope_dim + p.v_head_dim;
  const uint kvb_tok_stride = p.num_heads * kvb_head_dim;
  const uint latent_stride = p.kv_lora_rank + p.qk_rope_dim;
  const uint ctx_len = token + 1u;
  const uint num_pages = (ctx_len + p.page_tokens - 1u) / p.page_tokens;

  device const bfloat *q_row = query + ulong(th) * q_head_dim;
  device bfloat *out_row = mixer + ulong(th) * p.v_head_dim;

  float max_score = -INFINITY;
  for (uint page = 0u; page < num_pages; ++page) {
    const uint p_start = page * p.page_tokens;
    const uint valid = min(p.page_tokens, ctx_len - p_start);
    const ulong phys_base = ulong(page_table[page]) * ulong(p.page_tokens);
    for (uint within = 0u; within < valid; ++within) {
      const uint j = p_start + within;
      device const bfloat *kn_row =
          kv_b_out + ulong(j) * kvb_tok_stride + ulong(head) * kvb_head_dim;
      device const bfloat *kp_row =
          latent_cache + (phys_base + within) * latent_stride + p.kv_lora_rank;
      float dot = 0.0f;
      for (uint d = lane; d < p.qk_nope_dim; d += 32u) {
        dot = fma(float(q_row[d]), float(kn_row[d]), dot);
      }
      for (uint r = lane; r < p.qk_rope_dim; r += 32u) {
        dot = fma(float(q_row[p.qk_nope_dim + r]), float(kp_row[r]), dot);
      }
      max_score = max(max_score, simd_sum(dot) * p.attn_scale);
    }
  }

  for (uint v_base = 0u; v_base < p.v_head_dim; v_base += 256u) {
    float4 a0(0.0f);
    float4 a1(0.0f);
    float denom = 0.0f;
    for (uint page = 0u; page < num_pages; ++page) {
      const uint p_start = page * p.page_tokens;
      const uint valid = min(p.page_tokens, ctx_len - p_start);
      const ulong phys_base = ulong(page_table[page]) * ulong(p.page_tokens);
      for (uint within = 0u; within < valid; ++within) {
        const uint j = p_start + within;
        device const bfloat *kvb_row =
            kv_b_out + ulong(j) * kvb_tok_stride + ulong(head) * kvb_head_dim;
        device const bfloat *kp_row =
            latent_cache + (phys_base + within) * latent_stride + p.kv_lora_rank;
        float dot = 0.0f;
        for (uint d = lane; d < p.qk_nope_dim; d += 32u) {
          dot = fma(float(q_row[d]), float(kvb_row[d]), dot);
        }
        for (uint r = lane; r < p.qk_rope_dim; r += 32u) {
          dot = fma(float(q_row[p.qk_nope_dim + r]), float(kp_row[r]), dot);
        }
        const float s = simd_sum(dot) * p.attn_scale;
        const float prob = (s == max_score) ? 1.0f : exp(s - max_score);
        denom += prob;
        device const bfloat *v_row = kvb_row + p.qk_nope_dim;
        const uint c0 = v_base + lane;
        if (c0 + 0u < p.v_head_dim) a0.x = fma(prob, float(v_row[c0 + 0u]), a0.x);
        if (c0 + 32u < p.v_head_dim) a0.y = fma(prob, float(v_row[c0 + 32u]), a0.y);
        if (c0 + 64u < p.v_head_dim) a0.z = fma(prob, float(v_row[c0 + 64u]), a0.z);
        if (c0 + 96u < p.v_head_dim) a0.w = fma(prob, float(v_row[c0 + 96u]), a0.w);
        if (c0 + 128u < p.v_head_dim) a1.x = fma(prob, float(v_row[c0 + 128u]), a1.x);
        if (c0 + 160u < p.v_head_dim) a1.y = fma(prob, float(v_row[c0 + 160u]), a1.y);
        if (c0 + 192u < p.v_head_dim) a1.z = fma(prob, float(v_row[c0 + 192u]), a1.z);
        if (c0 + 224u < p.v_head_dim) a1.w = fma(prob, float(v_row[c0 + 224u]), a1.w);
      }
    }
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    const uint c0 = v_base + lane;
    if (c0 + 0u < p.v_head_dim) out_row[c0 + 0u] = bfloat(a0.x * inv_denom);
    if (c0 + 32u < p.v_head_dim) out_row[c0 + 32u] = bfloat(a0.y * inv_denom);
    if (c0 + 64u < p.v_head_dim) out_row[c0 + 64u] = bfloat(a0.z * inv_denom);
    if (c0 + 96u < p.v_head_dim) out_row[c0 + 96u] = bfloat(a0.w * inv_denom);
    if (c0 + 128u < p.v_head_dim) out_row[c0 + 128u] = bfloat(a1.x * inv_denom);
    if (c0 + 160u < p.v_head_dim) out_row[c0 + 160u] = bfloat(a1.y * inv_denom);
    if (c0 + 192u < p.v_head_dim) out_row[c0 + 192u] = bfloat(a1.z * inv_denom);
    if (c0 + 224u < p.v_head_dim) out_row[c0 + 224u] = bfloat(a1.w * inv_denom);
  }
}

// Paged 3) Compressed Latent Causal Attention over active 64-token pages:
//          Scans active length `active_kv_start + token + 1` via page_table.
//          Uses 256-col sweeps (float4 a0, a1 -> 8 FP32 regs/lane) for 0 B spill.
//          Grid: width=32, height=tokens * num_heads, threads=32. 0 B SRAM.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_mla_latent_attention_paged(
    device const bfloat *q_abs [[buffer(0)]],
    device const bfloat *query [[buffer(1)]],
    device const bfloat *latent_cache [[buffer(2)]],
    device bfloat *latent_ctx [[buffer(3)]],
    device const uint *page_table [[buffer(4)]],
    constant MlaPagedAttentionParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.only_if_pos_nz != 0u && p.logical_rope_pos == 0u &&
      p.active_kv_start == 0u) {
    return;
  }
  const uint th = tg.y;
  const uint token = th / p.num_heads;
  if (token >= p.tokens || p.page_tokens == 0u) {
    return;
  }
  const uint q_head_dim = p.qk_nope_dim + p.qk_rope_dim;
  const uint latent_stride = p.kv_lora_rank + p.qk_rope_dim;
  const uint ctx_len = p.active_kv_start + token + 1u;
  const uint num_pages = (ctx_len + p.page_tokens - 1u) / p.page_tokens;

  device const bfloat *qa_row = q_abs + ulong(th) * p.kv_lora_rank;
  device const bfloat *qp_row = query + ulong(th) * q_head_dim + p.qk_nope_dim;
  device bfloat *out_row = latent_ctx + ulong(th) * p.kv_lora_rank;

  float max_score = -INFINITY;
  for (uint page = 0u; page < num_pages; ++page) {
    const uint p_start = page * p.page_tokens;
    const uint valid = min(p.page_tokens, ctx_len - p_start);
    const ulong phys_base = ulong(page_table[page]) * ulong(p.page_tokens);
    for (uint within = 0u; within < valid; ++within) {
      device const bfloat *k_row =
          latent_cache + (phys_base + within) * latent_stride;
      float dot = 0.0f;
      for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
        dot = fma(float(qa_row[c]), float(k_row[c]), dot);
      }
      for (uint r = lane; r < p.qk_rope_dim; r += 32u) {
        dot = fma(float(qp_row[r]), float(k_row[p.kv_lora_rank + r]), dot);
      }
      max_score = max(max_score, simd_sum(dot) * p.attn_scale);
    }
  }

  for (uint c_base = 0u; c_base < p.kv_lora_rank; c_base += 256u) {
    float4 a0(0.0f);
    float4 a1(0.0f);
    float denom = 0.0f;
    for (uint page = 0u; page < num_pages; ++page) {
      const uint p_start = page * p.page_tokens;
      const uint valid = min(p.page_tokens, ctx_len - p_start);
      const ulong phys_base = ulong(page_table[page]) * ulong(p.page_tokens);
      for (uint within = 0u; within < valid; ++within) {
        device const bfloat *k_row =
            latent_cache + (phys_base + within) * latent_stride;
        float dot = 0.0f;
        for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
          dot = fma(float(qa_row[c]), float(k_row[c]), dot);
        }
        for (uint r = lane; r < p.qk_rope_dim; r += 32u) {
          dot = fma(float(qp_row[r]), float(k_row[p.kv_lora_rank + r]), dot);
        }
        const float s = simd_sum(dot) * p.attn_scale;
        const float prob = (s == max_score) ? 1.0f : exp(s - max_score);
        denom += prob;
        const uint c0 = c_base + lane;
        if (c0 + 0u < p.kv_lora_rank) a0.x = fma(prob, float(k_row[c0 + 0u]), a0.x);
        if (c0 + 32u < p.kv_lora_rank) a0.y = fma(prob, float(k_row[c0 + 32u]), a0.y);
        if (c0 + 64u < p.kv_lora_rank) a0.z = fma(prob, float(k_row[c0 + 64u]), a0.z);
        if (c0 + 96u < p.kv_lora_rank) a0.w = fma(prob, float(k_row[c0 + 96u]), a0.w);
        if (c0 + 128u < p.kv_lora_rank) a1.x = fma(prob, float(k_row[c0 + 128u]), a1.x);
        if (c0 + 160u < p.kv_lora_rank) a1.y = fma(prob, float(k_row[c0 + 160u]), a1.y);
        if (c0 + 192u < p.kv_lora_rank) a1.z = fma(prob, float(k_row[c0 + 192u]), a1.z);
        if (c0 + 224u < p.kv_lora_rank) a1.w = fma(prob, float(k_row[c0 + 224u]), a1.w);
      }
    }
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    const uint c0 = c_base + lane;
    if (c0 + 0u < p.kv_lora_rank) out_row[c0 + 0u] = bfloat(a0.x * inv_denom);
    if (c0 + 32u < p.kv_lora_rank) out_row[c0 + 32u] = bfloat(a0.y * inv_denom);
    if (c0 + 64u < p.kv_lora_rank) out_row[c0 + 64u] = bfloat(a0.z * inv_denom);
    if (c0 + 96u < p.kv_lora_rank) out_row[c0 + 96u] = bfloat(a0.w * inv_denom);
    if (c0 + 128u < p.kv_lora_rank) out_row[c0 + 128u] = bfloat(a1.x * inv_denom);
    if (c0 + 160u < p.kv_lora_rank) out_row[c0 + 160u] = bfloat(a1.y * inv_denom);
    if (c0 + 192u < p.kv_lora_rank) out_row[c0 + 192u] = bfloat(a1.z * inv_denom);
    if (c0 + 224u < p.kv_lora_rank) out_row[c0 + 224u] = bfloat(a1.w * inv_denom);
  }
}

// Paged 4) Split-KV Compressed Latent Causal Attention Partial:
//          Materializes FP32 `partial_max` & `partial_sum` (ln domain) in
//          `[tokens * num_heads, split_count]` for both merge and Page-Level
//          Recovery Score reuse!
//          Grid: width=split_count * 32, height=tokens * num_heads, threads=32.
//          0 B TG SRAM, 0 B register spill.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_mla_latent_attention_paged_split_partial(
    device const bfloat *q_abs [[buffer(0)]],
    device const bfloat *query [[buffer(1)]],
    device const bfloat *latent_cache [[buffer(2)]],
    device float *partial_max [[buffer(3)]],
    device float *partial_sum [[buffer(4)]],
    device float *partial_output_f32 [[buffer(5)]],
    device const uint *page_table [[buffer(6)]],
    constant MlaPagedAttentionParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.only_if_pos_nz != 0u && p.logical_rope_pos == 0u &&
      p.active_kv_start == 0u) {
    return;
  }
  const uint split = tg.x;
  const uint th = tg.y;
  const uint token = th / p.num_heads;
  if (split >= p.split_count || token >= p.tokens || p.page_tokens == 0u ||
      p.split_tokens == 0u) {
    return;
  }
  const uint ctx_len = p.active_kv_start + token + 1u;
  const uint first = split * p.split_tokens;
  const uint last = min(first + p.split_tokens, ctx_len);
  const ulong record = ulong(th) * ulong(p.split_count) + split;
  if (first >= last) {
    if (lane == 0u) {
      partial_max[record] = -INFINITY;
      partial_sum[record] = 0.0f;
    }
    return;
  }

  const uint q_head_dim = p.qk_nope_dim + p.qk_rope_dim;
  const uint latent_stride = p.kv_lora_rank + p.qk_rope_dim;
  device const bfloat *qa_row = q_abs + ulong(th) * p.kv_lora_rank;
  device const bfloat *qp_row = query + ulong(th) * q_head_dim + p.qk_nope_dim;
  device float *po_row = partial_output_f32 + record * ulong(p.kv_lora_rank);

  const uint first_page = first / p.page_tokens;
  const uint final_page = (last + p.page_tokens - 1u) / p.page_tokens;

  float max_score = -INFINITY;
  for (uint page = first_page; page < final_page; ++page) {
    const uint p_start = page * p.page_tokens;
    const uint begin = max(first, p_start) - p_start;
    const uint end = min(last, p_start + p.page_tokens) - p_start;
    const ulong phys_base = ulong(page_table[page]) * ulong(p.page_tokens);
    for (uint within = begin; within < end; ++within) {
      device const bfloat *k_row =
          latent_cache + (phys_base + within) * latent_stride;
      float dot = 0.0f;
      for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
        dot = fma(float(qa_row[c]), float(k_row[c]), dot);
      }
      for (uint r = lane; r < p.qk_rope_dim; r += 32u) {
        dot = fma(float(qp_row[r]), float(k_row[p.kv_lora_rank + r]), dot);
      }
      max_score = max(max_score, simd_sum(dot) * p.attn_scale);
    }
  }

  float denom_final = 0.0f;
  for (uint c_base = 0u; c_base < p.kv_lora_rank; c_base += 256u) {
    float4 a0(0.0f);
    float4 a1(0.0f);
    float denom = 0.0f;
    for (uint page = first_page; page < final_page; ++page) {
      const uint p_start = page * p.page_tokens;
      const uint begin = max(first, p_start) - p_start;
      const uint end = min(last, p_start + p.page_tokens) - p_start;
      const ulong phys_base = ulong(page_table[page]) * ulong(p.page_tokens);
      for (uint within = begin; within < end; ++within) {
        device const bfloat *k_row =
            latent_cache + (phys_base + within) * latent_stride;
        float dot = 0.0f;
        for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
          dot = fma(float(qa_row[c]), float(k_row[c]), dot);
        }
        for (uint r = lane; r < p.qk_rope_dim; r += 32u) {
          dot = fma(float(qp_row[r]), float(k_row[p.kv_lora_rank + r]), dot);
        }
        const float s = simd_sum(dot) * p.attn_scale;
        const float prob = (s == max_score) ? 1.0f : exp(s - max_score);
        denom += prob;
        const uint c0 = c_base + lane;
        if (c0 + 0u < p.kv_lora_rank) a0.x = fma(prob, float(k_row[c0 + 0u]), a0.x);
        if (c0 + 32u < p.kv_lora_rank) a0.y = fma(prob, float(k_row[c0 + 32u]), a0.y);
        if (c0 + 64u < p.kv_lora_rank) a0.z = fma(prob, float(k_row[c0 + 64u]), a0.z);
        if (c0 + 96u < p.kv_lora_rank) a0.w = fma(prob, float(k_row[c0 + 96u]), a0.w);
        if (c0 + 128u < p.kv_lora_rank) a1.x = fma(prob, float(k_row[c0 + 128u]), a1.x);
        if (c0 + 160u < p.kv_lora_rank) a1.y = fma(prob, float(k_row[c0 + 160u]), a1.y);
        if (c0 + 192u < p.kv_lora_rank) a1.z = fma(prob, float(k_row[c0 + 192u]), a1.z);
        if (c0 + 224u < p.kv_lora_rank) a1.w = fma(prob, float(k_row[c0 + 224u]), a1.w);
      }
    }
    denom_final = denom;
    const uint c0 = c_base + lane;
    if (c0 + 0u < p.kv_lora_rank) po_row[c0 + 0u] = a0.x;
    if (c0 + 32u < p.kv_lora_rank) po_row[c0 + 32u] = a0.y;
    if (c0 + 64u < p.kv_lora_rank) po_row[c0 + 64u] = a0.z;
    if (c0 + 96u < p.kv_lora_rank) po_row[c0 + 96u] = a0.w;
    if (c0 + 128u < p.kv_lora_rank) po_row[c0 + 128u] = a1.x;
    if (c0 + 160u < p.kv_lora_rank) po_row[c0 + 160u] = a1.y;
    if (c0 + 192u < p.kv_lora_rank) po_row[c0 + 192u] = a1.z;
    if (c0 + 224u < p.kv_lora_rank) po_row[c0 + 224u] = a1.w;
  }

  if (lane == 0u) {
    partial_max[record] = max_score;
    partial_sum[record] = denom_final;
  }
}

// Paged 5) Split-KV Compressed Latent Merge:
//          Reduces `[tokens * num_heads, split_count]` FP32 partials -> BF16 latent_ctx.
//          Grid: width=32, height=tokens * num_heads, threads=32. 0 B SRAM, 0 B spill.
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_mla_latent_attention_paged_split_merge(
    device const float *partial_max [[buffer(0)]],
    device const float *partial_sum [[buffer(1)]],
    device const float *partial_output_f32 [[buffer(2)]],
    device bfloat *latent_ctx [[buffer(3)]],
    constant MlaPagedAttentionParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.only_if_pos_nz != 0u && p.logical_rope_pos == 0u &&
      p.active_kv_start == 0u) {
    return;
  }
  const uint th = tg.y;
  const uint token = th / p.num_heads;
  if (token >= p.tokens || p.split_count == 0u) {
    return;
  }
  const ulong base = ulong(th) * ulong(p.split_count);
  float global_max = -INFINITY;
  for (uint s = 0u; s < p.split_count; ++s) {
    global_max = max(global_max, partial_max[base + s]);
  }
  float global_denom = 0.0f;
  for (uint s = 0u; s < p.split_count; ++s) {
    const float ls = partial_sum[base + s];
    const float ms = partial_max[base + s];
    if (ls > 0.0f && ms > -INFINITY) {
      global_denom += ls * exp(ms - global_max);
    }
  }
  const float inv_denom = (global_denom > 0.0f) ? (1.0f / global_denom) : 0.0f;
  device bfloat *out_row = latent_ctx + ulong(th) * p.kv_lora_rank;
  for (uint c = lane; c < p.kv_lora_rank; c += 32u) {
    float acc = 0.0f;
    for (uint s = 0u; s < p.split_count; ++s) {
      const float ls = partial_sum[base + s];
      const float ms = partial_max[base + s];
      if (ls > 0.0f && ms > -INFINITY) {
        acc = fma(exp(ms - global_max),
                  partial_output_f32[(base + s) * ulong(p.kv_lora_rank) + c],
                  acc);
      }
    }
    out_row[c] = bfloat(acc * inv_denom);
  }
}
