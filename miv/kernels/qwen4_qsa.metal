#include <metal_simdgroup_matrix>

// The index bank uses logical token positions; the main KV bank uses physical
// pages.
struct QsaParams {
  uint rows, start, nh, d, ratio, topk, max_blocks, rotary;
  float eps, theta;
};

struct QsaParamsDelta {
  QsaParams base;
  int rope_delta;
};

constant constexpr uint kQsaIndexRawRingTokens = 64u;
constant constexpr uint kQsaIndexRawRingMask = kQsaIndexRawRingTokens - 1u;

__attribute__((always_inline)) inline uint qsa_score_radix_key(uint u) {
  return ((u & 0x80000000u) != 0u && (u & 0x7FFFFFFFu) != 0u)
             ? 0u
             : (u | 0x80000000u);
}

// [MODEL:Qwen4-35B-A3B] Canonicalize IEEE-754 -0.0f (0x80000000u) to +0.0f (0u)
// before unsigned uint32 atomic radix selection and page-score max tracking.
__attribute__((always_inline)) inline uint qsa_nonneg_score_bits(float s) {
  return as_type<uint>(s) & 0x7FFFFFFFu;
}

kernel void qwen4_index_append(device const bfloat *qk, device bfloat *raw,
                               constant QsaParams &p,
                               uint i [[thread_position_in_grid]]) {
  uint t = i / p.d;
  const uint t_write_start =
      (p.rows > kQsaIndexRawRingTokens) ? (p.rows - kQsaIndexRawRingTokens)
                                        : 0u;
  if (t >= t_write_start && t < p.rows)
    raw[ulong((p.start + t) & kQsaIndexRawRingMask) * p.d + i % p.d] =
        qk[(ulong(t) * (p.nh + 1u) + p.nh) * p.d + i % p.d];
}

template <bool Pool>
inline float qsa_input(device const bfloat *src, ulong base, uint d,
                       const constant QsaParams &p) {
  if (!Pool)
    return float(src[base + d]);
  float sum = 0;
  const uint blk_pos = uint(base);
  for (uint k = 0; k < p.ratio; ++k)
    sum += float(src[ulong((blk_pos + k) & kQsaIndexRawRingMask) * p.d + d]);
  return float(bfloat(sum / float(p.ratio)));
}

inline float qwen4_inv_freq(float theta, uint j, uint half_dim) {
  return precise::divide(
      1.0f, precise::pow(theta, precise::divide(float(j), float(half_dim))));
}

__attribute__((always_inline)) inline bool qwen4_yarn_sincos(
    device const uchar *yarn_table, uint pos, uint j, uint rot_dim, float theta,
    thread float &cs, thread float &sn, thread float &mscale) {
  mscale = 1.0f;
  if (yarn_table != nullptr) {
    const RopeYarnGpuHeader hdr =
        *reinterpret_cast<device const RopeYarnGpuHeader *>(yarn_table);
    if (((hdr.flags & (kRopeYarnFlagActive | kRopeYarnFlagExact2Pi)) != 0u) &&
        j < hdr.half_rotary_dim) {
      device const RopeYarnFreqPair *entries =
          reinterpret_cast<device const RopeYarnFreqPair *>(yarn_table + 16ul);
      const RopeYarnFreqPair fp = entries[j];
      rope_exact_sincos_from_turns_hilo(pos, fp.freq_over_2pi_hi,
                                        fp.freq_over_2pi_lo, cs, sn);
      if ((hdr.flags & kRopeYarnFlagActive) != 0u && hdr.mscale > 0.0f &&
          isfinite(hdr.mscale)) {
        mscale = hdr.mscale;
      }
      return mscale != 1.0f;
    }
  }
  const float angle = float(pos) * qwen4_inv_freq(theta, j, rot_dim / 2u);
  cs = precise::cos(angle);
  sn = precise::sin(angle);
  return false;
}

__attribute__((always_inline)) inline uint qwen4_mrope_axis(uint j,
                                                            uint4 cfg) {
  if ((j % 3u) == 1u && j < cfg.z * 3u)
    return 1u;
  if ((j % 3u) == 2u && j < cfg.w * 3u)
    return 2u;
  return 0u;
}

__attribute__((always_inline)) inline bool qwen4_mrope_sincos(
    device const uchar *yarn_table, device const int *mrope_pos,
    uint4 mrope_cfg, uint tok_idx, uint j, uint rot_dim, float theta,
    thread float &cs, thread float &sn, thread float &mscale) {
  const uint safe_stride = max(1u, mrope_cfg.x);
  const uint clamped_tok = min(tok_idx, safe_stride - 1u);
  const uint axis = qwen4_mrope_axis(j, mrope_cfg);
  const uint pos =
      uint(max(0, mrope_pos[ulong(axis) * safe_stride + clamped_tok]));
  return qwen4_yarn_sincos(yarn_table, pos, j, rot_dim, theta, cs, sn, mscale);
}

template <bool Pool>
inline void qsa_norm_rope(device const bfloat *src, device const bfloat *w,
                          device bfloat *dst, device const uchar *yarn_table,
                          constant QsaParams &p, uint row, uint lane,
                          int rope_delta = 0) {
  uint t = Pool ? row : row / p.nh;
  if (t >= p.rows)
    return;
  uint pos = p.start + t;
  ulong base, dest;
  if (Pool) {
    if ((pos + 1u) % p.ratio)
      return;
    pos = pos + 1u - p.ratio;
    base = ulong(pos);
    dest = ulong(pos / p.ratio) * p.d;
  } else {
    base = (ulong(t) * (p.nh + 1u) + row % p.nh) * p.d;
    dest = ulong(row) * p.d;
  }
  float ss = 0;
  for (uint d = lane; d < p.d; d += 32) {
    float v = qsa_input<Pool>(src, base, d, p);
    ss = fma(v, v, ss);
  }
  float inv = precise::rsqrt(simd_sum(ss) / float(p.d) + p.eps);
  uint half_dim = p.rotary / 2;
  for (uint d = lane; d < p.d; d += 32) {
#pragma clang fp contract(off)
    const float w_scale = 1.f + float(w[d]);
    bfloat a_bf = bfloat(w_scale * (qsa_input<Pool>(src, base, d, p) * inv));
    if (d < p.rotary) {
      uint j = d % half_dim, k = d < half_dim ? d + half_dim : d - half_dim;
      const float wk_scale = 1.f + float(w[k]);
      bfloat b_bf = bfloat(wk_scale * (qsa_input<Pool>(src, base, k, p) * inv));
      float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
      const uint rpos = uint(max(0, int(pos) + rope_delta));
      if (qwen4_yarn_sincos(yarn_table, rpos, j, p.rotary, p.theta, cs, sn,
                            mscale)) {
        const bfloat c_bf = bfloat(cs * mscale);
        const bfloat s_bf = bfloat(sn * mscale);
        dst[dest + d] = a_bf * c_bf + (d < half_dim ? -b_bf : b_bf) * s_bf;
      } else {
        float a = float(a_bf), b = float(b_bf);
        dst[dest + d] = bfloat(a * cs + (d < half_dim ? -b : b) * sn);
      }
    } else {
      dst[dest + d] = a_bf;
    }
  }
}

// Race-free fused index_append + index_pool for arbitrary T >= 1:
// Writes current token's raw key, and whenever (cur_pos + 1) % ratio == 0,
// pools [blk_pos .. blk_pos + ratio - 1] reading committed prior tokens from
// `raw` (pos < p.start) and current-step tokens from read-only `qk` (pos >= p.start).
inline float qsa_fused_pool_val(device const bfloat *qk,
                                device const bfloat *raw, uint blk_pos,
                                uint dim, constant QsaParams &p) {
  float sum = 0.0f;
  for (uint k = 0u; k < p.ratio; ++k) {
    const uint pk = blk_pos + k;
    const bfloat v =
        (pk >= p.start)
            ? qk[(ulong(pk - p.start) * (p.nh + 1u) + p.nh) * p.d + dim]
            : raw[ulong(pk & kQsaIndexRawRingMask) * p.d + dim];
    sum += float(v);
  }
  return float(bfloat(sum / float(p.ratio)));
}

template <bool UseYarn>
inline void qsa_append_pool_row(device const bfloat *qk,
                                device const bfloat *kw, device bfloat *raw,
                                device bfloat *pooled,
                                device const uchar *yarn_table,
                                constant QsaParams &p, uint t, uint lane,
                                int rope_delta = 0) {
  if (t >= p.rows)
    return;
  const uint cur_pos = p.start + t;
  const uint t_write_start =
      (p.rows > kQsaIndexRawRingTokens) ? (p.rows - kQsaIndexRawRingTokens)
                                        : 0u;
  const uint rem = p.start % p.ratio;
  const uint blk0 = p.start - rem;
  const uint t_pool0 = p.ratio - 1u - rem;
  const bool has_blk0_pool = (rem != 0u) && (t_pool0 < p.rows);
  const bool aliases_blk0 =
      has_blk0_pool && (((cur_pos - blk0) & kQsaIndexRawRingMask) < rem);
  if (t >= t_write_start && !aliases_blk0) {
    const ulong qk_k_base = (ulong(t) * (p.nh + 1u) + p.nh) * p.d;
    const ulong raw_cur_base = ulong(cur_pos & kQsaIndexRawRingMask) * p.d;
    for (uint d = lane; d < p.d; d += 32u) {
      raw[raw_cur_base + d] = qk[qk_k_base + d];
    }
  }
  if (((cur_pos + 1u) % p.ratio) != 0u)
    return;
  const uint blk_pos = cur_pos + 1u - p.ratio;
  const ulong dest = ulong(blk_pos / p.ratio) * p.d;
  float ss = 0.0f;
  for (uint d = lane; d < p.d; d += 32u) {
    const float v = qsa_fused_pool_val(qk, raw, blk_pos, d, p);
    ss = fma(v, v, ss);
  }
  const float inv = precise::rsqrt(simd_sum(ss) / float(p.d) + p.eps);
  const uint half_dim = p.rotary / 2u;
  for (uint d = lane; d < p.d; d += 32u) {
#pragma clang fp contract(off)
    const float w_scale = 1.0f + float(kw[d]);
    const bfloat a_bf =
        bfloat(w_scale * (qsa_fused_pool_val(qk, raw, blk_pos, d, p) * inv));
    if (d < p.rotary) {
      const uint j = d % half_dim;
      const uint k = d < half_dim ? d + half_dim : d - half_dim;
      const float wk_scale = 1.0f + float(kw[k]);
      const bfloat b_bf =
          bfloat(wk_scale * (qsa_fused_pool_val(qk, raw, blk_pos, k, p) * inv));
      float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
      const uint rpos = uint(max(0, int(blk_pos) + rope_delta));
      if (qwen4_yarn_sincos(UseYarn ? yarn_table : nullptr, rpos, j,
                            p.rotary, p.theta, cs, sn, mscale)) {
        const bfloat c_bf = bfloat(cs * mscale);
        const bfloat s_bf = bfloat(sn * mscale);
        pooled[dest + d] = a_bf * c_bf + (d < half_dim ? -b_bf : b_bf) * s_bf;
      } else {
        const float a = float(a_bf), b = float(b_bf);
        pooled[dest + d] = bfloat(a * cs + (d < half_dim ? -b : b) * sn);
      }
    } else {
      pooled[dest + d] = a_bf;
    }
  }
  if (has_blk0_pool && t == t_pool0) {
    for (uint r = 0u; r < rem; ++r) {
      const uint first_t = (kQsaIndexRawRingTokens - rem) + r;
      if (first_t < p.rows) {
        const uint last_k =
            (p.rows - 1u - first_t) / kQsaIndexRawRingTokens;
        const uint t_alias = first_t + last_k * kQsaIndexRawRingTokens;
        if (t_alias >= t_write_start) {
          const ulong qk_alias_base =
              (ulong(t_alias) * (p.nh + 1u) + p.nh) * p.d;
          const ulong raw_alias_base =
              ulong((p.start + t_alias) & kQsaIndexRawRingMask) * p.d;
          for (uint d = lane; d < p.d; d += 32u) {
            raw[raw_alias_base + d] = qk[qk_alias_base + d];
          }
        }
      }
    }
  }
}

// Compute a single pooled compressed block [blk_pos .. blk_pos + ratio - 1]
// bit-exactly into TG SRAM (`dst[0..d-1]`) reading only committed `raw`
// (`pk < p.start`) and read-only `qk` (`pk >= p.start`), enabling zero-spin,
// race-free 1-dispatch multi-token indexing across T = 2..8.
template <bool UseYarn>
inline void qsa_pool_block_to_tg(device const bfloat *qk,
                                 device const bfloat *kw,
                                 device const bfloat *raw,
                                 threadgroup bfloat *dst,
                                 device const uchar *yarn_table,
                                 constant QsaParams &p, uint blk_pos,
                                 uint lane, int rope_delta = 0) {
  float ss = 0.0f;
  for (uint d = lane; d < p.d; d += 32u) {
    const float v = qsa_fused_pool_val(qk, raw, blk_pos, d, p);
    ss = fma(v, v, ss);
  }
  const float inv = precise::rsqrt(simd_sum(ss) / float(p.d) + p.eps);
  const uint half_dim = p.rotary / 2u;
  for (uint d = lane; d < p.d; d += 32u) {
#pragma clang fp contract(off)
    const float w_scale = 1.0f + float(kw[d]);
    const bfloat a_bf =
        bfloat(w_scale * (qsa_fused_pool_val(qk, raw, blk_pos, d, p) * inv));
    if (d < p.rotary) {
      const uint j = d % half_dim;
      const uint k = d < half_dim ? d + half_dim : d - half_dim;
      const float wk_scale = 1.0f + float(kw[k]);
      const bfloat b_bf =
          bfloat(wk_scale * (qsa_fused_pool_val(qk, raw, blk_pos, k, p) * inv));
      float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
      const uint rpos = uint(max(0, int(blk_pos) + rope_delta));
      if (qwen4_yarn_sincos(UseYarn ? yarn_table : nullptr, rpos, j,
                            p.rotary, p.theta, cs, sn, mscale)) {
        const bfloat c_bf = bfloat(cs * mscale);
        const bfloat s_bf = bfloat(sn * mscale);
        dst[d] = a_bf * c_bf + (d < half_dim ? -b_bf : b_bf) * s_bf;
      } else {
        const float a = float(a_bf), b = float(b_bf);
        dst[d] = bfloat(a * cs + (d < half_dim ? -b : b) * sn);
      }
    } else {
      dst[d] = a_bf;
    }
  }
}

kernel void qwen4_index_query(device const bfloat *qk,
                              device const bfloat *weight, device bfloat *query,
                              constant QsaParams &p,
                              uint lane [[thread_index_in_simdgroup]],
                              uint3 g [[threadgroup_position_in_grid]]) {
  qsa_norm_rope<false>(qk, weight, query, nullptr, p, g.y, lane);
}
kernel void qwen4_index_query_yarn(device const bfloat *qk,
                                   device const bfloat *weight,
                                   device bfloat *query,
                                   device const uchar *yarn_table,
                                   constant QsaParams &p,
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint3 g [[threadgroup_position_in_grid]]) {
  qsa_norm_rope<false>(qk, weight, query, yarn_table, p, g.y, lane);
}
kernel void qwen4_index_pool(device const bfloat *raw,
                             device const bfloat *weight, device bfloat *pooled,
                             constant QsaParams &p,
                             uint lane [[thread_index_in_simdgroup]],
                             uint3 g [[threadgroup_position_in_grid]]) {
  qsa_norm_rope<true>(raw, weight, pooled, nullptr, p, g.y, lane);
}
kernel void qwen4_index_pool_yarn(device const bfloat *raw,
                                  device const bfloat *weight,
                                  device bfloat *pooled,
                                  device const uchar *yarn_table,
                                  constant QsaParams &p,
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint3 g [[threadgroup_position_in_grid]]) {
  qsa_norm_rope<true>(raw, weight, pooled, yarn_table, p, g.y, lane);
}

// Fused append + pool for short-context (end_pos <= budget): 1 dispatch instead
// of 5, keeping index_raw and index_pooled exact for when pos later crosses budget.
[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_append_pool(device const bfloat *qk,
                                    device const bfloat *k_weight,
                                    device bfloat *raw, device bfloat *pooled,
                                    constant QsaParams &p,
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_append_pool_row<false>(qk, k_weight, raw, pooled, nullptr, p, g.y, lane);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_append_pool_yarn(
    device const bfloat *qk, device const bfloat *k_weight, device bfloat *raw,
    device bfloat *pooled, device const uchar *yarn_table,
    constant QsaParams &p, uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_append_pool_row<true>(qk, k_weight, raw, pooled, yarn_table, p, g.y,
                            lane);
}

// Fused append + query + pool (replaces 3 serial dispatches with 1).
// Launch: grid = {32, t * (nh + 1)}, tptg = {32}.
[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep(device const bfloat *qk,
                             device const bfloat *q_weight,
                             device const bfloat *k_weight, device bfloat *raw,
                             device bfloat *pooled, device bfloat *query,
                             constant QsaParams &p,
                             uint lane [[thread_index_in_simdgroup]],
                             uint3 g [[threadgroup_position_in_grid]]) {
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) <= p.topk)
      return;
    qsa_norm_rope<false>(qk, q_weight, query, nullptr, p, t * p.nh + local,
                         lane);
  } else {
    qsa_append_pool_row<false>(qk, k_weight, raw, pooled, nullptr, p, t, lane);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, device const uchar *yarn_table, constant QsaParams &p,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) <= p.topk)
      return;
    qsa_norm_rope<false>(qk, q_weight, query, yarn_table, p, t * p.nh + local,
                         lane);
  } else {
    qsa_append_pool_row<true>(qk, k_weight, raw, pooled, yarn_table, p, t,
                              lane);
  }
}

template <bool UseYarn>
inline void qwen4_index_commit_tree_impl(
    device const bfloat *tree_k, device const bfloat *kw, device bfloat *raw,
    device bfloat *pooled, device const uint *accepted_path_slots,
    device const uchar *yarn_table, constant QsaParams &p, uint slot_offset,
    uint lane, uint sg) {
  const uint count = min(p.rows, 16u);
  if (count == 0u)
    return;
  for (uint s = sg; s < count; s += 8u) {
    const uint src_row = accepted_path_slots[slot_offset + s];
    const ulong dst_base = ulong((p.start + s) & kQsaIndexRawRingMask) * p.d;
    const ulong src_base = ulong(src_row) * p.d;
    for (uint d = lane; d < p.d; d += 32u) {
      raw[dst_base + d] = tree_k[src_base + d];
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  const uint half_dim = p.rotary / 2u;
  for (uint s = sg; s < count; s += 8u) {
    const uint cur_pos = p.start + s;
    if (((cur_pos + 1u) % p.ratio) != 0u)
      continue;
    const uint blk_pos = cur_pos + 1u - p.ratio;
    const ulong dest = ulong(blk_pos / p.ratio) * p.d;
    float ss = 0.0f;
    for (uint d = lane; d < p.d; d += 32u) {
      float sum = 0.0f;
      for (uint k = 0u; k < p.ratio; ++k)
        sum += float(raw[ulong((blk_pos + k) & kQsaIndexRawRingMask) * p.d + d]);
      const float v = float(bfloat(sum / float(p.ratio)));
      ss = fma(v, v, ss);
    }
    const float inv = precise::rsqrt(simd_sum(ss) / float(p.d) + p.eps);
    for (uint d = lane; d < p.d; d += 32u) {
#pragma clang fp contract(off)
      float sum_a = 0.0f;
      for (uint k = 0u; k < p.ratio; ++k)
        sum_a += float(raw[ulong((blk_pos + k) & kQsaIndexRawRingMask) * p.d + d]);
      const float va = float(bfloat(sum_a / float(p.ratio)));
      const bfloat a_bf = bfloat((1.0f + float(kw[d])) * (va * inv));
      if (d < p.rotary) {
        const uint j = d % half_dim;
        const uint kc = d < half_dim ? d + half_dim : d - half_dim;
        float sum_b = 0.0f;
        for (uint k = 0u; k < p.ratio; ++k)
          sum_b +=
              float(raw[ulong((blk_pos + k) & kQsaIndexRawRingMask) * p.d + kc]);
        const float vb = float(bfloat(sum_b / float(p.ratio)));
        const bfloat b_bf = bfloat((1.0f + float(kw[kc])) * (vb * inv));
        float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
        if (qwen4_yarn_sincos(UseYarn ? yarn_table : nullptr, blk_pos, j,
                              p.rotary, p.theta, cs, sn, mscale)) {
          const bfloat c_bf = bfloat(cs * mscale);
          const bfloat s_bf = bfloat(sn * mscale);
          pooled[dest + d] =
              a_bf * c_bf + (d < half_dim ? -b_bf : b_bf) * s_bf;
        } else {
          const float a = float(a_bf), b = float(b_bf);
          pooled[dest + d] = bfloat(a * cs + (d < half_dim ? -b : b) * sn);
        }
      } else {
        pooled[dest + d] = a_bf;
      }
    }
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_tree_prep(
    device const bfloat *qk [[buffer(0)]],
    device bfloat *tree_k [[buffer(1)]],
    constant QsaParams &p [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  if (t >= p.rows)
    return;
  const ulong src = (ulong(t) * (p.nh + 1u) + p.nh) * p.d;
  const ulong dst = ulong(t) * p.d;
  for (uint d = lane; d < p.d; d += 32u) {
    tree_k[dst + d] = qk[src + d];
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_commit_tree(
    device const bfloat *tree_k [[buffer(0)]],
    device const bfloat *k_weight [[buffer(1)]],
    device bfloat *raw [[buffer(2)]],
    device bfloat *pooled [[buffer(3)]],
    device const uint *accepted_path_slots [[buffer(4)]],
    constant QsaParams &p [[buffer(5)]],
    constant uint &slot_offset [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_index_commit_tree_impl<false>(tree_k, k_weight, raw, pooled,
                                      accepted_path_slots, nullptr, p,
                                      slot_offset, lane, sg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_commit_tree_yarn(
    device const bfloat *tree_k [[buffer(0)]],
    device const bfloat *k_weight [[buffer(1)]],
    device bfloat *raw [[buffer(2)]],
    device bfloat *pooled [[buffer(3)]],
    device const uint *accepted_path_slots [[buffer(4)]],
    device const uchar *yarn_table [[buffer(5)]],
    constant QsaParams &p [[buffer(6)]],
    constant uint &slot_offset [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_index_commit_tree_impl<true>(tree_k, k_weight, raw, pooled,
                                     accepted_path_slots, yarn_table, p,
                                     slot_offset, lane, sg);
}

// Multi-TG parallel indexer scoring: supports grid.x = score_tgs * 256 (and
// remains 100% backwards-compatible with single-TG grid.x = 256).
// Fast register-resident vectorized bfloat4 path for nh==4, d==128 reads each
// pooled key ONCE across all 4 heads with ZERO threadgroup barriers.
kernel void qwen4_index_scores(
    device const bfloat *query, device const bfloat *pooled,
    device float *scores, constant QsaParams &p,
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  const uint t = g.y;
  const uint count = (p.start + t + 1u) / p.ratio;
  if (t >= p.rows || count <= p.topk)
    return;
  const uint num_sg = max(1u, tg_size.x >> 5u);
  const uint stride_b = tgs.x * num_sg;
  if (g.x * num_sg >= count)
    return;
  const uint start_b = g.x * num_sg + sg;
  const float div = precise::sqrt(float(p.d));

  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;

  if (p.nh == 4u && p.d == 128u) {
    if (start_b >= count)
      return;
    device const bfloat *q_row = query + ulong(t) * 512ul;
    const float4 q0 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 0u)[lane]);
    const float4 q1 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 128u)[lane]);
    const float4 q2 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 256u)[lane]);
    const float4 q3 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 384u)[lane]);
    device float *out_row = scores + ulong(t) * max_blocks_clean;
    for (uint b = start_b; b < count; b += stride_b) {
      const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
          pooled + ulong(b) * 128ul)[lane]);
      const float4 d0 = q0 * pv;
      const float4 d1 = q1 * pv;
      const float4 d2 = q2 * pv;
      const float4 d3 = q3 * pv;
      float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
      sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
      sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
      sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
      if (lane == 0u)
        out_row[b] = precise::divide(sum, div);
    }
    return;
  }

  const uint tid = sg * 32u + lane;
  const uint q_elems = p.nh * p.d;
  threadgroup bfloat q_sh[2048];
  if (q_elems <= 2048u) {
    device const bfloat *q_row = query + ulong(t) * q_elems;
    for (uint i = tid; i < q_elems; i += tg_size.x)
      q_sh[i] = q_row[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = start_b; b < count; b += stride_b) {
      float sum = 0.0f;
      for (uint h = 0u; h < p.nh; ++h) {
        float dot = 0.0f;
        for (uint j = lane; j < p.d; j += 32u)
          dot = fma(float(q_sh[h * p.d + j]),
                    float(pooled[ulong(b) * p.d + j]), dot);
        sum += max(simd_sum(dot), 0.0f);
      }
      if (lane == 0u)
        scores[ulong(t) * max_blocks_clean + b] = precise::divide(sum, div);
    }
    return;
  }
  for (uint b = start_b; b < count; b += stride_b) {
    float sum = 0.0f;
    for (uint h = 0u; h < p.nh; ++h) {
      float dot = 0.0f;
      for (uint j = lane; j < p.d; j += 32u)
        dot = fma(float(query[(ulong(t) * p.nh + h) * p.d + j]),
                  float(pooled[ulong(b) * p.d + j]), dot);
      sum += max(simd_sum(dot), 0.0f);
    }
    if (lane == 0u)
      scores[ulong(t) * max_blocks_clean + b] = precise::divide(sum, div);
  }
}

// Four most-significant-byte passes on the nonnegative score, then parallel
// 256-thread vectorized (4 blocks/thread = 1024 blocks/chunk) packed prefix-sum
// compaction producing exact ascending block IDs with descending block-ID tie
// breaking (bit-identical to reference radix).
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select(device const float *scores,
                               device uint *selected, constant QsaParams &p,
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  const uint count = (p.start + t + 1u) / p.ratio;
  if (t >= p.rows || count <= p.topk)
    return;

  // Pass 0 uses 4-bank histogram (4 KiB) to cut MSB atomic contention 4x;
  // Passes 1..3 use single bank 0 (minimal contention, 4x faster zeroing).
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint prefix, remaining, total_eq;
  if (tid == 0u) {
    prefix = 0u;
    remaining = p.topk;
    total_eq = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float *row = scores + ulong(t) * (p.max_blocks & 0x7FFFFFFFu);
  device const uint *row_u = reinterpret_cast<device const uint *>(row);
  device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row);
  const bool aligned16 = ((reinterpret_cast<ulong>(row_u) & 15ul) == 0ul);
  const uint count4 = count >> 2u;
  const uint bank = sg & 3u;

  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint shift = 24u - pass * 8u;
    const uint prev = prefix;
    if (pass == 0u) {
      atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
      atomic_store_explicit(&hist_banks[1][tid], 0u, memory_order_relaxed);
      atomic_store_explicit(&hist_banks[2][tid], 0u, memory_order_relaxed);
      atomic_store_explicit(&hist_banks[3][tid], 0u, memory_order_relaxed);
    } else {
      atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pass == 0u) {
      for (uint b4 = tid; b4 < count4; b4 += 256u) {
        const uint b0 = b4 << 2u;
        const uint4 raw4 = aligned16
                               ? row_u4[b4]
                               : uint4(row_u[b0 + 0u], row_u[b0 + 1u],
                                       row_u[b0 + 2u], row_u[b0 + 3u]);
        const uint4 kv(qsa_score_radix_key(raw4.x), qsa_score_radix_key(raw4.y),
                       qsa_score_radix_key(raw4.z),
                       qsa_score_radix_key(raw4.w));
        atomic_fetch_add_explicit(&hist_banks[bank][(kv.x >> 24u) & 255u], 1u,
                                  memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_banks[bank][(kv.y >> 24u) & 255u], 1u,
                                  memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_banks[bank][(kv.z >> 24u) & 255u], 1u,
                                  memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_banks[bank][(kv.w >> 24u) & 255u], 1u,
                                  memory_order_relaxed);
      }
      const uint tail_b = (count4 << 2u) + tid;
      if (tail_b < count) {
        atomic_fetch_add_explicit(
            &hist_banks[bank][(qsa_score_radix_key(row_u[tail_b]) >> 24u) &
                              255u],
            1u, memory_order_relaxed);
      }
    } else {
      const uint prev_shift = shift + 8u;
      for (uint b4 = tid; b4 < count4; b4 += 256u) {
        const uint b0 = b4 << 2u;
        const uint4 raw4 = aligned16
                               ? row_u4[b4]
                               : uint4(row_u[b0 + 0u], row_u[b0 + 1u],
                                       row_u[b0 + 2u], row_u[b0 + 3u]);
        const uint4 kv(qsa_score_radix_key(raw4.x), qsa_score_radix_key(raw4.y),
                       qsa_score_radix_key(raw4.z),
                       qsa_score_radix_key(raw4.w));
        if ((kv.x >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(kv.x >> shift) & 255u], 1u,
                                    memory_order_relaxed);
        if ((kv.y >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(kv.y >> shift) & 255u], 1u,
                                    memory_order_relaxed);
        if ((kv.z >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(kv.z >> shift) & 255u], 1u,
                                    memory_order_relaxed);
        if ((kv.w >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(kv.w >> shift) & 255u], 1u,
                                    memory_order_relaxed);
      }
      const uint tail_b = (count4 << 2u) + tid;
      if (tail_b < count) {
        const uint key = qsa_score_radix_key(row_u[tail_b]);
        if ((key >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(key >> shift) & 255u], 1u,
                                    memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread descending-digit prefix scan: tid 0 -> digit 255.
    const uint rem = remaining;
    const uint digit = 255u - tid;
    const uint c =
        (pass == 0u)
            ? (atomic_load_explicit(&hist_banks[0][digit],
                                    memory_order_relaxed) +
               atomic_load_explicit(&hist_banks[1][digit],
                                    memory_order_relaxed) +
               atomic_load_explicit(&hist_banks[2][digit],
                                    memory_order_relaxed) +
               atomic_load_explicit(&hist_banks[3][digit],
                                    memory_order_relaxed))
            : atomic_load_explicit(&hist_banks[0][digit], memory_order_relaxed);
    const uint sg_incl = simd_prefix_inclusive_sum(c);
    if (lane == 31u)
      sg_totals[0][sg] = sg_incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const uint sv = (lane < 8u) ? sg_totals[0][lane] : 0u;
      const uint so = simd_prefix_exclusive_sum(sv);
      if (lane < 8u)
        sg_offsets[0][lane] = so;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint incl = sg_offsets[0][sg] + sg_incl;
    const uint excl = incl - c;
    if (excl < rem && rem <= incl) {
      prefix = (prev << 8u) | digit;
      remaining = rem - excl;
      if (pass == 3u)
        total_eq = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Parallel 256-thread vectorized compaction (4 blocks/thread = 1024 blocks/chunk)
  // using ping-pong TG scratch -> only 2 barriers per 1024 blocks!
  const uint thr_key = prefix;
  const uint eq_skip = (total_eq > remaining) ? (total_eq - remaining) : 0u;
  device uint *sel_out = selected + ulong(t) * p.topk;
  uint out_cursor = 0u;
  uint eq_seen = 0u;
  uint ping = 0u;

  for (uint base = 0u; base < count; base += 1024u) {
    const uint b0 = base + tid * 4u;
    uint4 kv(0u);
    if (b0 + 4u <= count) {
      const uint4 raw4 = aligned16
                             ? row_u4[b0 >> 2u]
                             : uint4(row_u[b0 + 0u], row_u[b0 + 1u],
                                     row_u[b0 + 2u], row_u[b0 + 3u]);
      kv = uint4(qsa_score_radix_key(raw4.x), qsa_score_radix_key(raw4.y),
                 qsa_score_radix_key(raw4.z), qsa_score_radix_key(raw4.w));
    } else {
      if (b0 + 0u < count) kv.x = qsa_score_radix_key(row_u[b0 + 0u]);
      if (b0 + 1u < count) kv.y = qsa_score_radix_key(row_u[b0 + 1u]);
      if (b0 + 2u < count) kv.z = qsa_score_radix_key(row_u[b0 + 2u]);
      if (b0 + 3u < count) kv.w = qsa_score_radix_key(row_u[b0 + 3u]);
    }
    const bool v0 = (b0 + 0u < count), v1 = (b0 + 1u < count);
    const bool v2 = (b0 + 2u < count), v3 = (b0 + 3u < count);
    const bool gt0 = v0 && (kv.x > thr_key), eq0 = v0 && (kv.x == thr_key);
    const bool gt1 = v1 && (kv.y > thr_key), eq1 = v1 && (kv.y == thr_key);
    const bool gt2 = v2 && (kv.z > thr_key), eq2 = v2 && (kv.z == thr_key);
    const bool gt3 = v3 && (kv.w > thr_key), eq3 = v3 && (kv.w == thr_key);

    const uint t_gt = uint(gt0) + uint(gt1) + uint(gt2) + uint(gt3);
    const uint t_eq = uint(eq0) + uint(eq1) + uint(eq2) + uint(eq3);
    const uint packed = (t_gt << 16u) | t_eq;

    const uint sg_incl = simd_prefix_inclusive_sum(packed);
    if (lane == 31u)
      sg_totals[ping][sg] = sg_incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const uint sv = (lane < 8u) ? sg_totals[ping][lane] : 0u;
      const uint so = simd_prefix_exclusive_sum(sv);
      if (lane < 8u)
        sg_offsets[ping][lane] = so;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tot_packed = sg_offsets[ping][7] + sg_totals[ping][7];
    const uint chunk_gt = tot_packed >> 16u;
    const uint chunk_eq = tot_packed & 0xFFFFu;
    const uint eq_floor = max(eq_seen, eq_skip);
    const uint chunk_eq_end = eq_seen + chunk_eq;
    const uint chunk_eq_kept =
        (chunk_eq_end > eq_floor) ? (chunk_eq_end - eq_floor) : 0u;

    if (chunk_gt != 0u || chunk_eq_kept != 0u) {
      const uint excl_packed = sg_offsets[ping][sg] + (sg_incl - packed);
      uint gt_run = excl_packed >> 16u;
      uint eq_rank = eq_seen + (excl_packed & 0xFFFFu);
      if (gt0 || (eq0 && eq_rank >= eq_skip)) {
        const uint keq = (eq_rank > eq_floor) ? (eq_rank - eq_floor) : 0u;
        sel_out[out_cursor + gt_run + keq] = b0 + 0u;
      }
      gt_run += uint(gt0);
      eq_rank += uint(eq0);
      if (gt1 || (eq1 && eq_rank >= eq_skip)) {
        const uint keq = (eq_rank > eq_floor) ? (eq_rank - eq_floor) : 0u;
        sel_out[out_cursor + gt_run + keq] = b0 + 1u;
      }
      gt_run += uint(gt1);
      eq_rank += uint(eq1);
      if (gt2 || (eq2 && eq_rank >= eq_skip)) {
        const uint keq = (eq_rank > eq_floor) ? (eq_rank - eq_floor) : 0u;
        sel_out[out_cursor + gt_run + keq] = b0 + 2u;
      }
      gt_run += uint(gt2);
      eq_rank += uint(eq2);
      if (gt3 || (eq3 && eq_rank >= eq_skip)) {
        const uint keq = (eq_rank > eq_floor) ? (eq_rank - eq_floor) : 0u;
        sel_out[out_cursor + gt_run + keq] = b0 + 3u;
      }
      out_cursor += chunk_gt + chunk_eq_kept;
    }
    eq_seen = chunk_eq_end;
    ping ^= 1u;
  }
}

// kv_mode: 0 = BF16, 1 = Affine4 head-major (legacy), 2 = Affine4 planar (NAX).
inline float qsa_kv(device const uchar *cache, uint page, uint within,
                    uint head, uint d, constant QfPagedAttentionParams &p,
                    uint kv_mode) {
  if (kv_mode == 0u)
    return float(reinterpret_cast<device const bfloat *>(
        cache)[((ulong(page) * p.page_tokens + within) * p.key_value_heads +
                head) *
                   p.head_dim +
               d]);
  const uint gs = min(128u, p.head_dim), group = d / gs, within_group = d % gs;
  const ulong codes = ulong(p.page_tokens) * p.head_dim / 2ul;
  const ulong head_bytes = codes + ulong(p.page_tokens) * 16ul + 32ul;
  const ulong page_bytes = ulong(p.key_value_heads) * head_bytes;
  device const uchar *page_ptr = cache + ulong(page) * page_bytes;
  device const uchar *code_base;
  device const QfAffine4VecMeta *meta_base;
  if (kv_mode == 2u) {
    code_base = page_ptr + ulong(head) * codes;
    meta_base = reinterpret_cast<device const QfAffine4VecMeta *>(
                    page_ptr + ulong(p.key_value_heads) * codes) +
                ulong(head) * p.page_tokens;
  } else {
    code_base = page_ptr + ulong(head) * head_bytes;
    meta_base = reinterpret_cast<device const QfAffine4VecMeta *>(code_base +
                                                                  codes);
  }
  const QfAffine4VecMeta meta = meta_base[within];
  const uint nib =
      (uint(code_base[(ulong(group) * p.page_tokens + within) * (gs / 2u) +
                      within_group / 2u]) >>
       ((within_group & 1u) * 4u)) &
      15u;
  return fma(float(meta.scale[group]), float(nib), float(meta.zero[group]));
}

// Backwards-compatible general fallback for arbitrary head_dim (e.g. hd=64 in
// test fixtures and qwen4_primitives.mm <= 4 KiB TG SRAM contract).
kernel void qwen4_sparse_attention(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant uint3 &qsa, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint gqa = p.query_heads / p.key_value_heads;
  const uint hptg = min(8u, max(1u, gqa));
  const uint tgs_per_kv = (gqa + hptg - 1u) / hptg;
  const uint tgs_per_tok = p.key_value_heads * tgs_per_kv;
  const uint t = g.y / tgs_per_tok;
  if (t >= p.tokens)
    return;
  const uint rem = g.y - t * tgs_per_tok;
  const uint kvh = rem / tgs_per_kv;
  const uint sub = rem - kvh * tgs_per_kv;
  const uint head_base = kvh * gqa + sub * hptg;
  const uint active_heads = min(hptg, (kvh + 1u) * gqa - head_base);
  const uint head = head_base + sg;
  const bool head_valid = (sg < active_heads);
  const uint tid = sg * 32u + lane;
  const uint tg_threads = hptg * 32u;

  threadgroup float k_sh[256];
  threadgroup float v_sh[256];

  uint end = p.cache_start + t + 1, complete = end / qsa.x,
       used = min(complete, qsa.y) * qsa.x, tail = end % qsa.x;
  float qr[8] = {}, acc[8] = {};
  if (head_valid) {
    for (uint j = 0; j < 8; ++j) {
      uint d = lane + j * 32;
      qr[j] = d < p.head_dim ? float(q[ulong(t) * p.query_token_stride +
                                       head * p.query_head_stride + d])
                             : 0;
    }
  }
  float hi = -INFINITY, den = 0;
  for (uint i = 0; i < used + tail; ++i) {
    uint at =
        complete <= qsa.y
            ? i
            : (i >= used ? complete * qsa.x + i - used
                         : selected[ulong(t) * qsa.y + i / qsa.x] * qsa.x +
                               i % qsa.x);
    uint page = pages[at / p.page_tokens], within = at % p.page_tokens;
    const bool page_valid = (page != 0xFFFFFFFFu);
    if (page_valid) {
      for (uint d = tid; d < p.head_dim; d += tg_threads) {
        k_sh[d] = qsa_kv(kc, page, within, kvh, d, p, qsa.z);
        v_sh[d] = qsa_kv(vc, page, within, kvh, d, p, qsa.z);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (head_valid && page_valid) {
      float dot = 0;
      for (uint j = 0; j < 8; ++j) {
        uint d = lane + j * 32;
        if (d < p.head_dim)
          dot = fma(qr[j], k_sh[d], dot);
      }
      float score = simd_sum(dot) * rsqrt(float(p.head_dim)),
            m = max(hi, score), a = (hi == -INFINITY) ? 0.f : exp(hi - m),
            b = exp(score - m);
      den = fma(den, a, b);
      hi = m;
      for (uint j = 0; j < 8; ++j) {
        uint d = lane + j * 32;
        if (d < p.head_dim)
          acc[j] = fma(b, v_sh[d], acc[j] * a);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (head_valid) {
    const float inv_den = (den > 0.f) ? (1.f / den) : 0.f;
    for (uint j = 0; j < 8; ++j) {
      uint d = lane + j * 32;
      if (d < p.head_dim) {
        float sig =
            p.gate_token_stride
                ? 1.f / (1.f + exp(-float(gate[ulong(t) * p.gate_token_stride +
                                               ulong(head) * p.gate_head_stride +
                                               d])))
                : 1.f;
        out[(ulong(t) * p.query_heads + head) * p.head_dim + d] =
            bfloat(float(bfloat(acc[j] * inv_den)) * float(bfloat(sig)));
      }
    }
  }
}

kernel void qwen4_sparse_attention_tree(
    device const bfloat *q [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]], device const uchar *kc [[buffer(2)]],
    device const uchar *vc [[buffer(3)]], device bfloat *out [[buffer(4)]],
    device const uint *pages [[buffer(5)]],
    device const uint *selected [[buffer(6)]],
    device const SpecTreeRow *tree_rows [[buffer(7)]],
    constant QfPagedAttentionParams &p [[buffer(8)]],
    constant uint3 &qsa [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint gqa = p.query_heads / p.key_value_heads;
  const uint hptg = min(8u, max(1u, gqa));
  const uint tgs_per_kv = (gqa + hptg - 1u) / hptg;
  const uint tgs_per_tok = p.key_value_heads * tgs_per_kv;
  const uint t = g.y / tgs_per_tok;
  if (t >= p.tokens)
    return;
  const uint rem = g.y - t * tgs_per_tok;
  const uint kvh = rem / tgs_per_kv;
  const uint sub = rem - kvh * tgs_per_kv;
  const uint head_base = kvh * gqa + sub * hptg;
  const uint active_heads = min(hptg, (kvh + 1u) * gqa - head_base);
  const uint head = head_base + sg;
  const bool head_valid = (sg < active_heads);
  const uint tid = sg * 32u + lane;
  const uint tg_threads = hptg * 32u;

  threadgroup float k_sh[256];
  threadgroup float v_sh[256];
  threadgroup uchar depth_to_row[16];
  threadgroup uint tg_tree_depth;

  if (tid == 0u) {
    const uint d = min(uint(tree_rows[t].depth), 15u);
    uint cur = t;
    for (int dd = int(d); dd >= 0; --dd) {
      depth_to_row[dd] = uchar(cur);
      cur = uint(tree_rows[cur].parent);
    }
    tg_tree_depth = d;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint end = p.cache_start + tg_tree_depth + 1u;
  const uint complete = end / qsa.x;
  const uint used_blocks = min(complete, qsa.y);
  const uint full_toks = used_blocks * qsa.x;
  const uint tail = end % qsa.x;
  const uint total_valid = full_toks + tail;

  float qr[8] = {}, acc[8] = {};
  if (head_valid) {
    for (uint j = 0; j < 8; ++j) {
      uint d = lane + j * 32;
      qr[j] = d < p.head_dim ? float(q[ulong(t) * p.query_token_stride +
                                       head * p.query_head_stride + d])
                             : 0;
    }
  }
  float hi = -INFINITY, den = 0;
  for (uint i = 0; i < total_valid; ++i) {
    const uint logical_pos =
        (complete <= qsa.y)
            ? i
            : (i >= full_toks ? (complete * qsa.x + i - full_toks)
                              : (selected[ulong(t) * qsa.y + i / qsa.x] * qsa.x +
                                 (i % qsa.x)));
    const uint at =
        (logical_pos < p.cache_start)
            ? logical_pos
            : (p.cache_start + uint(depth_to_row[logical_pos - p.cache_start]));
    uint page = pages[at / p.page_tokens], within = at % p.page_tokens;
    const bool page_valid = (page != 0xFFFFFFFFu);
    if (page_valid) {
      for (uint d = tid; d < p.head_dim; d += tg_threads) {
        k_sh[d] = qsa_kv(kc, page, within, kvh, d, p, qsa.z);
        v_sh[d] = qsa_kv(vc, page, within, kvh, d, p, qsa.z);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (head_valid && page_valid) {
      float dot = 0;
      for (uint j = 0; j < 8; ++j) {
        uint d = lane + j * 32;
        if (d < p.head_dim)
          dot = fma(qr[j], k_sh[d], dot);
      }
      float score = simd_sum(dot) * rsqrt(float(p.head_dim)),
            m = max(hi, score), a = (hi == -INFINITY) ? 0.f : exp(hi - m),
            b = exp(score - m);
      den = fma(den, a, b);
      hi = m;
      for (uint j = 0; j < 8; ++j) {
        uint d = lane + j * 32;
        if (d < p.head_dim)
          acc[j] = fma(b, v_sh[d], acc[j] * a);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (head_valid) {
    const float inv_den = (den > 0.f) ? (1.f / den) : 0.f;
    for (uint j = 0; j < 8; ++j) {
      uint d = lane + j * 32;
      if (d < p.head_dim) {
        float sig =
            p.gate_token_stride
                ? 1.f / (1.f + exp(-float(gate[ulong(t) * p.gate_token_stride +
                                               ulong(head) * p.gate_head_stride +
                                               d])))
                : 1.f;
        out[(ulong(t) * p.query_heads + head) * p.head_dim + d] =
            bfloat(float(bfloat(acc[j] * inv_den)) * float(bfloat(sig)));
      }
    }
  }
}

// ============================================================================
// High-Occupancy Zero-Barrier Vectorized QSA Attention (head_dim == 256)
// - All 12 Q-heads per KV head run in ONE TG (4 SGs x 3 Q-heads/SG = 128 thr),
//   eliminating 2x redundant KV reads and using ZERO TG SRAM & ZERO barriers!
// - Splits <= 512 selected 4-token blocks across 16..64 splits (64..128 TGs on
//   80-core M5 Ultra) for decode/verify, or 1 TG per (token, kvh) for prefill.
// - Reads `selected[]` and `pages[]` ONCE per 4-token compressed block,
//   vectorized coalesced bfloat4 / affine4 ushort loads, 1 softmax rescale per
//   4-token block!
// ============================================================================
struct QsaSplitParams {
  uint ratio;
  uint topk;
  uint kv_mode; // 0 = BF16, 1 = Affine4 head-major, 2 = Affine4 planar
  uint split_count;
};

template <uint KV_MODE>
inline void qsa_page_ptrs_hd256(device const uchar *cache, uint phys, uint kvh,
                                uint kh, uint page_tokens,
                                thread device const uchar *&codes_out,
                                thread device const QfAffine4VecMeta *&meta_out) {
  if (KV_MODE == 0u) {
    codes_out = cache + ulong(phys) * ulong(page_tokens) * ulong(kh) * 512ul;
    meta_out = nullptr;
  } else {
    const ulong head_codes = ulong(page_tokens) * 128ul;
    const ulong head_bytes = head_codes + ulong(page_tokens) * 16ul + 32ul;
    const ulong page_bytes = ulong(kh) * head_bytes;
    device const uchar *page_ptr = cache + ulong(phys) * page_bytes;
    if (KV_MODE == 2u) {
      codes_out = page_ptr + ulong(kvh) * head_codes;
      meta_out = reinterpret_cast<device const QfAffine4VecMeta *>(
                     page_ptr + ulong(kh) * head_codes) +
                 ulong(kvh) * page_tokens;
    } else {
      codes_out = page_ptr + ulong(kvh) * head_bytes;
      meta_out = reinterpret_cast<device const QfAffine4VecMeta *>(codes_out +
                                                                  head_codes);
    }
  }
}

template <uint KV_MODE>
struct QsaVecOps {
  using QVec4 = half4;
  using KVVec4 = half4;

  __attribute__((always_inline)) static inline void load_q(
      device const bfloat4 *q4, uint lane, float scale, thread half4 &q0,
      thread half4 &q1) {
    q0 = half4(float4(q4[lane]) * scale);
    q1 = half4(float4(q4[32u + lane]) * scale);
  }

  __attribute__((always_inline)) static inline void zero_q(thread half4 &q0,
                                                           thread half4 &q1) {
    q0 = half4(0.0h);
    q1 = half4(0.0h);
  }

  __attribute__((always_inline)) static inline void load_kv(
      device const uchar *codes_base, device const QfAffine4VecMeta *meta_base,
      uint within, uint page_tokens, uint /*kvh*/, uint /*kh*/, uint lane,
      thread half4 &out0, thread half4 &out1) {
    const QfAffine4VecMeta m = meta_base[within];
    const ushort pk0 = reinterpret_cast<device const ushort *>(
        codes_base + ulong(within) * 64ul)[lane];
    const ushort pk1 = reinterpret_cast<device const ushort *>(
        codes_base + (ulong(page_tokens) + ulong(within)) * 64ul)[lane];
    // Apple GPU 2x-rate half4(ushort4) nibble unpack + half4 FMA dequant!
    const ushort4 u0 = ushort4(pk0 & 15u, (pk0 >> 4u) & 15u, (pk0 >> 8u) & 15u,
                               pk0 >> 12u);
    const ushort4 u1 = ushort4(pk1 & 15u, (pk1 >> 4u) & 15u, (pk1 >> 8u) & 15u,
                               pk1 >> 12u);
    out0 = fma(half4(u0), half4(m.scale[0]), half4(m.zero[0]));
    out1 = fma(half4(u1), half4(m.scale[1]), half4(m.zero[1]));
  }

  __attribute__((always_inline)) static inline float dot_qk(
      half4 q0, half4 q1, half4 k0, half4 k1, float /*scale*/) {
    const half4 dp = fma(q0, k0, q1 * k1);
    const float2 dp01 = float2(dp.xy) + float2(dp.zw);
    return simd_sum(dp01.x + dp01.y);
  }
};

template <>
struct QsaVecOps<0u> {
  using QVec4 = bfloat4;
  using KVVec4 = bfloat4;

  __attribute__((always_inline)) static inline void load_q(
      device const bfloat4 *q4, uint lane, float /*scale*/, thread bfloat4 &q0,
      thread bfloat4 &q1) {
    q0 = q4[lane];
    q1 = q4[32u + lane];
  }

  __attribute__((always_inline)) static inline void zero_q(thread bfloat4 &q0,
                                                           thread bfloat4 &q1) {
    q0 = bfloat4(bfloat(0.0f));
    q1 = bfloat4(bfloat(0.0f));
  }

  __attribute__((always_inline)) static inline void load_kv(
      device const uchar *codes_base,
      device const QfAffine4VecMeta * /*meta_base*/, uint within,
      uint /*page_tokens*/, uint kvh, uint kh, uint lane, thread bfloat4 &out0,
      thread bfloat4 &out1) {
    device const bfloat *bf_page =
        reinterpret_cast<device const bfloat *>(codes_base);
    device const bfloat4 *v4 = reinterpret_cast<device const bfloat4 *>(
        bf_page + (ulong(within) * kh + kvh) * 256ul);
    out0 = v4[lane];
    out1 = v4[32u + lane];
  }

  __attribute__((always_inline)) static inline float dot_qk(
      bfloat4 q0, bfloat4 q1, bfloat4 k0, bfloat4 k1, float scale) {
    const float4 dp = fma(float4(q0), float4(k0), float4(q1) * float4(k1));
    return simd_sum((dp.x + dp.y) + (dp.z + dp.w)) * scale;
  }
};

__attribute__((always_inline)) inline half4 qsa_pack_partial_half4(float4 v) {
  return half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
}

template <uint KV_MODE, bool SPLIT_MODE, bool FP32_PARTIAL = false>
inline void qsa_attention_hd256_core(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device float *partial_max,
    device float *partial_sum, device half *partial_output,
    device const uint *pages, device const uint *selected,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa, uint lane,
    uint sg, uint3 g) {
  using VecOps = QsaVecOps<KV_MODE>;
  using QVec4 = typename VecOps::QVec4;
  using KVVec4 = typename VecOps::KVVec4;

  const uint gqa = p.query_heads / p.key_value_heads;
  const uint tgs_per_kv = (gqa + 11u) / 12u;
  const uint tgs_per_tok = p.key_value_heads * tgs_per_kv;
  const uint t = g.y / tgs_per_tok;
  if (t >= p.tokens)
    return;
  const uint rem = g.y - t * tgs_per_tok;
  const uint kvh = rem / tgs_per_kv;
  const uint sub = rem - kvh * tgs_per_kv;
  const uint kv_head_end = (kvh + 1u) * gqa;
  const uint head0 = kvh * gqa + sub * 12u + sg * 3u;
  if (head0 >= kv_head_end)
    return;
  const uint active_h = min(3u, kv_head_end - head0);
  const uint split = SPLIT_MODE ? g.x : 0u;
  const uint split_count = SPLIT_MODE ? max(1u, qsa.split_count) : 1u;
  if (SPLIT_MODE && split >= split_count)
    return;

  const uint end = p.cache_start + t + 1u;
  const uint complete = end / qsa.ratio;
  const bool is_sparse = (complete > qsa.topk);
  const uint total_blocks = is_sparse ? qsa.topk : complete;
  const uint tail = end - complete * qsa.ratio;

  const uint b_start =
      SPLIT_MODE ? ((split * total_blocks) / split_count) : 0u;
  const uint b_end =
      SPLIT_MODE ? (((split + 1u) * total_blocks) / split_count) : total_blocks;
  const bool do_tail = (!SPLIT_MODE || split == 0u) && (tail > 0u);

  if (SPLIT_MODE && b_start >= b_end && !do_tail) {
    if (lane == 0u) {
      for (uint h = 0u; h < active_h; ++h) {
        const ulong rec =
            (ulong(t) * p.query_heads + (head0 + h)) * split_count + split;
        partial_max[rec] = -INFINITY;
        partial_sum[rec] = 0.0f;
      }
    }
    return;
  }

  constexpr float kInvSqrt256 = 0.0625f;

  // BF16 (`KV_MODE == 0`) keeps unrounded `bfloat4` Q + exact FP32 dot product;
  // Affine4 (`KV_MODE != 0`) keeps pre-scaled `half4` Q for 2x-rate FP16 FMA.
  QVec4 qh0[3], qh1[3];
  float4 acc0[3], acc1[3];
  float hi[3], den[3];
  for (uint h = 0u; h < 3u; ++h) {
    if (h < active_h) {
      device const bfloat *q_row = q + ulong(t) * p.query_token_stride +
                                   ulong(head0 + h) * p.query_head_stride;
      device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(q_row);
      VecOps::load_q(q4, lane, kInvSqrt256, qh0[h], qh1[h]);
    } else {
      VecOps::zero_q(qh0[h], qh1[h]);
    }
    acc0[h] = float4(0.0f);
    acc1[h] = float4(0.0f);
    hi[h] = -INFINITY;
    den[h] = 0.0f;
  }

  device const uint *sel_row =
      is_sparse ? (selected + ulong(t) * qsa.topk) : nullptr;

  if (qsa.ratio == 4u && (p.page_tokens & 3u) == 0u) {
    const uint blocks_per_page = p.page_tokens >> 2u;
    for (uint bi = b_start; bi < b_end; ++bi) {
      const uint blk = is_sparse ? sel_row[bi] : bi;
      const uint lpage = blk / blocks_per_page;
      const uint within0 = (blk - lpage * blocks_per_page) << 2u;
      const uint phys = pages[lpage];
      if (phys == 0xFFFFFFFFu)
        continue;

      device const uchar *k_codes = nullptr;
      device const QfAffine4VecMeta *k_meta = nullptr;
      qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, k_codes, k_meta);

      float sc[3][4];
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        KVVec4 k0, k1;
        VecOps::load_kv(k_codes, k_meta, within0 + k, p.page_tokens, kvh,
                        p.key_value_heads, lane, k0, k1);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 3u; ++h) {
          sc[h][k] = VecOps::dot_qk(qh0[h], qh1[h], k0, k1, kInvSqrt256);
        }
      }

      float w[3][4];
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 3u; ++h) {
        const float bmax =
            max(max(sc[h][0], sc[h][1]), max(sc[h][2], sc[h][3]));
        const float m = max(hi[h], bmax);
        const float a = (hi[h] == -INFINITY) ? 0.0f : exp(hi[h] - m);
        const float w0 = exp(sc[h][0] - m);
        const float w1 = exp(sc[h][1] - m);
        const float w2 = exp(sc[h][2] - m);
        const float w3 = exp(sc[h][3] - m);
        den[h] = fma(den[h], a, (w0 + w1) + (w2 + w3));
        hi[h] = m;
        acc0[h] *= a;
        acc1[h] *= a;
        w[h][0] = w0;
        w[h][1] = w1;
        w[h][2] = w2;
        w[h][3] = w3;
      }

      device const uchar *v_codes = nullptr;
      device const QfAffine4VecMeta *v_meta = nullptr;
      qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, v_codes, v_meta);

      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        KVVec4 v0_raw, v1_raw;
        VecOps::load_kv(v_codes, v_meta, within0 + k, p.page_tokens, kvh,
                        p.key_value_heads, lane, v0_raw, v1_raw);
        const float4 v0 = float4(v0_raw);
        const float4 v1 = float4(v1_raw);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 3u; ++h) {
          acc0[h] = fma(float4(w[h][k]), v0, acc0[h]);
          acc1[h] = fma(float4(w[h][k]), v1, acc1[h]);
        }
      }
    }
  } else {
    for (uint bi = b_start; bi < b_end; ++bi) {
      const uint blk = is_sparse ? sel_row[bi] : bi;
      const uint tok_base = blk * qsa.ratio;
      for (uint k = 0u; k < qsa.ratio; ++k) {
        const uint at = tok_base + k;
        const uint lpage = at / p.page_tokens;
        const uint within = at - lpage * p.page_tokens;
        const uint phys = pages[lpage];
        if (phys == 0xFFFFFFFFu)
          continue;
        device const uchar *k_codes = nullptr, *v_codes = nullptr;
        device const QfAffine4VecMeta *k_meta = nullptr, *v_meta = nullptr;
        qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                     p.page_tokens, k_codes, k_meta);
        qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                     p.page_tokens, v_codes, v_meta);
        KVVec4 k0, k1, v0, v1;
        VecOps::load_kv(k_codes, k_meta, within, p.page_tokens, kvh,
                        p.key_value_heads, lane, k0, k1);
        VecOps::load_kv(v_codes, v_meta, within, p.page_tokens, kvh,
                        p.key_value_heads, lane, v0, v1);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 3u; ++h) {
          const float score =
              VecOps::dot_qk(qh0[h], qh1[h], k0, k1, kInvSqrt256);
          const float m = max(hi[h], score);
          const float a = (hi[h] == -INFINITY) ? 0.0f : exp(hi[h] - m);
          const float b = exp(score - m);
          den[h] = fma(den[h], a, b);
          hi[h] = m;
          acc0[h] = fma(float4(b), float4(v0), acc0[h] * a);
          acc1[h] = fma(float4(b), float4(v1), acc1[h] * a);
        }
      }
    }
  }

  if (do_tail) {
    const uint tail_base = complete * qsa.ratio;
    for (uint k = 0u; k < tail; ++k) {
      const uint at = tail_base + k;
      const uint lpage = at / p.page_tokens;
      const uint within = at - lpage * p.page_tokens;
      const uint phys = pages[lpage];
      if (phys == 0xFFFFFFFFu)
        continue;
      device const uchar *k_codes = nullptr, *v_codes = nullptr;
      device const QfAffine4VecMeta *k_meta = nullptr, *v_meta = nullptr;
      qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, k_codes, k_meta);
      qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, v_codes, v_meta);
      KVVec4 k0, k1, v0, v1;
      VecOps::load_kv(k_codes, k_meta, within, p.page_tokens, kvh,
                      p.key_value_heads, lane, k0, k1);
      VecOps::load_kv(v_codes, v_meta, within, p.page_tokens, kvh,
                      p.key_value_heads, lane, v0, v1);
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 3u; ++h) {
        const float score =
            VecOps::dot_qk(qh0[h], qh1[h], k0, k1, kInvSqrt256);
        const float m = max(hi[h], score);
        const float a = (hi[h] == -INFINITY) ? 0.0f : exp(hi[h] - m);
        const float b = exp(score - m);
        den[h] = fma(den[h], a, b);
        hi[h] = m;
        acc0[h] = fma(float4(b), float4(v0), acc0[h] * a);
        acc1[h] = fma(float4(b), float4(v1), acc1[h] * a);
      }
    }
  }

  if (SPLIT_MODE) {
    for (uint h = 0u; h < active_h; ++h) {
      const ulong rec =
          (ulong(t) * p.query_heads + (head0 + h)) * split_count + split;
      if (lane == 0u) {
        partial_max[rec] = hi[h];
        partial_sum[rec] = den[h];
      }
      // Store normalized half4 partials -> 2x less split DRAM/L2 traffic!
      const float inv_den = (den[h] > 0.0f) ? (1.0f / den[h]) : 0.0f;
      if (FP32_PARTIAL) {
        device float4 *po4 =
            reinterpret_cast<device float4 *>(partial_output) + rec * 64ul;
        po4[lane] = acc0[h] * inv_den;
        po4[32u + lane] = acc1[h] * inv_den;
      } else {
        device half4 *po4 =
            reinterpret_cast<device half4 *>(partial_output + rec * 256ul);
        po4[lane] = qsa_pack_partial_half4(acc0[h] * inv_den);
        po4[32u + lane] = qsa_pack_partial_half4(acc1[h] * inv_den);
      }
    }
  } else {
    for (uint h = 0u; h < active_h; ++h) {
      const float inv_den = (den[h] > 0.0f) ? (1.0f / den[h]) : 0.0f;
      const float4 o0 = acc0[h] * inv_den;
      const float4 o1 = acc1[h] * inv_den;
      bfloat4 out0, out1;
      if (p.gate_token_stride != 0u) {
        device const bfloat *g_row = gate + ulong(t) * p.gate_token_stride +
                                     ulong(head0 + h) * p.gate_head_stride;
        device const bfloat4 *g4 =
            reinterpret_cast<device const bfloat4 *>(g_row);
        const float4 s0 = 1.0f / (1.0f + exp(-float4(g4[lane])));
        const float4 s1 = 1.0f / (1.0f + exp(-float4(g4[32u + lane])));
        out0 = bfloat4(float4(bfloat4(o0)) * float4(bfloat4(s0)));
        out1 = bfloat4(float4(bfloat4(o1)) * float4(bfloat4(s1)));
      } else {
        out0 = bfloat4(o0);
        out1 = bfloat4(o1);
      }
      device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
          out + (ulong(t) * p.query_heads + (head0 + h)) * 256ul);
      dst4[lane] = out0;
      dst4[32u + lane] = out1;
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_split_partial_bf16_f32_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max, device float *partial_sum,
    device half *partial_output, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_attention_hd256_core<0u, true, true>(q, nullptr, kc, vc, nullptr,
                                           partial_max, partial_sum,
                                           partial_output, pages, selected, p,
                                           qsa, lane, sg, g);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_split_partial_bf16_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max, device float *partial_sum,
    device half *partial_output, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_attention_hd256_core<0u, true>(q, nullptr, kc, vc, nullptr, partial_max,
                                     partial_sum, partial_output, pages,
                                     selected, p, qsa, lane, sg, g);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_split_partial_affine4_legacy_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max, device float *partial_sum,
    device half *partial_output, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_attention_hd256_core<1u, true>(q, nullptr, kc, vc, nullptr, partial_max,
                                     partial_sum, partial_output, pages,
                                     selected, p, qsa, lane, sg, g);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_split_partial_affine4_planar_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max, device float *partial_sum,
    device half *partial_output, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_attention_hd256_core<2u, true>(q, nullptr, kc, vc, nullptr, partial_max,
                                     partial_sum, partial_output, pages,
                                     selected, p, qsa, lane, sg, g);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_prefill_bf16_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_attention_hd256_core<0u, false>(q, gate, kc, vc, out, nullptr, nullptr,
                                      nullptr, pages, selected, p, qsa, lane,
                                      sg, g);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_prefill_affine4_legacy_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_attention_hd256_core<1u, false>(q, gate, kc, vc, out, nullptr, nullptr,
                                      nullptr, pages, selected, p, qsa, lane,
                                      sg, g);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_prefill_affine4_planar_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_attention_hd256_core<2u, false>(q, gate, kc, vc, out, nullptr, nullptr,
                                      nullptr, pages, selected, p, qsa, lane,
                                      sg, g);
}

__attribute__((always_inline)) inline void qsa_split_merge_write_gated(
    device const bfloat *gate, device bfloat *out,
    constant QfPagedAttentionParams &p, uint t, uint head, uint logical_head,
    uint d, float val) {
  device bfloat *o_row = out + ulong(logical_head) * 256ul;
  if (p.gate_token_stride != 0u) {
    device const bfloat *g_row = gate + ulong(t) * p.gate_token_stride +
                                 ulong(head) * p.gate_head_stride;
    const float sig = 1.0f / (1.0f + exp(-float(g_row[d])));
    o_row[d] = bfloat(float(bfloat(val)) * float(bfloat(sig)));
  } else {
    o_row[d] = bfloat(val);
  }
}

// 4-SG (128-thread) parallel Split-KV merge over normalized half4 partials
// with exact Qwen4 output gating.
// Launch: grid = {128, tokens * query_heads}, tptg = {128}.
[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_split_merge_hd256(
    device const bfloat *gate, device const float *partial_max,
    device const float *partial_sum, device const half *partial_output,
    device bfloat *out, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint logical_head = g.y;
  const uint t = logical_head / p.query_heads;
  if (t >= p.tokens)
    return;
  const uint head = logical_head - t * p.query_heads;
  const uint tid = sg * 32u + lane;
  const uint splits = max(1u, qsa.split_count);
  const ulong base_rec = ulong(logical_head) * ulong(splits);

  // Single-split fast path: 0 barriers, 0 exp(), 0 TG SRAM touched.
  if (splits == 1u) {
    const bool active = (partial_max[base_rec] > -INFINITY);
    device const half *po_row = partial_output + base_rec * 256ul;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 2u; ++k) {
      const uint d = tid + k * 128u;
      const float val = active ? float(po_row[d]) : 0.0f;
      qsa_split_merge_write_gated(gate, out, p, t, head, logical_head, d, val);
    }
    return;
  }

  threadgroup float sg_m[4];
  threadgroup float sg_l[4];
  threadgroup uint sg_cnt[4];
  threadgroup uint sg_only_s[4];
  threadgroup float tg_w[256];
  threadgroup float tg_o[4 * 256]; // 4 KiB

  float local_m = -INFINITY;
  uint local_cnt = 0u;
  uint local_only_s = 0u;
  for (uint s = tid; s < splits; s += 128u) {
    const float m_s = partial_max[base_rec + s];
    if (m_s > -INFINITY) {
      local_m = max(local_m, m_s);
      ++local_cnt;
      local_only_s = s;
    }
  }
  const float warp_m = simd_max(local_m);
  const uint warp_cnt = simd_sum(local_cnt);
  const uint warp_only_s = simd_max(local_only_s);
  if (lane == 0u) {
    sg_m[sg] = warp_m;
    sg_cnt[sg] = warp_cnt;
    sg_only_s[sg] = warp_only_s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_active = (sg_cnt[0] + sg_cnt[1]) + (sg_cnt[2] + sg_cnt[3]);
  if (total_active <= 1u) {
    const uint only_s = max(max(sg_only_s[0], sg_only_s[1]),
                            max(sg_only_s[2], sg_only_s[3]));
    device const half *po_row = partial_output + (base_rec + only_s) * 256ul;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 2u; ++k) {
      const uint d = tid + k * 128u;
      const float val = (total_active == 1u) ? float(po_row[d]) : 0.0f;
      qsa_split_merge_write_gated(gate, out, p, t, head, logical_head, d, val);
    }
    return;
  }

  const float global_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));

  float local_l = 0.0f;
  for (uint s = tid; s < splits; s += 128u) {
    const float m_s = partial_max[base_rec + s];
    float w_s = 0.0f;
    if (m_s > -INFINITY) {
      w_s = partial_sum[base_rec + s] * exp(m_s - global_m);
      local_l += w_s;
    }
    if (s < 256u)
      tg_w[s] = w_s;
  }
  const float warp_l = simd_sum(local_l);
  if (lane == 0u)
    sg_l[sg] = warp_l;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float global_l = (sg_l[0] + sg_l[1]) + (sg_l[2] + sg_l[3]);
  const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;

  // Each SG stripes across splits; lane owns dims [lane*4..+3] and [128+lane*4..+3].
  float4 acc0(0.0f), acc1(0.0f);
  for (uint s = sg; s < splits; s += 4u) {
    const float w_s =
        (s < 256u)
            ? tg_w[s]
            : ((partial_max[base_rec + s] > -INFINITY)
                   ? (partial_sum[base_rec + s] *
                      exp(partial_max[base_rec + s] - global_m))
                   : 0.0f);
    if (w_s > 0.0f) {
      const float nw = w_s * inv_l;
      device const half4 *po4 = reinterpret_cast<device const half4 *>(
          partial_output + (base_rec + s) * 256ul);
      acc0 = fma(float4(po4[lane]), float4(nw), acc0);
      acc1 = fma(float4(po4[32u + lane]), float4(nw), acc1);
    }
  }
  reinterpret_cast<threadgroup float4 *>(tg_o + sg * 256u)[lane] = acc0;
  reinterpret_cast<threadgroup float4 *>(tg_o + sg * 256u)[32u + lane] = acc1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const bfloat *g_row = gate + ulong(t) * p.gate_token_stride +
                               ulong(head) * p.gate_head_stride;
  device bfloat *o_row = out + ulong(logical_head) * 256ul;
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < 2u; ++k) {
    const uint d = tid + k * 128u;
    const float val = (tg_o[0u * 256u + d] + tg_o[1u * 256u + d]) +
                      (tg_o[2u * 256u + d] + tg_o[3u * 256u + d]);
    if (p.gate_token_stride != 0u) {
      const float sig = 1.0f / (1.0f + exp(-float(g_row[d])));
      o_row[d] = bfloat(float(bfloat(val)) * float(bfloat(sig)));
    } else {
      o_row[d] = bfloat(val);
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_split_merge_f32_hd256(
    device const bfloat *gate, device const float *partial_max,
    device const float *partial_sum, device const half *partial_output,
    device bfloat *out, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint logical_head = g.y;
  const uint t = logical_head / p.query_heads;
  if (t >= p.tokens)
    return;
  const uint head = logical_head - t * p.query_heads;
  const uint tid = sg * 32u + lane;
  const uint splits = max(1u, qsa.split_count);
  const ulong base_rec = ulong(logical_head) * ulong(splits);

  // Single-split fast path: 0 barriers, 0 exp(), 0 TG SRAM touched.
  if (splits == 1u) {
    const bool active = (partial_max[base_rec] > -INFINITY);
    device const float *po_row =
        reinterpret_cast<device const float *>(partial_output) +
        base_rec * 256ul;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 2u; ++k) {
      const uint d = tid + k * 128u;
      const float val = active ? po_row[d] : 0.0f;
      qsa_split_merge_write_gated(gate, out, p, t, head, logical_head, d, val);
    }
    return;
  }

  threadgroup float sg_m[4];
  threadgroup float sg_l[4];
  threadgroup uint sg_cnt[4];
  threadgroup uint sg_only_s[4];
  threadgroup float tg_w[256];
  threadgroup float tg_o[4 * 256]; // 4 KiB

  float local_m = -INFINITY;
  uint local_cnt = 0u;
  uint local_only_s = 0u;
  for (uint s = tid; s < splits; s += 128u) {
    const float m_s = partial_max[base_rec + s];
    if (m_s > -INFINITY) {
      local_m = max(local_m, m_s);
      ++local_cnt;
      local_only_s = s;
    }
  }
  const float warp_m = simd_max(local_m);
  const uint warp_cnt = simd_sum(local_cnt);
  const uint warp_only_s = simd_max(local_only_s);
  if (lane == 0u) {
    sg_m[sg] = warp_m;
    sg_cnt[sg] = warp_cnt;
    sg_only_s[sg] = warp_only_s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_active = (sg_cnt[0] + sg_cnt[1]) + (sg_cnt[2] + sg_cnt[3]);
  if (total_active <= 1u) {
    const uint only_s = max(max(sg_only_s[0], sg_only_s[1]),
                            max(sg_only_s[2], sg_only_s[3]));
    device const float *po_row =
        reinterpret_cast<device const float *>(partial_output) +
        (base_rec + only_s) * 256ul;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 2u; ++k) {
      const uint d = tid + k * 128u;
      const float val = (total_active == 1u) ? po_row[d] : 0.0f;
      qsa_split_merge_write_gated(gate, out, p, t, head, logical_head, d, val);
    }
    return;
  }

  const float global_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));

  float local_l = 0.0f;
  for (uint s = tid; s < splits; s += 128u) {
    const float m_s = partial_max[base_rec + s];
    float w_s = 0.0f;
    if (m_s > -INFINITY) {
      w_s = partial_sum[base_rec + s] * exp(m_s - global_m);
      local_l += w_s;
    }
    if (s < 256u)
      tg_w[s] = w_s;
  }
  const float warp_l = simd_sum(local_l);
  if (lane == 0u)
    sg_l[sg] = warp_l;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float global_l = (sg_l[0] + sg_l[1]) + (sg_l[2] + sg_l[3]);
  const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;

  // Each SG stripes across splits; lane owns dims [lane*4..+3] and [128+lane*4..+3].
  float4 acc0(0.0f), acc1(0.0f);
  for (uint s = sg; s < splits; s += 4u) {
    const float w_s =
        (s < 256u)
            ? tg_w[s]
            : ((partial_max[base_rec + s] > -INFINITY)
                   ? (partial_sum[base_rec + s] *
                      exp(partial_max[base_rec + s] - global_m))
                   : 0.0f);
    if (w_s > 0.0f) {
      const float nw = w_s * inv_l;
      device const float4 *po4 = reinterpret_cast<device const float4 *>(
          partial_output) + (base_rec + s) * 64ul;
      acc0 = fma(float4(po4[lane]), float4(nw), acc0);
      acc1 = fma(float4(po4[32u + lane]), float4(nw), acc1);
    }
  }
  reinterpret_cast<threadgroup float4 *>(tg_o + sg * 256u)[lane] = acc0;
  reinterpret_cast<threadgroup float4 *>(tg_o + sg * 256u)[32u + lane] = acc1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const bfloat *g_row = gate + ulong(t) * p.gate_token_stride +
                               ulong(head) * p.gate_head_stride;
  device bfloat *o_row = out + ulong(logical_head) * 256ul;
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < 2u; ++k) {
    const uint d = tid + k * 128u;
    const float val = (tg_o[0u * 256u + d] + tg_o[1u * 256u + d]) +
                      (tg_o[2u * 256u + d] + tg_o[3u * 256u + d]);
    if (p.gate_token_stride != 0u) {
      const float sig = 1.0f / (1.0f + exp(-float(g_row[d])));
      o_row[d] = bfloat(float(bfloat(val)) * float(bfloat(sig)));
    } else {
      o_row[d] = bfloat(val);
    }
  }
}

// The source first rounds RMS-normalized Q/K to BF16, then rotates half-split
// pairs.
struct Q4Rope {
  uint qh, kh, d, rot, tokens, qrow, qhead, krow, khead, start;
  float eps, theta, off;
};

struct Q4RopeDelta {
  Q4Rope base;
  int rope_delta;
};

struct Q4RopeKv {
  uint qh, kh, d, rot, tokens, qrow, qhead, krow, khead, start;
  float eps, theta, off;
  uint vrow, page_tokens, kv_mode, r_stride;
};

struct Q4RopeKvDelta {
  Q4RopeKv base;
  int rope_delta;
};

inline void qwen4_qk_rope_impl(device bfloat *q, device bfloat *k,
                               device const bfloat *qw, device const bfloat *kw,
                               device const uchar *yarn_table,
                               constant Q4Rope &p, threadgroup float *partial,
                               threadgroup float &inv,
                               threadgroup bfloat *vals, uint tid, uint lane,
                               uint sg, uint row_idx, int rope_delta = 0) {
  uint t = row_idx / (p.qh + p.kh), head = row_idx % (p.qh + p.kh);
  if (t >= p.tokens)
    return;
  device bfloat *v =
      head < p.qh ? q + ulong(t) * p.qrow + ulong(head) * p.qhead
                  : k + ulong(t) * p.krow + ulong(head - p.qh) * p.khead;
  device const bfloat *w = head < p.qh ? qw : kw;
  float sum = 0;
  for (uint i = tid * 4; i < min(p.d, tid * 4 + 4); ++i) {
    float z = float(v[i]);
    sum = fma(z, z, sum);
  }
  sum = simd_sum(sum);
  if (!lane)
    partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid)
    inv = p.eps < 0
              ? 1.f
              : precise::rsqrt((partial[0] + partial[1]) / float(p.d) + p.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < p.d; i += 64) {
#pragma clang fp contract(off)
    const float w_scale = p.off + float(w[i]);
    vals[i] = p.eps < 0 ? v[i] : bfloat(w_scale * (float(v[i]) * inv));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < p.d; i += 64) {
#pragma clang fp contract(off)
    if (i >= p.rot) {
      v[i] = vals[i];
      continue;
    }
    uint n = p.rot / 2, j = i % n;
    bfloat a_bf = vals[i], b_bf = vals[i < n ? i + n : i - n];
    float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
    const uint rpos = uint(max(0, int(p.start + t) + rope_delta));
    if (qwen4_yarn_sincos(yarn_table, rpos, j, p.rot, p.theta, cs, sn,
                          mscale)) {
      const bfloat c_bf = bfloat(cs * mscale);
      const bfloat s_bf = bfloat(sn * mscale);
      v[i] = a_bf * c_bf + (i < n ? -b_bf : b_bf) * s_bf;
    } else {
      float a = float(a_bf), b = float(b_bf);
      v[i] = bfloat(a * cs + (i < n ? -b : b) * sn);
    }
  }
}

inline void qwen4_quantize_g128_sg(float4 v, device ushort *dst16, uint lane,
                                   thread half &out_s, thread half &out_z) {
  constexpr float kHalfMax = 65504.0f;
  v = clamp(v, float4(-kHalfMax), float4(kHalfMax));
  const float lane_lo = min(min(v.x, v.y), min(v.z, v.w));
  const float lane_hi = max(max(v.x, v.y), max(v.z, v.w));
  const float gmin = clamp(simd_min(lane_lo), -kHalfMax, kHalfMax);
  const float gmax = clamp(simd_max(lane_hi), -kHalfMax, kHalfMax);
  const half z_h = half(gmin);
  const float z_f = float(z_h);
  const float span = max(0.0f, gmax - z_f);
  const half s_h = half(min(span * (1.0f / 15.0f), kHalfMax));
  const float s_f = float(s_h);
  const float inv_s = (s_f > 0.0f) ? precise::divide(1.0f, s_f) : 0.0f;
  const uint q0 = uint(clamp(rint((v.x - z_f) * inv_s), 0.0f, 15.0f));
  const uint q1 = uint(clamp(rint((v.y - z_f) * inv_s), 0.0f, 15.0f));
  const uint q2 = uint(clamp(rint((v.z - z_f) * inv_s), 0.0f, 15.0f));
  const uint q3 = uint(clamp(rint((v.w - z_f) * inv_s), 0.0f, 15.0f));
  dst16[lane] = ushort(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
  out_s = s_h;
  out_z = z_h;
}

// Fused exact Qwen4 QK-Norm (BF16-rounded) + RoPE (optional YaRN) + Paged KV
// Append (BF16 / Affine4 planar / Affine4 legacy) + optional FOSCAR Q->half pack.
// Launch: grid = {64, tokens * (qh + kh)}, tptg = {64} (2 SGs quantize g=0/1
// of K & V in parallel directly from TG SRAM!).
template <bool PackQ, bool UseYarn>
inline void qwen4_qk_rope_kv_append_impl(
    device bfloat *q, device bfloat *k, device const bfloat *val_buf,
    device const bfloat *qw, device const bfloat *kw, device uchar *cache_key,
    device uchar *cache_value, device const uint *page_table,
    device half *q_half, device float *q_sum, device const uchar *yarn_table,
    constant Q4RopeKv &p, threadgroup float *partial, threadgroup float &inv,
    threadgroup bfloat *vals, threadgroup half *meta_sh, uint tid, uint lane,
    uint sg, uint row_idx, int rope_delta = 0) {
  const uint heads_per_tok = p.qh + p.kh;
  const uint t = row_idx / heads_per_tok;
  if (t >= p.tokens)
    return;
  const uint head = row_idx - t * heads_per_tok;
  const bool is_query = (head < p.qh);
  device bfloat *v = is_query
                         ? q + ulong(t) * p.qrow + ulong(head) * p.qhead
                         : k + ulong(t) * p.krow + ulong(head - p.qh) * p.khead;
  device const bfloat *w = is_query ? qw : kw;

  float sum = 0.0f;
  for (uint i = tid * 4u; i < min(p.d, tid * 4u + 4u); ++i) {
    const float z = float(v[i]);
    sum = fma(z, z, sum);
  }
  sum = simd_sum(sum);
  if (lane == 0u)
    partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    inv = p.eps < 0.0f
              ? 1.0f
              : precise::rsqrt((partial[0] + partial[1]) / float(p.d) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < p.d; i += 64u) {
#pragma clang fp contract(off)
    const float w_scale = p.off + float(w[i]);
    vals[i] = p.eps < 0.0f ? v[i] : bfloat(w_scale * (float(v[i]) * inv));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bfloat rot_r[4];
  const uint n = p.rot / 2u;
  #pragma clang loop unroll(full)
  for (uint idx = 0u; idx < 4u; ++idx) {
    const uint i = tid + idx * 64u;
    if (i < p.d) {
#pragma clang fp contract(off)
      if (i >= p.rot) {
        rot_r[idx] = vals[i];
      } else {
        const uint j = i % n;
        const bfloat a_bf = vals[i];
        const bfloat b_bf = vals[i < n ? i + n : i - n];
        float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
        const uint rpos = uint(max(0, int(p.start + t) + rope_delta));
        if (qwen4_yarn_sincos(UseYarn ? yarn_table : nullptr, rpos, j,
                              p.rot, p.theta, cs, sn, mscale)) {
          const bfloat c_bf = bfloat(cs * mscale);
          const bfloat s_bf = bfloat(sn * mscale);
          rot_r[idx] = a_bf * c_bf + (i < n ? -b_bf : b_bf) * s_bf;
        } else {
          const float a = float(a_bf), b = float(b_bf);
          rot_r[idx] = bfloat(a * cs + (i < n ? -b : b) * sn);
        }
      }
      v[i] = rot_r[idx];
    }
  }

  if (is_query) {
    if (PackQ) {
      if (p.r_stride > 0u && p.d == 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint idx = 0u; idx < 4u; ++idx) {
          vals[tid + idx * 64u] = rot_r[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint repeat = p.qh / p.kh;
        const uint kvh = head / repeat;
        const uint q_in_group = head - kvh * repeat;
        const uint r = t * repeat + q_in_group;
        const ulong dst_row =
            (ulong(kvh) * 2ul + ulong(sg)) * ulong(p.r_stride) + ulong(r);
        threadgroup const bfloat4 *q4 =
            reinterpret_cast<threadgroup const bfloat4 *>(vals + sg * 128u);
        const half4 qh4 = half4(float4(q4[lane]));
        reinterpret_cast<device half4 *>(q_half + dst_row * 128ul)[lane] = qh4;
        const float4 qf = float4(qh4);
        const float s = simd_sum((qf.x + qf.y) + (qf.z + qf.w));
        if (lane == 0u)
          q_sum[dst_row] = s;
        if (r == 0u) {
          const uint active_rows = p.tokens * repeat;
          const uint pad_end = min(p.r_stride, (active_rows + 15u) & ~15u);
          for (uint rr = active_rows; rr < pad_end; ++rr) {
            const ulong pad_row =
                (ulong(kvh) * 2ul + ulong(sg)) * ulong(p.r_stride) + ulong(rr);
            reinterpret_cast<device half4 *>(q_half + pad_row * 128ul)[lane] =
                half4(0.0h);
            if (lane == 0u)
              q_sum[pad_row] = 0.0f;
          }
        }
      }
    }
    return;
  }

  // Key head: store rotated K in vals[] and quantize/append both K & V to cache.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint idx = 0u; idx < 4u; ++idx) {
    const uint i = tid + idx * 64u;
    if (i < p.d)
      vals[i] = rot_r[idx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint kvh = head - p.qh;
  const uint logical = p.start + t;
  const uint lpage = logical / p.page_tokens;
  const uint within = logical - lpage * p.page_tokens;
  const uint phys = page_table[lpage];
  if (phys == 0xFFFFFFFFu)
    return;
  device const bfloat *v_src = val_buf + ulong(t) * p.vrow + ulong(kvh) * p.d;

  if (p.kv_mode == 0u) {
    const ulong kv_base =
        ((ulong(phys) * p.page_tokens + within) * p.kh + kvh) * p.d;
    device bfloat *kc_dst =
        reinterpret_cast<device bfloat *>(cache_key) + kv_base;
    device bfloat *vc_dst =
        reinterpret_cast<device bfloat *>(cache_value) + kv_base;
    for (uint i = tid; i < p.d; i += 64u) {
      kc_dst[i] = vals[i];
      vc_dst[i] = v_src[i];
    }
    return;
  }

  // Affine4Group128 (kv_mode == 2 planar or kv_mode == 1 legacy head-major).
  const ulong head_codes = ulong(p.page_tokens) * ulong(p.d / 2u);
  const ulong head_bytes = head_codes + ulong(p.page_tokens) * 16ul + 32ul;
  const ulong page_bytes = ulong(p.kh) * head_bytes;
  device uchar *k_page = cache_key + ulong(phys) * page_bytes;
  device uchar *v_page = cache_value + ulong(phys) * page_bytes;
  device uchar *k_codes_head;
  device uchar *v_codes_head;
  device QfAffine4VecMeta *k_meta_head;
  device QfAffine4VecMeta *v_meta_head;
  if (p.kv_mode == 2u) {
    const ulong all_codes = ulong(p.kh) * head_codes;
    k_codes_head = k_page + ulong(kvh) * head_codes;
    v_codes_head = v_page + ulong(kvh) * head_codes;
    k_meta_head = reinterpret_cast<device QfAffine4VecMeta *>(k_page + all_codes) +
                  ulong(kvh) * p.page_tokens;
    v_meta_head = reinterpret_cast<device QfAffine4VecMeta *>(v_page + all_codes) +
                  ulong(kvh) * p.page_tokens;
  } else {
    k_codes_head = k_page + ulong(kvh) * head_bytes;
    v_codes_head = v_page + ulong(kvh) * head_bytes;
    k_meta_head =
        reinterpret_cast<device QfAffine4VecMeta *>(k_codes_head + head_codes);
    v_meta_head =
        reinterpret_cast<device QfAffine4VecMeta *>(v_codes_head + head_codes);
  }

  const uint groups = p.d / 128u;
  if (sg < groups) {
    const float4 kv4 = float4(
        reinterpret_cast<threadgroup const bfloat4 *>(vals + sg * 128u)[lane]);
    device ushort *k_dst16 = reinterpret_cast<device ushort *>(
        k_codes_head + (ulong(sg) * p.page_tokens + within) * 64ul);
    half ks = half(0.0h), kz = half(0.0h);
    qwen4_quantize_g128_sg(kv4, k_dst16, lane, ks, kz);

    const float4 vv4 = float4(
        reinterpret_cast<device const bfloat4 *>(v_src + sg * 128u)[lane]);
    device ushort *v_dst16 = reinterpret_cast<device ushort *>(
        v_codes_head + (ulong(sg) * p.page_tokens + within) * 64ul);
    half vs = half(0.0h), vz = half(0.0h);
    qwen4_quantize_g128_sg(vv4, v_dst16, lane, vs, vz);

    if (lane == 0u) {
      meta_sh[sg] = ks;
      meta_sh[2u + sg] = kz;
      meta_sh[4u + sg] = vs;
      meta_sh[6u + sg] = vz;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    QfAffine4VecMeta km, vm;
    km.scale[0] = meta_sh[0];
    km.scale[1] = (groups > 1u) ? meta_sh[1] : half(0.0h);
    km.scale[2] = half(0.0h);
    km.scale[3] = half(0.0h);
    km.zero[0] = meta_sh[2];
    km.zero[1] = (groups > 1u) ? meta_sh[3] : half(0.0h);
    km.zero[2] = half(0.0h);
    km.zero[3] = half(0.0h);
    vm.scale[0] = meta_sh[4];
    vm.scale[1] = (groups > 1u) ? meta_sh[5] : half(0.0h);
    vm.scale[2] = half(0.0h);
    vm.scale[3] = half(0.0h);
    vm.zero[0] = meta_sh[6];
    vm.zero[1] = (groups > 1u) ? meta_sh[7] : half(0.0h);
    vm.zero[2] = half(0.0h);
    vm.zero[3] = half(0.0h);
    k_meta_head[within] = km;
    v_meta_head[within] = vm;
  }
}

kernel void qwen4_qk_rope(device bfloat *q, device bfloat *k,
                          device const bfloat *qw, device const bfloat *kw,
                          constant Q4Rope &p,
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  qwen4_qk_rope_impl(q, k, qw, kw, nullptr, p, partial, inv, vals, tid, lane,
                     sg, g.y);
}

kernel void qwen4_qk_rope_yarn(device bfloat *q, device bfloat *k,
                               device const bfloat *qw, device const bfloat *kw,
                               device const uchar *yarn_table,
                               constant Q4Rope &p,
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  qwen4_qk_rope_impl(q, k, qw, kw, yarn_table, p, partial, inv, vals, tid, lane,
                     sg, g.y);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void qwen4_qk_rope_kv_append(
    device bfloat *q, device bfloat *k, device const bfloat *val_buf,
    device const bfloat *qw, device const bfloat *kw, device uchar *cache_key,
    device uchar *cache_value, device const uint *page_table,
    constant Q4RopeKv &p, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  threadgroup half meta_sh[8];
  qwen4_qk_rope_kv_append_impl<false, false>(
      q, k, val_buf, qw, kw, cache_key, cache_value, page_table, nullptr,
      nullptr, nullptr, p, partial, inv, vals, meta_sh, tid, lane, sg, g.y);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void qwen4_qk_rope_kv_append_yarn(
    device bfloat *q, device bfloat *k, device const bfloat *val_buf,
    device const bfloat *qw, device const bfloat *kw, device uchar *cache_key,
    device uchar *cache_value, device const uint *page_table,
    device const uchar *yarn_table, constant Q4RopeKv &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  threadgroup half meta_sh[8];
  qwen4_qk_rope_kv_append_impl<false, true>(
      q, k, val_buf, qw, kw, cache_key, cache_value, page_table, nullptr,
      nullptr, yarn_table, p, partial, inv, vals, meta_sh, tid, lane, sg, g.y);
}

template <bool UseYarn>
inline void qwen4_qk_rope_kv_append_tree_impl(
    device bfloat *q, device bfloat *k, device const bfloat *val_buf,
    device const bfloat *qw, device const bfloat *kw, device uchar *cache_key,
    device uchar *cache_value, device const uint *page_table,
    device const SpecTreeRow *tree_rows, device const uchar *yarn_table,
    constant Q4RopeKv &p, threadgroup float *partial, threadgroup float &inv,
    threadgroup bfloat *vals, threadgroup half *meta_sh, uint tid, uint lane,
    uint sg, uint row_idx) {
  const uint heads_per_tok = p.qh + p.kh;
  const uint t = row_idx / heads_per_tok;
  if (t >= p.tokens)
    return;
  const uint head = row_idx - t * heads_per_tok;
  const bool is_query = (head < p.qh);
  device bfloat *v = is_query
                         ? q + ulong(t) * p.qrow + ulong(head) * p.qhead
                         : k + ulong(t) * p.krow + ulong(head - p.qh) * p.khead;
  device const bfloat *w = is_query ? qw : kw;

  float sum = 0.0f;
  for (uint i = tid * 4u; i < min(p.d, tid * 4u + 4u); ++i) {
    const float z = float(v[i]);
    sum = fma(z, z, sum);
  }
  sum = simd_sum(sum);
  if (lane == 0u)
    partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    inv = p.eps < 0.0f
              ? 1.0f
              : precise::rsqrt((partial[0] + partial[1]) / float(p.d) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < p.d; i += 64u) {
#pragma clang fp contract(off)
    const float w_scale = p.off + float(w[i]);
    vals[i] = p.eps < 0.0f ? v[i] : bfloat(w_scale * (float(v[i]) * inv));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bfloat rot_r[4];
  const uint n = p.rot / 2u;
  const uint rpos = p.start + uint(tree_rows[t].depth);
  #pragma clang loop unroll(full)
  for (uint idx = 0u; idx < 4u; ++idx) {
    const uint i = tid + idx * 64u;
    if (i < p.d) {
#pragma clang fp contract(off)
      if (i >= p.rot) {
        rot_r[idx] = vals[i];
      } else {
        const uint j = i % n;
        const bfloat a_bf = vals[i];
        const bfloat b_bf = vals[i < n ? i + n : i - n];
        float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
        if (qwen4_yarn_sincos(UseYarn ? yarn_table : nullptr, rpos, j,
                              p.rot, p.theta, cs, sn, mscale)) {
          const bfloat c_bf = bfloat(cs * mscale);
          const bfloat s_bf = bfloat(sn * mscale);
          rot_r[idx] = a_bf * c_bf + (i < n ? -b_bf : b_bf) * s_bf;
        } else {
          const float a = float(a_bf), b = float(b_bf);
          rot_r[idx] = bfloat(a * cs + (i < n ? -b : b) * sn);
        }
      }
      v[i] = rot_r[idx];
    }
  }
  if (is_query)
    return;

  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint idx = 0u; idx < 4u; ++idx) {
    const uint i = tid + idx * 64u;
    if (i < p.d)
      vals[i] = rot_r[idx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint kvh = head - p.qh;
  const uint logical = p.start + t;
  const uint lpage = logical / p.page_tokens;
  const uint within = logical - lpage * p.page_tokens;
  const uint phys = page_table[lpage];
  if (phys == 0xFFFFFFFFu)
    return;
  device const bfloat *v_src = val_buf + ulong(t) * p.vrow + ulong(kvh) * p.d;

  if (p.kv_mode == 0u) {
    const ulong kv_base =
        ((ulong(phys) * p.page_tokens + within) * p.kh + kvh) * p.d;
    device bfloat *kc_dst =
        reinterpret_cast<device bfloat *>(cache_key) + kv_base;
    device bfloat *vc_dst =
        reinterpret_cast<device bfloat *>(cache_value) + kv_base;
    for (uint i = tid; i < p.d; i += 64u) {
      kc_dst[i] = vals[i];
      vc_dst[i] = v_src[i];
    }
    return;
  }

  const ulong head_codes = ulong(p.page_tokens) * ulong(p.d / 2u);
  const ulong head_bytes = head_codes + ulong(p.page_tokens) * 16ul + 32ul;
  const ulong page_bytes = ulong(p.kh) * head_bytes;
  device uchar *k_page = cache_key + ulong(phys) * page_bytes;
  device uchar *v_page = cache_value + ulong(phys) * page_bytes;
  device uchar *k_codes_head, *v_codes_head;
  device QfAffine4VecMeta *k_meta_head, *v_meta_head;
  if (p.kv_mode == 2u) {
    const ulong all_codes = ulong(p.kh) * head_codes;
    k_codes_head = k_page + ulong(kvh) * head_codes;
    v_codes_head = v_page + ulong(kvh) * head_codes;
    k_meta_head =
        reinterpret_cast<device QfAffine4VecMeta *>(k_page + all_codes) +
        ulong(kvh) * p.page_tokens;
    v_meta_head =
        reinterpret_cast<device QfAffine4VecMeta *>(v_page + all_codes) +
        ulong(kvh) * p.page_tokens;
  } else {
    k_codes_head = k_page + ulong(kvh) * head_bytes;
    v_codes_head = v_page + ulong(kvh) * head_bytes;
    k_meta_head =
        reinterpret_cast<device QfAffine4VecMeta *>(k_codes_head + head_codes);
    v_meta_head =
        reinterpret_cast<device QfAffine4VecMeta *>(v_codes_head + head_codes);
  }

  const uint groups = p.d / 128u;
  if (sg < groups) {
    const float4 kv4 = float4(
        reinterpret_cast<threadgroup const bfloat4 *>(vals + sg * 128u)[lane]);
    device ushort *k_dst16 = reinterpret_cast<device ushort *>(
        k_codes_head + (ulong(sg) * p.page_tokens + within) * 64ul);
    half ks = half(0.0h), kz = half(0.0h);
    qwen4_quantize_g128_sg(kv4, k_dst16, lane, ks, kz);

    const float4 vv4 = float4(
        reinterpret_cast<device const bfloat4 *>(v_src + sg * 128u)[lane]);
    device ushort *v_dst16 = reinterpret_cast<device ushort *>(
        v_codes_head + (ulong(sg) * p.page_tokens + within) * 64ul);
    half vs = half(0.0h), vz = half(0.0h);
    qwen4_quantize_g128_sg(vv4, v_dst16, lane, vs, vz);

    if (lane == 0u) {
      meta_sh[sg] = ks;
      meta_sh[2u + sg] = kz;
      meta_sh[4u + sg] = vs;
      meta_sh[6u + sg] = vz;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    QfAffine4VecMeta km, vm;
    km.scale[0] = meta_sh[0];
    km.scale[1] = (groups > 1u) ? meta_sh[1] : half(0.0h);
    km.scale[2] = half(0.0h);
    km.scale[3] = half(0.0h);
    km.zero[0] = meta_sh[2];
    km.zero[1] = (groups > 1u) ? meta_sh[3] : half(0.0h);
    km.zero[2] = half(0.0h);
    km.zero[3] = half(0.0h);
    vm.scale[0] = meta_sh[4];
    vm.scale[1] = (groups > 1u) ? meta_sh[5] : half(0.0h);
    vm.scale[2] = half(0.0h);
    vm.scale[3] = half(0.0h);
    vm.zero[0] = meta_sh[6];
    vm.zero[1] = (groups > 1u) ? meta_sh[7] : half(0.0h);
    vm.zero[2] = half(0.0h);
    vm.zero[3] = half(0.0h);
    k_meta_head[within] = km;
    v_meta_head[within] = vm;
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void qwen4_qk_rope_kv_append_tree(
    device bfloat *q [[buffer(0)]], device bfloat *k [[buffer(1)]],
    device const bfloat *val_buf [[buffer(2)]],
    device const bfloat *qw [[buffer(3)]],
    device const bfloat *kw [[buffer(4)]], device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const SpecTreeRow *tree_rows [[buffer(8)]],
    constant Q4RopeKv &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  threadgroup half meta_sh[8];
  qwen4_qk_rope_kv_append_tree_impl<false>(
      q, k, val_buf, qw, kw, cache_key, cache_value, page_table, tree_rows,
      nullptr, p, partial, inv, vals, meta_sh, tid, lane, sg, g.y);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void qwen4_qk_rope_kv_append_tree_yarn(
    device bfloat *q [[buffer(0)]], device bfloat *k [[buffer(1)]],
    device const bfloat *val_buf [[buffer(2)]],
    device const bfloat *qw [[buffer(3)]],
    device const bfloat *kw [[buffer(4)]], device uchar *cache_key [[buffer(5)]],
    device uchar *cache_value [[buffer(6)]],
    device const uint *page_table [[buffer(7)]],
    device const SpecTreeRow *tree_rows [[buffer(8)]],
    device const uchar *yarn_table [[buffer(9)]],
    constant Q4RopeKv &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  threadgroup half meta_sh[8];
  qwen4_qk_rope_kv_append_tree_impl<true>(
      q, k, val_buf, qw, kw, cache_key, cache_value, page_table, tree_rows,
      yarn_table, p, partial, inv, vals, meta_sh, tid, lane, sg, g.y);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void qwen4_qk_rope_kv_append_pack_q(
    device bfloat *q, device bfloat *k, device const bfloat *val_buf,
    device const bfloat *qw, device const bfloat *kw, device uchar *cache_key,
    device uchar *cache_value, device const uint *page_table,
    device half *q_half, device float *q_sum, constant Q4RopeKv &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  threadgroup half meta_sh[8];
  qwen4_qk_rope_kv_append_impl<true, false>(
      q, k, val_buf, qw, kw, cache_key, cache_value, page_table, q_half, q_sum,
      nullptr, p, partial, inv, vals, meta_sh, tid, lane, sg, g.y);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void qwen4_qk_rope_kv_append_pack_q_yarn(
    device bfloat *q, device bfloat *k, device const bfloat *val_buf,
    device const bfloat *qw, device const bfloat *kw, device uchar *cache_key,
    device uchar *cache_value, device const uint *page_table,
    device half *q_half, device float *q_sum, device const uchar *yarn_table,
    constant Q4RopeKv &p, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  threadgroup half meta_sh[8];
  qwen4_qk_rope_kv_append_impl<true, true>(
      q, k, val_buf, qw, kw, cache_key, cache_value, page_table, q_half, q_sum,
      yarn_table, p, partial, inv, vals, meta_sh, tid, lane, sg, g.y);
}

// ============================================================================
// Round-2 Barrier-Crushing QSA Kernels:
// 1. 1-Dispatch Fused Indexer (`qwen4_index_t1_fused[_yarn]` for <= 8K ctx,
//    plus `qwen4_index_prep_zero_done[_yarn]` + `qwen4_index_scores_select`
//    for > 8K ctx) — cuts 3 -> 1 (<=8K) or 3 -> 2 (>8K) dispatches & overlaps
//    cleanly with `linear_attn_qkv`.
// 2. 1-Dispatch Single-Pass Short-Ctx Attention (`<= 512` ctx, 24*t TGs x 8 SGs,
//    0 atomics, 0 scratch DRAM, 0-barrier fast path at pos < 4).
// 3. 1-Dispatch Atomic Self-Merging Split-KV Attention (`> 512` dense & sparse,
//    4 B TG SRAM, dynamic active_splits, producer-only fan-in, 0 spin-wait,
//    eliminates ALL 12 `split_merge` dispatches & ICB barriers!).
// ============================================================================

template <bool UseYarn>
inline void qsa_index_query_head_to_tg(device const bfloat *qk,
                                       device const bfloat *qw,
                                       threadgroup bfloat *dst,
                                       device const uchar *yarn_table,
                                       constant QsaParams &p, uint head,
                                       uint lane, uint t = 0u,
                                       int rope_delta = 0) {
  const ulong base = (ulong(t) * (p.nh + 1u) + ulong(head)) * p.d;
  float ss = 0.0f;
  for (uint d = lane; d < p.d; d += 32u) {
    const float v = float(qk[base + d]);
    ss = fma(v, v, ss);
  }
  const float inv = precise::rsqrt(simd_sum(ss) / float(p.d) + p.eps);
  const uint half_dim = p.rotary / 2u;
  for (uint d = lane; d < p.d; d += 32u) {
#pragma clang fp contract(off)
    const float w_scale = 1.0f + float(qw[d]);
    const bfloat a_bf = bfloat(w_scale * (float(qk[base + d]) * inv));
    if (d < p.rotary) {
      const uint j = d % half_dim;
      const uint k = (d < half_dim) ? (d + half_dim) : (d - half_dim);
      const float wk_scale = 1.0f + float(qw[k]);
      const bfloat b_bf = bfloat(wk_scale * (float(qk[base + k]) * inv));
      float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
      const uint rpos = uint(max(0, int(p.start + t) + rope_delta));
      if (qwen4_yarn_sincos(UseYarn ? yarn_table : nullptr, rpos, j,
                            p.rotary, p.theta, cs, sn, mscale)) {
        const bfloat c_bf = bfloat(cs * mscale);
        const bfloat s_bf = bfloat(sn * mscale);
        dst[d] = a_bf * c_bf + ((d < half_dim) ? -b_bf : b_bf) * s_bf;
      } else {
        const float a = float(a_bf), b = float(b_bf);
        dst[d] = bfloat(a * cs + ((d < half_dim) ? -b : b) * sn);
      }
    } else {
      dst[d] = a_bf;
    }
  }
}

template <bool UseYarn>
inline void qwen4_index_t1_fused_impl(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device float *scores_fallback, device uint *selected,
    device const uchar *yarn_table, constant QsaParams &p,
    threadgroup bfloat *tg_q, threadgroup atomic_uint (&hist_banks)[4][256],
    threadgroup uint *tg_scores, threadgroup uint (&sg_totals)[2][8],
    threadgroup uint (&sg_offsets)[2][8], threadgroup uint &prefix,
    threadgroup uint &remaining, threadgroup uint &total_eq, uint tid,
    uint lane, uint sg) {
  if (p.rows == 0u)
    return;
  const uint count = (p.start + 1u) / p.ratio;

  if (count > p.topk) {
    atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist_banks[1][tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist_banks[2][tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist_banks[3][tid], 0u, memory_order_relaxed);
    if (tid == 0u) {
      prefix = 0u;
      remaining = p.topk;
      total_eq = 0u;
    }
    if (sg < 4u) {
      qsa_index_query_head_to_tg<UseYarn>(qk, q_weight, tg_q + sg * 128u,
                                          yarn_table, p, sg, lane);
    }
  }
  if (sg == 4u) {
    qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p, 0u,
                                 lane);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  if (count <= p.topk)
    return;

  const float div = precise::sqrt(float(p.d));
  const uint l4 = lane * 4u;
  const float4 q0 = float4(float(tg_q[0u + l4]), float(tg_q[1u + l4]),
                           float(tg_q[2u + l4]), float(tg_q[3u + l4]));
  const float4 q1 = float4(float(tg_q[128u + l4]), float(tg_q[129u + l4]),
                           float(tg_q[130u + l4]), float(tg_q[131u + l4]));
  const float4 q2 = float4(float(tg_q[256u + l4]), float(tg_q[257u + l4]),
                           float(tg_q[258u + l4]), float(tg_q[259u + l4]));
  const float4 q3 = float4(float(tg_q[384u + l4]), float(tg_q[385u + l4]),
                           float(tg_q[386u + l4]), float(tg_q[387u + l4]));
  const uint bank = sg & 3u;
  const bool use_tg_scores = (count <= 2048u);

  device uint *dev_u = reinterpret_cast<device uint *>(scores_fallback);
  for (uint b = sg; b < count; b += 8u) {
    const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
        pooled + ulong(b) * 128ul)[lane]);
    const float4 d0 = q0 * pv;
    const float4 d1 = q1 * pv;
    const float4 d2 = q2 * pv;
    const float4 d3 = q3 * pv;
    float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
    sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
    sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
    sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
    if (lane == 0u) {
      const uint key = qsa_nonneg_score_bits(precise::divide(sum, div));
      if (use_tg_scores) {
        tg_scores[b] = key;
      } else {
        dev_u[b] = key;
      }
      atomic_fetch_add_explicit(&hist_banks[bank][(key >> 24u) & 255u], 1u,
                                memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  const uint count4 = count >> 2u;
  device const uint4 *dev_u4 = reinterpret_cast<device const uint4 *>(dev_u);

  // Pass 0 histogram was already built during scoring!
  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint shift = 24u - pass * 8u;
    const uint prev = prefix;
    if (pass > 0u) {
      atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint prev_shift = shift + 8u;
      for (uint b4 = tid; b4 < count4; b4 += 256u) {
        const uint4 kv =
            use_tg_scores
                ? uint4(tg_scores[b4 * 4u + 0u], tg_scores[b4 * 4u + 1u],
                        tg_scores[b4 * 4u + 2u], tg_scores[b4 * 4u + 3u])
                : dev_u4[b4];
        if ((kv.x >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(kv.x >> shift) & 255u], 1u,
                                    memory_order_relaxed);
        if ((kv.y >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(kv.y >> shift) & 255u], 1u,
                                    memory_order_relaxed);
        if ((kv.z >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(kv.z >> shift) & 255u], 1u,
                                    memory_order_relaxed);
        if ((kv.w >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(kv.w >> shift) & 255u], 1u,
                                    memory_order_relaxed);
      }
      const uint tail_b = (count4 << 2u) + tid;
      if (tail_b < count) {
        const uint key = use_tg_scores ? tg_scores[tail_b] : dev_u[tail_b];
        if ((key >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(key >> shift) & 255u], 1u,
                                    memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint rem = remaining;
    const uint digit = 255u - tid;
    const uint c =
        (pass == 0u)
            ? (atomic_load_explicit(&hist_banks[0][digit],
                                    memory_order_relaxed) +
               atomic_load_explicit(&hist_banks[1][digit],
                                    memory_order_relaxed) +
               atomic_load_explicit(&hist_banks[2][digit],
                                    memory_order_relaxed) +
               atomic_load_explicit(&hist_banks[3][digit],
                                    memory_order_relaxed))
            : atomic_load_explicit(&hist_banks[0][digit], memory_order_relaxed);
    const uint sg_incl = simd_prefix_inclusive_sum(c);
    if (lane == 31u)
      sg_totals[0][sg] = sg_incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const uint sv = (lane < 8u) ? sg_totals[0][lane] : 0u;
      const uint so = simd_prefix_exclusive_sum(sv);
      if (lane < 8u)
        sg_offsets[0][lane] = so;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint incl = sg_offsets[0][sg] + sg_incl;
    const uint excl = incl - c;
    if (excl < rem && rem <= incl) {
      prefix = (prev << 8u) | digit;
      remaining = rem - excl;
      if (pass == 3u)
        total_eq = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint thr_key = prefix;
  const uint eq_skip = (total_eq > remaining) ? (total_eq - remaining) : 0u;
  uint out_cursor = 0u;
  uint eq_seen = 0u;
  uint ping = 0u;

  for (uint base = 0u; base < count; base += 1024u) {
    const uint b0 = base + tid * 4u;
    uint4 kv(0u);
    if (b0 + 4u <= count) {
      kv = use_tg_scores
               ? uint4(tg_scores[b0 + 0u], tg_scores[b0 + 1u],
                       tg_scores[b0 + 2u], tg_scores[b0 + 3u])
               : dev_u4[b0 >> 2u];
    } else {
      if (b0 + 0u < count)
        kv.x = use_tg_scores ? tg_scores[b0 + 0u] : dev_u[b0 + 0u];
      if (b0 + 1u < count)
        kv.y = use_tg_scores ? tg_scores[b0 + 1u] : dev_u[b0 + 1u];
      if (b0 + 2u < count)
        kv.z = use_tg_scores ? tg_scores[b0 + 2u] : dev_u[b0 + 2u];
      if (b0 + 3u < count)
        kv.w = use_tg_scores ? tg_scores[b0 + 3u] : dev_u[b0 + 3u];
    }
    const bool v0 = (b0 + 0u < count), v1 = (b0 + 1u < count);
    const bool v2 = (b0 + 2u < count), v3 = (b0 + 3u < count);
    const bool gt0 = v0 && (kv.x > thr_key), eq0 = v0 && (kv.x == thr_key);
    const bool gt1 = v1 && (kv.y > thr_key), eq1 = v1 && (kv.y == thr_key);
    const bool gt2 = v2 && (kv.z > thr_key), eq2 = v2 && (kv.z == thr_key);
    const bool gt3 = v3 && (kv.w > thr_key), eq3 = v3 && (kv.w == thr_key);

    const uint t_gt = uint(gt0) + uint(gt1) + uint(gt2) + uint(gt3);
    const uint t_eq = uint(eq0) + uint(eq1) + uint(eq2) + uint(eq3);
    const uint packed = (t_gt << 16u) | t_eq;

    const uint sg_incl = simd_prefix_inclusive_sum(packed);
    if (lane == 31u)
      sg_totals[ping][sg] = sg_incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const uint sv = (lane < 8u) ? sg_totals[ping][lane] : 0u;
      const uint so = simd_prefix_exclusive_sum(sv);
      if (lane < 8u)
        sg_offsets[ping][lane] = so;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tot_packed = sg_offsets[ping][7] + sg_totals[ping][7];
    const uint chunk_gt = tot_packed >> 16u;
    const uint chunk_eq = tot_packed & 0xFFFFu;
    const uint eq_floor = max(eq_seen, eq_skip);
    const uint chunk_eq_end = eq_seen + chunk_eq;
    const uint chunk_eq_kept =
        (chunk_eq_end > eq_floor) ? (chunk_eq_end - eq_floor) : 0u;

    if (chunk_gt != 0u || chunk_eq_kept != 0u) {
      const uint excl_packed = sg_offsets[ping][sg] + (sg_incl - packed);
      uint gt_run = excl_packed >> 16u;
      uint eq_rank = eq_seen + (excl_packed & 0xFFFFu);
      if (gt0 || (eq0 && eq_rank >= eq_skip)) {
        const uint keq = (eq_rank > eq_floor) ? (eq_rank - eq_floor) : 0u;
        selected[out_cursor + gt_run + keq] = b0 + 0u;
      }
      gt_run += uint(gt0);
      eq_rank += uint(eq0);
      if (gt1 || (eq1 && eq_rank >= eq_skip)) {
        const uint keq = (eq_rank > eq_floor) ? (eq_rank - eq_floor) : 0u;
        selected[out_cursor + gt_run + keq] = b0 + 1u;
      }
      gt_run += uint(gt1);
      eq_rank += uint(eq1);
      if (gt2 || (eq2 && eq_rank >= eq_skip)) {
        const uint keq = (eq_rank > eq_floor) ? (eq_rank - eq_floor) : 0u;
        selected[out_cursor + gt_run + keq] = b0 + 2u;
      }
      gt_run += uint(gt2);
      eq_rank += uint(eq2);
      if (gt3 || (eq3 && eq_rank >= eq_skip)) {
        const uint keq = (eq_rank > eq_floor) ? (eq_rank - eq_floor) : 0u;
        selected[out_cursor + gt_run + keq] = b0 + 3u;
      }
      out_cursor += chunk_gt + chunk_eq_kept;
    }
    eq_seen = chunk_eq_end;
    ping ^= 1u;
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_fused(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device float *scores_fallback, device uint *selected, constant QsaParams &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_scores[2048];
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint prefix, remaining, total_eq;
  qwen4_index_t1_fused_impl<false>(qk, q_weight, k_weight, raw, pooled,
                                   scores_fallback, selected, nullptr, p, tg_q,
                                   hist_banks, tg_scores, sg_totals, sg_offsets,
                                   prefix, remaining, total_eq, tid, lane, sg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_fused_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device float *scores_fallback, device uint *selected,
    device const uchar *yarn_table, constant QsaParams &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_scores[2048];
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint prefix, remaining, total_eq;
  qwen4_index_t1_fused_impl<true>(qk, q_weight, k_weight, raw, pooled,
                                  scores_fallback, selected, yarn_table, p,
                                  tg_q, hist_banks, tg_scores, sg_totals,
                                  sg_offsets, prefix, remaining, total_eq, tid,
                                  lane, sg);
}

// Shared 256-thread descending-digit scan over a 256-bin histogram in
// `hist_banks` (4-bank sum when `four_banks == true`, else bank 0).
// Updates `tg_meta[1] = (prev << 8) | digit`, `tg_meta[2] = rem - excl`,
// `tg_meta[3] = c`, `tg_meta[4] = c`.
__attribute__((always_inline)) inline void qsa_index_radix_scan_step(
    threadgroup atomic_uint (&hist_banks)[4][256],
    threadgroup uint (&sg_totals)[2][8], threadgroup uint (&sg_offsets)[2][8],
    threadgroup uint *tg_meta, bool four_banks, uint prev, uint tid, uint lane,
    uint sg) {
  const uint rem = tg_meta[2];
  const uint digit = 255u - tid;
  const uint c =
      four_banks
          ? (atomic_load_explicit(&hist_banks[0][digit], memory_order_relaxed) +
             atomic_load_explicit(&hist_banks[1][digit], memory_order_relaxed) +
             atomic_load_explicit(&hist_banks[2][digit], memory_order_relaxed) +
             atomic_load_explicit(&hist_banks[3][digit], memory_order_relaxed))
          : atomic_load_explicit(&hist_banks[0][digit], memory_order_relaxed);
  const uint sg_incl = simd_prefix_inclusive_sum(c);
  if (lane == 31u)
    sg_totals[0][sg] = sg_incl;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint sv = (lane < 8u) ? sg_totals[0][lane] : 0u;
    const uint so = simd_prefix_exclusive_sum(sv);
    if (lane < 8u)
      sg_offsets[0][lane] = so;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint incl = sg_offsets[0][sg] + sg_incl;
  const uint excl = incl - c;
  if (excl < rem && rem <= incl) {
    tg_meta[1] = (prev << 8u) | digit;
    tg_meta[2] = rem - excl;
    tg_meta[3] = c;
    tg_meta[4] = c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Atomic 4-wide load over post-fence `scores_u32` so every read goes through
// the device atomic unit rather than non-coherent vector L1 caches.
__attribute__((always_inline)) inline uint4 qsa_index_load_u4_atomic(
    device atomic_uint *row_u32, uint b0, uint count) {
  if (b0 + 4u <= count) {
    return uint4(
        atomic_load_explicit(&row_u32[b0 + 0u], memory_order_relaxed),
        atomic_load_explicit(&row_u32[b0 + 1u], memory_order_relaxed),
        atomic_load_explicit(&row_u32[b0 + 2u], memory_order_relaxed),
        atomic_load_explicit(&row_u32[b0 + 3u], memory_order_relaxed));
  }
  uint4 v(0u);
  if (b0 + 0u < count)
    v.x = atomic_load_explicit(&row_u32[b0 + 0u], memory_order_relaxed);
  if (b0 + 1u < count)
    v.y = atomic_load_explicit(&row_u32[b0 + 1u], memory_order_relaxed);
  if (b0 + 2u < count)
    v.z = atomic_load_explicit(&row_u32[b0 + 2u], memory_order_relaxed);
  if (b0 + 3u < count)
    v.w = atomic_load_explicit(&row_u32[b0 + 3u], memory_order_relaxed);
  return v;
}

__attribute__((always_inline)) inline uint4 qsa_index_load_chunk4(
    device atomic_uint *row_u32, uint b0, uint count,
    thread uint &local_exact_zero) {
  const uint4 v = qsa_index_load_u4_atomic(row_u32, b0, count);
  if (b0 + 4u <= count) {
    local_exact_zero += uint(v.x == 0u) + uint(v.y == 0u) + uint(v.z == 0u) +
                        uint(v.w == 0u);
  } else {
    if (b0 + 0u < count)
      local_exact_zero += uint(v.x == 0u);
    if (b0 + 1u < count)
      local_exact_zero += uint(v.y == 0u);
    if (b0 + 2u < count)
      local_exact_zero += uint(v.z == 0u);
    if (b0 + 3u < count)
      local_exact_zero += uint(v.w == 0u);
  }
  return v;
}

__attribute__((always_inline)) inline void qsa_index_hist_p0_chunk4(
    uint4 v, uint b0, uint count, uint bank,
    threadgroup atomic_uint (&hist_banks)[4][256]) {
  if (b0 + 4u <= count) {
    atomic_fetch_add_explicit(&hist_banks[bank][(v.x >> 24u) & 255u], 1u,
                              memory_order_relaxed);
    atomic_fetch_add_explicit(&hist_banks[bank][(v.y >> 24u) & 255u], 1u,
                              memory_order_relaxed);
    atomic_fetch_add_explicit(&hist_banks[bank][(v.z >> 24u) & 255u], 1u,
                              memory_order_relaxed);
    atomic_fetch_add_explicit(&hist_banks[bank][(v.w >> 24u) & 255u], 1u,
                              memory_order_relaxed);
  } else {
    if (b0 + 0u < count)
      atomic_fetch_add_explicit(&hist_banks[bank][(v.x >> 24u) & 255u], 1u,
                                memory_order_relaxed);
    if (b0 + 1u < count)
      atomic_fetch_add_explicit(&hist_banks[bank][(v.y >> 24u) & 255u], 1u,
                                memory_order_relaxed);
    if (b0 + 2u < count)
      atomic_fetch_add_explicit(&hist_banks[bank][(v.z >> 24u) & 255u], 1u,
                                memory_order_relaxed);
    if (b0 + 3u < count)
      atomic_fetch_add_explicit(&hist_banks[bank][(v.w >> 24u) & 255u], 1u,
                                memory_order_relaxed);
  }
}

__attribute__((always_inline)) inline void qsa_index_hist_filtered_chunk4(
    uint4 v, uint b0, uint count, uint prev, uint prev_shift, uint shift,
    threadgroup atomic_uint (&hist_banks)[4][256]) {
  if (b0 + 0u < count && (v.x >> prev_shift) == prev)
    atomic_fetch_add_explicit(&hist_banks[0][(v.x >> shift) & 255u], 1u,
                              memory_order_relaxed);
  if (b0 + 1u < count && (v.y >> prev_shift) == prev)
    atomic_fetch_add_explicit(&hist_banks[0][(v.y >> shift) & 255u], 1u,
                              memory_order_relaxed);
  if (b0 + 2u < count && (v.z >> prev_shift) == prev)
    atomic_fetch_add_explicit(&hist_banks[0][(v.z >> shift) & 255u], 1u,
                              memory_order_relaxed);
  if (b0 + 3u < count && (v.w >> prev_shift) == prev)
    atomic_fetch_add_explicit(&hist_banks[0][(v.w >> shift) & 255u], 1u,
                              memory_order_relaxed);
}

__attribute__((always_inline)) inline void qsa_index_compact_chunk4(
    uint4 v, uint b0, uint count, uint thr_key, uint eq_skip,
    device uint *sel_out, threadgroup uint (&sg_totals)[2][8],
    threadgroup uint (&sg_offsets)[2][8], thread uint &out_cursor,
    thread uint &eq_seen, thread uint &ping, uint lane, uint sg) {
  const bool v0 = (b0 + 0u < count), v1 = (b0 + 1u < count);
  const bool v2 = (b0 + 2u < count), v3 = (b0 + 3u < count);
  const bool gt0 = v0 && (v.x > thr_key), eq0 = v0 && (v.x == thr_key);
  const bool gt1 = v1 && (v.y > thr_key), eq1 = v1 && (v.y == thr_key);
  const bool gt2 = v2 && (v.z > thr_key), eq2 = v2 && (v.z == thr_key);
  const bool gt3 = v3 && (v.w > thr_key), eq3 = v3 && (v.w == thr_key);

  const uint t_gt = uint(gt0) + uint(gt1) + uint(gt2) + uint(gt3);
  const uint t_eq = uint(eq0) + uint(eq1) + uint(eq2) + uint(eq3);
  const uint packed = (t_gt << 16u) | t_eq;

  const uint sg_incl = simd_prefix_inclusive_sum(packed);
  if (lane == 31u)
    sg_totals[ping][sg] = sg_incl;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint sv = (lane < 8u) ? sg_totals[ping][lane] : 0u;
    const uint so = simd_prefix_exclusive_sum(sv);
    if (lane < 8u)
      sg_offsets[ping][lane] = so;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tot_packed = sg_offsets[ping][7] + sg_totals[ping][7];
  const uint chunk_gt = tot_packed >> 16u;
  const uint chunk_eq = tot_packed & 0xFFFFu;
  const uint eq_floor = max(eq_seen, eq_skip);
  const uint chunk_eq_end = eq_seen + chunk_eq;
  const uint chunk_eq_kept =
      (chunk_eq_end > eq_floor) ? (chunk_eq_end - eq_floor) : 0u;

  if (chunk_gt != 0u || chunk_eq_kept != 0u) {
    const uint excl_packed = sg_offsets[ping][sg] + (sg_incl - packed);
    uint gt_run = excl_packed >> 16u;
    uint eq_rank = eq_seen + (excl_packed & 0xFFFFu);
    if (gt0 || (eq0 && eq_rank >= eq_skip)) {
      const uint keq = (eq_rank > eq_floor) ? (eq_rank - eq_floor) : 0u;
      sel_out[out_cursor + gt_run + keq] = b0 + 0u;
    }
    gt_run += uint(gt0);
    eq_rank += uint(eq0);
    if (gt1 || (eq1 && eq_rank >= eq_skip)) {
      const uint keq = (eq_rank > eq_floor) ? (eq_rank - eq_floor) : 0u;
      sel_out[out_cursor + gt_run + keq] = b0 + 1u;
    }
    gt_run += uint(gt1);
    eq_rank += uint(eq1);
    if (gt2 || (eq2 && eq_rank >= eq_skip)) {
      const uint keq = (eq_rank > eq_floor) ? (eq_rank - eq_floor) : 0u;
      sel_out[out_cursor + gt_run + keq] = b0 + 2u;
    }
    gt_run += uint(gt2);
    eq_rank += uint(eq2);
    if (gt3 || (eq3 && eq_rank >= eq_skip)) {
      const uint keq = (eq_rank > eq_floor) ? (eq_rank - eq_floor) : 0u;
      sel_out[out_cursor + gt_run + keq] = b0 + 3u;
    }
    out_cursor += chunk_gt + chunk_eq_kept;
  }
  eq_seen = chunk_eq_end;
  ping ^= 1u;
}

__attribute__((always_inline)) inline uint qsa_index_count_eq4(
    uint4 v, uint b0, uint count, uint target) {
  return uint(b0 + 0u < count && v.x == target) +
         uint(b0 + 1u < count && v.y == target) +
         uint(b0 + 2u < count && v.z == target) +
         uint(b0 + 3u < count && v.w == target);
}

// Fast 100% bit-exact register-resident 128-bit `uint4` parallel radix top-K
// selector over post-fence `device atomic_uint *row_u32` (0 stack allocas,
// 8/8 SGs active on every pass, early exit on exact-zero/lo0/cnt==rem!).
__attribute__((always_inline)) inline void qsa_index_select_from_atomic_u32(
    device atomic_uint *row_u32, device uint *sel_out, uint count, uint topk,
    bool use_fast_select, threadgroup atomic_uint (&hist_banks)[4][256],
    threadgroup uint *tg_cand_val, threadgroup atomic_uint &tg_cand_cnt,
    threadgroup uint (&sg_totals)[2][8], threadgroup uint (&sg_offsets)[2][8],
    threadgroup uint *tg_meta, uint tid, uint lane, uint sg) {
  const uint bank = sg & 3u;

  if (use_fast_select && count <= 4096u) {
    atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist_banks[1][tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist_banks[2][tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist_banks[3][tid], 0u, memory_order_relaxed);
    if (tid == 0u) {
      tg_meta[1] = 0u;
      tg_meta[2] = topk;
      tg_meta[3] = 0u;
      tg_meta[4] = 0u;
      tg_meta[5] = 0u;
    }

    // 4 explicit uint4 registers (16 GPRs, 0 stack allocas, atomic loads!).
    const uint n_chunks = (count + 1023u) >> 10u;
    uint local_exact_zero = 0u;
    const uint4 kv0 =
        qsa_index_load_chunk4(row_u32, 0u + tid * 4u, count, local_exact_zero);
    const uint4 kv1 = (n_chunks > 1u)
                          ? qsa_index_load_chunk4(row_u32, 1024u + tid * 4u,
                                                  count, local_exact_zero)
                          : uint4(0u);
    const uint4 kv2 = (n_chunks > 2u)
                          ? qsa_index_load_chunk4(row_u32, 2048u + tid * 4u,
                                                  count, local_exact_zero)
                          : uint4(0u);
    const uint4 kv3 = (n_chunks > 3u)
                          ? qsa_index_load_chunk4(row_u32, 3072u + tid * 4u,
                                                  count, local_exact_zero)
                          : uint4(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 0 (bits 31..24) purely from registers.
    qsa_index_hist_p0_chunk4(kv0, 0u + tid * 4u, count, bank, hist_banks);
    if (n_chunks > 1u)
      qsa_index_hist_p0_chunk4(kv1, 1024u + tid * 4u, count, bank, hist_banks);
    if (n_chunks > 2u)
      qsa_index_hist_p0_chunk4(kv2, 2048u + tid * 4u, count, bank, hist_banks);
    if (n_chunks > 3u)
      qsa_index_hist_p0_chunk4(kv3, 3072u + tid * 4u, count, bank, hist_banks);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta, true,
                              0u, tid, lane, sg);
    const uint b0_dig = tg_meta[1];
    const uint rem0 = tg_meta[2];
    const uint cnt0 = tg_meta[4];
    bool resolved = false;

    if (cnt0 == rem0) {
      if (tid == 0u) {
        tg_meta[1] = b0_dig << 24u;
        tg_meta[2] = rem0;
        tg_meta[3] = rem0;
      }
      resolved = true;
    } else if (b0_dig == 0u) {
      const uint ez_sg = simd_sum(local_exact_zero);
      if (lane == 0u)
        sg_totals[1][sg] = ez_sg;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const uint tot_ez = simd_sum((lane < 8u) ? sg_totals[1][lane] : 0u);
        if (lane == 0u)
          tg_meta[5] = tot_ez;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint exact_zero = tg_meta[5];
      const uint gt_zero = (cnt0 > exact_zero) ? (cnt0 - exact_zero) : 0u;
      if (gt_zero < rem0) {
        if (tid == 0u) {
          tg_meta[1] = 0u;
          tg_meta[2] = rem0 - gt_zero;
          tg_meta[3] = exact_zero;
        }
        resolved = true;
      }
    }

    // Pass 1 (bits 23..16) purely from registers (all 8 SGs active!).
    if (!resolved) {
      atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      qsa_index_hist_filtered_chunk4(kv0, 0u + tid * 4u, count, b0_dig, 24u,
                                     16u, hist_banks);
      if (n_chunks > 1u)
        qsa_index_hist_filtered_chunk4(kv1, 1024u + tid * 4u, count, b0_dig,
                                       24u, 16u, hist_banks);
      if (n_chunks > 2u)
        qsa_index_hist_filtered_chunk4(kv2, 2048u + tid * 4u, count, b0_dig,
                                       24u, 16u, hist_banks);
      if (n_chunks > 3u)
        qsa_index_hist_filtered_chunk4(kv3, 3072u + tid * 4u, count, b0_dig,
                                       24u, 16u, hist_banks);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta,
                                false, b0_dig, tid, lane, sg);
      const uint prefix16 = tg_meta[1];
      const uint rem1 = tg_meta[2];
      const uint cnt1 = tg_meta[4];

      if (cnt1 == rem1) {
        if (tid == 0u) {
          tg_meta[1] = prefix16 << 16u;
          tg_meta[2] = rem1;
          tg_meta[3] = rem1;
        }
        resolved = true;
      } else if (cnt1 > 128u) {
        const uint target = prefix16 << 16u;
        uint local_lo0 = qsa_index_count_eq4(kv0, 0u + tid * 4u, count, target);
        if (n_chunks > 1u)
          local_lo0 +=
              qsa_index_count_eq4(kv1, 1024u + tid * 4u, count, target);
        if (n_chunks > 2u)
          local_lo0 +=
              qsa_index_count_eq4(kv2, 2048u + tid * 4u, count, target);
        if (n_chunks > 3u)
          local_lo0 +=
              qsa_index_count_eq4(kv3, 3072u + tid * 4u, count, target);
        const uint lo0_sg = simd_sum(local_lo0);
        if (lane == 0u)
          sg_totals[1][sg] = lo0_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
          const uint tot_lo0 = simd_sum((lane < 8u) ? sg_totals[1][lane] : 0u);
          if (lane == 0u)
            tg_meta[5] = tot_lo0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint exact_lo0 = tg_meta[5];
        const uint gt_lo0 = (cnt1 > exact_lo0) ? (cnt1 - exact_lo0) : 0u;
        if (gt_lo0 < rem1) {
          if (tid == 0u) {
            tg_meta[1] = target;
            tg_meta[2] = rem1 - gt_lo0;
            tg_meta[3] = exact_lo0;
          }
          resolved = true;
        }
      }
    }

    // Pass 2 (bits 15..8) purely from registers (8/8 SGs parallel, zero scatter!).
    // Early-exits when `cnt2 == rem2` (catches `cnt2 == 1` on peaked real scores,
    // skipping Pass 3 completely!).
    if (!resolved) {
      const uint prefix16 = tg_meta[1];
      atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      qsa_index_hist_filtered_chunk4(kv0, 0u + tid * 4u, count, prefix16, 16u,
                                     8u, hist_banks);
      if (n_chunks > 1u)
        qsa_index_hist_filtered_chunk4(kv1, 1024u + tid * 4u, count, prefix16,
                                       16u, 8u, hist_banks);
      if (n_chunks > 2u)
        qsa_index_hist_filtered_chunk4(kv2, 2048u + tid * 4u, count, prefix16,
                                       16u, 8u, hist_banks);
      if (n_chunks > 3u)
        qsa_index_hist_filtered_chunk4(kv3, 3072u + tid * 4u, count, prefix16,
                                       16u, 8u, hist_banks);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta,
                                false, prefix16, tid, lane, sg);
      const uint prefix24 = tg_meta[1];
      const uint rem2 = tg_meta[2];
      const uint cnt2 = tg_meta[4];
      if (cnt2 == rem2) {
        if (tid == 0u) {
          tg_meta[1] = prefix24 << 8u;
          tg_meta[2] = rem2;
          tg_meta[3] = rem2;
        }
        resolved = true;
      }
    }

    // Pass 3 (bits 7..0) purely from registers (only on rare 24-bit prefix ties).
    if (!resolved) {
      const uint prefix24 = tg_meta[1];
      atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      qsa_index_hist_filtered_chunk4(kv0, 0u + tid * 4u, count, prefix24, 8u,
                                     0u, hist_banks);
      if (n_chunks > 1u)
        qsa_index_hist_filtered_chunk4(kv1, 1024u + tid * 4u, count, prefix24,
                                       8u, 0u, hist_banks);
      if (n_chunks > 2u)
        qsa_index_hist_filtered_chunk4(kv2, 2048u + tid * 4u, count, prefix24,
                                       8u, 0u, hist_banks);
      if (n_chunks > 3u)
        qsa_index_hist_filtered_chunk4(kv3, 3072u + tid * 4u, count, prefix24,
                                       8u, 0u, hist_banks);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta,
                                false, prefix24, tid, lane, sg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Vectorized register compaction (0 global re-loads!).
    const uint thr_key = tg_meta[1];
    const uint eq_skip =
        (tg_meta[3] > tg_meta[2]) ? (tg_meta[3] - tg_meta[2]) : 0u;
    uint out_cursor = 0u;
    uint eq_seen = 0u;
    uint ping = 0u;

    qsa_index_compact_chunk4(kv0, 0u + tid * 4u, count, thr_key, eq_skip,
                             sel_out, sg_totals, sg_offsets, out_cursor,
                             eq_seen, ping, lane, sg);
    if (n_chunks > 1u)
      qsa_index_compact_chunk4(kv1, 1024u + tid * 4u, count, thr_key, eq_skip,
                               sel_out, sg_totals, sg_offsets, out_cursor,
                               eq_seen, ping, lane, sg);
    if (n_chunks > 2u)
      qsa_index_compact_chunk4(kv2, 2048u + tid * 4u, count, thr_key, eq_skip,
                               sel_out, sg_totals, sg_offsets, out_cursor,
                               eq_seen, ping, lane, sg);
    if (n_chunks > 3u)
      qsa_index_compact_chunk4(kv3, 3072u + tid * 4u, count, thr_key, eq_skip,
                               sel_out, sg_totals, sg_offsets, out_cursor,
                               eq_seen, ping, lane, sg);
    return;
  }

  // Path B (`count > 4096`) or Legacy Fallback (`!use_fast_select`):
  const uint count4 = count >> 2u;
  if (tid == 0u) {
    tg_meta[1] = 0u;
    tg_meta[2] = topk;
    tg_meta[3] = 0u;
    tg_meta[4] = 0u;
    tg_meta[5] = 0u;
  }
  atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&hist_banks[1][tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&hist_banks[2][tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&hist_banks[3][tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (use_fast_select) {
    // Pass 0 (bits 31..24) with atomic loads + zero count.
    uint local_exact_zero = 0u;
    for (uint b4 = tid; b4 < count4; b4 += 256u) {
      const uint4 kv = qsa_index_load_u4_atomic(row_u32, b4 << 2u, count);
      local_exact_zero += uint(kv.x == 0u) + uint(kv.y == 0u) +
                          uint(kv.z == 0u) + uint(kv.w == 0u);
      atomic_fetch_add_explicit(&hist_banks[bank][(kv.x >> 24u) & 255u], 1u,
                                memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_banks[bank][(kv.y >> 24u) & 255u], 1u,
                                memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_banks[bank][(kv.z >> 24u) & 255u], 1u,
                                memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_banks[bank][(kv.w >> 24u) & 255u], 1u,
                                memory_order_relaxed);
    }
    const uint tail_b = (count4 << 2u) + tid;
    if (tail_b < count) {
      const uint key =
          atomic_load_explicit(&row_u32[tail_b], memory_order_relaxed);
      local_exact_zero += uint(key == 0u);
      atomic_fetch_add_explicit(&hist_banks[bank][(key >> 24u) & 255u], 1u,
                                memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta, true,
                              0u, tid, lane, sg);
    const uint b0_dig = tg_meta[1];
    const uint rem0 = tg_meta[2];
    const uint cnt0 = tg_meta[4];
    bool resolved = false;

    if (cnt0 == rem0) {
      if (tid == 0u) {
        tg_meta[1] = b0_dig << 24u;
        tg_meta[2] = rem0;
        tg_meta[3] = rem0;
      }
      resolved = true;
    } else if (b0_dig == 0u) {
      const uint ez_sg = simd_sum(local_exact_zero);
      if (lane == 0u)
        sg_totals[1][sg] = ez_sg;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const uint tot_ez = simd_sum((lane < 8u) ? sg_totals[1][lane] : 0u);
        if (lane == 0u)
          tg_meta[5] = tot_ez;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint exact_zero = tg_meta[5];
      const uint gt_zero = (cnt0 > exact_zero) ? (cnt0 - exact_zero) : 0u;
      if (gt_zero < rem0) {
        if (tid == 0u) {
          tg_meta[1] = 0u;
          tg_meta[2] = rem0 - gt_zero;
          tg_meta[3] = exact_zero;
        }
        resolved = true;
      }
    }

    // Pass 1 (bits 23..16), collecting into `tg_cand_val[512]` if `cnt0 <= 512`.
    uint prefix16 = 0u;
    uint rem1 = 0u;
    uint cnt1 = 0u;
    if (!resolved) {
      const bool collect_p1 = (cnt0 <= 512u);
      atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
      if (collect_p1 && tid == 0u)
        atomic_store_explicit(&tg_cand_cnt, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint b4 = tid; b4 < count4; b4 += 256u) {
        const uint4 kv = qsa_index_load_u4_atomic(row_u32, b4 << 2u, count);
        if ((kv.x >> 24u) == b0_dig) {
          atomic_fetch_add_explicit(&hist_banks[0][(kv.x >> 16u) & 255u], 1u,
                                    memory_order_relaxed);
          if (collect_p1) {
            const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u,
                                                       memory_order_relaxed);
            if (pos < 512u)
              tg_cand_val[pos] = kv.x;
          }
        }
        if ((kv.y >> 24u) == b0_dig) {
          atomic_fetch_add_explicit(&hist_banks[0][(kv.y >> 16u) & 255u], 1u,
                                    memory_order_relaxed);
          if (collect_p1) {
            const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u,
                                                       memory_order_relaxed);
            if (pos < 512u)
              tg_cand_val[pos] = kv.y;
          }
        }
        if ((kv.z >> 24u) == b0_dig) {
          atomic_fetch_add_explicit(&hist_banks[0][(kv.z >> 16u) & 255u], 1u,
                                    memory_order_relaxed);
          if (collect_p1) {
            const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u,
                                                       memory_order_relaxed);
            if (pos < 512u)
              tg_cand_val[pos] = kv.z;
          }
        }
        if ((kv.w >> 24u) == b0_dig) {
          atomic_fetch_add_explicit(&hist_banks[0][(kv.w >> 16u) & 255u], 1u,
                                    memory_order_relaxed);
          if (collect_p1) {
            const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u,
                                                       memory_order_relaxed);
            if (pos < 512u)
              tg_cand_val[pos] = kv.w;
          }
        }
      }
      if (tail_b < count) {
        const uint key =
            atomic_load_explicit(&row_u32[tail_b], memory_order_relaxed);
        if ((key >> 24u) == b0_dig) {
          atomic_fetch_add_explicit(&hist_banks[0][(key >> 16u) & 255u], 1u,
                                    memory_order_relaxed);
          if (collect_p1) {
            const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u,
                                                       memory_order_relaxed);
            if (pos < 512u)
              tg_cand_val[pos] = key;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta,
                                false, b0_dig, tid, lane, sg);
      prefix16 = tg_meta[1];
      rem1 = tg_meta[2];
      cnt1 = tg_meta[4];

      if (cnt1 == rem1) {
        if (tid == 0u) {
          tg_meta[1] = prefix16 << 16u;
          tg_meta[2] = rem1;
          tg_meta[3] = rem1;
        }
        resolved = true;
      } else if (collect_p1) {
        // Passes 2 & 3 purely in TG SRAM over `<= 512` captured candidates,
        // with Pass 2 early exit when `cnt2 == rem2`!
        const uint cand_n =
            min(512u, atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed));
        for (uint pass = 2u; pass < 4u; ++pass) {
          const uint shift = 24u - pass * 8u;
          const uint prev_shift = shift + 8u;
          const uint prev = tg_meta[1];
          atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint idx = tid; idx < cand_n; idx += 256u) {
            const uint key = tg_cand_val[idx];
            if ((key >> prev_shift) == prev)
              atomic_fetch_add_explicit(&hist_banks[0][(key >> shift) & 255u],
                                        1u, memory_order_relaxed);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta,
                                    false, prev, tid, lane, sg);
          if (pass == 2u && tg_meta[4] == tg_meta[2]) {
            if (tid == 0u) {
              tg_meta[1] = tg_meta[1] << 8u;
              tg_meta[3] = tg_meta[2];
            }
            break;
          }
        }
        resolved = true;
      }
    }

    // Passes 2 & 3 when `cnt0 > 512` (captures `<= 512` in Pass 2).
    if (!resolved) {
      const bool collect_p2 = (cnt1 <= 512u);
      atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
      if (collect_p2 && tid == 0u)
        atomic_store_explicit(&tg_cand_cnt, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint b4 = tid; b4 < count4; b4 += 256u) {
        const uint4 kv = qsa_index_load_u4_atomic(row_u32, b4 << 2u, count);
        if ((kv.x >> 16u) == prefix16) {
          atomic_fetch_add_explicit(&hist_banks[0][(kv.x >> 8u) & 255u], 1u,
                                    memory_order_relaxed);
          if (collect_p2) {
            const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u,
                                                       memory_order_relaxed);
            if (pos < 512u)
              tg_cand_val[pos] = kv.x;
          }
        }
        if ((kv.y >> 16u) == prefix16) {
          atomic_fetch_add_explicit(&hist_banks[0][(kv.y >> 8u) & 255u], 1u,
                                    memory_order_relaxed);
          if (collect_p2) {
            const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u,
                                                       memory_order_relaxed);
            if (pos < 512u)
              tg_cand_val[pos] = kv.y;
          }
        }
        if ((kv.z >> 16u) == prefix16) {
          atomic_fetch_add_explicit(&hist_banks[0][(kv.z >> 8u) & 255u], 1u,
                                    memory_order_relaxed);
          if (collect_p2) {
            const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u,
                                                       memory_order_relaxed);
            if (pos < 512u)
              tg_cand_val[pos] = kv.z;
          }
        }
        if ((kv.w >> 16u) == prefix16) {
          atomic_fetch_add_explicit(&hist_banks[0][(kv.w >> 8u) & 255u], 1u,
                                    memory_order_relaxed);
          if (collect_p2) {
            const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u,
                                                       memory_order_relaxed);
            if (pos < 512u)
              tg_cand_val[pos] = kv.w;
          }
        }
      }
      if (tail_b < count) {
        const uint key =
            atomic_load_explicit(&row_u32[tail_b], memory_order_relaxed);
        if ((key >> 16u) == prefix16) {
          atomic_fetch_add_explicit(&hist_banks[0][(key >> 8u) & 255u], 1u,
                                    memory_order_relaxed);
          if (collect_p2) {
            const uint pos = atomic_fetch_add_explicit(&tg_cand_cnt, 1u,
                                                       memory_order_relaxed);
            if (pos < 512u)
              tg_cand_val[pos] = key;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta,
                                false, prefix16, tid, lane, sg);
      const uint prefix24 = tg_meta[1];
      const uint rem2 = tg_meta[2];
      const uint cnt2 = tg_meta[4];

      if (cnt2 == rem2) {
        if (tid == 0u) {
          tg_meta[1] = prefix24 << 8u;
          tg_meta[2] = rem2;
          tg_meta[3] = rem2;
        }
      } else if (collect_p2) {
        const uint cand_n =
            min(512u, atomic_load_explicit(&tg_cand_cnt, memory_order_relaxed));
        atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < cand_n; idx += 256u) {
          const uint key = tg_cand_val[idx];
          if ((key >> 8u) == prefix24)
            atomic_fetch_add_explicit(&hist_banks[0][key & 255u], 1u,
                                      memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta,
                                  false, prefix24, tid, lane, sg);
      } else {
        atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b4 = tid; b4 < count4; b4 += 256u) {
          const uint4 kv = qsa_index_load_u4_atomic(row_u32, b4 << 2u, count);
          if ((kv.x >> 8u) == prefix24)
            atomic_fetch_add_explicit(&hist_banks[0][kv.x & 255u], 1u,
                                      memory_order_relaxed);
          if ((kv.y >> 8u) == prefix24)
            atomic_fetch_add_explicit(&hist_banks[0][kv.y & 255u], 1u,
                                      memory_order_relaxed);
          if ((kv.z >> 8u) == prefix24)
            atomic_fetch_add_explicit(&hist_banks[0][kv.z & 255u], 1u,
                                      memory_order_relaxed);
          if ((kv.w >> 8u) == prefix24)
            atomic_fetch_add_explicit(&hist_banks[0][kv.w & 255u], 1u,
                                      memory_order_relaxed);
        }
        if (tail_b < count) {
          const uint key =
              atomic_load_explicit(&row_u32[tail_b], memory_order_relaxed);
          if ((key >> 8u) == prefix24)
            atomic_fetch_add_explicit(&hist_banks[0][key & 255u], 1u,
                                      memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta,
                                  false, prefix24, tid, lane, sg);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread vectorized compaction.
    const uint thr_key = tg_meta[1];
    const uint eq_skip =
        (tg_meta[3] > tg_meta[2]) ? (tg_meta[3] - tg_meta[2]) : 0u;
    uint out_cursor = 0u;
    uint eq_seen = 0u;
    uint ping = 0u;
    for (uint base = 0u; base < count; base += 1024u) {
      const uint b0 = base + tid * 4u;
      const uint4 kv = qsa_index_load_u4_atomic(row_u32, b0, count);
      qsa_index_compact_chunk4(kv, b0, count, thr_key, eq_skip, sel_out,
                               sg_totals, sg_offsets, out_cursor, eq_seen, ping,
                               lane, sg);
    }
    return;
  }

  // Legacy 4-pass radix fallback (for OMLX_M5_DISABLE_Q4_INDEX_FAST_SELECT=1).
  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint shift = 24u - pass * 8u;
    const uint prev = tg_meta[1];
    if (pass > 0u) {
      atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (pass == 0u) {
      for (uint b = tid; b < count; b += 256u) {
        const uint key =
            atomic_load_explicit(&row_u32[b], memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_banks[bank][(key >> 24u) & 255u], 1u,
                                  memory_order_relaxed);
      }
    } else {
      const uint prev_shift = shift + 8u;
      for (uint b = tid; b < count; b += 256u) {
        const uint key =
            atomic_load_explicit(&row_u32[b], memory_order_relaxed);
        if ((key >> prev_shift) == prev) {
          atomic_fetch_add_explicit(&hist_banks[0][(key >> shift) & 255u], 1u,
                                    memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta,
                              pass == 0u, prev, tid, lane, sg);
  }

  // Legacy parallel 256-thread vectorized compaction.
  const uint thr_key = tg_meta[1];
  const uint eq_skip =
      (tg_meta[3] > tg_meta[2]) ? (tg_meta[3] - tg_meta[2]) : 0u;
  uint out_cursor = 0u;
  uint eq_seen = 0u;
  uint ping = 0u;

  for (uint base = 0u; base < count; base += 1024u) {
    const uint b0 = base + tid * 4u;
    const bool v0 = (b0 + 0u < count), v1 = (b0 + 1u < count);
    const bool v2 = (b0 + 2u < count), v3 = (b0 + 3u < count);
    const uint k0 =
        v0 ? atomic_load_explicit(&row_u32[b0 + 0u], memory_order_relaxed) : 0u;
    const uint k1 =
        v1 ? atomic_load_explicit(&row_u32[b0 + 1u], memory_order_relaxed) : 0u;
    const uint k2 =
        v2 ? atomic_load_explicit(&row_u32[b0 + 2u], memory_order_relaxed) : 0u;
    const uint k3 =
        v3 ? atomic_load_explicit(&row_u32[b0 + 3u], memory_order_relaxed) : 0u;
    qsa_index_compact_chunk4(uint4(k0, k1, k2, k3), b0, count, thr_key, eq_skip,
                             sel_out, sg_totals, sg_offsets, out_cursor,
                             eq_seen, ping, lane, sg);
  }
}

// Standalone 2nd-pass atomic top-K selector (`{256, rows}`): pairs with 2-pass
// `qwen4_index_{t1,bt}_multi_scores[_kv_accel][_yarn]` and
// `qwen4_index_scores_only_kv_accel` so an ICB hardware barrier guarantees
// 100% dual-die UltraFusion SLC/L1 coherence with ZERO `done_buf` races.
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_u32(
    device atomic_uint *scores_u32, device uint *selected,
    constant QsaParams &p, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  const uint count = (p.start + t + 1u) / p.ratio;
  if (t >= p.rows || count <= p.topk)
    return;
  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  device atomic_uint *row_u32 = scores_u32 + ulong(t) * max_blocks_clean;

  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];

  const bool use_fast_select = ((p.max_blocks & 0x80000000u) == 0u);
  qsa_index_select_from_atomic_u32(
      row_u32, selected + ulong(t) * p.topk, count, p.topk, use_fast_select,
      hist_banks, tg_cand_val, tg_cand_cnt, sg_totals, sg_offsets, tg_meta, tid,
      lane, sg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_u32_tree(
    device atomic_uint *scores_u32 [[buffer(0)]],
    device uint *selected [[buffer(1)]],
    device const SpecTreeRow *tree_rows [[buffer(2)]],
    constant QsaParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  if (t >= p.rows)
    return;
  const uint count = (p.start + uint(tree_rows[t].depth) + 1u) / p.ratio;
  if (count <= p.topk)
    return;
  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  device atomic_uint *row_u32 = scores_u32 + ulong(t) * max_blocks_clean;

  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];

  const bool use_fast_select = ((p.max_blocks & 0x80000000u) == 0u);
  qsa_index_select_from_atomic_u32(
      row_u32, selected + ulong(t) * p.topk, count, p.topk, use_fast_select,
      hist_banks, tg_cand_val, tg_cand_cnt, sg_totals, sg_offsets, tg_meta, tid,
      lane, sg);
}

// Stage 4C: 128K-1M (active_blocks > 32768) 4-Pass Sharded Histogram Top-K Selector.
// Preserves 100% bit-exact ordering & descending block-ID tie-breaking with
// `qwen4_index_select_u32` (<= 8.1 KiB TG SRAM, 0 B register spill).
struct QsaShardSelectCfg {
  uint num_shards;
  uint cand_cap;
  uint pad0;
  uint pad1;
};

constant constexpr uint kQsaShardHistBins = 2048u;

// Pass 1: Parallel sharded 2048-bin (top 11 bits) histogram with vectorized 0-skip.
__attribute__((always_inline)) inline void qsa_index_select_shard_hist_impl(
    device atomic_uint *scores_u32, device uint *shard_hist,
    constant QsaParams &p, constant QsaShardSelectCfg &sc, uint t, uint s,
    uint count, threadgroup atomic_uint *tg_hist, uint tid, uint lane) {
  const uint S = max(1u, sc.num_shards);
  if (s >= S || count <= p.topk)
    return;

  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  device atomic_uint *row_u32 = scores_u32 + ulong(t) * max_blocks_clean;

  for (uint i = tid; i < kQsaShardHistBins; i += 256u) {
    atomic_store_explicit(&tg_hist[i], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count4 = count >> 2u;
  const uint s_begin = ((count4 * s) / S) << 2u;
  const uint s_end =
      (s + 1u == S) ? count : (((count4 * (s + 1u)) / S) << 2u);

  uint local_zero = 0u;
  for (uint b = s_begin + tid * 4u; b < s_end; b += 1024u) {
    const uint4 kv = qsa_index_load_u4_atomic(row_u32, b, s_end);
    if (b + 4u <= s_end) {
      if (kv.x == 0u) ++local_zero; else atomic_fetch_add_explicit(&tg_hist[kv.x >> 21u], 1u, memory_order_relaxed);
      if (kv.y == 0u) ++local_zero; else atomic_fetch_add_explicit(&tg_hist[kv.y >> 21u], 1u, memory_order_relaxed);
      if (kv.z == 0u) ++local_zero; else atomic_fetch_add_explicit(&tg_hist[kv.z >> 21u], 1u, memory_order_relaxed);
      if (kv.w == 0u) ++local_zero; else atomic_fetch_add_explicit(&tg_hist[kv.w >> 21u], 1u, memory_order_relaxed);
    } else {
      if (b + 0u < s_end) { if (kv.x == 0u) ++local_zero; else atomic_fetch_add_explicit(&tg_hist[kv.x >> 21u], 1u, memory_order_relaxed); }
      if (b + 1u < s_end) { if (kv.y == 0u) ++local_zero; else atomic_fetch_add_explicit(&tg_hist[kv.y >> 21u], 1u, memory_order_relaxed); }
      if (b + 2u < s_end) { if (kv.z == 0u) ++local_zero; else atomic_fetch_add_explicit(&tg_hist[kv.z >> 21u], 1u, memory_order_relaxed); }
      if (b + 3u < s_end) { if (kv.w == 0u) ++local_zero; else atomic_fetch_add_explicit(&tg_hist[kv.w >> 21u], 1u, memory_order_relaxed); }
    }
  }
  const uint sg_z = simd_sum(local_zero);
  if (lane == 0u && sg_z != 0u) {
    atomic_fetch_add_explicit(&tg_hist[0], sg_z, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong out_base = (ulong(t) * ulong(S) + ulong(s)) * kQsaShardHistBins;
  for (uint i = tid; i < kQsaShardHistBins; i += 256u) {
    shard_hist[out_base + i] =
        atomic_load_explicit(&tg_hist[i], memory_order_relaxed);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_shard_hist(
    device atomic_uint *scores_u32, device uint *shard_hist,
    constant QsaParams &p, constant QsaShardSelectCfg &sc,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  if (t >= p.rows)
    return;
  const uint count = (p.start + t + 1u) / p.ratio;
  threadgroup atomic_uint tg_hist[kQsaShardHistBins];
  qsa_index_select_shard_hist_impl(scores_u32, shard_hist, p, sc, t, g.x, count,
                                   tg_hist, tid, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_shard_hist_tree(
    device atomic_uint *scores_u32, device uint *shard_hist,
    device const SpecTreeRow *tree_rows, constant QsaParams &p,
    constant QsaShardSelectCfg &sc, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  if (t >= p.rows)
    return;
  const uint count = (p.start + uint(tree_rows[t].depth) + 1u) / p.ratio;
  threadgroup atomic_uint tg_hist[kQsaShardHistBins];
  qsa_index_select_shard_hist_impl(scores_u32, shard_hist, p, sc, t, g.x, count,
                                   tg_hist, tid, lane);
}

// Pass 2: Single-TG descending scan across 2048 bins to find thr_bin & overflow flag.
__attribute__((always_inline)) inline void qsa_index_select_shard_thresh_impl(
    device const uint *shard_hist, device uint *shard_meta,
    device atomic_uint *shard_cand_cnt, constant QsaParams &p,
    constant QsaShardSelectCfg &sc, uint t, uint count,
    threadgroup uint *sg_totals, threadgroup uint *sg_offsets,
    threadgroup uint *tg_res, uint tid, uint lane, uint sg) {
  if (count <= p.topk)
    return;

  const uint S = max(1u, sc.num_shards);
  const ulong row_hist_base = ulong(t) * ulong(S) * kQsaShardHistBins;

  if (tid < 4u)
    tg_res[tid] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint cum_above = 0u;
  for (uint chunk = 0u; chunk < 8u; ++chunk) {
    const uint bin = (kQsaShardHistBins - 1u) - (chunk * 256u + tid);
    uint c = 0u;
    for (uint s = 0u; s < S; ++s) {
      c += shard_hist[row_hist_base + ulong(s) * kQsaShardHistBins + bin];
    }
    const uint sg_incl = simd_prefix_inclusive_sum(c);
    if (lane == 31u)
      sg_totals[sg] = sg_incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const uint sv = (lane < 8u) ? sg_totals[lane] : 0u;
      const uint so = simd_prefix_exclusive_sum(sv);
      if (lane < 8u)
        sg_offsets[lane] = so;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk_tot = sg_offsets[7] + sg_totals[7];
    if (cum_above + chunk_tot >= p.topk) {
      const uint rem_target = p.topk - cum_above;
      const uint incl = sg_offsets[sg] + sg_incl;
      const uint excl = incl - c;
      if (excl < rem_target && rem_target <= incl) {
        const uint gt_cnt = cum_above + excl;
        const uint tot_cand = gt_cnt + c;
        tg_res[0] = bin;
        tg_res[1] = gt_cnt;
        tg_res[2] = c;
        tg_res[3] = (tot_cand > sc.cand_cap) ? 1u : 0u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      break;
    }
    cum_above += chunk_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid < 4u) {
    shard_meta[ulong(t) * 4u + tid] = tg_res[tid];
  }
  if (tid == 0u) {
    atomic_store_explicit(&shard_cand_cnt[t], 0u, memory_order_relaxed);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_shard_thresh(
    device const uint *shard_hist, device uint *shard_meta,
    device atomic_uint *shard_cand_cnt, constant QsaParams &p,
    constant QsaShardSelectCfg &sc, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  if (t >= p.rows)
    return;
  const uint count = (p.start + t + 1u) / p.ratio;
  threadgroup uint sg_totals[8];
  threadgroup uint sg_offsets[8];
  threadgroup uint tg_res[4];
  qsa_index_select_shard_thresh_impl(shard_hist, shard_meta, shard_cand_cnt, p,
                                     sc, t, count, sg_totals, sg_offsets,
                                     tg_res, tid, lane, sg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_shard_thresh_tree(
    device const uint *shard_hist, device uint *shard_meta,
    device atomic_uint *shard_cand_cnt, device const SpecTreeRow *tree_rows,
    constant QsaParams &p, constant QsaShardSelectCfg &sc,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  if (t >= p.rows)
    return;
  const uint count = (p.start + uint(tree_rows[t].depth) + 1u) / p.ratio;
  threadgroup uint sg_totals[8];
  threadgroup uint sg_offsets[8];
  threadgroup uint tg_res[4];
  qsa_index_select_shard_thresh_impl(shard_hist, shard_meta, shard_cand_cnt, p,
                                     sc, t, count, sg_totals, sg_offsets,
                                     tg_res, tid, lane, sg);
}

// Pass 3: Parallel sharded SG-compacted candidate collection (`bin >= thr_bin`).
__attribute__((always_inline)) inline void qsa_index_select_shard_collect_impl(
    device atomic_uint *scores_u32, device const uint *shard_meta,
    device atomic_uint *shard_cand_cnt, device uint *cand_scores,
    device uint *cand_ids, constant QsaParams &p,
    constant QsaShardSelectCfg &sc, uint t, uint s, uint count, uint tid,
    uint lane) {
  const uint S = max(1u, sc.num_shards);
  if (s >= S || count <= p.topk)
    return;

  const uint thr_bin = shard_meta[ulong(t) * 4u + 0u];
  const uint overflow = shard_meta[ulong(t) * 4u + 3u];
  if (overflow != 0u)
    return;

  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  device atomic_uint *row_u32 = scores_u32 + ulong(t) * max_blocks_clean;
  const uint cand_cap = sc.cand_cap;
  const ulong row_cand_base = ulong(t) * ulong(cand_cap);

  const uint count4 = count >> 2u;
  const uint s_begin = ((count4 * s) / S) << 2u;
  const uint s_end =
      (s + 1u == S) ? count : (((count4 * (s + 1u)) / S) << 2u);

  for (uint b = s_begin + tid * 4u; b < s_end; b += 1024u) {
    const uint4 kv = qsa_index_load_u4_atomic(row_u32, b, s_end);
    const bool m0 = (b + 0u < s_end) && ((kv.x >> 21u) >= thr_bin);
    const bool m1 = (b + 1u < s_end) && ((kv.y >> 21u) >= thr_bin);
    const bool m2 = (b + 2u < s_end) && ((kv.z >> 21u) >= thr_bin);
    const bool m3 = (b + 3u < s_end) && ((kv.w >> 21u) >= thr_bin);
    const uint n_hit = uint(m0) + uint(m1) + uint(m2) + uint(m3);
    const uint sg_tot = simd_sum(n_hit);
    if (sg_tot > 0u) {
      const uint sg_off = simd_prefix_exclusive_sum(n_hit);
      uint sg_base = 0u;
      if (lane == 0u) {
        sg_base = atomic_fetch_add_explicit(&shard_cand_cnt[t], sg_tot,
                                            memory_order_relaxed);
      }
      sg_base = simd_broadcast_first(sg_base);
      uint cursor = sg_base + sg_off;
      if (m0) {
        if (cursor < cand_cap) {
          cand_scores[row_cand_base + cursor] = kv.x;
          cand_ids[row_cand_base + cursor] = b + 0u;
        }
        ++cursor;
      }
      if (m1) {
        if (cursor < cand_cap) {
          cand_scores[row_cand_base + cursor] = kv.y;
          cand_ids[row_cand_base + cursor] = b + 1u;
        }
        ++cursor;
      }
      if (m2) {
        if (cursor < cand_cap) {
          cand_scores[row_cand_base + cursor] = kv.z;
          cand_ids[row_cand_base + cursor] = b + 2u;
        }
        ++cursor;
      }
      if (m3) {
        if (cursor < cand_cap) {
          cand_scores[row_cand_base + cursor] = kv.w;
          cand_ids[row_cand_base + cursor] = b + 3u;
        }
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_shard_collect(
    device atomic_uint *scores_u32, device const uint *shard_meta,
    device atomic_uint *shard_cand_cnt, device uint *cand_scores,
    device uint *cand_ids, constant QsaParams &p,
    constant QsaShardSelectCfg &sc, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  if (t >= p.rows)
    return;
  const uint count = (p.start + t + 1u) / p.ratio;
  qsa_index_select_shard_collect_impl(scores_u32, shard_meta, shard_cand_cnt,
                                      cand_scores, cand_ids, p, sc, t, g.x,
                                      count, tid, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_shard_collect_tree(
    device atomic_uint *scores_u32, device const uint *shard_meta,
    device atomic_uint *shard_cand_cnt, device uint *cand_scores,
    device uint *cand_ids, device const SpecTreeRow *tree_rows,
    constant QsaParams &p, constant QsaShardSelectCfg &sc,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  if (t >= p.rows)
    return;
  const uint count = (p.start + uint(tree_rows[t].depth) + 1u) / p.ratio;
  qsa_index_select_shard_collect_impl(scores_u32, shard_meta, shard_cand_cnt,
                                      cand_scores, cand_ids, p, sc, t, g.x,
                                      count, tid, lane);
}

// Pass 4: Exact candidate radix select + descending-ID tie-break + 256-thr bitonic sort
// (with exact overflow fallback to `qsa_index_select_from_atomic_u32`).
__attribute__((always_inline)) inline void qsa_index_select_shard_finalize_impl(
    device atomic_uint *scores_u32, device uint *selected,
    device const uint *shard_meta, device atomic_uint *shard_cand_cnt,
    device const uint *cand_scores, device const uint *cand_ids,
    constant QsaParams &p, constant QsaShardSelectCfg &sc, uint t, uint count,
    threadgroup atomic_uint (&hist_banks)[4][256], threadgroup uint *tg_cand_val,
    threadgroup atomic_uint &tg_cand_cnt,
    threadgroup uint (&sg_totals)[2][8], threadgroup uint (&sg_offsets)[2][8],
    threadgroup uint *tg_meta, uint tid, uint lane, uint sg) {
  if (count <= p.topk)
    return;

  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  device atomic_uint *row_u32 = scores_u32 + ulong(t) * max_blocks_clean;
  device uint *sel_out = selected + ulong(t) * p.topk;

  const uint overflow = shard_meta[ulong(t) * 4u + 3u];
  const uint cand_n =
      atomic_load_explicit(&shard_cand_cnt[t], memory_order_relaxed);
  if (overflow != 0u || cand_n > sc.cand_cap || cand_n < p.topk) {
    const bool use_fast_select = ((p.max_blocks & 0x80000000u) == 0u);
    qsa_index_select_from_atomic_u32(
        row_u32, sel_out, count, p.topk, use_fast_select, hist_banks,
        tg_cand_val, tg_cand_cnt, sg_totals, sg_offsets, tg_meta, tid, lane,
        sg);
    return;
  }

  const ulong row_cand_base = ulong(t) * ulong(sc.cand_cap);
  device const uint *c_scores = cand_scores + row_cand_base;
  device const uint *c_ids = cand_ids + row_cand_base;

  tg_cand_val[tid] = 0xFFFFFFFFu;
  tg_cand_val[tid + 256u] = 0xFFFFFFFFu;

  uint thr_key = 0u;
  uint id_thr = 0u;
  if (cand_n > p.topk) {
    if (tid == 0u) {
      tg_meta[1] = 0u;
      tg_meta[2] = p.topk;
      tg_meta[3] = 0u;
      tg_meta[4] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact 4-pass descending 8-bit radix on candidate scores.
    for (uint pass = 0u; pass < 4u; ++pass) {
      const uint shift = 24u - pass * 8u;
      const uint prev_shift = shift + 8u;
      const uint prev = tg_meta[1];
      atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint idx = tid; idx < cand_n; idx += 256u) {
        const uint key = c_scores[idx];
        if (pass == 0u || (key >> prev_shift) == prev) {
          atomic_fetch_add_explicit(&hist_banks[0][(key >> shift) & 255u], 1u,
                                    memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta,
                                false, prev, tid, lane, sg);
    }

    thr_key = tg_meta[1];
    const uint rem_eq = tg_meta[2];
    const uint cnt_eq = tg_meta[3];
    if (cnt_eq > rem_eq) {
      if (tid == 0u) {
        tg_meta[1] = 0u;
        tg_meta[2] = rem_eq;
        tg_meta[3] = 0u;
        tg_meta[4] = 0u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint prev_shift = shift + 8u;
        const uint prev = tg_meta[1];
        atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < cand_n; idx += 256u) {
          if (c_scores[idx] == thr_key) {
            const uint bid = c_ids[idx];
            if (pass == 0u || (bid >> prev_shift) == prev) {
              atomic_fetch_add_explicit(&hist_banks[0][(bid >> shift) & 255u],
                                        1u, memory_order_relaxed);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_index_radix_scan_step(hist_banks, sg_totals, sg_offsets, tg_meta,
                                  false, prev, tid, lane, sg);
      }
      id_thr = tg_meta[1];
    }
  }

  if (tid == 0u) {
    atomic_store_explicit(&tg_cand_cnt, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < cand_n; idx += 256u) {
    const uint sc_val = c_scores[idx];
    const uint bid = c_ids[idx];
    const bool keep =
        (cand_n == p.topk) || (sc_val > thr_key) ||
        (sc_val == thr_key && bid >= id_thr);
    if (keep) {
      const uint pos =
          atomic_fetch_add_explicit(&tg_cand_cnt, 1u, memory_order_relaxed);
      if (pos < 512u) {
        tg_cand_val[pos] = bid;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 256-thread in-place 512-element ascending Bitonic Sort.
  for (uint k = 2u; k <= 512u; k <<= 1u) {
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
      const uint lo = (tid & ~(j - 1u)) * 2u + (tid & (j - 1u));
      const uint hi = lo + j;
      const bool asc = ((lo & k) == 0u);
      const uint a = tg_cand_val[lo];
      const uint b = tg_cand_val[hi];
      if (asc ? (a > b) : (a < b)) {
        tg_cand_val[lo] = b;
        tg_cand_val[hi] = a;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (tid < p.topk) {
    sel_out[tid] = tg_cand_val[tid];
  }
  if (tid + 256u < p.topk) {
    sel_out[tid + 256u] = tg_cand_val[tid + 256u];
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_shard_finalize(
    device atomic_uint *scores_u32, device uint *selected,
    device const uint *shard_meta, device atomic_uint *shard_cand_cnt,
    device const uint *cand_scores, device const uint *cand_ids,
    constant QsaParams &p, constant QsaShardSelectCfg &sc,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  if (t >= p.rows)
    return;
  const uint count = (p.start + t + 1u) / p.ratio;
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];
  qsa_index_select_shard_finalize_impl(
      scores_u32, selected, shard_meta, shard_cand_cnt, cand_scores, cand_ids,
      p, sc, t, count, hist_banks, tg_cand_val, tg_cand_cnt, sg_totals,
      sg_offsets, tg_meta, tid, lane, sg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_shard_finalize_tree(
    device atomic_uint *scores_u32, device uint *selected,
    device const uint *shard_meta, device atomic_uint *shard_cand_cnt,
    device const uint *cand_scores, device const uint *cand_ids,
    device const SpecTreeRow *tree_rows, constant QsaParams &p,
    constant QsaShardSelectCfg &sc, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  if (t >= p.rows)
    return;
  const uint count = (p.start + uint(tree_rows[t].depth) + 1u) / p.ratio;
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];
  qsa_index_select_shard_finalize_impl(
      scores_u32, selected, shard_meta, shard_cand_cnt, cand_scores, cand_ids,
      p, sc, t, count, hist_banks, tg_cand_val, tg_cand_cnt, sg_totals,
      sg_offsets, tg_meta, tid, lane, sg);
}

// 1-Dispatch Multi-TG Fused T=1 Indexer (ALL context lengths 2K..128K+):
// - Every TG computes `tg_q[4*128]` locally in 1 KiB TG SRAM (0 DRAM round-trip).
// - TG 0 appends `raw[pos]` & `pooled[last_blk]` and scores `last_blk` (0 race!).
// - All `tgs.x` TGs score `0..last_blk-1` in parallel across all GPU cores.
// - Producer-only atomic fan-in (`done_buf[0]` self-resets to 0) elects the last
//   TG to run fast register-resident 2-pass early-exit top-K selection.
template <bool UseYarn, bool SkipSelect = false>
inline void qwen4_index_t1_multi_fused_impl(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, device const uchar *yarn_table,
    constant QsaParams &p, threadgroup bfloat *tg_q,
    threadgroup atomic_uint (&hist_banks)[4][256],
    threadgroup uint *tg_cand_val, threadgroup atomic_uint &tg_cand_cnt,
    threadgroup uint (&sg_totals)[2][8], threadgroup uint (&sg_offsets)[2][8],
    threadgroup uint *tg_meta, uint tid, uint lane, uint sg, uint3 g,
    uint3 tgs, int rope_delta = 0) {
  if (p.rows == 0u)
    return;
  const uint count = (p.start + 1u) / p.ratio;
  if (count <= p.topk) {
    if (g.x == 0u && sg == 0u) {
      qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p, 0u,
                                   lane, rope_delta);
    }
    return;
  }

  if (sg < 4u) {
    qsa_index_query_head_to_tg<UseYarn>(qk, q_weight, tg_q + sg * 128u,
                                        yarn_table, p, sg, lane, 0u,
                                        rope_delta);
  }
  if (g.x == 0u && sg == 4u) {
    qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p, 0u,
                                 lane, rope_delta);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  const float div = precise::sqrt(float(p.d));
  const uint l4 = lane * 4u;
  const float4 q0 = float4(float(tg_q[0u + l4]), float(tg_q[1u + l4]),
                           float(tg_q[2u + l4]), float(tg_q[3u + l4]));
  const float4 q1 = float4(float(tg_q[128u + l4]), float(tg_q[129u + l4]),
                           float(tg_q[130u + l4]), float(tg_q[131u + l4]));
  const float4 q2 = float4(float(tg_q[256u + l4]), float(tg_q[257u + l4]),
                           float(tg_q[258u + l4]), float(tg_q[259u + l4]));
  const float4 q3 = float4(float(tg_q[384u + l4]), float(tg_q[385u + l4]),
                           float(tg_q[386u + l4]), float(tg_q[387u + l4]));

  const uint last_blk = count - 1u;
  if (g.x == 0u && sg == 0u) {
    const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
        pooled + ulong(last_blk) * 128ul)[lane]);
    const float4 d0 = q0 * pv;
    const float4 d1 = q1 * pv;
    const float4 d2 = q2 * pv;
    const float4 d3 = q3 * pv;
    float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
    sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
    sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
    sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
    if (lane == 0u) {
      atomic_store_explicit(&scores_u32[last_blk],
                            qsa_nonneg_score_bits(precise::divide(sum, div)),
                            memory_order_relaxed);
    }
  }

  const uint stride_b = tgs.x * 8u;
  for (uint b = g.x * 8u + sg; b < last_blk; b += stride_b) {
    const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
        pooled + ulong(b) * 128ul)[lane]);
    const float4 d0 = q0 * pv;
    const float4 d1 = q1 * pv;
    const float4 d2 = q2 * pv;
    const float4 d3 = q3 * pv;
    float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
    sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
    sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
    sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
    if (lane == 0u) {
      atomic_store_explicit(&scores_u32[b],
                            qsa_nonneg_score_bits(precise::divide(sum, div)),
                            memory_order_relaxed);
    }
  }

  if (SkipSelect) {
    return;
  }

  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint prev =
        atomic_fetch_add_explicit(&done_buf[0], 1u, memory_order_relaxed);
    if (prev == tgs.x - 1u) {
      atomic_store_explicit(&done_buf[0], 0u, memory_order_relaxed);
      tg_meta[0] = 1u; // is_last
    } else {
      tg_meta[0] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_meta[0] == 0u)
    return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);

  const bool use_fast_select = ((p.max_blocks & 0x80000000u) == 0u);
  qsa_index_select_from_atomic_u32(scores_u32, selected, count, p.topk,
                                   use_fast_select, hist_banks, tg_cand_val,
                                   tg_cand_cnt, sg_totals, sg_offsets, tg_meta,
                                   tid, lane, sg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_multi_scores(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, constant QsaParams &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_t1_multi_fused_impl<false, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      nullptr, p, tg_q, dummy_hist, dummy_cand, dummy_cnt, dummy_tot, dummy_off,
      dummy_meta, tid, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_multi_scores_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_t1_multi_fused_impl<true, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      yarn_table, p, tg_q, dummy_hist, dummy_cand, dummy_cnt, dummy_tot,
      dummy_off, dummy_meta, tid, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_multi_fused(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, constant QsaParams &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];
  qwen4_index_t1_multi_fused_impl<false>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, selected, done_buf,
      nullptr, p, tg_q, hist_banks, tg_cand_val, tg_cand_cnt, sg_totals,
      sg_offsets, tg_meta, tid, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_multi_fused_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, device const uchar *yarn_table,
    constant QsaParams &p, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];
  qwen4_index_t1_multi_fused_impl<true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, selected, done_buf,
      yarn_table, p, tg_q, hist_banks, tg_cand_val, tg_cand_cnt, sg_totals,
      sg_offsets, tg_meta, tid, lane, sg, g, tgs);
}

// Stage-4 P5b-3: 1-Dispatch Zero-Spin Multi-TG Fused T=1..8 Indexer:
// - Grid = {multi_tgs * 256, T}, TG = {256}.
// - TG (g.x == 0, g.y = t) appends raw[p.start + t] & pooled[blk] via
//   qsa_append_pool_row (independent per row, 0 cross-row race) and scores any
//   newly completed blocks b in [prior_blocks .. count_t - 1] locally via
//   qsa_pool_block_to_tg into 256 B `tg_pv` (ZERO spin-wait, ZERO deadlock!).
// - All TGs (g.x = 0..tgs.x-1, g.y = t) compute `tg_q[4*128]` locally in 1 KiB
//   TG SRAM and score all already-committed blocks b in [0 .. prior_blocks - 1].
// - Producer-only fan-in on cacheline-padded `done_buf[t * 32u]` (self-resets
//   to 0u) elects the last TG of row `t` to run coherent(device) uint4 radix
//   top-K selection into `selected + t * p.topk`.
template <bool UseYarn, bool SkipSelect = false>
inline void qwen4_index_bt_multi_fused_impl(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, device const uchar *yarn_table,
    constant QsaParams &p, threadgroup bfloat *tg_q, threadgroup bfloat *tg_pv,
    threadgroup atomic_uint (&hist_banks)[4][256],
    threadgroup uint *tg_cand_val, threadgroup atomic_uint &tg_cand_cnt,
    threadgroup uint (&sg_totals)[2][8], threadgroup uint (&sg_offsets)[2][8],
    threadgroup uint *tg_meta, uint tid, uint lane, uint sg, uint3 g,
    uint3 tgs, int rope_delta = 0) {
  const uint t = g.y;
  if (t >= p.rows)
    return;
  const uint count = (p.start + t + 1u) / p.ratio;
  if (count <= p.topk) {
    if (g.x == 0u && sg == 0u) {
      qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p, t,
                                   lane, rope_delta);
    }
    return;
  }

  if (sg < 4u) {
    qsa_index_query_head_to_tg<UseYarn>(qk, q_weight, tg_q + sg * 128u,
                                        yarn_table, p, sg, lane, t, rope_delta);
  }
  if (g.x == 0u && sg == 4u) {
    qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p, t,
                                 lane, rope_delta);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float div = precise::sqrt(float(p.d));
  const uint l4 = lane * 4u;
  const float4 q0 = float4(float(tg_q[0u + l4]), float(tg_q[1u + l4]),
                           float(tg_q[2u + l4]), float(tg_q[3u + l4]));
  const float4 q1 = float4(float(tg_q[128u + l4]), float(tg_q[129u + l4]),
                           float(tg_q[130u + l4]), float(tg_q[131u + l4]));
  const float4 q2 = float4(float(tg_q[256u + l4]), float(tg_q[257u + l4]),
                           float(tg_q[258u + l4]), float(tg_q[259u + l4]));
  const float4 q3 = float4(float(tg_q[384u + l4]), float(tg_q[385u + l4]),
                           float(tg_q[386u + l4]), float(tg_q[387u + l4]));

  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  device atomic_uint *row_u32 = scores_u32 + ulong(t) * max_blocks_clean;
  const uint prior_blocks = p.start / p.ratio;

  if (g.x == 0u && sg == 0u) {
    for (uint b = prior_blocks; b < count; ++b) {
      qsa_pool_block_to_tg<UseYarn>(qk, k_weight, raw, tg_pv, yarn_table, p,
                                    b * p.ratio, lane, rope_delta);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float4 pv = float4(float(tg_pv[l4]), float(tg_pv[l4 + 1u]),
                               float(tg_pv[l4 + 2u]), float(tg_pv[l4 + 3u]));
      const float4 d0 = q0 * pv;
      const float4 d1 = q1 * pv;
      const float4 d2 = q2 * pv;
      const float4 d3 = q3 * pv;
      float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
      sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
      sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
      sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
      if (lane == 0u) {
        atomic_store_explicit(&row_u32[b],
                              qsa_nonneg_score_bits(precise::divide(sum, div)),
                              memory_order_relaxed);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint stride_b = tgs.x * 8u;
  for (uint b = g.x * 8u + sg; b < prior_blocks; b += stride_b) {
    const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
        pooled + ulong(b) * 128ul)[lane]);
    const float4 d0 = q0 * pv;
    const float4 d1 = q1 * pv;
    const float4 d2 = q2 * pv;
    const float4 d3 = q3 * pv;
    float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
    sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
    sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
    sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
    if (lane == 0u) {
      atomic_store_explicit(&row_u32[b],
                            qsa_nonneg_score_bits(precise::divide(sum, div)),
                            memory_order_relaxed);
    }
  }

  if (SkipSelect) {
    return;
  }

  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint done_slot = t * 32u; // 128-byte cacheline stride per row
    const uint prev = atomic_fetch_add_explicit(&done_buf[done_slot], 1u,
                                                memory_order_relaxed);
    if (prev == tgs.x - 1u) {
      atomic_store_explicit(&done_buf[done_slot], 0u, memory_order_relaxed);
      tg_meta[0] = 1u;
    } else {
      tg_meta[0] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_meta[0] == 0u)
    return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);

  const bool use_fast_select = ((p.max_blocks & 0x80000000u) == 0u);
  qsa_index_select_from_atomic_u32(
      row_u32, selected + ulong(t) * p.topk, count, p.topk, use_fast_select,
      hist_banks, tg_cand_val, tg_cand_cnt, sg_totals, sg_offsets, tg_meta, tid,
      lane, sg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt_multi_scores(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, constant QsaParams &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup bfloat tg_pv[128];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_bt_multi_fused_impl<false, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      nullptr, p, tg_q, tg_pv, dummy_hist, dummy_cand, dummy_cnt, dummy_tot,
      dummy_off, dummy_meta, tid, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt_multi_scores_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup bfloat tg_pv[128];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_bt_multi_fused_impl<true, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      yarn_table, p, tg_q, tg_pv, dummy_hist, dummy_cand, dummy_cnt, dummy_tot,
      dummy_off, dummy_meta, tid, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt_multi_fused(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, constant QsaParams &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup bfloat tg_pv[128];
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];
  qwen4_index_bt_multi_fused_impl<false>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, selected, done_buf,
      nullptr, p, tg_q, tg_pv, hist_banks, tg_cand_val, tg_cand_cnt, sg_totals,
      sg_offsets, tg_meta, tid, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt_multi_fused_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, device const uchar *yarn_table,
    constant QsaParams &p, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup bfloat tg_pv[128];
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];
  qwen4_index_bt_multi_fused_impl<true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, selected, done_buf,
      yarn_table, p, tg_q, tg_pv, hist_banks, tg_cand_val, tg_cand_cnt,
      sg_totals, sg_offsets, tg_meta, tid, lane, sg, g, tgs);
}

// Prep variant that also clears `done_buf[t] = 0u` so `qwen4_index_scores_select`
// can fuse multi-TG scoring + radix selection into 1 dispatch at > 8K context.
[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_zero_done(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, device uint *done_buf, constant QsaParams &p,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (local == 0u && lane == 0u) {
    done_buf[t] = 0u;
  }
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) <= p.topk)
      return;
    qsa_norm_rope<false>(qk, q_weight, query, nullptr, p, t * p.nh + local,
                         lane);
  } else {
    qsa_append_pool_row<false>(qk, k_weight, raw, pooled, nullptr, p, t, lane);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_zero_done_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, device uint *done_buf, device const uchar *yarn_table,
    constant QsaParams &p, uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (local == 0u && lane == 0u) {
    done_buf[t] = 0u;
  }
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) <= p.topk)
      return;
    qsa_norm_rope<false>(qk, q_weight, query, yarn_table, p, t * p.nh + local,
                         lane);
  } else {
    qsa_append_pool_row<true>(qk, k_weight, raw, pooled, yarn_table, p, t,
                              lane);
  }
}

// Multi-TG fused indexer scoring + producer-only fan-in fast radix selection.
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_scores_select(
    device const bfloat *query, device const bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, constant QsaParams &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  const uint t = g.y;
  const uint count = (p.start + t + 1u) / p.ratio;
  if (t >= p.rows || count <= p.topk)
    return;

  const uint stride_b = tgs.x * 8u;
  const uint start_b = g.x * 8u + sg;
  const float div = precise::sqrt(float(p.d));
  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  device atomic_uint *row_u32 = scores_u32 + ulong(t) * max_blocks_clean;

  if (p.nh == 4u && p.d == 128u) {
    device const bfloat *q_row = query + ulong(t) * 512ul;
    const float4 q0 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 0u)[lane]);
    const float4 q1 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 128u)[lane]);
    const float4 q2 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 256u)[lane]);
    const float4 q3 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 384u)[lane]);
    for (uint b = start_b; b < count; b += stride_b) {
      const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
          pooled + ulong(b) * 128ul)[lane]);
      const float4 d0 = q0 * pv;
      const float4 d1 = q1 * pv;
      const float4 d2 = q2 * pv;
      const float4 d3 = q3 * pv;
      float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
      sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
      sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
      sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
      if (lane == 0u) {
        atomic_store_explicit(&row_u32[b],
                              qsa_nonneg_score_bits(precise::divide(sum, div)),
                              memory_order_relaxed);
      }
    }
  } else {
    for (uint b = start_b; b < count; b += stride_b) {
      float sum = 0.0f;
      for (uint h = 0u; h < p.nh; ++h) {
        float dot = 0.0f;
        for (uint j = lane; j < p.d; j += 32u)
          dot = fma(float(query[(ulong(t) * p.nh + h) * p.d + j]),
                    float(pooled[ulong(b) * p.d + j]), dot);
        sum += max(simd_sum(dot), 0.0f);
      }
      if (lane == 0u) {
        atomic_store_explicit(&row_u32[b],
                              qsa_nonneg_score_bits(precise::divide(sum, div)),
                              memory_order_relaxed);
      }
    }
  }

  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];

  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint prev =
        atomic_fetch_add_explicit(&done_buf[t], 1u, memory_order_relaxed);
    if (prev == tgs.x - 1u) {
      atomic_store_explicit(&done_buf[t], 0u, memory_order_relaxed);
      tg_meta[0] = 1u;
    } else {
      tg_meta[0] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_meta[0] == 0u)
    return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);

  const bool use_fast_select = ((p.max_blocks & 0x80000000u) == 0u);
  qsa_index_select_from_atomic_u32(
      row_u32, selected + ulong(t) * p.topk, count, p.topk, use_fast_select,
      hist_banks, tg_cand_val, tg_cand_cnt, sg_totals, sg_offsets, tg_meta, tid,
      lane, sg);
}

// ============================================================================
// Decoupled KV-Accel (ActKV-Lite / KVMem) QSA Indexer Kernels:
// - Keeps `kv_accel = off` kernels 100% untouched.
// - Aggregates native QSA Indexer `max` block score per logical KV page into
//   `page_scores_u32[lpage]` across BOTH resident AND cold evicted pages
//   (`pooled[]` stays resident in UMA, driving native KVMem cold-page recall!).
// - Masks evicted blocks (`pages[lpage] == 0xFFFFFFFFu`) to radix key `0u`
//   (strictly below `0.0f` = `0x80000000u`) during Top-512 block selection.
// ============================================================================
__attribute__((always_inline)) inline uint qsa_kv_accel_lpage(
    uint blk, uint ratio, uint page_tokens) {
  return (ratio == 4u && page_tokens == 64u)
             ? (blk >> 4u)
             : uint((ulong(blk) * ulong(ratio)) / ulong(max(1u, page_tokens)));
}

template <bool UseYarn, bool SkipSelect = false>
inline void qwen4_index_t1_multi_fused_kv_accel_impl(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, constant uint2 &kv_cfg, threadgroup bfloat *tg_q,
    threadgroup atomic_uint (&hist_banks)[4][256],
    threadgroup uint *tg_cand_val, threadgroup atomic_uint &tg_cand_cnt,
    threadgroup uint (&sg_totals)[2][8], threadgroup uint (&sg_offsets)[2][8],
    threadgroup uint *tg_meta, uint tid, uint lane, uint sg, uint3 g,
    uint3 tgs, int rope_delta = 0) {
  if (p.rows == 0u)
    return;
  const uint count = (p.start + 1u) / p.ratio;
  const uint page_tokens = max(1u, kv_cfg.x);
  const bool track_page_scores = ((kv_cfg.y & 1u) != 0u);
  if (count == 0u || (count <= p.topk && !track_page_scores)) {
    if (g.x == 0u && sg == 0u) {
      qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p, 0u,
                                   lane, rope_delta);
    }
    return;
  }

  if (sg < 4u) {
    qsa_index_query_head_to_tg<UseYarn>(qk, q_weight, tg_q + sg * 128u,
                                        yarn_table, p, sg, lane, 0u,
                                        rope_delta);
  }
  if (g.x == 0u && sg == 4u) {
    qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p, 0u,
                                 lane, rope_delta);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  const float div = precise::sqrt(float(p.d));
  const uint l4 = lane * 4u;
  const float4 q0 = float4(float(tg_q[0u + l4]), float(tg_q[1u + l4]),
                           float(tg_q[2u + l4]), float(tg_q[3u + l4]));
  const float4 q1 = float4(float(tg_q[128u + l4]), float(tg_q[129u + l4]),
                           float(tg_q[130u + l4]), float(tg_q[131u + l4]));
  const float4 q2 = float4(float(tg_q[256u + l4]), float(tg_q[257u + l4]),
                           float(tg_q[258u + l4]), float(tg_q[259u + l4]));
  const float4 q3 = float4(float(tg_q[384u + l4]), float(tg_q[385u + l4]),
                           float(tg_q[386u + l4]), float(tg_q[387u + l4]));

  const bool need_select = (count > p.topk);
  const uint last_blk = count - 1u;
  if (g.x == 0u && sg == 0u) {
    const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
        pooled + ulong(last_blk) * 128ul)[lane]);
    const float4 d0 = q0 * pv;
    const float4 d1 = q1 * pv;
    const float4 d2 = q2 * pv;
    const float4 d3 = q3 * pv;
    float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
    sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
    sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
    sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
    if (lane == 0u) {
      const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
      const uint lp = qsa_kv_accel_lpage(last_blk, p.ratio, page_tokens);
      if (track_page_scores) {
        atomic_fetch_max_explicit(&page_scores_u32[lp], raw_u,
                                  memory_order_relaxed);
      }
      if (need_select) {
        const uint rkey =
            (pages[lp] == 0xFFFFFFFFu) ? 0u : (raw_u | 0x80000000u);
        atomic_store_explicit(&scores_u32[last_blk], rkey,
                              memory_order_relaxed);
      }
    }
  }

  const uint stride_b = tgs.x * 8u;
  for (uint b = g.x * 8u + sg; b < last_blk; b += stride_b) {
    const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
        pooled + ulong(b) * 128ul)[lane]);
    const float4 d0 = q0 * pv;
    const float4 d1 = q1 * pv;
    const float4 d2 = q2 * pv;
    const float4 d3 = q3 * pv;
    float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
    sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
    sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
    sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
    if (lane == 0u) {
      const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
      const uint lp = qsa_kv_accel_lpage(b, p.ratio, page_tokens);
      if (track_page_scores) {
        atomic_fetch_max_explicit(&page_scores_u32[lp], raw_u,
                                  memory_order_relaxed);
      }
      if (need_select) {
        const uint rkey =
            (pages[lp] == 0xFFFFFFFFu) ? 0u : (raw_u | 0x80000000u);
        atomic_store_explicit(&scores_u32[b], rkey, memory_order_relaxed);
      }
    }
  }

  if (SkipSelect) {
    return;
  }

  if (!need_select)
    return;

  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint prev =
        atomic_fetch_add_explicit(&done_buf[0], 1u, memory_order_relaxed);
    if (prev == tgs.x - 1u) {
      atomic_store_explicit(&done_buf[0], 0u, memory_order_relaxed);
      tg_meta[0] = 1u;
    } else {
      tg_meta[0] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_meta[0] == 0u)
    return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);

  const bool use_fast_select = ((p.max_blocks & 0x80000000u) == 0u);
  qsa_index_select_from_atomic_u32(scores_u32, selected, count, p.topk,
                                   use_fast_select, hist_banks, tg_cand_val,
                                   tg_cand_cnt, sg_totals, sg_offsets, tg_meta,
                                   tid, lane, sg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_multi_scores_kv_accel(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParams &p,
    constant uint2 &kv_cfg, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_t1_multi_fused_kv_accel_impl<false, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr, pages,
      page_scores_u32, nullptr, p, kv_cfg, tg_q, dummy_hist, dummy_cand,
      dummy_cnt, dummy_tot, dummy_off, dummy_meta, tid, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_multi_scores_kv_accel_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, constant uint2 &kv_cfg,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_t1_multi_fused_kv_accel_impl<true, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr, pages,
      page_scores_u32, yarn_table, p, kv_cfg, tg_q, dummy_hist, dummy_cand,
      dummy_cnt, dummy_tot, dummy_off, dummy_meta, tid, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_multi_fused_kv_accel(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParams &p,
    constant uint2 &kv_cfg, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];
  qwen4_index_t1_multi_fused_kv_accel_impl<false>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, selected, done_buf, pages,
      page_scores_u32, nullptr, p, kv_cfg, tg_q, hist_banks, tg_cand_val,
      tg_cand_cnt, sg_totals, sg_offsets, tg_meta, tid, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_multi_fused_kv_accel_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, constant uint2 &kv_cfg,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];
  qwen4_index_t1_multi_fused_kv_accel_impl<true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, selected, done_buf, pages,
      page_scores_u32, yarn_table, p, kv_cfg, tg_q, hist_banks, tg_cand_val,
      tg_cand_cnt, sg_totals, sg_offsets, tg_meta, tid, lane, sg, g, tgs);
}

template <bool UseYarn, bool SkipSelect = false>
inline void qwen4_index_bt_multi_fused_kv_accel_impl(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, constant uint2 &kv_cfg, threadgroup bfloat *tg_q,
    threadgroup bfloat *tg_pv, threadgroup atomic_uint (&hist_banks)[4][256],
    threadgroup uint *tg_cand_val, threadgroup atomic_uint &tg_cand_cnt,
    threadgroup uint (&sg_totals)[2][8], threadgroup uint (&sg_offsets)[2][8],
    threadgroup uint *tg_meta, uint tid, uint lane, uint sg, uint3 g,
    uint3 tgs, int rope_delta = 0) {
  const uint t = g.y;
  if (t >= p.rows)
    return;
  const uint count = (p.start + t + 1u) / p.ratio;
  const uint page_tokens = max(1u, kv_cfg.x);
  const bool track_page_scores = ((kv_cfg.y & 1u) != 0u) && (t + 32u >= p.rows);
  if (count == 0u || (count <= p.topk && !track_page_scores)) {
    if (g.x == 0u && sg == 0u) {
      qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p, t,
                                   lane, rope_delta);
    }
    return;
  }

  if (sg < 4u) {
    qsa_index_query_head_to_tg<UseYarn>(qk, q_weight, tg_q + sg * 128u,
                                        yarn_table, p, sg, lane, t, rope_delta);
  }
  if (g.x == 0u && sg == 4u) {
    qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p, t,
                                 lane, rope_delta);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float div = precise::sqrt(float(p.d));
  const uint l4 = lane * 4u;
  const float4 q0 = float4(float(tg_q[0u + l4]), float(tg_q[1u + l4]),
                           float(tg_q[2u + l4]), float(tg_q[3u + l4]));
  const float4 q1 = float4(float(tg_q[128u + l4]), float(tg_q[129u + l4]),
                           float(tg_q[130u + l4]), float(tg_q[131u + l4]));
  const float4 q2 = float4(float(tg_q[256u + l4]), float(tg_q[257u + l4]),
                           float(tg_q[258u + l4]), float(tg_q[259u + l4]));
  const float4 q3 = float4(float(tg_q[384u + l4]), float(tg_q[385u + l4]),
                           float(tg_q[386u + l4]), float(tg_q[387u + l4]));

  const bool need_select = (count > p.topk);
  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  device atomic_uint *row_u32 = scores_u32 + ulong(t) * max_blocks_clean;
  const uint prior_blocks = p.start / p.ratio;

  if (g.x == 0u && sg == 0u) {
    for (uint b = prior_blocks; b < count; ++b) {
      qsa_pool_block_to_tg<UseYarn>(qk, k_weight, raw, tg_pv, yarn_table, p,
                                    b * p.ratio, lane, rope_delta);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float4 pv = float4(float(tg_pv[l4]), float(tg_pv[l4 + 1u]),
                               float(tg_pv[l4 + 2u]), float(tg_pv[l4 + 3u]));
      const float4 d0 = q0 * pv;
      const float4 d1 = q1 * pv;
      const float4 d2 = q2 * pv;
      const float4 d3 = q3 * pv;
      float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
      sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
      sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
      sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
      if (lane == 0u) {
        const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
        const uint lp = qsa_kv_accel_lpage(b, p.ratio, page_tokens);
        if (track_page_scores) {
          atomic_fetch_max_explicit(&page_scores_u32[lp], raw_u,
                                    memory_order_relaxed);
        }
        if (need_select) {
          const uint rkey =
              (pages[lp] == 0xFFFFFFFFu) ? 0u : (raw_u | 0x80000000u);
          atomic_store_explicit(&row_u32[b], rkey, memory_order_relaxed);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint stride_b = tgs.x * 8u;
  for (uint b = g.x * 8u + sg; b < prior_blocks; b += stride_b) {
    const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
        pooled + ulong(b) * 128ul)[lane]);
    const float4 d0 = q0 * pv;
    const float4 d1 = q1 * pv;
    const float4 d2 = q2 * pv;
    const float4 d3 = q3 * pv;
    float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
    sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
    sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
    sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
    if (lane == 0u) {
      const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
      const uint lp = qsa_kv_accel_lpage(b, p.ratio, page_tokens);
      if (track_page_scores) {
        atomic_fetch_max_explicit(&page_scores_u32[lp], raw_u,
                                  memory_order_relaxed);
      }
      if (need_select) {
        const uint rkey =
            (pages[lp] == 0xFFFFFFFFu) ? 0u : (raw_u | 0x80000000u);
        atomic_store_explicit(&row_u32[b], rkey, memory_order_relaxed);
      }
    }
  }

  if (SkipSelect) {
    return;
  }

  if (!need_select)
    return;

  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint done_slot = t * 32u;
    const uint prev = atomic_fetch_add_explicit(&done_buf[done_slot], 1u,
                                                memory_order_relaxed);
    if (prev == tgs.x - 1u) {
      atomic_store_explicit(&done_buf[done_slot], 0u, memory_order_relaxed);
      tg_meta[0] = 1u;
    } else {
      tg_meta[0] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_meta[0] == 0u)
    return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);

  const bool use_fast_select = ((p.max_blocks & 0x80000000u) == 0u);
  qsa_index_select_from_atomic_u32(
      row_u32, selected + ulong(t) * p.topk, count, p.topk, use_fast_select,
      hist_banks, tg_cand_val, tg_cand_cnt, sg_totals, sg_offsets, tg_meta, tid,
      lane, sg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt_multi_scores_kv_accel(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParams &p,
    constant uint2 &kv_cfg, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup bfloat tg_pv[128];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_bt_multi_fused_kv_accel_impl<false, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr, pages,
      page_scores_u32, nullptr, p, kv_cfg, tg_q, tg_pv, dummy_hist, dummy_cand,
      dummy_cnt, dummy_tot, dummy_off, dummy_meta, tid, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt_multi_scores_kv_accel_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, constant uint2 &kv_cfg,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup bfloat tg_pv[128];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_bt_multi_fused_kv_accel_impl<true, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr, pages,
      page_scores_u32, yarn_table, p, kv_cfg, tg_q, tg_pv, dummy_hist,
      dummy_cand, dummy_cnt, dummy_tot, dummy_off, dummy_meta, tid, lane, sg,
      g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt_multi_fused_kv_accel(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParams &p,
    constant uint2 &kv_cfg, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup bfloat tg_pv[128];
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];
  qwen4_index_bt_multi_fused_kv_accel_impl<false>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, selected, done_buf, pages,
      page_scores_u32, nullptr, p, kv_cfg, tg_q, tg_pv, hist_banks, tg_cand_val,
      tg_cand_cnt, sg_totals, sg_offsets, tg_meta, tid, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt_multi_fused_kv_accel_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, constant uint2 &kv_cfg,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup bfloat tg_pv[128];
  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];
  qwen4_index_bt_multi_fused_kv_accel_impl<true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, selected, done_buf, pages,
      page_scores_u32, yarn_table, p, kv_cfg, tg_q, tg_pv, hist_banks,
      tg_cand_val, tg_cand_cnt, sg_totals, sg_offsets, tg_meta, tid, lane, sg,
      g, tgs);
}

// ============================================================================
// [MODEL:Qwen4-35B-A3B] Stage 5 Work Item 1A: M=2..8 Shared Pooled-Key Indexer
// - Caches `inv_freq` ONCE per lane (1 pow instead of 64) and shares RoPE
//   `(cs, sn, mscale)` across all 4 heads & both rotary halves (0-ULP exact!).
// - Dedicated TG 0 handles `append_pool` + newly completed blocks (`<= 3`) in
//   parallel from `tg_new_pv` without re-pooling; TGs `1..tgs.x-1` split
//   `prior_blocks` cleanly with plain coalesced `device uint*` score stores.
// ============================================================================
template <bool UseYarn>
__attribute__((always_inline)) inline void qsa_bt8_sincos_for_pos(
    device const uchar *yarn_table, uint pos, uint j,
    float inv_freq_j, thread float &cs, thread float &sn, thread float &mscale,
    thread bool &use_mscale) {
  mscale = 1.0f;
  use_mscale = false;
  if (UseYarn && yarn_table != nullptr) {
    const RopeYarnGpuHeader hdr =
        *reinterpret_cast<device const RopeYarnGpuHeader *>(yarn_table);
    if (((hdr.flags & (kRopeYarnFlagActive | kRopeYarnFlagExact2Pi)) != 0u) &&
        j < hdr.half_rotary_dim) {
      device const RopeYarnFreqPair *entries =
          reinterpret_cast<device const RopeYarnFreqPair *>(yarn_table + 16ul);
      const RopeYarnFreqPair fp = entries[j];
      rope_exact_sincos_from_turns_hilo(pos, fp.freq_over_2pi_hi,
                                        fp.freq_over_2pi_lo, cs, sn);
      if ((hdr.flags & kRopeYarnFlagActive) != 0u && hdr.mscale > 0.0f &&
          isfinite(hdr.mscale)) {
        mscale = hdr.mscale;
      }
      use_mscale = (mscale != 1.0f);
      return;
    }
  }
  const float angle = float(pos) * inv_freq_j;
  cs = precise::cos(angle);
  sn = precise::sin(angle);
}

// Fast 0-ULP bit-exact Q head norm+RoPE for d == 128, rotary == 64 using
// precomputed `(cs, sn, mscale, use_mscale)` for `j = lane` (shared across
// both rotary halves d=lane & d=lane+32 and across all 4 heads of token `t`!).
__attribute__((always_inline)) inline void qsa_bt8_qhead_to_tg_d128(
    device const bfloat *qk, device const bfloat *qw, threadgroup bfloat *dst,
    constant QsaParams &p, uint head, uint lane, uint t, float cs, float sn,
    float mscale, bool use_mscale) {
  const ulong base = (ulong(t) * (p.nh + 1u) + ulong(head)) * 128ul;
  const float x0 = float(qk[base + lane]);
  const float x1 = float(qk[base + lane + 32u]);
  const float x2 = float(qk[base + lane + 64u]);
  const float x3 = float(qk[base + lane + 96u]);
  const float ss = fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3)));
  const float inv = precise::rsqrt(simd_sum(ss) / 128.0f + p.eps);
  {
#pragma clang fp contract(off)
    const bfloat a0 = bfloat((1.0f + float(qw[lane])) * (x0 * inv));
    const bfloat a1 = bfloat((1.0f + float(qw[lane + 32u])) * (x1 * inv));
    const bfloat a2 = bfloat((1.0f + float(qw[lane + 64u])) * (x2 * inv));
    const bfloat a3 = bfloat((1.0f + float(qw[lane + 96u])) * (x3 * inv));
    if (use_mscale) {
      const bfloat c_bf = bfloat(cs * mscale);
      const bfloat s_bf = bfloat(sn * mscale);
      dst[lane] = a0 * c_bf + (-a1) * s_bf;
      dst[lane + 32u] = a1 * c_bf + a0 * s_bf;
    } else {
      const float fa0 = float(a0), fa1 = float(a1);
      dst[lane] = bfloat(fa0 * cs + (-fa1) * sn);
      dst[lane + 32u] = bfloat(fa1 * cs + fa0 * sn);
    }
    dst[lane + 64u] = a2;
    dst[lane + 96u] = a3;
  }
}

template <bool UseYarn, uint MaxNewSlots = 3u>
__attribute__((always_inline)) inline void qsa_bt8_append_pool_row_d128(
    device const bfloat *qk, device const bfloat *kw, device bfloat *raw,
    device bfloat *pooled, threadgroup bfloat *tg_new_pv, uint prior_blocks,
    device const uchar *yarn_table, constant QsaParams &p, uint t, uint lane,
    float inv_freq_j, int rope_delta = 0) {
  const uint cur_pos = p.start + t;
  const ulong qk_k_base = (ulong(t) * (p.nh + 1u) + p.nh) * 128ul;
  const ulong raw_cur_base = ulong(cur_pos & kQsaIndexRawRingMask) * 128ul;
  raw[raw_cur_base + lane] = qk[qk_k_base + lane];
  raw[raw_cur_base + lane + 32u] = qk[qk_k_base + lane + 32u];
  raw[raw_cur_base + lane + 64u] = qk[qk_k_base + lane + 64u];
  raw[raw_cur_base + lane + 96u] = qk[qk_k_base + lane + 96u];
  if (((cur_pos + 1u) & 3u) != 0u)
    return;
  const uint blk_pos = cur_pos - 3u;
  const uint blk_idx = blk_pos >> 2u;
  const ulong dest = ulong(blk_idx) * 128ul;
  const float v0 = qsa_fused_pool_val(qk, raw, blk_pos, lane, p);
  const float v1 = qsa_fused_pool_val(qk, raw, blk_pos, lane + 32u, p);
  const float v2 = qsa_fused_pool_val(qk, raw, blk_pos, lane + 64u, p);
  const float v3 = qsa_fused_pool_val(qk, raw, blk_pos, lane + 96u, p);
  const float ss = fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3)));
  const float inv = precise::rsqrt(simd_sum(ss) / 128.0f + p.eps);
  float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
  bool use_mscale = false;
  const uint rpos = uint(max(0, int(blk_pos) + rope_delta));
  qsa_bt8_sincos_for_pos<UseYarn>(yarn_table, rpos, lane, inv_freq_j,
                                  cs, sn, mscale, use_mscale);
  bfloat o0, o1, a2, a3;
  {
#pragma clang fp contract(off)
    const bfloat a0 = bfloat((1.0f + float(kw[lane])) * (v0 * inv));
    const bfloat a1 = bfloat((1.0f + float(kw[lane + 32u])) * (v1 * inv));
    a2 = bfloat((1.0f + float(kw[lane + 64u])) * (v2 * inv));
    a3 = bfloat((1.0f + float(kw[lane + 96u])) * (v3 * inv));
    if (use_mscale) {
      const bfloat c_bf = bfloat(cs * mscale);
      const bfloat s_bf = bfloat(sn * mscale);
      o0 = a0 * c_bf + (-a1) * s_bf;
      o1 = a1 * c_bf + a0 * s_bf;
    } else {
      const float fa0 = float(a0), fa1 = float(a1);
      o0 = bfloat(fa0 * cs + (-fa1) * sn);
      o1 = bfloat(fa1 * cs + fa0 * sn);
    }
  }
  pooled[dest + lane] = o0;
  pooled[dest + lane + 32u] = o1;
  pooled[dest + lane + 64u] = a2;
  pooled[dest + lane + 96u] = a3;
  if (MaxNewSlots > 0u && tg_new_pv != nullptr && blk_idx >= prior_blocks) {
    const uint slot = blk_idx - prior_blocks;
    if (slot < MaxNewSlots) {
      threadgroup bfloat *dst_pv = tg_new_pv + slot * 128u;
      dst_pv[lane] = o0;
      dst_pv[lane + 32u] = o1;
      dst_pv[lane + 64u] = a2;
      dst_pv[lane + 96u] = a3;
    }
  }
}

template <bool UseYarn, bool KvAccel, uint MaxRows = 8u, uint MaxNewSlots = 3u>
inline void qwen4_index_bt8_shared_scores_impl(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, uint2 kv_cfg, threadgroup bfloat *tg_q,
    threadgroup bfloat *tg_new_pv, uint lane, uint sg, uint3 g, uint3 tgs,
    int rope_delta = 0) {
  const uint rows = p.rows;
  if (rows == 0u || rows > MaxRows)
    return;
  const uint page_tokens = KvAccel ? max(1u, kv_cfg.x) : 1u;
  const bool track_page_scores = KvAccel && ((kv_cfg.y & 1u) != 0u);
  const bool fast_d128_r64 = (p.d == 128u && p.rotary == 64u && p.ratio == 4u);

  uint active_mask = 0u;
  uint select_mask = 0u;
  for (uint t = 0u; t < rows; ++t) {
    const uint cnt_t = (p.start + t + 1u) / p.ratio;
    if (cnt_t > p.topk) {
      select_mask |= (1u << t);
      active_mask |= (1u << t);
    } else if (track_page_scores && cnt_t > 0u) {
      active_mask |= (1u << t);
    }
  }

  const float inv_freq_j =
      fast_d128_r64 ? qwen4_inv_freq(p.theta, lane, 32u) : 0.0f;
  const uint prior_blocks = p.start / p.ratio;
  const uint max_count = (p.start + rows) / p.ratio;

  if (active_mask == 0u) {
    if (g.x == 0u) {
      for (uint r = sg; r < rows; r += 8u) {
        if (fast_d128_r64) {
          qsa_bt8_append_pool_row_d128<UseYarn, MaxNewSlots>(
              qk, k_weight, raw, pooled, nullptr, prior_blocks, yarn_table, p,
              r, lane, inv_freq_j, rope_delta);
        } else {
          qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p,
                                       r, lane, rope_delta);
        }
      }
    }
    return;
  }

  // Stage Q[t, h=0..3, 128] using 1 SG per token `t` (8 SGs = up to 8 tokens
  // per wave, 1 cos/sin per token shared across all 4 heads!).
  for (uint r = sg; r < rows; r += 8u) {
    if (((active_mask >> r) & 1u) != 0u) {
      if (fast_d128_r64) {
        float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
        bool use_mscale = false;
        const uint rpos = uint(max(0, int(p.start + r) + rope_delta));
        qsa_bt8_sincos_for_pos<UseYarn>(yarn_table, rpos, lane,
                                        inv_freq_j, cs, sn, mscale, use_mscale);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 4u; ++h) {
          qsa_bt8_qhead_to_tg_d128(qk, q_weight, tg_q + r * 512u + h * 128u, p,
                                   h, lane, r, cs, sn, mscale, use_mscale);
        }
      } else {
        for (uint h = 0u; h < 4u; ++h) {
          qsa_index_query_head_to_tg<UseYarn>(
              qk, q_weight, tg_q + r * 512u + h * 128u, yarn_table, p, h, lane,
              r, rope_delta);
        }
      }
    }
  }
  if (g.x == 0u) {
    for (uint r = sg; r < rows; r += 8u) {
      if (fast_d128_r64) {
        qsa_bt8_append_pool_row_d128<UseYarn, MaxNewSlots>(
            qk, k_weight, raw, pooled, tg_new_pv, prior_blocks, yarn_table, p,
            r, lane, inv_freq_j, rope_delta);
      } else {
        qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p,
                                     r, lane, rope_delta);
      }
    }
  }
  if (MaxNewSlots == 0u && g.x == 0u) {
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  } else {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float div = precise::sqrt(float(p.d));
  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  threadgroup const bfloat4 *tg_q4 =
      reinterpret_cast<threadgroup const bfloat4 *>(tg_q);

  // TG 0 handles newly completed blocks [prior_blocks .. max_count - 1] in
  // parallel across SGs (0 extra DRAM pool pass when tg_new_pv != nullptr).
  if (g.x == 0u) {
    const uint n_new = (max_count > prior_blocks) ? (max_count - prior_blocks) : 0u;
    if (fast_d128_r64) {
      if (sg < n_new) {
        const uint b = prior_blocks + sg;
        const float4 pv = (MaxNewSlots > 0u)
            ? float4(reinterpret_cast<threadgroup const bfloat4 *>(
                  tg_new_pv + sg * 128u)[lane])
            : float4(reinterpret_cast<device const bfloat4 *>(
                  pooled + ulong(b) * 128ul)[lane]);
        const uint lp = KvAccel ? qsa_kv_accel_lpage(b, p.ratio, page_tokens) : 0u;
        const bool evicted =
            (KvAccel && lane == 0u) ? (pages[lp] == 0xFFFFFFFFu) : false;
        uint max_raw_u = 0u;
        bool any_track = false;
        for (uint t = 0u; t < rows; ++t) {
          if (((active_mask >> t) & 1u) == 0u)
            continue;
          const uint cnt_t = (p.start + t + 1u) / p.ratio;
          if (b >= cnt_t)
            continue;
          const uint q_base = t * 128u + lane;
          const float4 d0 = float4(tg_q4[q_base + 0u]) * pv;
          float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
          const float4 d1 = float4(tg_q4[q_base + 32u]) * pv;
          sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
          const float4 d2 = float4(tg_q4[q_base + 64u]) * pv;
          sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
          const float4 d3 = float4(tg_q4[q_base + 96u]) * pv;
          sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
          if (lane == 0u) {
            const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
            if (KvAccel) {
              if (track_page_scores) {
                max_raw_u = max(max_raw_u, raw_u);
                any_track = true;
              }
              if (((select_mask >> t) & 1u) != 0u) {
                scores_u32[ulong(t) * max_blocks_clean + b] =
                    evicted ? 0u : (raw_u | 0x80000000u);
              }
            } else {
              scores_u32[ulong(t) * max_blocks_clean + b] = raw_u;
            }
          }
        }
        if (KvAccel && any_track && lane == 0u) {
          atomic_fetch_max_explicit(&page_scores_u32[lp], max_raw_u,
                                    memory_order_relaxed);
        }
      }
    } else if (sg == 0u) {
      const uint l4 = lane * 4u;
      for (uint b = prior_blocks; b < max_count; ++b) {
        float4 pv;
        if (MaxNewSlots > 0u) {
          qsa_pool_block_to_tg<UseYarn>(qk, k_weight, raw, tg_new_pv, yarn_table,
                                        p, b * p.ratio, lane);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          pv = float4(float(tg_new_pv[l4]), float(tg_new_pv[l4 + 1u]),
                      float(tg_new_pv[l4 + 2u]), float(tg_new_pv[l4 + 3u]));
        } else {
          pv = float4(reinterpret_cast<device const bfloat4 *>(
              pooled + ulong(b) * 128ul)[lane]);
        }
        const uint lp = KvAccel ? qsa_kv_accel_lpage(b, p.ratio, page_tokens) : 0u;
        const bool evicted =
            (KvAccel && lane == 0u) ? (pages[lp] == 0xFFFFFFFFu) : false;
        uint max_raw_u = 0u;
        bool any_track = false;
        for (uint t = 0u; t < rows; ++t) {
          if (((active_mask >> t) & 1u) == 0u)
            continue;
          const uint cnt_t = (p.start + t + 1u) / p.ratio;
          if (b >= cnt_t)
            continue;
          const uint q_base = t * 128u + lane;
          const float4 d0 = float4(tg_q4[q_base + 0u]) * pv;
          float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
          const float4 d1 = float4(tg_q4[q_base + 32u]) * pv;
          sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
          const float4 d2 = float4(tg_q4[q_base + 64u]) * pv;
          sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
          const float4 d3 = float4(tg_q4[q_base + 96u]) * pv;
          sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
          if (lane == 0u) {
            const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
            if (KvAccel) {
              if (track_page_scores) {
                max_raw_u = max(max_raw_u, raw_u);
                any_track = true;
              }
              if (((select_mask >> t) & 1u) != 0u) {
                scores_u32[ulong(t) * max_blocks_clean + b] =
                    evicted ? 0u : (raw_u | 0x80000000u);
              }
            } else {
              scores_u32[ulong(t) * max_blocks_clean + b] = raw_u;
            }
          }
        }
        if (KvAccel && any_track && lane == 0u) {
          atomic_fetch_max_explicit(&page_scores_u32[lp], max_raw_u,
                                    memory_order_relaxed);
        }
        if (MaxNewSlots > 0u) {
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
    if (tgs.x > 1u)
      return;
  }

  const uint worker_tg = (tgs.x > 1u) ? (g.x - 1u) : 0u;
  const uint worker_cnt = (tgs.x > 1u) ? (tgs.x - 1u) : 1u;
  const uint stride_b = worker_cnt * 8u;
  for (uint b = worker_tg * 8u + sg; b < prior_blocks; b += stride_b) {
    const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
        pooled + ulong(b) * 128ul)[lane]);
    const uint lp = KvAccel ? qsa_kv_accel_lpage(b, p.ratio, page_tokens) : 0u;
    const bool evicted =
        (KvAccel && lane == 0u) ? (pages[lp] == 0xFFFFFFFFu) : false;
    uint max_raw_u = 0u;
    for (uint t = 0u; t < rows; ++t) {
      if (((active_mask >> t) & 1u) == 0u)
        continue;
      const uint q_base = t * 128u + lane;
      const float4 d0 = float4(tg_q4[q_base + 0u]) * pv;
      float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
      const float4 d1 = float4(tg_q4[q_base + 32u]) * pv;
      sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
      const float4 d2 = float4(tg_q4[q_base + 64u]) * pv;
      sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
      const float4 d3 = float4(tg_q4[q_base + 96u]) * pv;
      sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
      if (lane == 0u) {
        const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
        if (KvAccel) {
          if (track_page_scores) {
            max_raw_u = max(max_raw_u, raw_u);
          }
          if (((select_mask >> t) & 1u) != 0u) {
            scores_u32[ulong(t) * max_blocks_clean + b] =
                evicted ? 0u : (raw_u | 0x80000000u);
          }
        } else {
          scores_u32[ulong(t) * max_blocks_clean + b] = raw_u;
        }
      }
    }
    if (KvAccel && track_page_scores && lane == 0u) {
      atomic_fetch_max_explicit(&page_scores_u32[lp], max_raw_u,
                                memory_order_relaxed);
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt8_shared_scores_kv_accel(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParams &p,
    constant uint2 &kv_cfg, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[8 * 512];
  threadgroup bfloat tg_new_pv[3 * 128];
  qwen4_index_bt8_shared_scores_impl<false, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, pages, page_scores_u32,
      nullptr, p, kv_cfg, tg_q, tg_new_pv, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt8_shared_scores_kv_accel_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, constant uint2 &kv_cfg,
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[8 * 512];
  threadgroup bfloat tg_new_pv[3 * 128];
  qwen4_index_bt8_shared_scores_impl<true, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, pages, page_scores_u32,
      yarn_table, p, kv_cfg, tg_q, tg_new_pv, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt8_shared_scores(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, constant QsaParams &p,
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[8 * 512];
  threadgroup bfloat tg_new_pv[3 * 128];
  qwen4_index_bt8_shared_scores_impl<false, false>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      nullptr, p, uint2(64u, 0u), tg_q, tg_new_pv, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt8_shared_scores_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[8 * 512];
  threadgroup bfloat tg_new_pv[3 * 128];
  qwen4_index_bt8_shared_scores_impl<true, false>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      yarn_table, p, uint2(64u, 0u), tg_q, tg_new_pv, lane, sg, g, tgs);
}

// [MODEL:Qwen3.8-Flash-Next] WI6.8a: T=9..16 Shared Pooled-Key Indexer (0-ULP bit-exact, 16,384 B TG SRAM).
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt16_shared_scores_kv_accel(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParams &p,
    constant uint2 &kv_cfg, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[16 * 512];
  qwen4_index_bt8_shared_scores_impl<false, true, 16u, 0u>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, pages, page_scores_u32,
      nullptr, p, kv_cfg, tg_q, nullptr, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt16_shared_scores_kv_accel_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, constant uint2 &kv_cfg,
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[16 * 512];
  qwen4_index_bt8_shared_scores_impl<true, true, 16u, 0u>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, pages, page_scores_u32,
      yarn_table, p, kv_cfg, tg_q, nullptr, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt16_shared_scores(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, constant QsaParams &p,
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[16 * 512];
  qwen4_index_bt8_shared_scores_impl<false, false, 16u, 0u>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      nullptr, p, uint2(64u, 0u), tg_q, nullptr, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt16_shared_scores_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uchar *yarn_table,
    constant QsaParams &p, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[16 * 512];
  qwen4_index_bt8_shared_scores_impl<true, false, 16u, 0u>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      yarn_table, p, uint2(64u, 0u), tg_q, nullptr, lane, sg, g, tgs);
}

template <bool UseYarn, bool KvAccel, uint MaxRows = 16u>
inline void qwen4_index_bt16_shared_scores_tree_impl(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device const bfloat *raw,
    device bfloat *tree_k, device const bfloat *pooled, device uint *scores_u32,
    device const uint *pages, device atomic_uint *page_scores_u32,
    device const SpecTreeRow *tree_rows, device const uchar *yarn_table,
    constant QsaParams &p, uint2 kv_cfg, threadgroup bfloat *tg_q, uint lane,
    uint sg, uint3 g, uint3 tgs) {
  const uint rows = p.rows;
  if (rows == 0u || rows > MaxRows)
    return;
  if (g.x == 0u) {
    for (uint r = sg; r < rows; r += 8u) {
      const ulong src = (ulong(r) * (p.nh + 1u) + p.nh) * p.d;
      const ulong dst = ulong(r) * p.d;
      for (uint d = lane; d < p.d; d += 32u) {
        tree_k[dst + d] = qk[src + d];
      }
    }
  }
  const uint prior_blocks = p.start / p.ratio;
  const uint max_complete = (p.start + rows) / p.ratio;
  const uint page_tokens = KvAccel ? max(1u, kv_cfg.x) : 1u;
  const bool track_page_scores = KvAccel && ((kv_cfg.y & 1u) != 0u);
  const bool do_select = (max_complete > p.topk);
  if (max_complete == 0u || (!do_select && !track_page_scores))
    return;

  const bool fast_d128_r64 = (p.d == 128u && p.rotary == 64u);
  const float inv_freq_j =
      fast_d128_r64 ? qwen4_inv_freq(p.theta, lane, 32u) : 0.0f;
  for (uint r = sg; r < rows; r += 8u) {
    const uint rpos = p.start + uint(tree_rows[r].depth);
    if (fast_d128_r64) {
      float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
      bool use_mscale = false;
      qsa_bt8_sincos_for_pos<UseYarn>(yarn_table, rpos, lane, inv_freq_j, cs,
                                      sn, mscale, use_mscale);
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 4u; ++h) {
        qsa_bt8_qhead_to_tg_d128(qk, q_weight, tg_q + r * 512u + h * 128u, p, h,
                                 lane, r, cs, sn, mscale, use_mscale);
      }
    } else {
      for (uint h = 0u; h < p.nh; ++h) {
        // Fallback general RoPE using delta = depth - r so pos = p.start + depth.
        qsa_index_query_head_to_tg<UseYarn>(
            qk, q_weight, tg_q + r * p.nh * p.d + h * p.d, yarn_table, p, h,
            lane, r, int(tree_rows[r].depth) - int(r));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float div = precise::sqrt(float(p.d));
  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  if (g.x == 0u) {
    const uint half_dim = p.rotary / 2u;
    for (uint r = sg; r < rows; r += 8u) {
      const uint rd = min(uint(tree_rows[r].depth), 15u);
      const uint complete_r = (p.start + rd + 1u) / p.ratio;
      if (complete_r <= prior_blocks ||
          (complete_r <= p.topk && !track_page_scores)) {
        continue;
      }
      ulong d2r_packed = 0ul;
      uint cur = r;
      for (int dd = int(rd); dd >= 0; --dd) {
        d2r_packed |= (ulong(cur & 15u) << (uint(dd) * 4u));
        cur = uint(tree_rows[cur].parent);
      }
      const bool row_select = (complete_r > p.topk);
      for (uint b = prior_blocks; b < complete_r; ++b) {
        const uint blk_pos = b * p.ratio;
        const uint lp =
            KvAccel ? qsa_kv_accel_lpage(b, p.ratio, page_tokens) : 0u;
        const bool evicted =
            (KvAccel && lane == 0u) ? (pages[lp] == 0xFFFFFFFFu) : false;
        auto pool_dim = [&](uint dim) -> float {
          float acc_p = 0.0f;
          for (uint k = 0u; k < p.ratio; ++k) {
            const uint lpos = blk_pos + k;
            const uint t_row = uint((d2r_packed >> ((lpos - p.start) * 4u)) & 15ul);
            acc_p +=
                (lpos < p.start)
                    ? float(
                          raw[ulong(lpos & kQsaIndexRawRingMask) * p.d + dim])
                    : float(qk[(ulong(t_row) * (p.nh + 1u) + p.nh) * p.d + dim]);
          }
          return float(bfloat(acc_p / float(p.ratio)));
        };
        float sum_r = 0.0f;
        if (p.nh == 4u && fast_d128_r64) {
          const float v0 = pool_dim(lane + 0u);
          const float v1 = pool_dim(lane + 32u);
          const float v2 = pool_dim(lane + 64u);
          const float v3 = pool_dim(lane + 96u);
          const float ss = fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3)));
          const float inv = precise::rsqrt(simd_sum(ss) / 128.0f + p.eps);
          float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
          bool use_mscale = false;
          qsa_bt8_sincos_for_pos<UseYarn>(yarn_table, blk_pos, lane, inv_freq_j,
                                          cs, sn, mscale, use_mscale);
          bfloat o0, o1, o2, o3;
          {
#pragma clang fp contract(off)
            const bfloat a0 =
                bfloat((1.0f + float(k_weight[lane])) * (v0 * inv));
            const bfloat a1 =
                bfloat((1.0f + float(k_weight[lane + 32u])) * (v1 * inv));
            o2 = bfloat((1.0f + float(k_weight[lane + 64u])) * (v2 * inv));
            o3 = bfloat((1.0f + float(k_weight[lane + 96u])) * (v3 * inv));
            if (use_mscale) {
              const bfloat c_bf = bfloat(cs * mscale);
              const bfloat s_bf = bfloat(sn * mscale);
              o0 = a0 * c_bf + (-a1) * s_bf;
              o1 = a1 * c_bf + a0 * s_bf;
            } else {
              const float fa0 = float(a0), fa1 = float(a1);
              o0 = bfloat(fa0 * cs + (-fa1) * sn);
              o1 = bfloat(fa1 * cs + fa0 * sn);
            }
          }
          const float fo0 = float(o0), fo1 = float(o1), fo2 = float(o2),
                      fo3 = float(o3);
          #pragma clang loop unroll(full)
          for (uint h = 0u; h < 4u; ++h) {
            threadgroup const bfloat *qh = tg_q + r * 512u + h * 128u;
            float dot = fma(float(qh[lane + 0u]), fo0, 0.0f);
            dot = fma(float(qh[lane + 32u]), fo1, dot);
            dot = fma(float(qh[lane + 64u]), fo2, dot);
            dot = fma(float(qh[lane + 96u]), fo3, dot);
            sum_r += max(simd_sum(dot), 0.0f);
          }
        } else {
          float ss = 0.0f;
          for (uint d = lane; d < p.d; d += 32u) {
            const float v = pool_dim(d);
            ss = fma(v, v, ss);
          }
          const float inv = precise::rsqrt(simd_sum(ss) / float(p.d) + p.eps);
          for (uint h = 0u; h < p.nh; ++h) {
            float dot = 0.0f;
            for (uint d = lane; d < p.d; d += 32u) {
#pragma clang fp contract(off)
              const float va = pool_dim(d);
              const bfloat a_bf =
                  bfloat((1.0f + float(k_weight[d])) * (va * inv));
              bfloat ko = a_bf;
              if (d < p.rotary) {
                const uint j = d % half_dim;
                const uint dc = d < half_dim ? d + half_dim : d - half_dim;
                const float vb = pool_dim(dc);
                const bfloat b_bf =
                    bfloat((1.0f + float(k_weight[dc])) * (vb * inv));
                float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
                if (qwen4_yarn_sincos(UseYarn ? yarn_table : nullptr, blk_pos,
                                      j, p.rotary, p.theta, cs, sn, mscale)) {
                  const bfloat c_bf = bfloat(cs * mscale);
                  const bfloat s_bf = bfloat(sn * mscale);
                  ko = a_bf * c_bf + (d < half_dim ? -b_bf : b_bf) * s_bf;
                } else {
                  const float a = float(a_bf), b = float(b_bf);
                  ko = bfloat(a * cs + (d < half_dim ? -b : b) * sn);
                }
              }
              dot = fma(float(tg_q[(r * p.nh + h) * p.d + d]), float(ko), dot);
            }
            sum_r += max(simd_sum(dot), 0.0f);
          }
        }
        if (lane == 0u) {
          const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum_r, div));
          if (KvAccel) {
            if (track_page_scores) {
              atomic_fetch_max_explicit(&page_scores_u32[lp], raw_u,
                                        memory_order_relaxed);
            }
            if (row_select) {
              scores_u32[ulong(r) * max_blocks_clean + b] =
                  evicted ? 0u : (raw_u | 0x80000000u);
            }
          } else if (row_select) {
            scores_u32[ulong(r) * max_blocks_clean + b] = raw_u;
          }
        }
      }
    }
    if (tgs.x > 1u)
      return;
  }
  threadgroup const bfloat4 *tg_q4 =
      reinterpret_cast<threadgroup const bfloat4 *>(tg_q);
  const uint worker_tg = (tgs.x > 1u) ? (g.x - 1u) : 0u;
  const uint worker_cnt = (tgs.x > 1u) ? (tgs.x - 1u) : 1u;
  const uint stride_b = worker_cnt * 8u;
  for (uint b = worker_tg * 8u + sg; b < prior_blocks; b += stride_b) {
    const uint lp = KvAccel ? qsa_kv_accel_lpage(b, p.ratio, page_tokens) : 0u;
    const bool evicted =
        (KvAccel && lane == 0u) ? (pages[lp] == 0xFFFFFFFFu) : false;
    uint max_raw_u = 0u;
    if (p.nh == 4u && p.d == 128u) {
      const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
          pooled + ulong(b) * 128ul)[lane]);
      for (uint t = 0u; t < rows; ++t) {
        const uint q_base = t * 128u + lane;
        const float4 d0 = float4(tg_q4[q_base + 0u]) * pv;
        float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
        const float4 d1 = float4(tg_q4[q_base + 32u]) * pv;
        sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
        const float4 d2 = float4(tg_q4[q_base + 64u]) * pv;
        sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
        const float4 d3 = float4(tg_q4[q_base + 96u]) * pv;
        sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
        if (lane == 0u) {
          const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
          if (KvAccel) {
            if (track_page_scores)
              max_raw_u = max(max_raw_u, raw_u);
            if (do_select) {
              scores_u32[ulong(t) * max_blocks_clean + b] =
                  evicted ? 0u : (raw_u | 0x80000000u);
            }
          } else if (do_select) {
            scores_u32[ulong(t) * max_blocks_clean + b] = raw_u;
          }
        }
      }
    } else {
      for (uint t = 0u; t < rows; ++t) {
        float sum = 0.0f;
        for (uint h = 0u; h < p.nh; ++h) {
          float dot = 0.0f;
          for (uint j = lane; j < p.d; j += 32u) {
            dot = fma(float(tg_q[(t * p.nh + h) * p.d + j]),
                      float(pooled[ulong(b) * p.d + j]), dot);
          }
          sum += max(simd_sum(dot), 0.0f);
        }
        if (lane == 0u) {
          const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
          if (KvAccel) {
            if (track_page_scores)
              max_raw_u = max(max_raw_u, raw_u);
            if (do_select) {
              scores_u32[ulong(t) * max_blocks_clean + b] =
                  evicted ? 0u : (raw_u | 0x80000000u);
            }
          } else if (do_select) {
            scores_u32[ulong(t) * max_blocks_clean + b] = raw_u;
          }
        }
      }
    }
    if (KvAccel && track_page_scores && lane == 0u) {
      atomic_fetch_max_explicit(&page_scores_u32[lp], max_raw_u,
                                memory_order_relaxed);
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt16_shared_scores_tree(
    device const bfloat *qk [[buffer(0)]],
    device const bfloat *q_weight [[buffer(1)]],
    device const bfloat *k_weight [[buffer(2)]],
    device const bfloat *raw [[buffer(3)]],
    device bfloat *tree_k [[buffer(4)]],
    device const bfloat *pooled [[buffer(5)]],
    device uint *scores_u32 [[buffer(6)]],
    device const SpecTreeRow *tree_rows [[buffer(7)]],
    constant QsaParams &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[16 * 512];
  qwen4_index_bt16_shared_scores_tree_impl<false, false>(
      qk, q_weight, k_weight, raw, tree_k, pooled, scores_u32, nullptr, nullptr,
      tree_rows, nullptr, p, uint2(64u, 0u), tg_q, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt16_shared_scores_tree_yarn(
    device const bfloat *qk [[buffer(0)]],
    device const bfloat *q_weight [[buffer(1)]],
    device const bfloat *k_weight [[buffer(2)]],
    device const bfloat *raw [[buffer(3)]],
    device bfloat *tree_k [[buffer(4)]],
    device const bfloat *pooled [[buffer(5)]],
    device uint *scores_u32 [[buffer(6)]],
    device const SpecTreeRow *tree_rows [[buffer(7)]],
    device const uchar *yarn_table [[buffer(8)]],
    constant QsaParams &p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[16 * 512];
  qwen4_index_bt16_shared_scores_tree_impl<true, false>(
      qk, q_weight, k_weight, raw, tree_k, pooled, scores_u32, nullptr, nullptr,
      tree_rows, yarn_table, p, uint2(64u, 0u), tg_q, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt16_shared_scores_tree_kv_accel(
    device const bfloat *qk [[buffer(0)]],
    device const bfloat *q_weight [[buffer(1)]],
    device const bfloat *k_weight [[buffer(2)]],
    device const bfloat *raw [[buffer(3)]],
    device bfloat *tree_k [[buffer(4)]],
    device const bfloat *pooled [[buffer(5)]],
    device uint *scores_u32 [[buffer(6)]],
    device const uint *pages [[buffer(7)]],
    device atomic_uint *page_scores_u32 [[buffer(8)]],
    device const SpecTreeRow *tree_rows [[buffer(9)]],
    constant QsaParams &p [[buffer(10)]],
    constant uint2 &kv_cfg [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[16 * 512];
  qwen4_index_bt16_shared_scores_tree_impl<false, true>(
      qk, q_weight, k_weight, raw, tree_k, pooled, scores_u32, pages,
      page_scores_u32, tree_rows, nullptr, p, kv_cfg, tg_q, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt16_shared_scores_tree_kv_accel_yarn(
    device const bfloat *qk [[buffer(0)]],
    device const bfloat *q_weight [[buffer(1)]],
    device const bfloat *k_weight [[buffer(2)]],
    device const bfloat *raw [[buffer(3)]],
    device bfloat *tree_k [[buffer(4)]],
    device const bfloat *pooled [[buffer(5)]],
    device uint *scores_u32 [[buffer(6)]],
    device const uint *pages [[buffer(7)]],
    device atomic_uint *page_scores_u32 [[buffer(8)]],
    device const SpecTreeRow *tree_rows [[buffer(9)]],
    device const uchar *yarn_table [[buffer(10)]],
    constant QsaParams &p [[buffer(11)]],
    constant uint2 &kv_cfg [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[16 * 512];
  qwen4_index_bt16_shared_scores_tree_impl<true, true>(
      qk, q_weight, k_weight, raw, tree_k, pooled, scores_u32, pages,
      page_scores_u32, tree_rows, yarn_table, p, kv_cfg, tg_q, lane, sg, g,
      tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt8_shared_scores_tree(
    device const bfloat *qk [[buffer(0)]],
    device const bfloat *q_weight [[buffer(1)]],
    device const bfloat *k_weight [[buffer(2)]],
    device const bfloat *raw [[buffer(3)]],
    device bfloat *tree_k [[buffer(4)]],
    device const bfloat *pooled [[buffer(5)]],
    device uint *scores_u32 [[buffer(6)]],
    device const SpecTreeRow *tree_rows [[buffer(7)]],
    constant QsaParams &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[8 * 512];
  qwen4_index_bt16_shared_scores_tree_impl<false, false, 8u>(
      qk, q_weight, k_weight, raw, tree_k, pooled, scores_u32, nullptr, nullptr,
      tree_rows, nullptr, p, uint2(64u, 0u), tg_q, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt8_shared_scores_tree_yarn(
    device const bfloat *qk [[buffer(0)]],
    device const bfloat *q_weight [[buffer(1)]],
    device const bfloat *k_weight [[buffer(2)]],
    device const bfloat *raw [[buffer(3)]],
    device bfloat *tree_k [[buffer(4)]],
    device const bfloat *pooled [[buffer(5)]],
    device uint *scores_u32 [[buffer(6)]],
    device const SpecTreeRow *tree_rows [[buffer(7)]],
    device const uchar *yarn_table [[buffer(8)]],
    constant QsaParams &p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[8 * 512];
  qwen4_index_bt16_shared_scores_tree_impl<true, false, 8u>(
      qk, q_weight, k_weight, raw, tree_k, pooled, scores_u32, nullptr, nullptr,
      tree_rows, yarn_table, p, uint2(64u, 0u), tg_q, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt8_shared_scores_tree_kv_accel(
    device const bfloat *qk [[buffer(0)]],
    device const bfloat *q_weight [[buffer(1)]],
    device const bfloat *k_weight [[buffer(2)]],
    device const bfloat *raw [[buffer(3)]],
    device bfloat *tree_k [[buffer(4)]],
    device const bfloat *pooled [[buffer(5)]],
    device uint *scores_u32 [[buffer(6)]],
    device const uint *pages [[buffer(7)]],
    device atomic_uint *page_scores_u32 [[buffer(8)]],
    device const SpecTreeRow *tree_rows [[buffer(9)]],
    constant QsaParams &p [[buffer(10)]],
    constant uint2 &kv_cfg [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[8 * 512];
  qwen4_index_bt16_shared_scores_tree_impl<false, true, 8u>(
      qk, q_weight, k_weight, raw, tree_k, pooled, scores_u32, pages,
      page_scores_u32, tree_rows, nullptr, p, kv_cfg, tg_q, lane, sg, g, tgs);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt8_shared_scores_tree_kv_accel_yarn(
    device const bfloat *qk [[buffer(0)]],
    device const bfloat *q_weight [[buffer(1)]],
    device const bfloat *k_weight [[buffer(2)]],
    device const bfloat *raw [[buffer(3)]],
    device bfloat *tree_k [[buffer(4)]],
    device const bfloat *pooled [[buffer(5)]],
    device uint *scores_u32 [[buffer(6)]],
    device const uint *pages [[buffer(7)]],
    device atomic_uint *page_scores_u32 [[buffer(8)]],
    device const SpecTreeRow *tree_rows [[buffer(9)]],
    device const uchar *yarn_table [[buffer(10)]],
    constant QsaParams &p [[buffer(11)]],
    constant uint2 &kv_cfg [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[8 * 512];
  qwen4_index_bt16_shared_scores_tree_impl<true, true, 8u>(
      qk, q_weight, k_weight, raw, tree_k, pooled, scores_u32, pages,
      page_scores_u32, tree_rows, yarn_table, p, kv_cfg, tg_q, lane, sg, g,
      tgs);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_kv_accel(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, device uint *done_buf, constant QsaParams &p,
    constant uint2 &kv_cfg, uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (((kv_cfg.y & 2u) != 0u) && local == 0u && lane == 0u) {
    done_buf[t] = 0u;
  }
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) == 0u)
      return;
    qsa_norm_rope<false>(qk, q_weight, query, nullptr, p, t * p.nh + local,
                         lane);
  } else {
    qsa_append_pool_row<false>(qk, k_weight, raw, pooled, nullptr, p, t, lane);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_kv_accel_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, device uint *done_buf, device const uchar *yarn_table,
    constant QsaParams &p, constant uint2 &kv_cfg,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (((kv_cfg.y & 2u) != 0u) && local == 0u && lane == 0u) {
    done_buf[t] = 0u;
  }
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) == 0u)
      return;
    qsa_norm_rope<false>(qk, q_weight, query, yarn_table, p, t * p.nh + local,
                         lane);
  } else {
    qsa_append_pool_row<true>(qk, k_weight, raw, pooled, yarn_table, p, t,
                              lane);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_scores_select_kv_accel(
    device const bfloat *query, device const bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParams &p,
    constant uint2 &kv_cfg, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  const uint t = g.y;
  const uint count = (p.start + t + 1u) / p.ratio;
  const uint page_tokens = max(1u, kv_cfg.x);
  const bool track_page_scores = ((kv_cfg.y & 1u) != 0u) && (t + 32u >= p.rows);
  const bool need_select = (count > p.topk);
  if (t >= p.rows || count == 0u || (!need_select && !track_page_scores))
    return;

  const uint stride_b = tgs.x * 8u;
  const uint start_b = g.x * 8u + sg;
  const float div = precise::sqrt(float(p.d));
  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  device atomic_uint *row_u32 = scores_u32 + ulong(t) * max_blocks_clean;

  if (p.nh == 4u && p.d == 128u) {
    device const bfloat *q_row = query + ulong(t) * 512ul;
    const float4 q0 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 0u)[lane]);
    const float4 q1 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 128u)[lane]);
    const float4 q2 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 256u)[lane]);
    const float4 q3 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 384u)[lane]);
    for (uint b = start_b; b < count; b += stride_b) {
      const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
          pooled + ulong(b) * 128ul)[lane]);
      const float4 d0 = q0 * pv;
      const float4 d1 = q1 * pv;
      const float4 d2 = q2 * pv;
      const float4 d3 = q3 * pv;
      float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
      sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
      sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
      sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
      if (lane == 0u) {
        const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
        const uint lp = qsa_kv_accel_lpage(b, p.ratio, page_tokens);
        if (track_page_scores) {
          atomic_fetch_max_explicit(&page_scores_u32[lp], raw_u,
                                    memory_order_relaxed);
        }
        if (need_select) {
          const uint rkey =
              (pages[lp] == 0xFFFFFFFFu) ? 0u : (raw_u | 0x80000000u);
          atomic_store_explicit(&row_u32[b], rkey, memory_order_relaxed);
        }
      }
    }
  } else {
    for (uint b = start_b; b < count; b += stride_b) {
      float sum = 0.0f;
      for (uint h = 0u; h < p.nh; ++h) {
        float dot = 0.0f;
        for (uint j = lane; j < p.d; j += 32u)
          dot = fma(float(query[(ulong(t) * p.nh + h) * p.d + j]),
                    float(pooled[ulong(b) * p.d + j]), dot);
        sum += max(simd_sum(dot), 0.0f);
      }
      if (lane == 0u) {
        const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
        const uint lp = qsa_kv_accel_lpage(b, p.ratio, page_tokens);
        if (track_page_scores) {
          atomic_fetch_max_explicit(&page_scores_u32[lp], raw_u,
                                    memory_order_relaxed);
        }
        if (need_select) {
          const uint rkey =
              (pages[lp] == 0xFFFFFFFFu) ? 0u : (raw_u | 0x80000000u);
          atomic_store_explicit(&row_u32[b], rkey, memory_order_relaxed);
        }
      }
    }
  }

  if (!need_select)
    return;

  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_cand_val[512];
  threadgroup atomic_uint tg_cand_cnt;
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[6];

  if (tgs.x > 1u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                          thread_scope_device);
      const uint prev =
          atomic_fetch_add_explicit(&done_buf[t], 1u, memory_order_relaxed);
      if (prev == tgs.x - 1u) {
        atomic_store_explicit(&done_buf[t], 0u, memory_order_relaxed);
        tg_meta[0] = 1u;
      } else {
        tg_meta[0] = 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_meta[0] == 0u)
      return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
  } else {
    threadgroup_barrier(mem_flags::mem_device);
  }

  const bool use_fast_select = ((p.max_blocks & 0x80000000u) == 0u);
  qsa_index_select_from_atomic_u32(
      row_u32, selected + ulong(t) * p.topk, count, p.topk, use_fast_select,
      hist_banks, tg_cand_val, tg_cand_cnt, sg_totals, sg_offsets, tg_meta, tid,
      lane, sg);
}

__attribute__((always_inline)) inline uint4 qsa_kv_accel_load_key4(
    device const uint *row_u, device const uint4 *row_u4, bool aligned16,
    device const uint *pages, uint b0, uint count, uint ratio,
    uint page_tokens) {
  if (b0 + 4u <= count && ratio == 4u && page_tokens == 64u) {
    if (pages[b0 >> 4u] == 0xFFFFFFFFu)
      return uint4(0u);
    const uint4 raw4 =
        aligned16 ? row_u4[b0 >> 2u]
                  : uint4(row_u[b0 + 0u], row_u[b0 + 1u], row_u[b0 + 2u],
                          row_u[b0 + 3u]);
    return uint4(qsa_score_radix_key(raw4.x), qsa_score_radix_key(raw4.y),
                 qsa_score_radix_key(raw4.z), qsa_score_radix_key(raw4.w));
  }
  uint4 kv(0u);
  if (b0 + 0u < count &&
      pages[qsa_kv_accel_lpage(b0 + 0u, ratio, page_tokens)] != 0xFFFFFFFFu)
    kv.x = qsa_score_radix_key(row_u[b0 + 0u]);
  if (b0 + 1u < count &&
      pages[qsa_kv_accel_lpage(b0 + 1u, ratio, page_tokens)] != 0xFFFFFFFFu)
    kv.y = qsa_score_radix_key(row_u[b0 + 1u]);
  if (b0 + 2u < count &&
      pages[qsa_kv_accel_lpage(b0 + 2u, ratio, page_tokens)] != 0xFFFFFFFFu)
    kv.z = qsa_score_radix_key(row_u[b0 + 2u]);
  if (b0 + 3u < count &&
      pages[qsa_kv_accel_lpage(b0 + 3u, ratio, page_tokens)] != 0xFFFFFFFFu)
    kv.w = qsa_score_radix_key(row_u[b0 + 3u]);
  return kv;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_scores_only_kv_accel(
    device const bfloat *query, device const bfloat *pooled,
    device atomic_uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParams &p,
    constant uint2 &kv_cfg, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  const uint t = g.y;
  const uint count = (p.start + t + 1u) / p.ratio;
  const uint page_tokens = max(1u, kv_cfg.x);
  const bool track_page_scores = ((kv_cfg.y & 1u) != 0u) && (t + 32u >= p.rows);
  const bool need_select = (count > p.topk);
  if (t >= p.rows || count == 0u || (!need_select && !track_page_scores))
    return;

  const uint stride_b = tgs.x * 8u;
  const uint start_b = g.x * 8u + sg;
  const float div = precise::sqrt(float(p.d));
  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;
  device atomic_uint *row_u32 = scores_u32 + ulong(t) * max_blocks_clean;

  if (p.nh == 4u && p.d == 128u) {
    device const bfloat *q_row = query + ulong(t) * 512ul;
    const float4 q0 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 0u)[lane]);
    const float4 q1 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 128u)[lane]);
    const float4 q2 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 256u)[lane]);
    const float4 q3 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 384u)[lane]);
    for (uint b = start_b; b < count; b += stride_b) {
      const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
          pooled + ulong(b) * 128ul)[lane]);
      const float4 d0 = q0 * pv;
      const float4 d1 = q1 * pv;
      const float4 d2 = q2 * pv;
      const float4 d3 = q3 * pv;
      float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
      sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
      sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
      sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
      if (lane == 0u) {
        const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
        const uint lp = qsa_kv_accel_lpage(b, p.ratio, page_tokens);
        if (track_page_scores) {
          atomic_fetch_max_explicit(&page_scores_u32[lp], raw_u,
                                    memory_order_relaxed);
        }
        if (need_select) {
          const uint rkey =
              (pages[lp] == 0xFFFFFFFFu) ? 0u : (raw_u | 0x80000000u);
          atomic_store_explicit(&row_u32[b], rkey, memory_order_relaxed);
        }
      }
    }
  } else {
    for (uint b = start_b; b < count; b += stride_b) {
      float sum = 0.0f;
      for (uint h = 0u; h < p.nh; ++h) {
        float dot = 0.0f;
        for (uint j = lane; j < p.d; j += 32u)
          dot = fma(float(query[(ulong(t) * p.nh + h) * p.d + j]),
                    float(pooled[ulong(b) * p.d + j]), dot);
        sum += max(simd_sum(dot), 0.0f);
      }
      if (lane == 0u) {
        const uint raw_u = qsa_nonneg_score_bits(precise::divide(sum, div));
        const uint lp = qsa_kv_accel_lpage(b, p.ratio, page_tokens);
        if (track_page_scores) {
          atomic_fetch_max_explicit(&page_scores_u32[lp], raw_u,
                                    memory_order_relaxed);
        }
        if (need_select) {
          const uint rkey =
              (pages[lp] == 0xFFFFFFFFu) ? 0u : (raw_u | 0x80000000u);
          atomic_store_explicit(&row_u32[b], rkey, memory_order_relaxed);
        }
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_scores_kv_accel(
    device const bfloat *query, device const bfloat *pooled,
    device float *scores, constant QsaParams &p, constant uint2 &kv_cfg,
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  const uint t = g.y;
  const uint count = (p.start + t + 1u) / p.ratio;
  const bool track_page_scores = ((kv_cfg.y & 1u) != 0u) && (t + 32u >= p.rows);
  if (t >= p.rows || count == 0u || (count <= p.topk && !track_page_scores))
    return;
  const uint num_sg = max(1u, tg_size.x >> 5u);
  const uint stride_b = tgs.x * num_sg;
  const uint start_b = g.x * num_sg + sg;
  if (start_b >= count)
    return;
  const float div = precise::sqrt(float(p.d));
  const uint max_blocks_clean = p.max_blocks & 0x7FFFFFFFu;

  if (p.nh == 4u && p.d == 128u) {
    device const bfloat *q_row = query + ulong(t) * 512ul;
    const float4 q0 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 0u)[lane]);
    const float4 q1 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 128u)[lane]);
    const float4 q2 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 256u)[lane]);
    const float4 q3 =
        float4(reinterpret_cast<device const bfloat4 *>(q_row + 384u)[lane]);
    device float *out_row = scores + ulong(t) * max_blocks_clean;
    for (uint b = start_b; b < count; b += stride_b) {
      const float4 pv = float4(reinterpret_cast<device const bfloat4 *>(
          pooled + ulong(b) * 128ul)[lane]);
      const float4 d0 = q0 * pv;
      const float4 d1 = q1 * pv;
      const float4 d2 = q2 * pv;
      const float4 d3 = q3 * pv;
      float sum = max(simd_sum((d0.x + d0.y) + (d0.z + d0.w)), 0.0f);
      sum += max(simd_sum((d1.x + d1.y) + (d1.z + d1.w)), 0.0f);
      sum += max(simd_sum((d2.x + d2.y) + (d2.z + d2.w)), 0.0f);
      sum += max(simd_sum((d3.x + d3.y) + (d3.z + d3.w)), 0.0f);
      if (lane == 0u)
        out_row[b] = precise::divide(sum, div);
    }
    return;
  }

  for (uint b = start_b; b < count; b += stride_b) {
    float sum = 0.0f;
    for (uint h = 0u; h < p.nh; ++h) {
      float dot = 0.0f;
      for (uint j = lane; j < p.d; j += 32u)
        dot = fma(float(query[(ulong(t) * p.nh + h) * p.d + j]),
                  float(pooled[ulong(b) * p.d + j]), dot);
      sum += max(simd_sum(dot), 0.0f);
    }
    if (lane == 0u)
      scores[ulong(t) * max_blocks_clean + b] = precise::divide(sum, div);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_kv_accel(
    device const float *scores, device uint *selected, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParams &p,
    constant uint2 &kv_cfg, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint t = g.y;
  const uint count = (p.start + t + 1u) / p.ratio;
  const uint page_tokens = max(1u, kv_cfg.x);
  const bool track_page_scores = ((kv_cfg.y & 1u) != 0u) && (t + 32u >= p.rows);
  if (t >= p.rows || count == 0u)
    return;

  device const float *row = scores + ulong(t) * (p.max_blocks & 0x7FFFFFFFu);
  device const uint *row_u = reinterpret_cast<device const uint *>(row);
  device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row);
  const bool aligned16 = ((reinterpret_cast<ulong>(row_u) & 15ul) == 0ul);

  if (track_page_scores) {
    const uint blocks_per_page = max(1u, page_tokens / max(1u, p.ratio));
    const uint num_pages = (count + blocks_per_page - 1u) / blocks_per_page;
    for (uint lp = tid; lp < num_pages; lp += 256u) {
      const uint b_start = lp * blocks_per_page;
      const uint b_end = min(count, b_start + blocks_per_page);
      uint pmax = 0u;
      for (uint b = b_start; b < b_end; ++b) {
        const uint u = row_u[b];
        if ((u & 0x80000000u) == 0u && u > pmax)
          pmax = u;
      }
      atomic_fetch_max_explicit(&page_scores_u32[lp], pmax,
                                memory_order_relaxed);
    }
  }

  if (count <= p.topk)
    return;

  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint prefix, remaining, total_eq;
  if (tid == 0u) {
    prefix = 0u;
    remaining = p.topk;
    total_eq = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count4 = count >> 2u;
  const uint bank = sg & 3u;

  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint shift = 24u - pass * 8u;
    const uint prev = prefix;
    if (pass == 0u) {
      atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
      atomic_store_explicit(&hist_banks[1][tid], 0u, memory_order_relaxed);
      atomic_store_explicit(&hist_banks[2][tid], 0u, memory_order_relaxed);
      atomic_store_explicit(&hist_banks[3][tid], 0u, memory_order_relaxed);
    } else {
      atomic_store_explicit(&hist_banks[0][tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pass == 0u) {
      for (uint b4 = tid; b4 < count4; b4 += 256u) {
        const uint4 kv = qsa_kv_accel_load_key4(
            row_u, row_u4, aligned16, pages, b4 << 2u, count, p.ratio,
            page_tokens);
        atomic_fetch_add_explicit(&hist_banks[bank][(kv.x >> 24u) & 255u], 1u,
                                  memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_banks[bank][(kv.y >> 24u) & 255u], 1u,
                                  memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_banks[bank][(kv.z >> 24u) & 255u], 1u,
                                  memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_banks[bank][(kv.w >> 24u) & 255u], 1u,
                                  memory_order_relaxed);
      }
      const uint tail_b = (count4 << 2u) + tid;
      if (tail_b < count) {
        const uint lp = qsa_kv_accel_lpage(tail_b, p.ratio, page_tokens);
        const uint key = (pages[lp] == 0xFFFFFFFFu)
                             ? 0u
                             : qsa_score_radix_key(row_u[tail_b]);
        atomic_fetch_add_explicit(&hist_banks[bank][(key >> 24u) & 255u], 1u,
                                  memory_order_relaxed);
      }
    } else {
      const uint prev_shift = shift + 8u;
      for (uint b4 = tid; b4 < count4; b4 += 256u) {
        const uint4 kv = qsa_kv_accel_load_key4(
            row_u, row_u4, aligned16, pages, b4 << 2u, count, p.ratio,
            page_tokens);
        if ((kv.x >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(kv.x >> shift) & 255u], 1u,
                                    memory_order_relaxed);
        if ((kv.y >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(kv.y >> shift) & 255u], 1u,
                                    memory_order_relaxed);
        if ((kv.z >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(kv.z >> shift) & 255u], 1u,
                                    memory_order_relaxed);
        if ((kv.w >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(kv.w >> shift) & 255u], 1u,
                                    memory_order_relaxed);
      }
      const uint tail_b = (count4 << 2u) + tid;
      if (tail_b < count) {
        const uint lp = qsa_kv_accel_lpage(tail_b, p.ratio, page_tokens);
        const uint key = (pages[lp] == 0xFFFFFFFFu)
                             ? 0u
                             : qsa_score_radix_key(row_u[tail_b]);
        if ((key >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(key >> shift) & 255u], 1u,
                                    memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rem = remaining;
    const uint digit = 255u - tid;
    const uint c =
        (pass == 0u)
            ? (atomic_load_explicit(&hist_banks[0][digit],
                                    memory_order_relaxed) +
               atomic_load_explicit(&hist_banks[1][digit],
                                    memory_order_relaxed) +
               atomic_load_explicit(&hist_banks[2][digit],
                                    memory_order_relaxed) +
               atomic_load_explicit(&hist_banks[3][digit],
                                    memory_order_relaxed))
            : atomic_load_explicit(&hist_banks[0][digit], memory_order_relaxed);
    const uint sg_incl = simd_prefix_inclusive_sum(c);
    if (lane == 31u)
      sg_totals[0][sg] = sg_incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const uint sv = (lane < 8u) ? sg_totals[0][lane] : 0u;
      const uint so = simd_prefix_exclusive_sum(sv);
      if (lane < 8u)
        sg_offsets[0][lane] = so;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint incl = sg_offsets[0][sg] + sg_incl;
    const uint excl = incl - c;
    if (excl < rem && rem <= incl) {
      prefix = (prev << 8u) | digit;
      remaining = rem - excl;
      if (pass == 3u)
        total_eq = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint thr_key = prefix;
  const uint eq_skip = (total_eq > remaining) ? (total_eq - remaining) : 0u;
  device uint *sel_out = selected + ulong(t) * p.topk;
  uint out_cursor = 0u;
  uint eq_seen = 0u;
  uint ping = 0u;

  for (uint base = 0u; base < count; base += 1024u) {
    const uint b0 = base + tid * 4u;
    const uint4 kv = qsa_kv_accel_load_key4(row_u, row_u4, aligned16, pages, b0,
                                            count, p.ratio, page_tokens);
    qsa_index_compact_chunk4(kv, b0, count, thr_key, eq_skip, sel_out,
                             sg_totals, sg_offsets, out_cursor, eq_seen, ping,
                             lane, sg);
  }
}

// ============================================================================
// Stage 2B (WI-P2b): Single-Pass Ballot Top-512 Candidate-Compaction Select
//   - Pass 0 (DRAM #1): 11-bit histogram over bits 30..20 (skipping key==0u).
//   - Pass 1 (DRAM #2): zero-barrier simd_ballot/prefix compaction of `> bin0`
//     into gt_blk[512] and `== bin0` into (cand_key, cand_blk)[1024].
//   - Refinement + descending block-ID tie-break + bitonic sort: 100% TG SRAM.
//   - Overflow fallback (`bin0_count > 1024` or `topk > 512`): 4-bank 8-bit
//     radix refinement reusing the already-resolved top 12 bits + compact pass.
//   - E-class bit-identical to qwen4_index_select[_kv_accel] + page_scores.
// ============================================================================
constant constexpr uint kQsaBallotCandCap = 1024u;

struct QsaSelectBallotTg {
  union {
    atomic_uint hist11[2048];           // 8,192 B (Pass 0: bits 30..20)
    struct {
      uint cand_key[kQsaBallotCandCap]; // 4,096 B
      uint cand_blk[kQsaBallotCandCap]; // 4,096 B
      uint gt_blk[512];                 // 2,048 B
      atomic_uint hist8[256];           // 1,024 B
    } fast;                             // 11,264 B
    atomic_uint fallback_hist[4][256];  // 4,096 B
  } u;
  uint sg_totals[2][8];                 // 64 B
  uint sg_offsets[2][8];                // 64 B
  atomic_uint tg_cnt[2];                // 8 B (0: gt_cnt, 1: cand_cnt)
  uint meta[8];                         // 32 B
};
static_assert(sizeof(QsaSelectBallotTg) <= 12288u,
              "QsaSelectBallotTg must stay <= 12,288 B");

template <bool KvAccel, bool Bf16 = false>
__attribute__((always_inline)) inline uint4 qsa_ballot_load_key4(
    device const uint *row_u, device const uint4 *row_u4, bool aligned16,
    device const ushort *row_bf16, device const ushort4 *row_bf16_4,
    bool aligned8, device const uint *pages, uint b0, uint count, uint ratio,
    uint page_tokens) {
  if (Bf16) {
    if (KvAccel) {
      if (b0 + 4u <= count && ratio == 4u && page_tokens == 64u) {
        if (pages[b0 >> 4u] == 0xFFFFFFFFu)
          return uint4(0u);
        const ushort4 raw4 =
            aligned8 ? row_bf16_4[b0 >> 2u]
                     : ushort4(row_bf16[b0 + 0u], row_bf16[b0 + 1u],
                               row_bf16[b0 + 2u], row_bf16[b0 + 3u]);
        return uint4(qsa_score_radix_key(uint(raw4.x) << 16u),
                     qsa_score_radix_key(uint(raw4.y) << 16u),
                     qsa_score_radix_key(uint(raw4.z) << 16u),
                     qsa_score_radix_key(uint(raw4.w) << 16u));
      }
      uint4 kv(0u);
      if (b0 + 0u < count &&
          pages[qsa_kv_accel_lpage(b0 + 0u, ratio, page_tokens)] != 0xFFFFFFFFu)
        kv.x = qsa_score_radix_key(uint(row_bf16[b0 + 0u]) << 16u);
      if (b0 + 1u < count &&
          pages[qsa_kv_accel_lpage(b0 + 1u, ratio, page_tokens)] != 0xFFFFFFFFu)
        kv.y = qsa_score_radix_key(uint(row_bf16[b0 + 1u]) << 16u);
      if (b0 + 2u < count &&
          pages[qsa_kv_accel_lpage(b0 + 2u, ratio, page_tokens)] != 0xFFFFFFFFu)
        kv.z = qsa_score_radix_key(uint(row_bf16[b0 + 2u]) << 16u);
      if (b0 + 3u < count &&
          pages[qsa_kv_accel_lpage(b0 + 3u, ratio, page_tokens)] != 0xFFFFFFFFu)
        kv.w = qsa_score_radix_key(uint(row_bf16[b0 + 3u]) << 16u);
      return kv;
    } else {
      if (b0 + 4u <= count) {
        const ushort4 raw4 =
            aligned8 ? row_bf16_4[b0 >> 2u]
                     : ushort4(row_bf16[b0 + 0u], row_bf16[b0 + 1u],
                               row_bf16[b0 + 2u], row_bf16[b0 + 3u]);
        return uint4(qsa_score_radix_key(uint(raw4.x) << 16u),
                     qsa_score_radix_key(uint(raw4.y) << 16u),
                     qsa_score_radix_key(uint(raw4.z) << 16u),
                     qsa_score_radix_key(uint(raw4.w) << 16u));
      }
      uint4 kv(0u);
      if (b0 + 0u < count)
        kv.x = qsa_score_radix_key(uint(row_bf16[b0 + 0u]) << 16u);
      if (b0 + 1u < count)
        kv.y = qsa_score_radix_key(uint(row_bf16[b0 + 1u]) << 16u);
      if (b0 + 2u < count)
        kv.z = qsa_score_radix_key(uint(row_bf16[b0 + 2u]) << 16u);
      if (b0 + 3u < count)
        kv.w = qsa_score_radix_key(uint(row_bf16[b0 + 3u]) << 16u);
      return kv;
    }
  }
  if (KvAccel) {
    return qsa_kv_accel_load_key4(row_u, row_u4, aligned16, pages, b0, count,
                                  ratio, page_tokens);
  } else {
    if (b0 + 4u <= count) {
      const uint4 raw4 =
          aligned16 ? row_u4[b0 >> 2u]
                    : uint4(row_u[b0 + 0u], row_u[b0 + 1u], row_u[b0 + 2u],
                            row_u[b0 + 3u]);
      return uint4(qsa_score_radix_key(raw4.x), qsa_score_radix_key(raw4.y),
                   qsa_score_radix_key(raw4.z), qsa_score_radix_key(raw4.w));
    }
    uint4 kv(0u);
    if (b0 + 0u < count) kv.x = qsa_score_radix_key(row_u[b0 + 0u]);
    if (b0 + 1u < count) kv.y = qsa_score_radix_key(row_u[b0 + 1u]);
    if (b0 + 2u < count) kv.z = qsa_score_radix_key(row_u[b0 + 2u]);
    if (b0 + 3u < count) kv.w = qsa_score_radix_key(row_u[b0 + 3u]);
    return kv;
  }
}

__attribute__((always_inline)) inline void qsa_ballot_bitonic_sort_512(
    threadgroup uint *arr, uint tid) {
  for (uint k = 2u; k <= 512u; k <<= 1u) {
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
      const uint pos = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
      const uint partner = pos | j;
      const bool asc = ((pos & k) == 0u);
      const uint a = arr[pos];
      const uint b = arr[partner];
      if ((a > b) == asc) {
        arr[pos] = b;
        arr[partner] = a;
      }
      if (j >= 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (k >= 32u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

__attribute__((always_inline)) inline void qsa_ballot_scan256_desc(
    threadgroup atomic_uint *hist, threadgroup uint (&sg_totals)[2][8],
    threadgroup uint (&sg_offsets)[2][8], uint prev, uint rem, uint shift_left,
    threadgroup uint *meta, uint tid, uint lane, uint sg) {
  const uint digit = 255u - tid;
  const uint c = atomic_load_explicit(&hist[digit], memory_order_relaxed);
  const uint sg_incl = simd_prefix_inclusive_sum(c);
  if (lane == 31u) {
    sg_totals[0][sg] = sg_incl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint sv = (lane < 8u) ? sg_totals[0][lane] : 0u;
    const uint so = simd_prefix_exclusive_sum(sv);
    if (lane < 8u) {
      sg_offsets[0][lane] = so;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint incl = sg_offsets[0][sg] + sg_incl;
  const uint excl = incl - c;
  if (excl < rem && rem <= incl) {
    const uint new_rem = rem - excl;
    const uint next_pref = (prev << 8u) | digit;
    if (shift_left > 0u && c == new_rem) {
      meta[0] = next_pref << shift_left;
      meta[1] = new_rem;
      meta[2] = c;
      meta[3] = 1u;
    } else {
      meta[0] = next_pref;
      meta[1] = new_rem;
      meta[2] = c;
      meta[3] = (shift_left == 0u && c == new_rem) ? 1u : 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <bool KvAccel, bool Bf16 = false>
__attribute__((always_inline)) inline void qsa_index_select_ballot_impl(
    device const float *scores, device uint *selected, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParams &p, uint2 kv_cfg,
    threadgroup QsaSelectBallotTg &tg, uint tid, uint lane, uint sg, uint3 g) {
  const uint t = g.y;
  const uint count = (p.start + t + 1u) / p.ratio;
  if (t >= p.rows || count == 0u) {
    return;
  }

  const ulong row_stride = ulong(p.max_blocks & 0x7FFFFFFFu);
  device const float *row = scores + ulong(t) * row_stride;
  device const uint *row_u = reinterpret_cast<device const uint *>(row);
  device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row);
  const bool aligned16 = ((reinterpret_cast<ulong>(row_u) & 15ul) == 0ul);
  device const ushort *row_bf16 =
      reinterpret_cast<device const ushort *>(scores) + ulong(t) * row_stride;
  device const ushort4 *row_bf16_4 =
      reinterpret_cast<device const ushort4 *>(row_bf16);
  const bool aligned8 = ((reinterpret_cast<ulong>(row_bf16) & 7ul) == 0ul);

  uint page_tokens = 64u;
  if (KvAccel) {
    page_tokens = max(1u, kv_cfg.x);
    const bool track_page_scores =
        ((kv_cfg.y & 1u) != 0u) && (t + 32u >= p.rows);
    if (track_page_scores) {
      const uint blocks_per_page = max(1u, page_tokens / max(1u, p.ratio));
      const uint num_pages = (count + blocks_per_page - 1u) / blocks_per_page;
      for (uint lp = tid; lp < num_pages; lp += 256u) {
        const uint b_start = lp * blocks_per_page;
        const uint b_end = min(count, b_start + blocks_per_page);
        uint pmax = 0u;
        for (uint b = b_start; b < b_end; ++b) {
          const uint u = Bf16 ? (uint(row_bf16[b]) << 16u) : row_u[b];
          if ((u & 0x80000000u) == 0u && u > pmax) {
            pmax = u;
          }
        }
        atomic_fetch_max_explicit(&page_scores_u32[lp], pmax,
                                  memory_order_relaxed);
      }
    }
  }

  if (count <= p.topk || p.topk == 0u) {
    return;
  }

  // Pass 0 (DRAM #1): 11-bit MSB histogram (bits 30..20) skipping key == 0u.
  for (uint i = 0u; i < 8u; ++i) {
    atomic_store_explicit(&tg.u.hist11[i * 256u + tid], 0u,
                          memory_order_relaxed);
  }
  if (tid < 8u) {
    tg.meta[tid] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count4 = count >> 2u;
  for (uint b4 = tid; b4 < count4; b4 += 256u) {
    const uint4 kv = qsa_ballot_load_key4<KvAccel, Bf16>(
        row_u, row_u4, aligned16, row_bf16, row_bf16_4, aligned8, pages,
        b4 << 2u, count, p.ratio, page_tokens);
    if (kv.x != 0u)
      atomic_fetch_add_explicit(&tg.u.hist11[(kv.x >> 20u) & 2047u], 1u,
                                memory_order_relaxed);
    if (kv.y != 0u)
      atomic_fetch_add_explicit(&tg.u.hist11[(kv.y >> 20u) & 2047u], 1u,
                                memory_order_relaxed);
    if (kv.z != 0u)
      atomic_fetch_add_explicit(&tg.u.hist11[(kv.z >> 20u) & 2047u], 1u,
                                memory_order_relaxed);
    if (kv.w != 0u)
      atomic_fetch_add_explicit(&tg.u.hist11[(kv.w >> 20u) & 2047u], 1u,
                                memory_order_relaxed);
  }
  const uint tail_b = (count4 << 2u) + tid;
  if (tail_b < count) {
    uint key = 0u;
    const uint raw_tail =
        Bf16 ? (uint(row_bf16[tail_b]) << 16u) : row_u[tail_b];
    if (KvAccel) {
      const uint lp = qsa_kv_accel_lpage(tail_b, p.ratio, page_tokens);
      if (pages[lp] != 0xFFFFFFFFu) {
        key = qsa_score_radix_key(raw_tail);
      }
    } else {
      key = qsa_score_radix_key(raw_tail);
    }
    if (key != 0u) {
      atomic_fetch_add_explicit(&tg.u.hist11[(key >> 20u) & 2047u], 1u,
                                memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel descending scan of 2048 bins (8 bins / thread).
  uint c_local[8];
  uint local_sum = 0u;
  const uint b_hi = 2047u - tid * 8u;
  for (uint j = 0u; j < 8u; ++j) {
    const uint v = atomic_load_explicit(&tg.u.hist11[b_hi - j],
                                        memory_order_relaxed);
    c_local[j] = v;
    local_sum += v;
  }
  const uint sg_incl = simd_prefix_inclusive_sum(local_sum);
  if (lane == 31u) {
    tg.sg_totals[0][sg] = sg_incl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint sv = (lane < 8u) ? tg.sg_totals[0][lane] : 0u;
    const uint so = simd_prefix_exclusive_sum(sv);
    if (lane < 8u) {
      tg.sg_offsets[0][lane] = so;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_non_evicted = tg.sg_offsets[0][7] + tg.sg_totals[0][7];
  const uint above_thr = tg.sg_offsets[0][sg] + (sg_incl - local_sum);
  if (above_thr < p.topk && above_thr + local_sum >= p.topk) {
    uint running = above_thr;
    for (uint j = 0u; j < 8u; ++j) {
      const uint cnt = c_local[j];
      if (running + cnt >= p.topk) {
        tg.meta[0] = b_hi - j;
        tg.meta[1] = running;
        tg.meta[2] = cnt;
        tg.meta[3] = 1u;
        break;
      }
      running += cnt;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint bin0 = tg.meta[0];
  const uint gt_count = tg.meta[1];
  const uint bin0_count = tg.meta[2];
  const bool found = (tg.meta[3] != 0u);
  // Ensure all threads finish reading tg.meta[0..3] before Fallback D overwrites it.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device uint *sel_out = selected + ulong(t) * p.topk;

  // Case B: Fewer than topk non-evicted blocks -> threshold is evicted key 0u.
  if (!found) {
    const uint rem_ev = p.topk - total_non_evicted;
    const uint total_eq = count - total_non_evicted;
    const uint eq_skip = (total_eq > rem_ev) ? (total_eq - rem_ev) : 0u;
    uint out_cursor = 0u;
    uint eq_seen = 0u;
    uint ping = 0u;
    for (uint base = 0u; base < count; base += 1024u) {
      const uint b0 = base + tid * 4u;
      const uint4 kv = qsa_ballot_load_key4<KvAccel, Bf16>(
          row_u, row_u4, aligned16, row_bf16, row_bf16_4, aligned8, pages, b0,
          count, p.ratio, page_tokens);
      qsa_index_compact_chunk4(kv, b0, count, 0u, eq_skip, sel_out,
                               tg.sg_totals, tg.sg_offsets, out_cursor, eq_seen,
                               ping, lane, sg);
    }
    return;
  }

  // Fast Path A/C: candidates fit in TG SRAM (<= 1024) and topk <= 512.
  if (bin0_count <= kQsaBallotCandCap && p.topk <= 512u) {
    const uint rem0 = p.topk - gt_count;
    const bool exact_bin_match = (rem0 == bin0_count);
    if (tid < 2u) {
      atomic_store_explicit(&tg.tg_cnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1 (DRAM #2): uniform 4-block/thread scan with zero inner barriers.
    for (uint base = 0u; base < count; base += 1024u) {
      const uint b0 = base + tid * 4u;
      const uint4 kv = qsa_ballot_load_key4<KvAccel, Bf16>(
          row_u, row_u4, aligned16, row_bf16, row_bf16_4, aligned8, pages, b0,
          count, p.ratio, page_tokens);
      const uint bin_x = (kv.x >> 20u) & 2047u;
      const uint bin_y = (kv.y >> 20u) & 2047u;
      const uint bin_z = (kv.z >> 20u) & 2047u;
      const uint bin_w = (kv.w >> 20u) & 2047u;

      if (exact_bin_match) {
        const bool g0 = (kv.x != 0u) && (bin_x >= bin0);
        const bool g1 = (kv.y != 0u) && (bin_y >= bin0);
        const bool g2 = (kv.z != 0u) && (bin_z >= bin0);
        const bool g3 = (kv.w != 0u) && (bin_w >= bin0);
        const uint t_gt = uint(g0) + uint(g1) + uint(g2) + uint(g3);
        const uint sg_tot = simd_sum(t_gt);
        if (sg_tot != 0u) {
          const uint sg_ex = simd_prefix_exclusive_sum(t_gt);
          uint base_pos = 0u;
          if (lane == 0u) {
            base_pos = atomic_fetch_add_explicit(&tg.tg_cnt[0], sg_tot,
                                                 memory_order_relaxed);
          }
          uint wp = simd_broadcast_first(base_pos) + sg_ex;
          if (g0) tg.u.fast.gt_blk[wp++] = b0 + 0u;
          if (g1) tg.u.fast.gt_blk[wp++] = b0 + 1u;
          if (g2) tg.u.fast.gt_blk[wp++] = b0 + 2u;
          if (g3) tg.u.fast.gt_blk[wp++] = b0 + 3u;
        }
      } else {
        const bool g0 = (kv.x != 0u) && (bin_x > bin0);
        const bool g1 = (kv.y != 0u) && (bin_y > bin0);
        const bool g2 = (kv.z != 0u) && (bin_z > bin0);
        const bool g3 = (kv.w != 0u) && (bin_w > bin0);
        const uint t_gt = uint(g0) + uint(g1) + uint(g2) + uint(g3);
        const uint sg_gt_tot = simd_sum(t_gt);
        if (sg_gt_tot != 0u) {
          const uint sg_ex = simd_prefix_exclusive_sum(t_gt);
          uint base_pos = 0u;
          if (lane == 0u) {
            base_pos = atomic_fetch_add_explicit(&tg.tg_cnt[0], sg_gt_tot,
                                                 memory_order_relaxed);
          }
          uint wp = simd_broadcast_first(base_pos) + sg_ex;
          if (g0) tg.u.fast.gt_blk[wp++] = b0 + 0u;
          if (g1) tg.u.fast.gt_blk[wp++] = b0 + 1u;
          if (g2) tg.u.fast.gt_blk[wp++] = b0 + 2u;
          if (g3) tg.u.fast.gt_blk[wp++] = b0 + 3u;
        }

        const bool e0 = (kv.x != 0u) && (bin_x == bin0);
        const bool e1 = (kv.y != 0u) && (bin_y == bin0);
        const bool e2 = (kv.z != 0u) && (bin_z == bin0);
        const bool e3 = (kv.w != 0u) && (bin_w == bin0);
        const uint t_eq = uint(e0) + uint(e1) + uint(e2) + uint(e3);
        const uint sg_eq_tot = simd_sum(t_eq);
        if (sg_eq_tot != 0u) {
          const uint sg_ex = simd_prefix_exclusive_sum(t_eq);
          uint base_pos = 0u;
          if (lane == 0u) {
            base_pos = atomic_fetch_add_explicit(&tg.tg_cnt[1], sg_eq_tot,
                                                 memory_order_relaxed);
          }
          uint wp = simd_broadcast_first(base_pos) + sg_ex;
          if (e0) {
            tg.u.fast.cand_key[wp] = kv.x;
            tg.u.fast.cand_blk[wp++] = b0 + 0u;
          }
          if (e1) {
            tg.u.fast.cand_key[wp] = kv.y;
            tg.u.fast.cand_blk[wp++] = b0 + 1u;
          }
          if (e2) {
            tg.u.fast.cand_key[wp] = kv.z;
            tg.u.fast.cand_blk[wp++] = b0 + 2u;
          }
          if (e3) {
            tg.u.fast.cand_key[wp] = kv.w;
            tg.u.fast.cand_blk[wp++] = b0 + 3u;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!exact_bin_match) {
      const uint cand_n =
          atomic_load_explicit(&tg.tg_cnt[1], memory_order_relaxed);
      if (tid == 0u) {
        tg.meta[0] = 0x800u | bin0;
        tg.meta[1] = rem0;
        tg.meta[2] = cand_n;
        tg.meta[3] = 0u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (Bf16) {
        // BF16 keys have bits 15..0 == 0: single 4-bit pass (bits 19..16).
        const uint prev = tg.meta[0];
        const uint rem = tg.meta[1];
        if (tid < 16u) {
          atomic_store_explicit(&tg.u.fast.hist8[tid], 0u,
                                memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < cand_n; i += 256u) {
          const uint k = tg.u.fast.cand_key[i];
          if ((k >> 20u) == prev) {
            atomic_fetch_add_explicit(&tg.u.fast.hist8[(k >> 16u) & 15u], 1u,
                                      memory_order_relaxed);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
          const uint digit = 15u - lane;
          const uint c = (lane < 16u)
                             ? atomic_load_explicit(&tg.u.fast.hist8[digit],
                                                    memory_order_relaxed)
                             : 0u;
          const uint incl = simd_prefix_inclusive_sum(c);
          const uint excl = incl - c;
          if (lane < 16u && excl < rem && rem <= incl) {
            const uint new_rem = rem - excl;
            tg.meta[0] = ((prev << 4u) | digit) << 16u;
            tg.meta[1] = new_rem;
            tg.meta[2] = c;
            tg.meta[3] = (c == new_rem) ? 1u : 0u;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        // R1: bits 19..12 (8-bit, shift=12)
        {
          const uint prev = tg.meta[0];
          const uint rem = tg.meta[1];
          atomic_store_explicit(&tg.u.fast.hist8[tid], 0u, memory_order_relaxed);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint i = tid; i < cand_n; i += 256u) {
            const uint k = tg.u.fast.cand_key[i];
            if ((k >> 20u) == prev) {
              atomic_fetch_add_explicit(&tg.u.fast.hist8[(k >> 12u) & 255u], 1u,
                                        memory_order_relaxed);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          qsa_ballot_scan256_desc(tg.u.fast.hist8, tg.sg_totals, tg.sg_offsets,
                                  prev, rem, 12u, tg.meta, tid, lane, sg);
        }

        // R2: bits 11..4 (8-bit, shift=4)
        if (tg.meta[3] == 0u) {
          const uint prev = tg.meta[0];
          const uint rem = tg.meta[1];
          atomic_store_explicit(&tg.u.fast.hist8[tid], 0u, memory_order_relaxed);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint i = tid; i < cand_n; i += 256u) {
            const uint k = tg.u.fast.cand_key[i];
            if ((k >> 12u) == prev) {
              atomic_fetch_add_explicit(&tg.u.fast.hist8[(k >> 4u) & 255u], 1u,
                                        memory_order_relaxed);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          qsa_ballot_scan256_desc(tg.u.fast.hist8, tg.sg_totals, tg.sg_offsets,
                                  prev, rem, 4u, tg.meta, tid, lane, sg);
        }

        // R3: bits 3..0 (4-bit, shift=0)
        if (tg.meta[3] == 0u) {
          const uint prev = tg.meta[0];
          const uint rem = tg.meta[1];
          if (tid < 16u) {
            atomic_store_explicit(&tg.u.fast.hist8[tid], 0u,
                                  memory_order_relaxed);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint i = tid; i < cand_n; i += 256u) {
            const uint k = tg.u.fast.cand_key[i];
            if ((k >> 4u) == prev) {
              atomic_fetch_add_explicit(&tg.u.fast.hist8[k & 15u], 1u,
                                        memory_order_relaxed);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg == 0u) {
            const uint digit = 15u - lane;
            const uint c = (lane < 16u)
                               ? atomic_load_explicit(&tg.u.fast.hist8[digit],
                                                      memory_order_relaxed)
                               : 0u;
            const uint incl = simd_prefix_inclusive_sum(c);
            const uint excl = incl - c;
            if (lane < 16u && excl < rem && rem <= incl) {
              const uint new_rem = rem - excl;
              tg.meta[0] = (prev << 4u) | digit;
              tg.meta[1] = new_rem;
              tg.meta[2] = c;
              tg.meta[3] = (c == new_rem) ? 1u : 0u;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }

      const uint thr_key = tg.meta[0];
      const uint rem_final = tg.meta[1];
      const uint total_eq_final = tg.meta[2];
      const bool take_all_eq = (tg.meta[3] != 0u);
      uint thr_blk = 0u;

      // Exact in-SRAM descending block-ID tie-break (matches legacy eq_skip).
      if (!take_all_eq && rem_final < total_eq_final) {
        if (tid == 0u) {
          tg.meta[4] = 0u;
          tg.meta[5] = rem_final;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int start_shift =
            (count > 0x01000000u) ? 24 : ((count > 65536u) ? 16 : ((count > 256u) ? 8 : 0));
        bool first_blk_pass = true;
        for (int bsh = start_shift; bsh >= 0; bsh -= 8) {
          const uint shift = uint(bsh);
          const uint prev_shift = shift + 8u;
          const uint bprev = tg.meta[4];
          const uint brem = tg.meta[5];
          atomic_store_explicit(&tg.u.fast.hist8[tid], 0u,
                                memory_order_relaxed);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint i = tid; i < cand_n; i += 256u) {
            if (tg.u.fast.cand_key[i] == thr_key) {
              const uint blk = tg.u.fast.cand_blk[i];
              if (first_blk_pass || ((blk >> prev_shift) == bprev)) {
                atomic_fetch_add_explicit(&tg.u.fast.hist8[(blk >> shift) & 255u],
                                          1u, memory_order_relaxed);
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const uint digit = 255u - tid;
          const uint c = atomic_load_explicit(&tg.u.fast.hist8[digit],
                                              memory_order_relaxed);
          const uint sg_incl_b = simd_prefix_inclusive_sum(c);
          if (lane == 31u) {
            tg.sg_totals[0][sg] = sg_incl_b;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg == 0u) {
            const uint sv = (lane < 8u) ? tg.sg_totals[0][lane] : 0u;
            const uint so = simd_prefix_exclusive_sum(sv);
            if (lane < 8u) {
              tg.sg_offsets[0][lane] = so;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const uint incl_b = tg.sg_offsets[0][sg] + sg_incl_b;
          const uint excl_b = incl_b - c;
          if (excl_b < brem && brem <= incl_b) {
            tg.meta[4] = (bprev << 8u) | digit;
            tg.meta[5] = brem - excl_b;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          first_blk_pass = false;
        }
        thr_blk = tg.meta[4];
      }

      // Append kept candidates into gt_blk[gt_count .. p.topk - 1].
      for (uint base = 0u; base < cand_n; base += 256u) {
        const uint idx = base + tid;
        bool keep = false;
        uint blk = 0u;
        if (idx < cand_n) {
          const uint ck = tg.u.fast.cand_key[idx];
          blk = tg.u.fast.cand_blk[idx];
          keep = take_all_eq
                     ? (ck >= thr_key)
                     : ((ck > thr_key) || (ck == thr_key && blk >= thr_blk));
        }
        const uint bm = uint(static_cast<simd_vote::vote_t>(simd_ballot(keep)));
        if (bm != 0u) {
          uint base_pos = 0u;
          if (lane == 0u) {
            base_pos = atomic_fetch_add_explicit(&tg.tg_cnt[0], popcount(bm),
                                                 memory_order_relaxed);
          }
          base_pos = simd_broadcast_first(base_pos);
          if (keep) {
            tg.u.fast.gt_blk[base_pos + popcount(bm & ((1u << lane) - 1u))] =
                blk;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pad unused tail of 512-element bitonic sort buffer and sort ascending.
    if (tid >= p.topk) tg.u.fast.gt_blk[tid] = 0xFFFFFFFFu;
    if (tid + 256u >= p.topk) tg.u.fast.gt_blk[tid + 256u] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_ballot_bitonic_sort_512(tg.u.fast.gt_blk, tid);

    if (tid < p.topk) sel_out[tid] = tg.u.fast.gt_blk[tid];
    if (tid + 256u < p.topk) sel_out[tid + 256u] = tg.u.fast.gt_blk[tid + 256u];
    return;
  }

  // Overflow Fallback D (`bin0_count > 1024` or `topk > 512`):
  // Already resolved top 12 bits; refine lower 20 bits via 4-bank DRAM radix.
  const uint bank = sg & 3u;
  if (tid == 0u) {
    tg.meta[0] = 0x800u | bin0;
    tg.meta[1] = p.topk - gt_count;
    tg.meta[2] = bin0_count;
    tg.meta[3] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (Bf16) {
    // BF16 Overflow Fallback D: single 4-bit DRAM pass (bits 19..16).
    const uint prev = tg.meta[0];
    const uint rem = tg.meta[1];
    if (tid < 16u) {
      for (uint b = 0u; b < 4u; ++b) {
        atomic_store_explicit(&tg.u.fallback_hist[b][tid], 0u,
                              memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < count; base += 1024u) {
      const uint b0 = base + tid * 4u;
      const uint4 kv = qsa_ballot_load_key4<KvAccel, true>(
          row_u, row_u4, aligned16, row_bf16, row_bf16_4, aligned8, pages, b0,
          count, p.ratio, page_tokens);
      if ((kv.x >> 20u) == prev)
        atomic_fetch_add_explicit(&tg.u.fallback_hist[bank][(kv.x >> 16u) & 15u],
                                  1u, memory_order_relaxed);
      if ((kv.y >> 20u) == prev)
        atomic_fetch_add_explicit(&tg.u.fallback_hist[bank][(kv.y >> 16u) & 15u],
                                  1u, memory_order_relaxed);
      if ((kv.z >> 20u) == prev)
        atomic_fetch_add_explicit(&tg.u.fallback_hist[bank][(kv.z >> 16u) & 15u],
                                  1u, memory_order_relaxed);
      if ((kv.w >> 20u) == prev)
        atomic_fetch_add_explicit(&tg.u.fallback_hist[bank][(kv.w >> 16u) & 15u],
                                  1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint digit = 15u - lane;
      const uint c = (lane < 16u)
                         ? (atomic_load_explicit(&tg.u.fallback_hist[0][digit],
                                                 memory_order_relaxed) +
                            atomic_load_explicit(&tg.u.fallback_hist[1][digit],
                                                 memory_order_relaxed) +
                            atomic_load_explicit(&tg.u.fallback_hist[2][digit],
                                                 memory_order_relaxed) +
                            atomic_load_explicit(&tg.u.fallback_hist[3][digit],
                                                 memory_order_relaxed))
                         : 0u;
      const uint incl_l = simd_prefix_inclusive_sum(c);
      const uint excl_l = incl_l - c;
      if (lane < 16u && excl_l < rem && rem <= incl_l) {
        tg.meta[0] = ((prev << 4u) | digit) << 16u;
        tg.meta[1] = rem - excl_l;
        tg.meta[2] = c;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    // Fallback passes: shift=12 (8-bit), shift=4 (8-bit), shift=0 (4-bit).
    const uint shifts[2] = {12u, 4u};
    const uint slefts[2] = {12u, 4u};
    for (uint fp = 0u; fp < 2u; ++fp) {
      if (tg.meta[3] != 0u) {
        break;
      }
      const uint shift = shifts[fp];
      const uint prev_shift = shift + 8u;
      const uint prev = tg.meta[0];
      const uint rem = tg.meta[1];
      for (uint b = 0u; b < 4u; ++b) {
        atomic_store_explicit(&tg.u.fallback_hist[b][tid], 0u,
                              memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint base = 0u; base < count; base += 1024u) {
        const uint b0 = base + tid * 4u;
        const uint4 kv = qsa_ballot_load_key4<KvAccel, false>(
            row_u, row_u4, aligned16, row_bf16, row_bf16_4, aligned8, pages, b0,
            count, p.ratio, page_tokens);
        if ((kv.x >> prev_shift) == prev)
          atomic_fetch_add_explicit(
              &tg.u.fallback_hist[bank][(kv.x >> shift) & 255u], 1u,
              memory_order_relaxed);
        if ((kv.y >> prev_shift) == prev)
          atomic_fetch_add_explicit(
              &tg.u.fallback_hist[bank][(kv.y >> shift) & 255u], 1u,
              memory_order_relaxed);
        if ((kv.z >> prev_shift) == prev)
          atomic_fetch_add_explicit(
              &tg.u.fallback_hist[bank][(kv.z >> shift) & 255u], 1u,
              memory_order_relaxed);
        if ((kv.w >> prev_shift) == prev)
          atomic_fetch_add_explicit(
              &tg.u.fallback_hist[bank][(kv.w >> shift) & 255u], 1u,
              memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint digit = 255u - tid;
      const uint c =
          atomic_load_explicit(&tg.u.fallback_hist[0][digit],
                               memory_order_relaxed) +
          atomic_load_explicit(&tg.u.fallback_hist[1][digit],
                               memory_order_relaxed) +
          atomic_load_explicit(&tg.u.fallback_hist[2][digit],
                               memory_order_relaxed) +
          atomic_load_explicit(&tg.u.fallback_hist[3][digit],
                               memory_order_relaxed);
      const uint sg_incl_f = simd_prefix_inclusive_sum(c);
      if (lane == 31u) {
        tg.sg_totals[0][sg] = sg_incl_f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const uint sv = (lane < 8u) ? tg.sg_totals[0][lane] : 0u;
        const uint so = simd_prefix_exclusive_sum(sv);
        if (lane < 8u) {
          tg.sg_offsets[0][lane] = so;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint incl_f = tg.sg_offsets[0][sg] + sg_incl_f;
      const uint excl_f = incl_f - c;
      if (excl_f < rem && rem <= incl_f) {
        const uint new_rem = rem - excl_f;
        const uint next_pref = (prev << 8u) | digit;
        if (c == new_rem) {
          tg.meta[0] = next_pref << slefts[fp];
          tg.meta[1] = new_rem;
          tg.meta[2] = c;
          tg.meta[3] = 1u;
        } else {
          tg.meta[0] = next_pref;
          tg.meta[1] = new_rem;
          tg.meta[2] = c;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tg.meta[3] == 0u) {
      const uint prev = tg.meta[0];
      const uint rem = tg.meta[1];
      if (tid < 16u) {
        for (uint b = 0u; b < 4u; ++b) {
          atomic_store_explicit(&tg.u.fallback_hist[b][tid], 0u,
                                memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint base = 0u; base < count; base += 1024u) {
        const uint b0 = base + tid * 4u;
        const uint4 kv = qsa_ballot_load_key4<KvAccel, false>(
            row_u, row_u4, aligned16, row_bf16, row_bf16_4, aligned8, pages, b0,
            count, p.ratio, page_tokens);
        if ((kv.x >> 4u) == prev)
          atomic_fetch_add_explicit(&tg.u.fallback_hist[bank][kv.x & 15u], 1u,
                                    memory_order_relaxed);
        if ((kv.y >> 4u) == prev)
          atomic_fetch_add_explicit(&tg.u.fallback_hist[bank][kv.y & 15u], 1u,
                                    memory_order_relaxed);
        if ((kv.z >> 4u) == prev)
          atomic_fetch_add_explicit(&tg.u.fallback_hist[bank][kv.z & 15u], 1u,
                                    memory_order_relaxed);
        if ((kv.w >> 4u) == prev)
          atomic_fetch_add_explicit(&tg.u.fallback_hist[bank][kv.w & 15u], 1u,
                                    memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const uint digit = 15u - lane;
        const uint c = (lane < 16u)
                           ? (atomic_load_explicit(&tg.u.fallback_hist[0][digit],
                                                   memory_order_relaxed) +
                              atomic_load_explicit(&tg.u.fallback_hist[1][digit],
                                                   memory_order_relaxed) +
                              atomic_load_explicit(&tg.u.fallback_hist[2][digit],
                                                   memory_order_relaxed) +
                              atomic_load_explicit(&tg.u.fallback_hist[3][digit],
                                                   memory_order_relaxed))
                           : 0u;
        const uint incl_l = simd_prefix_inclusive_sum(c);
        const uint excl_l = incl_l - c;
        if (lane < 16u && excl_l < rem && rem <= incl_l) {
          tg.meta[0] = (prev << 4u) | digit;
          tg.meta[1] = rem - excl_l;
          tg.meta[2] = c;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint thr_key = tg.meta[0];
  const uint remaining = tg.meta[1];
  const uint total_eq = tg.meta[2];
  const uint eq_skip = (total_eq > remaining) ? (total_eq - remaining) : 0u;
  uint out_cursor = 0u;
  uint eq_seen = 0u;
  uint ping = 0u;
  for (uint base = 0u; base < count; base += 1024u) {
    const uint b0 = base + tid * 4u;
    const uint4 kv = qsa_ballot_load_key4<KvAccel, Bf16>(
        row_u, row_u4, aligned16, row_bf16, row_bf16_4, aligned8, pages, b0,
        count, p.ratio, page_tokens);
    qsa_index_compact_chunk4(kv, b0, count, thr_key, eq_skip, sel_out,
                             tg.sg_totals, tg.sg_offsets, out_cursor, eq_seen,
                             ping, lane, sg);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_ballot_kv_accel(
    device const float *scores, device uint *selected, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParams &p,
    constant uint2 &kv_cfg, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaSelectBallotTg tg;
  qsa_index_select_ballot_impl<true, false>(
      scores, selected, pages, page_scores_u32, p, kv_cfg, tg, tid, lane, sg,
      g);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_ballot(
    device const float *scores, device uint *selected, constant QsaParams &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaSelectBallotTg tg;
  const uint2 dummy_cfg(0u, 0u);
  qsa_index_select_ballot_impl<false, false>(
      scores, selected, nullptr, nullptr, p, dummy_cfg, tg, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_ballot_bf16_kv_accel(
    device const float *scores, device uint *selected, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParams &p,
    constant uint2 &kv_cfg, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaSelectBallotTg tg;
  qsa_index_select_ballot_impl<true, true>(
      scores, selected, pages, page_scores_u32, p, kv_cfg, tg, tid, lane, sg,
      g);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_select_ballot_bf16(
    device const float *scores, device uint *selected, constant QsaParams &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaSelectBallotTg tg;
  const uint2 dummy_cfg(0u, 0u);
  qsa_index_select_ballot_impl<false, true>(
      scores, selected, nullptr, nullptr, p, dummy_cfg, tg, tid, lane, sg, g);
}

// ----------------------------------------------------------------------------
// 1-Dispatch Single-Pass Short-Context QSA Attention (head_dim == 256)
// Launch: grid = {256, tokens * query_heads}, tptg = {256} (8 SGs / Q-head).
// ZERO device atomics, ZERO scratch DRAM, 1 TG barrier (0 barriers if <=1 blk).
// ----------------------------------------------------------------------------
template <uint KV_MODE>
inline void qsa_t1_single_pass_hd256_core(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, threadgroup float *sg_m,
    threadgroup float *sg_l, threadgroup float *tg_o, uint tid, uint lane,
    uint sg, uint3 g) {
  using VecOps = QsaVecOps<KV_MODE>;
  using QVec4 = typename VecOps::QVec4;
  using KVVec4 = typename VecOps::KVVec4;

  const uint logical_head = g.y;
  const uint t = logical_head / p.query_heads;
  if (t >= p.tokens)
    return;
  const uint head = logical_head - t * p.query_heads;
  const uint gqa = p.query_heads / p.key_value_heads;
  const uint kvh = head / gqa;

  const uint end = p.cache_start + t + 1u;
  const uint complete = end / qsa.ratio;
  const bool is_sparse = (complete > qsa.topk);
  const uint total_blocks = is_sparse ? qsa.topk : complete;
  const uint tail = end - complete * qsa.ratio;
  const uint active_sgs = min(8u, max(1u, total_blocks));
  const bool fast_1sg = (total_blocks <= 2u);
  const uint bi_step = fast_1sg ? 1u : 8u;

  if (fast_1sg && sg != 0u)
    return;

  constexpr float kInvSqrt256 = 0.0625f;

  device const bfloat *q_row = q + ulong(t) * p.query_token_stride +
                               ulong(head) * p.query_head_stride;
  device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(q_row);
  QVec4 qh0, qh1;
  VecOps::load_q(q4, lane, kInvSqrt256, qh0, qh1);

  float4 acc0(0.0f), acc1(0.0f);
  float hi = -INFINITY;
  float den = 0.0f;

  device const uint *sel_row =
      is_sparse ? (selected + ulong(t) * qsa.topk) : nullptr;

  if (sg < total_blocks) {
    if (qsa.ratio == 4u && (p.page_tokens & 3u) == 0u) {
      const uint blocks_per_page = p.page_tokens >> 2u;
      for (uint bi = sg; bi < total_blocks; bi += bi_step) {
        const uint blk = is_sparse ? sel_row[bi] : bi;
        const uint lpage = blk / blocks_per_page;
        const uint within0 = (blk - lpage * blocks_per_page) << 2u;
        const uint phys = pages[lpage];
        if (phys == 0xFFFFFFFFu)
          continue;

        device const uchar *k_codes = nullptr;
        device const QfAffine4VecMeta *k_meta = nullptr;
        qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                     p.page_tokens, k_codes, k_meta);

        float sc[4];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
          KVVec4 k0, k1;
          VecOps::load_kv(k_codes, k_meta, within0 + k, p.page_tokens, kvh,
                          p.key_value_heads, lane, k0, k1);
          sc[k] = VecOps::dot_qk(qh0, qh1, k0, k1, kInvSqrt256);
        }

        const float bmax = max(max(sc[0], sc[1]), max(sc[2], sc[3]));
        const float m = max(hi, bmax);
        const float a = (hi == -INFINITY) ? 0.0f : exp(hi - m);
        const float w0 = exp(sc[0] - m);
        const float w1 = exp(sc[1] - m);
        const float w2 = exp(sc[2] - m);
        const float w3 = exp(sc[3] - m);
        den = fma(den, a, (w0 + w1) + (w2 + w3));
        hi = m;
        acc0 *= a;
        acc1 *= a;

        device const uchar *v_codes = nullptr;
        device const QfAffine4VecMeta *v_meta = nullptr;
        qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                     p.page_tokens, v_codes, v_meta);
        const float ws[4] = {w0, w1, w2, w3};
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
          KVVec4 v0_raw, v1_raw;
          VecOps::load_kv(v_codes, v_meta, within0 + k, p.page_tokens, kvh,
                          p.key_value_heads, lane, v0_raw, v1_raw);
          acc0 = fma(float4(ws[k]), float4(v0_raw), acc0);
          acc1 = fma(float4(ws[k]), float4(v1_raw), acc1);
        }
      }
    } else {
      for (uint bi = sg; bi < total_blocks; bi += bi_step) {
        const uint blk = is_sparse ? sel_row[bi] : bi;
        const uint tok_base = blk * qsa.ratio;
        for (uint k = 0u; k < qsa.ratio; ++k) {
          const uint at = tok_base + k;
          const uint lpage = at / p.page_tokens;
          const uint within = at - lpage * p.page_tokens;
          const uint phys = pages[lpage];
          if (phys == 0xFFFFFFFFu)
            continue;
          device const uchar *k_codes = nullptr, *v_codes = nullptr;
          device const QfAffine4VecMeta *k_meta = nullptr, *v_meta = nullptr;
          qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                       p.page_tokens, k_codes, k_meta);
          qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                       p.page_tokens, v_codes, v_meta);
          KVVec4 k0, k1, v0, v1;
          VecOps::load_kv(k_codes, k_meta, within, p.page_tokens, kvh,
                          p.key_value_heads, lane, k0, k1);
          VecOps::load_kv(v_codes, v_meta, within, p.page_tokens, kvh,
                          p.key_value_heads, lane, v0, v1);
          const float score = VecOps::dot_qk(qh0, qh1, k0, k1, kInvSqrt256);
          const float m = max(hi, score);
          const float a = (hi == -INFINITY) ? 0.0f : exp(hi - m);
          const float b = exp(score - m);
          den = fma(den, a, b);
          hi = m;
          acc0 = fma(float4(b), float4(v0), acc0 * a);
          acc1 = fma(float4(b), float4(v1), acc1 * a);
        }
      }
    }
  }

  if (sg == 0u && tail > 0u) {
    const uint tail_base = complete * qsa.ratio;
    for (uint k = 0u; k < tail; ++k) {
      const uint at = tail_base + k;
      const uint lpage = at / p.page_tokens;
      const uint within = at - lpage * p.page_tokens;
      const uint phys = pages[lpage];
      if (phys == 0xFFFFFFFFu)
        continue;
      device const uchar *k_codes = nullptr, *v_codes = nullptr;
      device const QfAffine4VecMeta *k_meta = nullptr, *v_meta = nullptr;
      qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, k_codes, k_meta);
      qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, v_codes, v_meta);
      KVVec4 k0, k1, v0, v1;
      VecOps::load_kv(k_codes, k_meta, within, p.page_tokens, kvh,
                      p.key_value_heads, lane, k0, k1);
      VecOps::load_kv(v_codes, v_meta, within, p.page_tokens, kvh,
                      p.key_value_heads, lane, v0, v1);
      const float score = VecOps::dot_qk(qh0, qh1, k0, k1, kInvSqrt256);
      const float m = max(hi, score);
      const float a = (hi == -INFINITY) ? 0.0f : exp(hi - m);
      const float b = exp(score - m);
      den = fma(den, a, b);
      hi = m;
      acc0 = fma(float4(b), float4(v0), acc0 * a);
      acc1 = fma(float4(b), float4(v1), acc1 * a);
    }
  }

  if (fast_1sg) {
    const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
    const float4 o0 = acc0 * inv_den;
    const float4 o1 = acc1 * inv_den;
    bfloat4 out0, out1;
    if (p.gate_token_stride != 0u) {
      device const bfloat *g_row = gate + ulong(t) * p.gate_token_stride +
                                   ulong(head) * p.gate_head_stride;
      device const bfloat4 *g4 = reinterpret_cast<device const bfloat4 *>(g_row);
      const float4 s0 = 1.0f / (1.0f + exp(-float4(g4[lane])));
      const float4 s1 = 1.0f / (1.0f + exp(-float4(g4[32u + lane])));
      out0 = bfloat4(float4(bfloat4(o0)) * float4(bfloat4(s0)));
      out1 = bfloat4(float4(bfloat4(o1)) * float4(bfloat4(s1)));
    } else {
      out0 = bfloat4(o0);
      out1 = bfloat4(o1);
    }
    device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
        out + ulong(logical_head) * 256ul);
    dst4[lane] = out0;
    dst4[32u + lane] = out1;
    return;
  }

  // 8-SG single-barrier in-TG merge (8.06 KiB TG SRAM).
  if (sg < active_sgs) {
    if (lane == 0u) {
      sg_m[sg] = hi;
      sg_l[sg] = den;
    }
    const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
    const float4 n0 = acc0 * inv_den;
    const float4 n1 = acc1 * inv_den;
    const uint base0 = sg * 256u + lane * 4u;
    tg_o[base0 + 0u] = n0.x;
    tg_o[base0 + 1u] = n0.y;
    tg_o[base0 + 2u] = n0.z;
    tg_o[base0 + 3u] = n0.w;
    tg_o[base0 + 128u] = n1.x;
    tg_o[base0 + 129u] = n1.y;
    tg_o[base0 + 130u] = n1.z;
    tg_o[base0 + 131u] = n1.w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float global_m = -INFINITY;
  for (uint s = 0u; s < active_sgs; ++s) {
    global_m = max(global_m, sg_m[s]);
  }
  float ws[8];
  float global_l = 0.0f;
  for (uint s = 0u; s < active_sgs; ++s) {
    const float ms = sg_m[s];
    const float w = (ms > -INFINITY) ? (sg_l[s] * exp(ms - global_m)) : 0.0f;
    ws[s] = w;
    global_l += w;
  }
  const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
  float val = 0.0f;
  for (uint s = 0u; s < active_sgs; ++s) {
    if (ws[s] > 0.0f) {
      val = fma(tg_o[s * 256u + tid], ws[s] * inv_l, val);
    }
  }
  device bfloat *o_row = out + ulong(logical_head) * 256ul;
  if (p.gate_token_stride != 0u) {
    device const bfloat *g_row = gate + ulong(t) * p.gate_token_stride +
                                 ulong(head) * p.gate_head_stride;
    const float sig = 1.0f / (1.0f + exp(-float(g_row[tid])));
    o_row[tid] = bfloat(float(bfloat(val)) * float(bfloat(sig)));
  } else {
    o_row[tid] = bfloat(val);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_t1_single_pass_bf16_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float sg_m[8];
  threadgroup float sg_l[8];
  threadgroup float tg_o[8 * 256];
  qsa_t1_single_pass_hd256_core<0u>(q, gate, kc, vc, out, pages, selected, p,
                                    qsa, sg_m, sg_l, tg_o, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_t1_single_pass_affine4_legacy_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float sg_m[8];
  threadgroup float sg_l[8];
  threadgroup float tg_o[8 * 256];
  qsa_t1_single_pass_hd256_core<1u>(q, gate, kc, vc, out, pages, selected, p,
                                    qsa, sg_m, sg_l, tg_o, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_t1_single_pass_affine4_planar_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float sg_m[8];
  threadgroup float sg_l[8];
  threadgroup float tg_o[8 * 256];
  qsa_t1_single_pass_hd256_core<2u>(q, gate, kc, vc, out, pages, selected, p,
                                    qsa, sg_m, sg_l, tg_o, tid, lane, sg, g);
}

// ----------------------------------------------------------------------------
// 1-Dispatch Atomic Self-Merging Split-KV QSA Attention (head_dim == 256)
// Eliminates `qwen4_sparse_attention_split_merge_hd256` (-12 dispatches & -12
// UltraFusion ICB barriers across 12 QSA layers at ALL context lengths).
// - 3 Q-heads/TG (1 SG = 32 thr/TG, 8 base TGs for T=1):
//   * 100% 3-head register amortization of Affine4 K/V dequant (same 8 SGs/split
//     as 12-head/TG -> zero extra dequant ALU!)
//   * ZERO TG SRAM (0 bytes!) & ZERO threadgroup_barrier!
//   * 3.2x-4x less atomic scratch traffic (8-10 splits = 64-80 TGs = 96-120 KiB)
//   * 4x higher merge parallelism (8 parallel merge TGs = 12-15 KiB/TG!)
// - Producer-only fan-in (`split_done[g.y]` self-resets to 0) -> 0 spin-wait,
//   100% deadlock-free on every GPU (10c M4 through 80c M5 Ultra).
// - Dynamic `active_splits = min(split_count, max(1u, total_blocks))`: when
//   `total_blocks <= 1` (pos <= 7) or `split_count == 1`, writes `out` directly
//   with ZERO atomics & ZERO scratch traffic!
// ----------------------------------------------------------------------------
template <uint KV_MODE>
inline void qsa_attention_split_fused_hd256_core(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out,
    device atomic_uint *partial_max_u32, device atomic_uint *partial_sum_u32,
    device atomic_uint *partial_out_u32, device atomic_uint *split_done,
    device const uint *pages, device const uint *selected,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa,
    uint lane, uint3 g) {
  using VecOps = QsaVecOps<KV_MODE>;
  using QVec4 = typename VecOps::QVec4;
  using KVVec4 = typename VecOps::KVVec4;

  const uint gqa = p.query_heads / p.key_value_heads;
  const uint tgs_per_kv = (gqa + 2u) / 3u;
  const uint tgs_per_tok = p.key_value_heads * tgs_per_kv;
  const uint t = g.y / tgs_per_tok;
  if (t >= p.tokens)
    return;
  const uint split = g.x;
  const uint split_count = max(1u, qsa.split_count);
  if (split >= split_count)
    return;

  const uint end = p.cache_start + t + 1u;
  const uint complete = end / qsa.ratio;
  const bool is_sparse = (complete > qsa.topk);
  const uint total_blocks = is_sparse ? qsa.topk : complete;
  const uint tail = end - complete * qsa.ratio;
  const uint active_splits = min(split_count, max(1u, total_blocks));
  if (split >= active_splits)
    return;

  const uint rem = g.y - t * tgs_per_tok;
  const uint kvh = rem / tgs_per_kv;
  const uint sub = rem - kvh * tgs_per_kv;
  const uint kv_head_end = (kvh + 1u) * gqa;
  const uint head0 = kvh * gqa + sub * 3u;
  if (head0 >= kv_head_end)
    return;
  const uint active_h = min(3u, kv_head_end - head0);

  const uint b_start = (split * total_blocks) / active_splits;
  const uint b_end = ((split + 1u) * total_blocks) / active_splits;
  const bool do_tail = (split == 0u) && (tail > 0u);

  constexpr float kInvSqrt256 = 0.0625f;

  QVec4 qh0[3], qh1[3];
  float4 acc0[3], acc1[3];
  float hi[3], den[3];
  for (uint h = 0u; h < 3u; ++h) {
    if (h < active_h) {
      device const bfloat *q_row = q + ulong(t) * p.query_token_stride +
                                   ulong(head0 + h) * p.query_head_stride;
      device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(q_row);
      VecOps::load_q(q4, lane, kInvSqrt256, qh0[h], qh1[h]);
    } else {
      VecOps::zero_q(qh0[h], qh1[h]);
    }
    acc0[h] = float4(0.0f);
    acc1[h] = float4(0.0f);
    hi[h] = -INFINITY;
    den[h] = 0.0f;
  }

  device const uint *sel_row =
      is_sparse ? (selected + ulong(t) * qsa.topk) : nullptr;

  if (qsa.ratio == 4u && (p.page_tokens & 3u) == 0u) {
    const uint blocks_per_page = p.page_tokens >> 2u;
    for (uint bi = b_start; bi < b_end; ++bi) {
      const uint blk = is_sparse ? sel_row[bi] : bi;
      const uint lpage = blk / blocks_per_page;
      const uint within0 = (blk - lpage * blocks_per_page) << 2u;
      const uint phys = pages[lpage];
      if (phys == 0xFFFFFFFFu)
        continue;

      device const uchar *k_codes = nullptr;
      device const QfAffine4VecMeta *k_meta = nullptr;
      qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, k_codes, k_meta);

      float sc[3][4];
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        KVVec4 k0, k1;
        VecOps::load_kv(k_codes, k_meta, within0 + k, p.page_tokens, kvh,
                        p.key_value_heads, lane, k0, k1);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 3u; ++h) {
          sc[h][k] = VecOps::dot_qk(qh0[h], qh1[h], k0, k1, kInvSqrt256);
        }
      }

      float w[3][4];
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 3u; ++h) {
        const float bmax =
            max(max(sc[h][0], sc[h][1]), max(sc[h][2], sc[h][3]));
        const float m = max(hi[h], bmax);
        const float a = (hi[h] == -INFINITY) ? 0.0f : exp(hi[h] - m);
        const float w0 = exp(sc[h][0] - m);
        const float w1 = exp(sc[h][1] - m);
        const float w2 = exp(sc[h][2] - m);
        const float w3 = exp(sc[h][3] - m);
        den[h] = fma(den[h], a, (w0 + w1) + (w2 + w3));
        hi[h] = m;
        acc0[h] *= a;
        acc1[h] *= a;
        w[h][0] = w0;
        w[h][1] = w1;
        w[h][2] = w2;
        w[h][3] = w3;
      }

      device const uchar *v_codes = nullptr;
      device const QfAffine4VecMeta *v_meta = nullptr;
      qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, v_codes, v_meta);
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        KVVec4 v0_raw, v1_raw;
        VecOps::load_kv(v_codes, v_meta, within0 + k, p.page_tokens, kvh,
                        p.key_value_heads, lane, v0_raw, v1_raw);
        const float4 v0 = float4(v0_raw);
        const float4 v1 = float4(v1_raw);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 3u; ++h) {
          acc0[h] = fma(float4(w[h][k]), v0, acc0[h]);
          acc1[h] = fma(float4(w[h][k]), v1, acc1[h]);
        }
      }
    }
  } else {
    for (uint bi = b_start; bi < b_end; ++bi) {
      const uint blk = is_sparse ? sel_row[bi] : bi;
      const uint tok_base = blk * qsa.ratio;
      for (uint k = 0u; k < qsa.ratio; ++k) {
        const uint at = tok_base + k;
        const uint lpage = at / p.page_tokens;
        const uint within = at - lpage * p.page_tokens;
        const uint phys = pages[lpage];
        if (phys == 0xFFFFFFFFu)
          continue;
        device const uchar *k_codes = nullptr, *v_codes = nullptr;
        device const QfAffine4VecMeta *k_meta = nullptr, *v_meta = nullptr;
        qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                     p.page_tokens, k_codes, k_meta);
        qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                     p.page_tokens, v_codes, v_meta);
        KVVec4 k0, k1, v0, v1;
        VecOps::load_kv(k_codes, k_meta, within, p.page_tokens, kvh,
                        p.key_value_heads, lane, k0, k1);
        VecOps::load_kv(v_codes, v_meta, within, p.page_tokens, kvh,
                        p.key_value_heads, lane, v0, v1);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 3u; ++h) {
          const float score =
              VecOps::dot_qk(qh0[h], qh1[h], k0, k1, kInvSqrt256);
          const float m = max(hi[h], score);
          const float a = (hi[h] == -INFINITY) ? 0.0f : exp(hi[h] - m);
          const float b = exp(score - m);
          den[h] = fma(den[h], a, b);
          hi[h] = m;
          acc0[h] = fma(float4(b), float4(v0), acc0[h] * a);
          acc1[h] = fma(float4(b), float4(v1), acc1[h] * a);
        }
      }
    }
  }

  if (do_tail) {
    const uint tail_base = complete * qsa.ratio;
    for (uint k = 0u; k < tail; ++k) {
      const uint at = tail_base + k;
      const uint lpage = at / p.page_tokens;
      const uint within = at - lpage * p.page_tokens;
      const uint phys = pages[lpage];
      if (phys == 0xFFFFFFFFu)
        continue;
      device const uchar *k_codes = nullptr, *v_codes = nullptr;
      device const QfAffine4VecMeta *k_meta = nullptr, *v_meta = nullptr;
      qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, k_codes, k_meta);
      qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, v_codes, v_meta);
      KVVec4 k0, k1, v0, v1;
      VecOps::load_kv(k_codes, k_meta, within, p.page_tokens, kvh,
                      p.key_value_heads, lane, k0, k1);
      VecOps::load_kv(v_codes, v_meta, within, p.page_tokens, kvh,
                      p.key_value_heads, lane, v0, v1);
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 3u; ++h) {
        const float score =
            VecOps::dot_qk(qh0[h], qh1[h], k0, k1, kInvSqrt256);
        const float m = max(hi[h], score);
        const float a = (hi[h] == -INFINITY) ? 0.0f : exp(hi[h] - m);
        const float b = exp(score - m);
        den[h] = fma(den[h], a, b);
        hi[h] = m;
        acc0[h] = fma(float4(b), float4(v0), acc0[h] * a);
        acc1[h] = fma(float4(b), float4(v1), acc1[h] * a);
      }
    }
  }

  // Fast bypass when only 1 split is active: write gated output directly with
  // ZERO scratch traffic, ZERO atomics, ZERO barriers!
  if (active_splits == 1u) {
    for (uint h = 0u; h < active_h; ++h) {
      const float inv_den = (den[h] > 0.0f) ? (1.0f / den[h]) : 0.0f;
      const float4 o0 = acc0[h] * inv_den;
      const float4 o1 = acc1[h] * inv_den;
      bfloat4 out0, out1;
      if (p.gate_token_stride != 0u) {
        device const bfloat *g_row = gate + ulong(t) * p.gate_token_stride +
                                     ulong(head0 + h) * p.gate_head_stride;
        device const bfloat4 *g4 =
            reinterpret_cast<device const bfloat4 *>(g_row);
        const float4 s0 = 1.0f / (1.0f + exp(-float4(g4[lane])));
        const float4 s1 = 1.0f / (1.0f + exp(-float4(g4[32u + lane])));
        out0 = bfloat4(float4(bfloat4(o0)) * float4(bfloat4(s0)));
        out1 = bfloat4(float4(bfloat4(o1)) * float4(bfloat4(s1)));
      } else {
        out0 = bfloat4(o0);
        out1 = bfloat4(o1);
      }
      device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
          out + (ulong(t) * p.query_heads + ulong(head0 + h)) * 256ul);
      dst4[lane] = out0;
      dst4[32u + lane] = out1;
    }
    return;
  }

  // Store unit-stride coalesced normalized half2 partials via device atomics.
  for (uint h = 0u; h < active_h; ++h) {
    const ulong rec =
        (ulong(t) * p.query_heads + ulong(head0 + h)) * ulong(split_count) +
        ulong(split);
    if (lane == 0u) {
      atomic_store_explicit(&partial_max_u32[rec], as_type<uint>(hi[h]),
                            memory_order_relaxed);
      atomic_store_explicit(&partial_sum_u32[rec], as_type<uint>(den[h]),
                            memory_order_relaxed);
    }
    const float inv_den = (den[h] > 0.0f) ? (1.0f / den[h]) : 0.0f;
    const half4 o0 = qsa_pack_partial_half4(acc0[h] * inv_den);
    const half4 o1 = qsa_pack_partial_half4(acc1[h] * inv_den);
    device atomic_uint *po = partial_out_u32 + rec * 128ul;
    atomic_store_explicit(&po[0u + lane], as_type<uint>(o0.xy),
                          memory_order_relaxed);
    atomic_store_explicit(&po[32u + lane], as_type<uint>(o0.zw),
                          memory_order_relaxed);
    atomic_store_explicit(&po[64u + lane], as_type<uint>(o1.xy),
                          memory_order_relaxed);
    atomic_store_explicit(&po[96u + lane], as_type<uint>(o1.zw),
                          memory_order_relaxed);
  }

  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  simdgroup_barrier(mem_flags::mem_device);
  uint is_last = 0u;
  if (lane == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint prev =
        atomic_fetch_add_explicit(&split_done[g.y], 1u, memory_order_relaxed);
    if (prev == active_splits - 1u) {
      atomic_store_explicit(&split_done[g.y], 0u, memory_order_relaxed);
      is_last = 1u;
    }
  }
  is_last = simd_broadcast_first(is_last);
  if (is_last == 0u)
    return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);

  // Elected last split TG: 8 independent merge TGs (for T=1) each merge ONLY
  // 3 Q-heads x 8-10 splits with ZERO TG barriers and ZERO TG SRAM!
  for (uint h = 0u; h < active_h; ++h) {
    const uint head = head0 + h;
    const ulong base_rec =
        (ulong(t) * p.query_heads + ulong(head)) * ulong(split_count);

    const float m0 =
        (lane < active_splits)
            ? as_type<float>(atomic_load_explicit(
                  &partial_max_u32[base_rec + lane], memory_order_relaxed))
            : -INFINITY;
    const float l0 =
        (lane < active_splits)
            ? as_type<float>(atomic_load_explicit(
                  &partial_sum_u32[base_rec + lane], memory_order_relaxed))
            : 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    if (active_splits > 32u && (32u + lane) < active_splits) {
      m1 = as_type<float>(atomic_load_explicit(
          &partial_max_u32[base_rec + 32u + lane], memory_order_relaxed));
      l1 = as_type<float>(atomic_load_explicit(
          &partial_sum_u32[base_rec + 32u + lane], memory_order_relaxed));
    }
    const float global_m = simd_max(max(m0, m1));
    const float w0 = (m0 > -INFINITY) ? (l0 * exp(m0 - global_m)) : 0.0f;
    const float w1 = (m1 > -INFINITY) ? (l1 * exp(m1 - global_m)) : 0.0f;
    const float global_l = simd_sum(w0 + w1);
    const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
    const float nw0 = w0 * inv_l;
    const float nw1 = w1 * inv_l;

    float4 mo0(0.0f), mo1(0.0f);
    const uint lim0 = min(active_splits, 32u);
    for (uint s = 0u; s < lim0; ++s) {
      const float nw = simd_shuffle(nw0, s);
      if (nw > 0.0f) {
        device atomic_uint *po = partial_out_u32 + (base_rec + s) * 128ul;
        const half2 p0 = as_type<half2>(
            atomic_load_explicit(&po[0u + lane], memory_order_relaxed));
        const half2 p1 = as_type<half2>(
            atomic_load_explicit(&po[32u + lane], memory_order_relaxed));
        const half2 p2 = as_type<half2>(
            atomic_load_explicit(&po[64u + lane], memory_order_relaxed));
        const half2 p3 = as_type<half2>(
            atomic_load_explicit(&po[96u + lane], memory_order_relaxed));
        mo0 = fma(float4(p0.x, p0.y, p1.x, p1.y), float4(nw), mo0);
        mo1 = fma(float4(p2.x, p2.y, p3.x, p3.y), float4(nw), mo1);
      }
    }
    if (active_splits > 32u) {
      const uint lim1 = min(active_splits, 64u);
      for (uint s = 32u; s < lim1; ++s) {
        const float nw = simd_shuffle(nw1, s - 32u);
        if (nw > 0.0f) {
          device atomic_uint *po = partial_out_u32 + (base_rec + s) * 128ul;
          const half2 p0 = as_type<half2>(
              atomic_load_explicit(&po[0u + lane], memory_order_relaxed));
          const half2 p1 = as_type<half2>(
              atomic_load_explicit(&po[32u + lane], memory_order_relaxed));
          const half2 p2 = as_type<half2>(
              atomic_load_explicit(&po[64u + lane], memory_order_relaxed));
          const half2 p3 = as_type<half2>(
              atomic_load_explicit(&po[96u + lane], memory_order_relaxed));
          mo0 = fma(float4(p0.x, p0.y, p1.x, p1.y), float4(nw), mo0);
          mo1 = fma(float4(p2.x, p2.y, p3.x, p3.y), float4(nw), mo1);
        }
      }
    }

    bfloat4 out0, out1;
    if (p.gate_token_stride != 0u) {
      device const bfloat *g_row = gate + ulong(t) * p.gate_token_stride +
                                   ulong(head) * p.gate_head_stride;
      device const bfloat4 *g4 =
          reinterpret_cast<device const bfloat4 *>(g_row);
      const float4 s0 = 1.0f / (1.0f + exp(-float4(g4[lane])));
      const float4 s1 = 1.0f / (1.0f + exp(-float4(g4[32u + lane])));
      out0 = bfloat4(float4(bfloat4(mo0)) * float4(bfloat4(s0)));
      out1 = bfloat4(float4(bfloat4(mo1)) * float4(bfloat4(s1)));
    } else {
      out0 = bfloat4(mo0);
      out1 = bfloat4(mo1);
    }
    device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
        out + (ulong(t) * p.query_heads + ulong(head)) * 256ul);
    dst4[lane] = out0;
    dst4[32u + lane] = out1;
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_sparse_attention_split_fused_bf16_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out,
    device atomic_uint *partial_max_u32, device atomic_uint *partial_sum_u32,
    device atomic_uint *partial_out_u32, device atomic_uint *split_done,
    device const uint *pages, device const uint *selected,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_attention_split_fused_hd256_core<0u>(
      q, gate, kc, vc, out, partial_max_u32, partial_sum_u32, partial_out_u32,
      split_done, pages, selected, p, qsa, lane, g);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_sparse_attention_split_fused_affine4_legacy_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out,
    device atomic_uint *partial_max_u32, device atomic_uint *partial_sum_u32,
    device atomic_uint *partial_out_u32, device atomic_uint *split_done,
    device const uint *pages, device const uint *selected,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_attention_split_fused_hd256_core<1u>(
      q, gate, kc, vc, out, partial_max_u32, partial_sum_u32, partial_out_u32,
      split_done, pages, selected, p, qsa, lane, g);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_sparse_attention_split_fused_affine4_planar_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out,
    device atomic_uint *partial_max_u32, device atomic_uint *partial_sum_u32,
    device atomic_uint *partial_out_u32, device atomic_uint *split_done,
    device const uint *pages, device const uint *selected,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_attention_split_fused_hd256_core<2u>(
      q, gate, kc, vc, out, partial_max_u32, partial_sum_u32, partial_out_u32,
      split_done, pages, selected, p, qsa, lane, g);
}

// ----------------------------------------------------------------------------
// P2 (Stage-1b Overhaul): 4-Barrier Q-in-Registers GQA-12 BK=16
// `simdgroup_matrix` Flash-Decoding (hd == 256)
// - 128 threads (4 SGs) cooperatively serve ALL 12 Q-heads of 1 KV head
//   (`BM=16`, padded rows 12..15 zeroed), reading & dequantizing each KV token
//   ONLY ONCE (-75% KV traffic & dequant ALU vs 3-head `split_fused`!).
// - Scaled Q (`16 x 256`) stays resident in per-SG registers (`q00..q07,
//   q10..q17` = 16 GPRs/thr -> 0 TG SRAM reads for Q inside the loop!).
// - Full `[16, 256]` `K` / `V` staged in `tg.buf.kv` (8 KiB) disjoint from
//   `tg.s[4][16*16]` (4 KiB) -> 13,488 B static TG SRAM (<= 14,336 B GQA cap,
//   2 TGs/core capacity on Apple10 for 80-TG grid, 0 AIR allocas!).
// - Fast 16-bit MMA for BOTH `Q@K^T` (`bfloat8x8`/`half8x8 -> float8x8`) AND
//   `P@V` (`half8x8 -> float8x8`, 4x higher Apple10 MMA throughput than FP32!)
//   with ONLY 4 `threadgroup_barrier`s per 16-token KV tile (down from 14!)
//   and overlapped `V` load + 4-SG parallel 16-lane warp-reduce FP32 softmax!
// - Exposes BOTH:
//   * 2-pass `gqa12_mma_split_partial_*_hd256` (80 TGs = 40 splits x 2 KVH,
//     0 cross-TG atomics, pairs with existing 24-TG `split_merge_hd256`!)
//   * 1-pass `gqa12_mma_split_fused_*_hd256` (self-merging fallback/A/B).
// ----------------------------------------------------------------------------
template <uint KV_MODE>
struct QsaMmaTraits {
  using QkT = half;
  using QkFragT = simdgroup_half8x8;
};

template <>
struct QsaMmaTraits<0u> {
  using QkT = bfloat;
  using QkFragT = simdgroup_bfloat8x8;
};

template <uint KV_MODE>
struct QsaMmaTgShared {
  using QkT = typename QsaMmaTraits<KV_MODE>::QkT;
  union {
    QkT kv[16 * 256];       // 8,192 B: prologue Q, then full K [16, 256]
    half kv_h[16 * 256];    // 8,192 B: full V [16, 256] in half for fast P@V
    float out8[8 * 256];    // 8,192 B: epilogue 8-row FP32 staging
  } buf;
  float s[4][16 * 16];      // 4,096 B: 4 SGs x [16, 16] partial Q@K^T
  half p[16 * 16];          //   512 B: FP16 softmax weights P [16, 16]
  float diag[2][8 * 8];     //   512 B: 2 x [8, 8] diagonal rescale matrices
  float row_m[16];          //    64 B: running row max
  float row_l[16];          //    64 B: running row sum
  uint rescale_flags[4];    //    16 B: per-SG rescale flags
  uint meta[8];             //    32 B: loop-invariant metadata
  uchar col_valid[16];      //    16 B: per-tile resident page validity
};

template <uint KV_MODE>
struct QsaMmaOps {
  // Affine4 (KV_MODE == 1 or 2): QkT = half, V = half (coalesced 64B lines).
  __attribute__((always_inline)) static inline void store_q_row(
      device const bfloat4 *q4, threadgroup half *dst_row, uint v_local,
      float scale) {
    threadgroup half4 *dst_h4 = reinterpret_cast<threadgroup half4 *>(dst_row);
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 8u; ++c) {
      const uint idx = c * 8u + v_local;
      dst_h4[idx] = half4(clamp(float4(q4[idx]) * scale, float4(-65504.0f),
                                float4(65504.0f)));
    }
  }

  __attribute__((always_inline)) static inline void load_kv256_half(
      device const uchar *cache, uint phys, uint within, bool tok_valid,
      uint kvh, uint kh, uint page_tokens, uint t_local, uint v_local,
      threadgroup half *dst_kv) {
    if (!tok_valid) {
      threadgroup uint4 *dst_u4 =
          reinterpret_cast<threadgroup uint4 *>(dst_kv + t_local * 256u);
      dst_u4[v_local + 0u] = uint4(0u);
      dst_u4[v_local + 8u] = uint4(0u);
      dst_u4[v_local + 16u] = uint4(0u);
      dst_u4[v_local + 24u] = uint4(0u);
      return;
    }
    device const uchar *codes = nullptr;
    device const QfAffine4VecMeta *meta = nullptr;
    qsa_page_ptrs_hd256<KV_MODE>(cache, phys, kvh, kh, page_tokens, codes,
                                 meta);
    // Group 0 (dims 0..127): 8 threads read 8 contiguous uint2s = 1 64B line.
    {
      const half4 hs = half4(meta[within].scale[0]);
      const half4 hz = half4(meta[within].zero[0]);
      const uint2 pk = reinterpret_cast<device const uint2 *>(
          codes + ulong(within) * 64ul)[v_local];
      threadgroup half4 *dst_h4 = reinterpret_cast<threadgroup half4 *>(
          dst_kv + t_local * 256u + v_local * 16u);
      const ushort lo0 = ushort(pk.x & 0xFFFFu);
      const ushort hi0 = ushort(pk.x >> 16u);
      const ushort lo1 = ushort(pk.y & 0xFFFFu);
      const ushort hi1 = ushort(pk.y >> 16u);
      dst_h4[0] = fma(half4(ushort4(lo0 & 15u, (lo0 >> 4u) & 15u,
                                    (lo0 >> 8u) & 15u, lo0 >> 12u)),
                      hs, hz);
      dst_h4[1] = fma(half4(ushort4(hi0 & 15u, (hi0 >> 4u) & 15u,
                                    (hi0 >> 8u) & 15u, hi0 >> 12u)),
                      hs, hz);
      dst_h4[2] = fma(half4(ushort4(lo1 & 15u, (lo1 >> 4u) & 15u,
                                    (lo1 >> 8u) & 15u, lo1 >> 12u)),
                      hs, hz);
      dst_h4[3] = fma(half4(ushort4(hi1 & 15u, (hi1 >> 4u) & 15u,
                                    (hi1 >> 8u) & 15u, hi1 >> 12u)),
                      hs, hz);
    }
    // Group 1 (dims 128..255): 8 threads read 8 contiguous uint2s = 1 64B line.
    {
      const half4 hs = half4(meta[within].scale[1]);
      const half4 hz = half4(meta[within].zero[1]);
      const uint2 pk = reinterpret_cast<device const uint2 *>(
          codes + (ulong(page_tokens) + ulong(within)) * 64ul)[v_local];
      threadgroup half4 *dst_h4 = reinterpret_cast<threadgroup half4 *>(
          dst_kv + t_local * 256u + 128u + v_local * 16u);
      const ushort lo0 = ushort(pk.x & 0xFFFFu);
      const ushort hi0 = ushort(pk.x >> 16u);
      const ushort lo1 = ushort(pk.y & 0xFFFFu);
      const ushort hi1 = ushort(pk.y >> 16u);
      dst_h4[0] = fma(half4(ushort4(lo0 & 15u, (lo0 >> 4u) & 15u,
                                    (lo0 >> 8u) & 15u, lo0 >> 12u)),
                      hs, hz);
      dst_h4[1] = fma(half4(ushort4(hi0 & 15u, (hi0 >> 4u) & 15u,
                                    (hi0 >> 8u) & 15u, hi0 >> 12u)),
                      hs, hz);
      dst_h4[2] = fma(half4(ushort4(lo1 & 15u, (lo1 >> 4u) & 15u,
                                    (lo1 >> 8u) & 15u, lo1 >> 12u)),
                      hs, hz);
      dst_h4[3] = fma(half4(ushort4(hi1 & 15u, (hi1 >> 4u) & 15u,
                                    (hi1 >> 8u) & 15u, hi1 >> 12u)),
                      hs, hz);
    }
  }

  __attribute__((always_inline)) static inline void load_k256(
      device const uchar *kc, uint phys, uint within, bool tok_valid, uint kvh,
      uint kh, uint page_tokens, uint t_local, uint v_local,
      threadgroup half *dst_kv) {
    load_kv256_half(kc, phys, within, tok_valid, kvh, kh, page_tokens, t_local,
                    v_local, dst_kv);
  }

  __attribute__((always_inline)) static inline void load_v256(
      device const uchar *vc, uint phys, uint within, bool tok_valid, uint kvh,
      uint kh, uint page_tokens, uint t_local, uint v_local,
      threadgroup half *dst_kv_h) {
    load_kv256_half(vc, phys, within, tok_valid, kvh, kh, page_tokens, t_local,
                    v_local, dst_kv_h);
  }

  __attribute__((always_inline)) static inline float exp_score(float diff) {
    constexpr float kLog2E = 1.4426950408889634f;
    return fast::exp2(diff * kLog2E);
  }
};

template <>
struct QsaMmaOps<0u> {
  // BF16 (KV_MODE == 0): bfloat8x8 for Q@K^T, half8x8 for P@V (10-bit P mantissa!).
  __attribute__((always_inline)) static inline void store_q_row(
      device const bfloat4 *q4, threadgroup bfloat *dst_row, uint v_local,
      float scale) {
    threadgroup bfloat4 *dst_bf4 =
        reinterpret_cast<threadgroup bfloat4 *>(dst_row);
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 8u; ++c) {
      const uint idx = c * 8u + v_local;
      dst_bf4[idx] = bfloat4(float4(q4[idx]) * scale);
    }
  }

  __attribute__((always_inline)) static inline void load_k256(
      device const uchar *kc, uint phys, uint within, bool tok_valid, uint kvh,
      uint kh, uint page_tokens, uint t_local, uint v_local,
      threadgroup bfloat *dst_kv) {
    threadgroup uint4 *dst_u4 =
        reinterpret_cast<threadgroup uint4 *>(dst_kv + t_local * 256u);
    if (!tok_valid) {
      dst_u4[v_local + 0u] = uint4(0u);
      dst_u4[v_local + 8u] = uint4(0u);
      dst_u4[v_local + 16u] = uint4(0u);
      dst_u4[v_local + 24u] = uint4(0u);
      return;
    }
    device const uchar *codes = nullptr;
    device const QfAffine4VecMeta *meta = nullptr;
    qsa_page_ptrs_hd256<0u>(kc, phys, kvh, kh, page_tokens, codes, meta);
    device const uint4 *src_u4 = reinterpret_cast<device const uint4 *>(
        reinterpret_cast<device const bfloat *>(codes) +
        (ulong(within) * ulong(kh) + ulong(kvh)) * 256ul);
    dst_u4[v_local + 0u] = src_u4[v_local + 0u];
    dst_u4[v_local + 8u] = src_u4[v_local + 8u];
    dst_u4[v_local + 16u] = src_u4[v_local + 16u];
    dst_u4[v_local + 24u] = src_u4[v_local + 24u];
  }

  __attribute__((always_inline)) static inline void load_v256(
      device const uchar *vc, uint phys, uint within, bool tok_valid, uint kvh,
      uint kh, uint page_tokens, uint t_local, uint v_local,
      threadgroup half *dst_kv_h) {
    if (!tok_valid) {
      threadgroup uint4 *dst_u4 =
          reinterpret_cast<threadgroup uint4 *>(dst_kv_h + t_local * 256u);
      dst_u4[v_local + 0u] = uint4(0u);
      dst_u4[v_local + 8u] = uint4(0u);
      dst_u4[v_local + 16u] = uint4(0u);
      dst_u4[v_local + 24u] = uint4(0u);
      return;
    }
    device const uchar *codes = nullptr;
    device const QfAffine4VecMeta *meta = nullptr;
    qsa_page_ptrs_hd256<0u>(vc, phys, kvh, kh, page_tokens, codes, meta);
    device const bfloat4 *src_bf4 = reinterpret_cast<device const bfloat4 *>(
        reinterpret_cast<device const bfloat *>(codes) +
        (ulong(within) * ulong(kh) + ulong(kvh)) * 256ul);
    threadgroup half4 *dst_h4 =
        reinterpret_cast<threadgroup half4 *>(dst_kv_h + t_local * 256u);
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 8u; ++c) {
      const uint idx = c * 8u + v_local;
      dst_h4[idx] = half4(
          clamp(float4(src_bf4[idx]), float4(-65504.0f), float4(65504.0f)));
    }
  }

  __attribute__((always_inline)) static inline float exp_score(float diff) {
    return exp(diff);
  }
};

__attribute__((always_inline)) inline void qsa_mma_store_o_row8(
    simdgroup_float8x8 r0, simdgroup_float8x8 r1, simdgroup_float8x8 r2,
    simdgroup_float8x8 r3, simdgroup_float8x8 r4, simdgroup_float8x8 r5,
    simdgroup_float8x8 r6, simdgroup_float8x8 r7, uint sg,
    threadgroup float *out8) {
  const uint base = sg * 64u;
  simdgroup_store(r0, &out8[base + 0u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r1, &out8[base + 8u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r2, &out8[base + 16u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r3, &out8[base + 24u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r4, &out8[base + 32u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r5, &out8[base + 40u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r6, &out8[base + 48u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(r7, &out8[base + 56u], 256ul, ulong2(0ul, 0ul), false);
}

// [MODEL:Qwen3.8-Flash-Next] Stage 6 (WI6.6a): optional GridOrderTFirst=true (`g.x = token`, `g.y = split * tgs_per_tok + rem`)
// to co-locate TGs sharing the same `(split, kvh)` KV slice across tokens in SLC/L2.
template <uint KV_MODE, bool SELF_MERGE, bool FP32_PARTIAL = false,
          bool GridOrderTFirst = false>
__attribute__((always_inline)) inline void qsa_attention_gqa12_mma_hd256_core(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out,
    device float *partial_max_f, device float *partial_sum_f,
    device half *partial_out_h, device atomic_uint *partial_max_u32,
    device atomic_uint *partial_sum_u32, device atomic_uint *partial_out_u32,
    device atomic_uint *split_done, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, threadgroup QsaMmaTgShared<KV_MODE> &tg,
    uint tid, uint lane, uint sg, uint3 g) {
  using QkFragT = typename QsaMmaTraits<KV_MODE>::QkFragT;
  using Ops = QsaMmaOps<KV_MODE>;

  const uint gqa = p.query_heads / p.key_value_heads;
  const uint gqa_groups_per_kv = (gqa + 11u) / 12u;
  const uint tgs_per_tok = p.key_value_heads * gqa_groups_per_kv;
  const uint split_count = max(1u, qsa.split_count);
  uint t = 0u;
  uint split = 0u;
  uint rem = 0u;
  if (GridOrderTFirst) {
    t = g.x;
    if (t >= p.tokens)
      return;
    split = g.y / tgs_per_tok;
    if (split >= split_count)
      return;
    rem = g.y - split * tgs_per_tok;
  } else {
    const uint base_id = g.y;
    t = base_id / tgs_per_tok;
    if (t >= p.tokens)
      return;
    split = g.x;
    if (split >= split_count)
      return;
    rem = base_id - t * tgs_per_tok;
  }
  const uint kvh = rem / gqa_groups_per_kv;
  const uint sub = rem - kvh * gqa_groups_per_kv;
  const uint kv_head_end = (kvh + 1u) * gqa;
  const uint head0 = kvh * gqa + sub * 12u;
  if (head0 >= kv_head_end)
    return;
  const uint active_h = min(12u, kv_head_end - head0);

  const uint end = p.cache_start + t + 1u;
  const uint complete = end >> 2u; // ratio == 4u
  const uint tail = end & 3u;
  const bool is_sparse = (complete > qsa.topk);
  const uint full_blocks = is_sparse ? qsa.topk : complete;
  const uint total_valid_toks = (full_blocks << 2u) + tail;
  const uint total_tiles = max(1u, (total_valid_toks + 15u) >> 4u);
  const uint active_splits = min(split_count, total_tiles);
  if (split >= active_splits) {
    if (!SELF_MERGE && tid < active_h) {
      const ulong rec =
          (ulong(t) * p.query_heads + ulong(head0 + tid)) * ulong(split_count) +
          ulong(split);
      partial_max_f[rec] = -INFINITY;
      partial_sum_f[rec] = 0.0f;
    }
    return;
  }

  const uint tile_start = (split * total_tiles) / active_splits;
  const uint tile_end = ((split + 1u) * total_tiles) / active_splits;

  constexpr float kInvSqrt256 = 0.0625f;

  // Initialize metadata & stage scaled Q [16, 256] into tg.buf.kv once.
  tg.diag[tid >> 6u][tid & 63u] = 0.0f;
  if (tid < 16u) {
    tg.row_m[tid] = -INFINITY;
    tg.row_l[tid] = 0.0f;
  }
  if (tid == 0u) {
    tg.meta[0] = active_h;
    tg.meta[1] = active_splits;
    tg.meta[2] = head0;
    tg.meta[3] = t;
    tg.meta[4] = kvh;
    tg.meta[5] = full_blocks;
    tg.meta[6] = total_valid_toks;
    tg.meta[7] = (complete << 1u) | (is_sparse ? 1u : 0u);
  }

  const uint t_local = tid >> 3u;
  const uint v_local = tid & 7u;
  if (t_local < active_h) {
    device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
        q + ulong(t) * p.query_token_stride +
        ulong(head0 + t_local) * p.query_head_stride);
    Ops::store_q_row(q4, tg.buf.kv + t_local * 256u, v_local, kInvSqrt256);
  } else {
    threadgroup uint4 *dst_u4 =
        reinterpret_cast<threadgroup uint4 *>(tg.buf.kv + t_local * 256u);
    dst_u4[v_local + 0u] = uint4(0u);
    dst_u4[v_local + 8u] = uint4(0u);
    dst_u4[v_local + 16u] = uint4(0u);
    dst_u4[v_local + 24u] = uint4(0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Load scaled Q [16, 64] per SG into 16 explicit scalar fragments (16 GPRs,
  // 0 AIR allocas) -> ZERO TG SRAM reads for Q inside the main KV loop!
  const uint sg_col = sg * 64u;
  QkFragT q00, q01, q02, q03, q04, q05, q06, q07;
  QkFragT q10, q11, q12, q13, q14, q15, q16, q17;
  simdgroup_load(q00, &tg.buf.kv[0u * 256u + sg_col + 0u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q01, &tg.buf.kv[0u * 256u + sg_col + 8u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q02, &tg.buf.kv[0u * 256u + sg_col + 16u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q03, &tg.buf.kv[0u * 256u + sg_col + 24u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q04, &tg.buf.kv[0u * 256u + sg_col + 32u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q05, &tg.buf.kv[0u * 256u + sg_col + 40u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q06, &tg.buf.kv[0u * 256u + sg_col + 48u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q07, &tg.buf.kv[0u * 256u + sg_col + 56u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q10, &tg.buf.kv[8u * 256u + sg_col + 0u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q11, &tg.buf.kv[8u * 256u + sg_col + 8u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q12, &tg.buf.kv[8u * 256u + sg_col + 16u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q13, &tg.buf.kv[8u * 256u + sg_col + 24u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q14, &tg.buf.kv[8u * 256u + sg_col + 32u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q15, &tg.buf.kv[8u * 256u + sg_col + 40u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q16, &tg.buf.kv[8u * 256u + sg_col + 48u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q17, &tg.buf.kv[8u * 256u + sg_col + 56u], 256ul, ulong2(0ul, 0ul), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 16 explicit scalar FP32 simdgroup_float8x8 accumulators (32 GPRs, 0 allocas!).
  simdgroup_float8x8 o00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 o01 = o00, o02 = o00, o03 = o00;
  simdgroup_float8x8 o04 = o00, o05 = o00, o06 = o00, o07 = o00;
  simdgroup_float8x8 o10 = o00, o11 = o00, o12 = o00, o13 = o00;
  simdgroup_float8x8 o14 = o00, o15 = o00, o16 = o00, o17 = o00;

  // Main BK=16 Flash-Decoding loop: EXACTLY 4 barriers per 16-token KV tile!
  const bool pt_pow2 = (p.page_tokens & (p.page_tokens - 1u)) == 0u;
  const uint pt_shift = ctz(p.page_tokens);
  const uint pt_mask = p.page_tokens - 1u;
  for (uint ti = tile_start; ti < tile_end; ++ti) {
    const uint m_kvh = tg.meta[4];
    const uint m_full_blocks = tg.meta[5];
    const uint m_total_valid = tg.meta[6];
    const uint m_cflag = tg.meta[7];
    const uint tile_valid_n = min(16u, m_total_valid - ti * 16u);
    bool tok_valid = (t_local < tile_valid_n);
    uint my_phys = 0u;
    uint my_within = 0u;
    if (tok_valid) {
      const uint b_idx = (ti << 2u) + (t_local >> 2u);
      const uint sub_tok = t_local & 3u;
      uint blk;
      if (b_idx < m_full_blocks) {
        blk = ((m_cflag & 1u) != 0u)
                  ? selected[ulong(tg.meta[3]) * qsa.topk + b_idx]
                  : b_idx;
      } else {
        blk = m_cflag >> 1u;
      }
      const uint at = (blk << 2u) + sub_tok;
      const uint lpage = pt_pow2 ? (at >> pt_shift) : (at / p.page_tokens);
      my_phys = pages[lpage];
      if (my_phys == 0xFFFFFFFFu) {
        tok_valid = false;
      } else {
        my_within = pt_pow2 ? (at & pt_mask) : (at - lpage * p.page_tokens);
      }
    }
    if (v_local == 0u) {
      tg.col_valid[t_local] = tok_valid ? uchar(1u) : uchar(0u);
    }

    // 1. Load full K [16, 256] -> tg.buf.kv (Barrier #1).
    Ops::load_k256(kc, my_phys, my_within, tok_valid, m_kvh, p.key_value_heads,
                   p.page_tokens, t_local, v_local, tg.buf.kv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. S_part[sg] = Q_reg [16, 64] @ K^T [64, 16] + store disjoint tg.s[sg]
    //    (Barrier #2).
    simdgroup_float8x8 s00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s01 = s00, s10 = s00, s11 = s00;
#define QSA_MMA_QK_STEP(Q0, Q1, KOFF)                                          \
  do {                                                                         \
    QkFragT k0, k1;                                                            \
    simdgroup_load(k0, &tg.buf.kv[0u * 256u + sg_col + (KOFF)], 256ul,         \
                   ulong2(0ul, 0ul), true);                                    \
    simdgroup_load(k1, &tg.buf.kv[8u * 256u + sg_col + (KOFF)], 256ul,         \
                   ulong2(0ul, 0ul), true);                                    \
    simdgroup_multiply_accumulate(s00, Q0, k0, s00);                           \
    simdgroup_multiply_accumulate(s01, Q0, k1, s01);                           \
    simdgroup_multiply_accumulate(s10, Q1, k0, s10);                           \
    simdgroup_multiply_accumulate(s11, Q1, k1, s11);                           \
  } while (0)
    QSA_MMA_QK_STEP(q00, q10, 0u);
    QSA_MMA_QK_STEP(q01, q11, 8u);
    QSA_MMA_QK_STEP(q02, q12, 16u);
    QSA_MMA_QK_STEP(q03, q13, 24u);
    QSA_MMA_QK_STEP(q04, q14, 32u);
    QSA_MMA_QK_STEP(q05, q15, 40u);
    QSA_MMA_QK_STEP(q06, q16, 48u);
    QSA_MMA_QK_STEP(q07, q17, 56u);
#undef QSA_MMA_QK_STEP

    simdgroup_store(s00, &tg.s[sg][0u * 16u + 0u], 16ul, ulong2(0ul, 0ul),
                    false);
    simdgroup_store(s01, &tg.s[sg][0u * 16u + 8u], 16ul, ulong2(0ul, 0ul),
                    false);
    simdgroup_store(s10, &tg.s[sg][8u * 16u + 0u], 16ul, ulong2(0ul, 0ul),
                    false);
    simdgroup_store(s11, &tg.s[sg][8u * 16u + 8u], 16ul, ulong2(0ul, 0ul),
                    false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Overlapped full V [16, 256] load (-> tg.buf.kv_h) + 4-SG parallel
    //    16-lane warp-reduce FP32 online softmax (tg.s -> tg.p/diag)
    //    (ZERO barrier between them; Barrier #3 after both!).
    Ops::load_v256(vc, my_phys, my_within, tok_valid, m_kvh, p.key_value_heads,
                   p.page_tokens, t_local, v_local, tg.buf.kv_h);
    {
      const uint m_active_h = tg.meta[0];
      const uint half_sg = lane >> 4u;
      const uint col = lane & 15u;
      bool sg_need_rescale = false;
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 2u; ++r) {
        const uint row = sg * 4u + r * 2u + half_sg;
        const bool row_ok = (row < m_active_h);
        const bool c_valid = row_ok && (tg.col_valid[col] != 0u);
        const float sv =
            c_valid ? ((tg.s[0][row * 16u + col] + tg.s[1][row * 16u + col]) +
                       (tg.s[2][row * 16u + col] + tg.s[3][row * 16u + col]))
                    : -INFINITY;
        float tmax = sv;
        tmax = max(tmax, simd_shuffle_xor(tmax, 8u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 4u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 2u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
        const bool has_valid_score = row_ok && (tmax > -INFINITY);
        const float prev_m = row_ok ? tg.row_m[row] : -INFINITY;
        const float new_m = has_valid_score ? max(prev_m, tmax) : prev_m;
        const float alpha = (prev_m == -INFINITY || !has_valid_score)
                                ? 0.0f
                                : Ops::exp_score(prev_m - new_m);
        const half pv_h =
            c_valid ? half(Ops::exp_score(sv - new_m)) : half(0.0h);
        float psum = float(pv_h);
        psum += simd_shuffle_xor(psum, 8u);
        psum += simd_shuffle_xor(psum, 4u);
        psum += simd_shuffle_xor(psum, 2u);
        psum += simd_shuffle_xor(psum, 1u);
        tg.p[row * 16u + col] = pv_h;
        if (col == 0u) {
          if (row_ok) {
            const float diag_val =
                (prev_m == -INFINITY || !has_valid_score) ? 1.0f : alpha;
            tg.diag[row >> 3u][(row & 7u) * 8u + (row & 7u)] = diag_val;
            if (has_valid_score) {
              tg.row_l[row] = fma(tg.row_l[row], alpha, psum);
              tg.row_m[row] = new_m;
            }
            if ((prev_m > -INFINITY) && has_valid_score && (alpha != 1.0f)) {
              sg_need_rescale = true;
            }
          } else {
            tg.diag[row >> 3u][(row & 7u) * 8u + (row & 7u)] = 1.0f;
          }
        }
      }
      const uint any_r = simd_any(sg_need_rescale) ? 1u : 0u;
      if (lane == 0u)
        tg.rescale_flags[sg] = any_r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Diagonal rescale + full `half8x8 -> float8x8` P@V (Barrier #4).
    if ((tg.rescale_flags[0] | tg.rescale_flags[1]) != 0u) {
      simdgroup_float8x8 d_alpha;
      const simdgroup_float8x8 zm =
          make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_load(d_alpha, &tg.diag[0][0], 8ul, ulong2(0ul, 0ul), false);
      simdgroup_multiply_accumulate(o00, d_alpha, o00, zm);
      simdgroup_multiply_accumulate(o01, d_alpha, o01, zm);
      simdgroup_multiply_accumulate(o02, d_alpha, o02, zm);
      simdgroup_multiply_accumulate(o03, d_alpha, o03, zm);
      simdgroup_multiply_accumulate(o04, d_alpha, o04, zm);
      simdgroup_multiply_accumulate(o05, d_alpha, o05, zm);
      simdgroup_multiply_accumulate(o06, d_alpha, o06, zm);
      simdgroup_multiply_accumulate(o07, d_alpha, o07, zm);
    }
    if ((tg.rescale_flags[2] | tg.rescale_flags[3]) != 0u) {
      simdgroup_float8x8 d_alpha;
      const simdgroup_float8x8 zm =
          make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_load(d_alpha, &tg.diag[1][0], 8ul, ulong2(0ul, 0ul), false);
      simdgroup_multiply_accumulate(o10, d_alpha, o10, zm);
      simdgroup_multiply_accumulate(o11, d_alpha, o11, zm);
      simdgroup_multiply_accumulate(o12, d_alpha, o12, zm);
      simdgroup_multiply_accumulate(o13, d_alpha, o13, zm);
      simdgroup_multiply_accumulate(o14, d_alpha, o14, zm);
      simdgroup_multiply_accumulate(o15, d_alpha, o15, zm);
      simdgroup_multiply_accumulate(o16, d_alpha, o16, zm);
      simdgroup_multiply_accumulate(o17, d_alpha, o17, zm);
    }

    simdgroup_half8x8 p00, p01, p10, p11;
    simdgroup_load(p00, &tg.p[0u * 16u + 0u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_load(p01, &tg.p[0u * 16u + 8u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_load(p10, &tg.p[8u * 16u + 0u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_load(p11, &tg.p[8u * 16u + 8u], 16ul, ulong2(0ul, 0ul), false);
#define QSA_MMA_PV_COL2(O0, O1, VOFF)                                          \
  do {                                                                         \
    simdgroup_half8x8 v0, v1;                                                  \
    simdgroup_load(v0, &tg.buf.kv_h[0u * 256u + sg_col + (VOFF)], 256ul,       \
                   ulong2(0ul, 0ul), false);                                   \
    simdgroup_load(v1, &tg.buf.kv_h[8u * 256u + sg_col + (VOFF)], 256ul,       \
                   ulong2(0ul, 0ul), false);                                   \
    simdgroup_multiply_accumulate(O0, p00, v0, O0);                            \
    simdgroup_multiply_accumulate(O0, p01, v1, O0);                            \
    simdgroup_multiply_accumulate(O1, p10, v0, O1);                            \
    simdgroup_multiply_accumulate(O1, p11, v1, O1);                            \
  } while (0)
    QSA_MMA_PV_COL2(o00, o10, 0u);
    QSA_MMA_PV_COL2(o01, o11, 8u);
    QSA_MMA_PV_COL2(o02, o12, 16u);
    QSA_MMA_PV_COL2(o03, o13, 24u);
    QSA_MMA_PV_COL2(o04, o14, 32u);
    QSA_MMA_PV_COL2(o05, o15, 40u);
    QSA_MMA_PV_COL2(o06, o16, 48u);
    QSA_MMA_PV_COL2(o07, o17, 56u);
#undef QSA_MMA_PV_COL2
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint e_active_h = tg.meta[0];
  const uint e_active_splits = tg.meta[1];
  const uint e_head0 = tg.meta[2];
  const uint e_t = tg.meta[3];
  const uint e_split = GridOrderTFirst ? (g.y / tgs_per_tok) : g.x;
  const uint e_split_count = max(1u, qsa.split_count);

  // 2-Pass Split-Partial Epilogue (ZERO cross-TG atomics, ZERO seq_cst fences;
  // pairs directly with fast 24-TG `qwen4_sparse_attention_split_merge_hd256`!).
  if (!SELF_MERGE) {
    #pragma clang loop unroll(full)
    for (uint m8 = 0u; m8 < 2u; ++m8) {
      const uint row_base = m8 * 8u;
      if (row_base < e_active_h) {
        if (m8 == 1u)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m8 == 0u) {
          qsa_mma_store_o_row8(o00, o01, o02, o03, o04, o05, o06, o07, sg,
                               tg.buf.out8);
        } else {
          qsa_mma_store_o_row8(o10, o11, o12, o13, o14, o15, o16, o17, sg,
                               tg.buf.out8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_rows_in_half = min(8u, e_active_h - row_base);
        for (uint r_in_8 = sg; r_in_8 < n_rows_in_half; r_in_8 += 4u) {
          const uint m = row_base + r_in_8;
          const uint head = e_head0 + m;
          const ulong rec =
              (ulong(e_t) * p.query_heads + ulong(head)) * ulong(e_split_count) +
              ulong(e_split);
          const float hm = tg.row_m[m];
          const float den = tg.row_l[m];
          if (lane == 0u) {
            partial_max_f[rec] = hm;
            partial_sum_f[rec] = den;
          }
          const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
          threadgroup const float4 *o_src4 =
              reinterpret_cast<threadgroup const float4 *>(tg.buf.out8 +
                                                           r_in_8 * 256u);
          if (FP32_PARTIAL) {
            device float4 *po4 =
                reinterpret_cast<device float4 *>(partial_out_h) + rec * 64ul;
            po4[lane] = o_src4[lane] * inv_den;
            po4[32u + lane] = o_src4[32u + lane] * inv_den;
          } else {
            device half4 *po4 =
                reinterpret_cast<device half4 *>(partial_out_h + rec * 256ul);
            po4[lane] = qsa_pack_partial_half4(o_src4[lane] * inv_den);
            po4[32u + lane] =
                qsa_pack_partial_half4(o_src4[32u + lane] * inv_den);
          }
        }
      }
    }
    return;
  }

  // 1-Pass Self-Merging Epilogue: fast single-split bypass (zero atomics!).
  if (e_active_splits == 1u) {
    #pragma clang loop unroll(full)
    for (uint m8 = 0u; m8 < 2u; ++m8) {
      const uint row_base = m8 * 8u;
      if (row_base < e_active_h) {
        if (m8 == 1u)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m8 == 0u) {
          qsa_mma_store_o_row8(o00, o01, o02, o03, o04, o05, o06, o07, sg,
                               tg.buf.out8);
        } else {
          qsa_mma_store_o_row8(o10, o11, o12, o13, o14, o15, o16, o17, sg,
                               tg.buf.out8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_rows_in_half = min(8u, e_active_h - row_base);
        for (uint r_in_8 = sg; r_in_8 < n_rows_in_half; r_in_8 += 4u) {
          const uint m = row_base + r_in_8;
          const uint head = e_head0 + m;
          const float den = tg.row_l[m];
          const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
          threadgroup const float4 *o_src4 =
              reinterpret_cast<threadgroup const float4 *>(tg.buf.out8 +
                                                           r_in_8 * 256u);
          const float4 r0 = o_src4[lane] * inv_den;
          const float4 r1 = o_src4[32u + lane] * inv_den;
          bfloat4 out0, out1;
          if (p.gate_token_stride != 0u) {
            device const bfloat *g_row = gate +
                                         ulong(e_t) * p.gate_token_stride +
                                         ulong(head) * p.gate_head_stride;
            device const bfloat4 *g4 =
                reinterpret_cast<device const bfloat4 *>(g_row);
            const float4 s0 = 1.0f / (1.0f + exp(-float4(g4[lane])));
            const float4 s1 = 1.0f / (1.0f + exp(-float4(g4[32u + lane])));
            out0 = bfloat4(float4(bfloat4(r0)) * float4(bfloat4(s0)));
            out1 = bfloat4(float4(bfloat4(r1)) * float4(bfloat4(s1)));
          } else {
            out0 = bfloat4(r0);
            out1 = bfloat4(r1);
          }
          device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
              out + (ulong(e_t) * p.query_heads + ulong(head)) * 256ul);
          dst4[lane] = out0;
          dst4[32u + lane] = out1;
        }
      }
    }
    return;
  }

  // Multi-split self-merge epilogue: store 1/l-normalized half2 partials +
  // self-resetting `split_done[g.y]` producer-only merge.
  #pragma clang loop unroll(full)
  for (uint m8 = 0u; m8 < 2u; ++m8) {
    const uint row_base = m8 * 8u;
    if (row_base < e_active_h) {
      if (m8 == 1u)
        threadgroup_barrier(mem_flags::mem_threadgroup);
      if (m8 == 0u) {
        qsa_mma_store_o_row8(o00, o01, o02, o03, o04, o05, o06, o07, sg,
                             tg.buf.out8);
      } else {
        qsa_mma_store_o_row8(o10, o11, o12, o13, o14, o15, o16, o17, sg,
                             tg.buf.out8);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint n_rows_in_half = min(8u, e_active_h - row_base);
      for (uint r_in_8 = sg; r_in_8 < n_rows_in_half; r_in_8 += 4u) {
        const uint m = row_base + r_in_8;
        const uint head = e_head0 + m;
        const ulong rec =
            (ulong(e_t) * p.query_heads + ulong(head)) * ulong(e_split_count) +
            ulong(e_split);
        const float hm = tg.row_m[m];
        const float den = tg.row_l[m];
        if (lane == 0u) {
          atomic_store_explicit(&partial_max_u32[rec], as_type<uint>(hm),
                                memory_order_relaxed);
          atomic_store_explicit(&partial_sum_u32[rec], as_type<uint>(den),
                                memory_order_relaxed);
        }
        const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
        threadgroup const float4 *o_src4 =
            reinterpret_cast<threadgroup const float4 *>(tg.buf.out8 +
                                                         r_in_8 * 256u);
        const half4 h0 = qsa_pack_partial_half4(o_src4[lane] * inv_den);
        const half4 h1 = qsa_pack_partial_half4(o_src4[32u + lane] * inv_den);
        device atomic_uint *po = partial_out_u32 + rec * 128ul;
        atomic_store_explicit(&po[0u + lane], as_type<uint>(h0.xy),
                              memory_order_relaxed);
        atomic_store_explicit(&po[32u + lane], as_type<uint>(h0.zw),
                              memory_order_relaxed);
        atomic_store_explicit(&po[64u + lane], as_type<uint>(h1.xy),
                              memory_order_relaxed);
        atomic_store_explicit(&po[96u + lane], as_type<uint>(h1.zw),
                              memory_order_relaxed);
      }
    }
  }

  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    const uint prev = atomic_fetch_add_explicit(&split_done[g.y], 1u,
                                                memory_order_relaxed);
    if (prev == e_active_splits - 1u) {
      atomic_store_explicit(&split_done[g.y], 0u, memory_order_relaxed);
      tg.meta[7] = 1u;
    } else {
      tg.meta[7] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg.meta[7] == 0u)
    return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);

  for (uint m = sg; m < e_active_h; m += 4u) {
    const uint head = e_head0 + m;
    const ulong base_rec =
        (ulong(e_t) * p.query_heads + ulong(head)) * ulong(e_split_count);

    const float m0 =
        (lane < e_active_splits)
            ? as_type<float>(atomic_load_explicit(
                  &partial_max_u32[base_rec + lane], memory_order_relaxed))
            : -INFINITY;
    const float l0 =
        (lane < e_active_splits)
            ? as_type<float>(atomic_load_explicit(
                  &partial_sum_u32[base_rec + lane], memory_order_relaxed))
            : 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    if (e_active_splits > 32u && (32u + lane) < e_active_splits) {
      m1 = as_type<float>(atomic_load_explicit(
          &partial_max_u32[base_rec + 32u + lane], memory_order_relaxed));
      l1 = as_type<float>(atomic_load_explicit(
          &partial_sum_u32[base_rec + 32u + lane], memory_order_relaxed));
    }
    const float global_m = simd_max(max(m0, m1));
    const float w0 = (m0 > -INFINITY) ? (l0 * exp(m0 - global_m)) : 0.0f;
    const float w1 = (m1 > -INFINITY) ? (l1 * exp(m1 - global_m)) : 0.0f;
    const float global_l = simd_sum(w0 + w1);
    const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
    const float nw0 = w0 * inv_l;
    const float nw1 = w1 * inv_l;

    float4 mo0(0.0f), mo1(0.0f);
    const uint lim0 = min(e_active_splits, 32u);
    for (uint s = 0u; s < lim0; ++s) {
      const float nw = simd_shuffle(nw0, s);
      if (nw > 0.0f) {
        device atomic_uint *po = partial_out_u32 + (base_rec + s) * 128ul;
        const half2 p0 = as_type<half2>(
            atomic_load_explicit(&po[0u + lane], memory_order_relaxed));
        const half2 p1 = as_type<half2>(
            atomic_load_explicit(&po[32u + lane], memory_order_relaxed));
        const half2 p2 = as_type<half2>(
            atomic_load_explicit(&po[64u + lane], memory_order_relaxed));
        const half2 p3 = as_type<half2>(
            atomic_load_explicit(&po[96u + lane], memory_order_relaxed));
        mo0 = fma(float4(p0.x, p0.y, p1.x, p1.y), float4(nw), mo0);
        mo1 = fma(float4(p2.x, p2.y, p3.x, p3.y), float4(nw), mo1);
      }
    }
    if (e_active_splits > 32u) {
      const uint lim1 = min(e_active_splits, 64u);
      for (uint s = 32u; s < lim1; ++s) {
        const float nw = simd_shuffle(nw1, s - 32u);
        if (nw > 0.0f) {
          device atomic_uint *po = partial_out_u32 + (base_rec + s) * 128ul;
          const half2 p0 = as_type<half2>(
              atomic_load_explicit(&po[0u + lane], memory_order_relaxed));
          const half2 p1 = as_type<half2>(
              atomic_load_explicit(&po[32u + lane], memory_order_relaxed));
          const half2 p2 = as_type<half2>(
              atomic_load_explicit(&po[64u + lane], memory_order_relaxed));
          const half2 p3 = as_type<half2>(
              atomic_load_explicit(&po[96u + lane], memory_order_relaxed));
          mo0 = fma(float4(p0.x, p0.y, p1.x, p1.y), float4(nw), mo0);
          mo1 = fma(float4(p2.x, p2.y, p3.x, p3.y), float4(nw), mo1);
        }
      }
    }

    bfloat4 out0, out1;
    if (p.gate_token_stride != 0u) {
      device const bfloat *g_row = gate + ulong(e_t) * p.gate_token_stride +
                                   ulong(head) * p.gate_head_stride;
      device const bfloat4 *g4 =
          reinterpret_cast<device const bfloat4 *>(g_row);
      const float4 s0 = 1.0f / (1.0f + exp(-float4(g4[lane])));
      const float4 s1 = 1.0f / (1.0f + exp(-float4(g4[32u + lane])));
      out0 = bfloat4(float4(bfloat4(mo0)) * float4(bfloat4(s0)));
      out1 = bfloat4(float4(bfloat4(mo1)) * float4(bfloat4(s1)));
    } else {
      out0 = bfloat4(mo0);
      out1 = bfloat4(mo1);
    }
    device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
        out + (ulong(e_t) * p.query_heads + ulong(head)) * 256ul);
    dst4[lane] = out0;
    dst4[32u + lane] = out1;
  }
}

// 2-Pass Split-Partial kernels (80 TGs = 40 splits x 2 KVH, 0 atomics,
// pairs directly with existing 24-TG `qwen4_sparse_attention_split_merge_hd256`).
[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_gqa12_mma_split_partial_bf16_f32_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max, device float *partial_sum,
    device half *partial_output, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaMmaTgShared<0u> tg;
  qsa_attention_gqa12_mma_hd256_core<0u, false, true>(
      q, nullptr, kc, vc, nullptr, partial_max, partial_sum, partial_output,
      nullptr, nullptr, nullptr, nullptr, pages, selected, p, qsa, tg, tid,
      lane, sg, g);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_gqa12_mma_split_partial_bf16_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max, device float *partial_sum,
    device half *partial_output, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaMmaTgShared<0u> tg;
  qsa_attention_gqa12_mma_hd256_core<0u, false>(
      q, nullptr, kc, vc, nullptr, partial_max, partial_sum, partial_output,
      nullptr, nullptr, nullptr, nullptr, pages, selected, p, qsa, tg, tid,
      lane, sg, g);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_gqa12_mma_split_partial_affine4_legacy_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max, device float *partial_sum,
    device half *partial_output, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaMmaTgShared<1u> tg;
  qsa_attention_gqa12_mma_hd256_core<1u, false>(
      q, nullptr, kc, vc, nullptr, partial_max, partial_sum, partial_output,
      nullptr, nullptr, nullptr, nullptr, pages, selected, p, qsa, tg, tid,
      lane, sg, g);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max, device float *partial_sum,
    device half *partial_output, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaMmaTgShared<2u> tg;
  qsa_attention_gqa12_mma_hd256_core<2u, false>(
      q, nullptr, kc, vc, nullptr, partial_max, partial_sum, partial_output,
      nullptr, nullptr, nullptr, nullptr, pages, selected, p, qsa, tg, tid,
      lane, sg, g);
}

// [MODEL:Qwen3.8-Flash-Next] Stage 6 (WI6.6a): Token-first GridOrder=2 (4-SG, 128 thr/TG, Affine4 planar)
[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_gqa12_mma_split_partial_affine4_planar_go2_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max, device float *partial_sum,
    device half *partial_output, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaMmaTgShared<2u> tg;
  qsa_attention_gqa12_mma_hd256_core<2u, false, false, true>(
      q, nullptr, kc, vc, nullptr, partial_max, partial_sum, partial_output,
      nullptr, nullptr, nullptr, nullptr, pages, selected, p, qsa, tg, tid,
      lane, sg, g);
}

// 1-Pass Self-Merging kernels (fallback / A/B via OMLX_M5_QSA_GQA12_2PASS=0).
[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_gqa12_mma_split_fused_bf16_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out,
    device atomic_uint *partial_max_u32, device atomic_uint *partial_sum_u32,
    device atomic_uint *partial_out_u32, device atomic_uint *split_done,
    device const uint *pages, device const uint *selected,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaMmaTgShared<0u> tg;
  qsa_attention_gqa12_mma_hd256_core<0u, true>(
      q, gate, kc, vc, out, nullptr, nullptr, nullptr, partial_max_u32,
      partial_sum_u32, partial_out_u32, split_done, pages, selected, p, qsa,
      tg, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_gqa12_mma_split_fused_affine4_legacy_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out,
    device atomic_uint *partial_max_u32, device atomic_uint *partial_sum_u32,
    device atomic_uint *partial_out_u32, device atomic_uint *split_done,
    device const uint *pages, device const uint *selected,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaMmaTgShared<1u> tg;
  qsa_attention_gqa12_mma_hd256_core<1u, true>(
      q, gate, kc, vc, out, nullptr, nullptr, nullptr, partial_max_u32,
      partial_sum_u32, partial_out_u32, split_done, pages, selected, p, qsa,
      tg, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_sparse_attention_gqa12_mma_split_fused_affine4_planar_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out,
    device atomic_uint *partial_max_u32, device atomic_uint *partial_sum_u32,
    device atomic_uint *partial_out_u32, device atomic_uint *split_done,
    device const uint *pages, device const uint *selected,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaMmaTgShared<2u> tg;
  qsa_attention_gqa12_mma_hd256_core<2u, true>(
      q, gate, kc, vc, out, nullptr, nullptr, nullptr, partial_max_u32,
      partial_sum_u32, partial_out_u32, split_done, pages, selected, p, qsa,
      tg, tid, lane, sg, g);
}

// ============================================================================
// [MODEL:Qwen4-35B-A3B] Stage 5 Work Item 1B:
// 10L QSA M=2..8 Exact [8, 256] GQA-8 MMA Split-KV (Affine4 planar, hd == 256)
// - 256 threads (8 SGs x 32 cols/SG): eliminates gqa12_mma's 50% dead rows
//   (rows 8..15) AND halves per-SG register state (4 float8x8 O + 4 half8x8 Q
//   vs 16 + 16) -> 54 GPR, 0 B spill, 12,944 B TG SRAM!
// - 256 threads cooperatively dequantize each 16x256 affine4_planar K/V tile
//   (1 uint2 load/thr), with 4 barriers/tile, Q resident in registers, and
//   100% overlapped V load + 8-SG parallel 16-lane warp-reduce FP32 softmax.
// - Pairs directly with existing `qwen4_sparse_attention_split_merge_hd256`.
// ============================================================================
template <typename ElemT>
struct QsaGqa8MmaTgShared {
  union {
    ElemT kv[16 * 256];     // 8,192 B: prologue Q, then full K/V [16, 256]
    float out8[8 * 256];    // 8,192 B: epilogue 8-row FP32 staging
  } buf;
  float s[8][8 * 16];       // 4,096 B: 8 SGs x [8, 16] partial Q@K^T
  ElemT p[8 * 16];          //   256 B: softmax weights P [8, 16] (half or bfloat)
  float diag[8 * 8];        //   256 B: [8, 8] diagonal rescale matrix
  float row_m[8];           //    32 B: running row max
  float row_l[8];           //    32 B: running row sum
  uint rescale_flags[8];    //    32 B: per-SG rescale flags
  uint meta[8];             //    32 B: loop-invariant metadata
  uchar col_valid[16];      //    16 B: per-tile resident page validity
};

__attribute__((always_inline)) inline void qsa_gqa8_load_bf16_256thr(
    device const uchar *cache, uint phys, uint within, bool tok_valid, uint kvh,
    uint kh, uint page_tokens, uint grp, uint t_local, uint v_local,
    threadgroup bfloat *dst_kv) {
  threadgroup uint4 *dst_u4 = reinterpret_cast<threadgroup uint4 *>(
      dst_kv + t_local * 256u + grp * 128u);
  if (!tok_valid) {
    dst_u4[v_local + 0u] = uint4(0u);
    dst_u4[v_local + 8u] = uint4(0u);
    return;
  }
  device const uchar *codes = nullptr;
  device const QfAffine4VecMeta *meta = nullptr;
  qsa_page_ptrs_hd256<0u>(cache, phys, kvh, kh, page_tokens, codes, meta);
  device const uint4 *src_u4 = reinterpret_cast<device const uint4 *>(
      reinterpret_cast<device const bfloat *>(codes) +
      (ulong(within) * ulong(kh) + ulong(kvh)) * 256ul + ulong(grp) * 128ul);
  dst_u4[v_local + 0u] = src_u4[v_local + 0u];
  dst_u4[v_local + 8u] = src_u4[v_local + 8u];
}

__attribute__((always_inline)) inline void qsa_gqa8_load_aff4_planar_256thr(
    device const uchar *cache, uint phys, uint within, bool tok_valid, uint kvh,
    uint kh, uint page_tokens, uint grp, uint t_local, uint v_local,
    threadgroup half *dst_kv) {
  threadgroup half4 *dst_h4 = reinterpret_cast<threadgroup half4 *>(
      dst_kv + t_local * 256u + grp * 128u + v_local * 16u);
  if (!tok_valid) {
    dst_h4[0] = half4(0.0h);
    dst_h4[1] = half4(0.0h);
    dst_h4[2] = half4(0.0h);
    dst_h4[3] = half4(0.0h);
    return;
  }
  device const uchar *codes = nullptr;
  device const QfAffine4VecMeta *meta = nullptr;
  qsa_page_ptrs_hd256<2u>(cache, phys, kvh, kh, page_tokens, codes, meta);
  const half4 hs = half4(meta[within].scale[grp]);
  const half4 hz = half4(meta[within].zero[grp]);
  const uint2 pk = reinterpret_cast<device const uint2 *>(
      codes + (ulong(grp) * ulong(page_tokens) + ulong(within)) * 64ul)[v_local];
  const ushort lo0 = ushort(pk.x & 0xFFFFu);
  const ushort hi0 = ushort(pk.x >> 16u);
  const ushort lo1 = ushort(pk.y & 0xFFFFu);
  const ushort hi1 = ushort(pk.y >> 16u);
  dst_h4[0] = fma(half4(ushort4(lo0 & 15u, (lo0 >> 4u) & 15u,
                                (lo0 >> 8u) & 15u, lo0 >> 12u)),
                  hs, hz);
  dst_h4[1] = fma(half4(ushort4(hi0 & 15u, (hi0 >> 4u) & 15u,
                                (hi0 >> 8u) & 15u, hi0 >> 12u)),
                  hs, hz);
  dst_h4[2] = fma(half4(ushort4(lo1 & 15u, (lo1 >> 4u) & 15u,
                                (lo1 >> 8u) & 15u, lo1 >> 12u)),
                  hs, hz);
  dst_h4[3] = fma(half4(ushort4(hi1 & 15u, (hi1 >> 4u) & 15u,
                                (hi1 >> 8u) & 15u, hi1 >> 12u)),
                  hs, hz);
}

template <bool IS_BF16_F32>
struct QsaGqa8Ops {
  using ElemT = half;
  using FragT = simdgroup_half8x8;
  __attribute__((always_inline)) static inline void stage_q(
      device const bfloat4 *q4, threadgroup half *dst_row, uint v, float scale) {
    threadgroup half4 *d4 = reinterpret_cast<threadgroup half4 *>(dst_row);
    d4[v] = half4(clamp(float4(q4[v]) * scale, float4(-65504.0f),
                        float4(65504.0f)));
    d4[32u + v] = half4(clamp(float4(q4[32u + v]) * scale, float4(-65504.0f),
                              float4(65504.0f)));
  }
  __attribute__((always_inline)) static inline void load_kv(
      device const uchar *cache, uint phys, uint within, bool tok_valid,
      uint kvh, uint kh, uint page_tokens, uint grp, uint t_local, uint v_local,
      threadgroup half *dst_kv) {
    qsa_gqa8_load_aff4_planar_256thr(cache, phys, within, tok_valid, kvh, kh,
                                     page_tokens, grp, t_local, v_local, dst_kv);
  }
  __attribute__((always_inline)) static inline void store_partial(
      device half *partial_out_h, ulong rec, threadgroup const float4 *o_src4,
      float inv_den, uint lane) {
    device half4 *po4 =
        reinterpret_cast<device half4 *>(partial_out_h + rec * 256ul);
    po4[lane] = qsa_pack_partial_half4(o_src4[lane] * inv_den);
    po4[32u + lane] = qsa_pack_partial_half4(o_src4[32u + lane] * inv_den);
  }
};

template <>
struct QsaGqa8Ops<true> {
  using ElemT = bfloat;
  using FragT = simdgroup_bfloat8x8;
  __attribute__((always_inline)) static inline void stage_q(
      device const bfloat4 *q4, threadgroup bfloat *dst_row, uint v,
      float scale) {
    threadgroup bfloat4 *d4 = reinterpret_cast<threadgroup bfloat4 *>(dst_row);
    d4[v] = bfloat4(float4(q4[v]) * scale);
    d4[32u + v] = bfloat4(float4(q4[32u + v]) * scale);
  }
  __attribute__((always_inline)) static inline void load_kv(
      device const uchar *cache, uint phys, uint within, bool tok_valid,
      uint kvh, uint kh, uint page_tokens, uint grp, uint t_local, uint v_local,
      threadgroup bfloat *dst_kv) {
    qsa_gqa8_load_bf16_256thr(cache, phys, within, tok_valid, kvh, kh,
                              page_tokens, grp, t_local, v_local, dst_kv);
  }
  __attribute__((always_inline)) static inline void store_partial(
      device half *partial_out_h, ulong rec, threadgroup const float4 *o_src4,
      float inv_den, uint lane) {
    device float4 *po4 =
        reinterpret_cast<device float4 *>(partial_out_h) + rec * 64ul;
    po4[lane] = o_src4[lane] * inv_den;
    po4[32u + lane] = o_src4[32u + lane] * inv_den;
  }
};

template <bool IS_BF16_F32, bool DirectWrite = false>
__attribute__((always_inline)) inline void qsa_gqa8_mma_split_partial_hd256_impl(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device float *partial_max_f,
    device float *partial_sum_f, device half *partial_out_h,
    device bfloat *direct_out, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa,
    threadgroup QsaGqa8MmaTgShared<typename QsaGqa8Ops<IS_BF16_F32>::ElemT> &tg,
    uint tid, uint lane, uint sg, uint3 g) {
  using Ops = QsaGqa8Ops<IS_BF16_F32>;
  using ElemT = typename Ops::ElemT;
  using FragT = typename Ops::FragT;

  const uint split = DirectWrite ? 0u : g.x;
  const uint split_count = DirectWrite ? 1u : max(1u, qsa.split_count);
  if (split >= split_count)
    return;

  const uint base_id = g.y;
  const uint t = base_id / p.key_value_heads;
  if (t >= p.tokens)
    return;
  const uint kvh = base_id - t * p.key_value_heads;
  const uint head0 = kvh * 8u;

  const uint end = p.cache_start + t + 1u;
  const uint complete = end >> 2u;
  const uint tail = end & 3u;
  const bool is_sparse = (complete > qsa.topk);
  const uint full_blocks = is_sparse ? qsa.topk : complete;
  const uint total_valid_toks = (full_blocks << 2u) + tail;
  const uint total_tiles = max(1u, (total_valid_toks + 15u) >> 4u);
  const uint active_splits = min(split_count, total_tiles);
  if (split >= active_splits) {
    if (!DirectWrite && tid < 8u) {
      const ulong rec =
          (ulong(t) * p.query_heads + ulong(head0 + tid)) * ulong(split_count) +
          ulong(split);
      partial_max_f[rec] = -INFINITY;
      partial_sum_f[rec] = 0.0f;
    }
    return;
  }

  const uint tile_start =
      DirectWrite ? 0u : ((split * total_tiles) / active_splits);
  const uint tile_end =
      DirectWrite ? total_tiles : (((split + 1u) * total_tiles) / active_splits);

  if (tid < 64u)
    tg.diag[tid] = 0.0f;
  if (tid < 8u) {
    tg.row_m[tid] = -INFINITY;
    tg.row_l[tid] = 0.0f;
  }
  if (tid == 0u) {
    tg.meta[0] = t;
    tg.meta[1] = kvh;
    tg.meta[2] = head0;
    tg.meta[3] = full_blocks;
    tg.meta[4] = total_valid_toks;
    tg.meta[5] = (complete << 1u) | (is_sparse ? 1u : 0u);
    tg.meta[6] = tile_end;
  }

  // Cooperatively stage scaled Q [8, 256] across 256 threads (2 vec4 / thr).
  // BF16 path preserves full FP32/BF16 exponent range (zero FP16 clamping!).
  constexpr float kInvSqrt256 = 0.0625f;
  {
    const uint r = tid >> 5u;
    const uint v = tid & 31u;
    device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
        q + ulong(t) * p.query_token_stride +
        ulong(head0 + r) * p.query_head_stride);
    Ops::stage_q(q4, tg.buf.kv + r * 256u, v, kInvSqrt256);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each of 8 SGs holds ONLY 4 FragT Q fragments + 4 float8x8 O accumulators!
  const uint sg_col = sg * 32u;
  FragT q0, q1, q2, q3;
  simdgroup_load(q0, &tg.buf.kv[sg_col + 0u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q1, &tg.buf.kv[sg_col + 8u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q2, &tg.buf.kv[sg_col + 16u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q3, &tg.buf.kv[sg_col + 24u], 256ul, ulong2(0ul, 0ul), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 o1 = o0, o2 = o0, o3 = o0;

  constexpr float kLog2E = 1.4426950408889634f;
  for (uint ti = tile_start; ti < tg.meta[6]; ++ti) {
    const uint grp = tid >> 7u;
    const uint t128 = tid & 127u;
    const uint t_local = t128 >> 3u;
    const uint v_local = t128 & 7u;
    const uint m_kvh = tg.meta[1];
    const uint m_full_blocks = tg.meta[3];
    const uint m_total_valid = tg.meta[4];
    const uint m_cflag = tg.meta[5];
    const uint tile_valid_n = min(16u, m_total_valid - ti * 16u);
    bool tok_valid = (t_local < tile_valid_n);
    uint my_phys = 0u;
    uint my_within = 0u;
    if (tok_valid) {
      const uint b_idx = (ti << 2u) + (t_local >> 2u);
      const uint blk =
          (b_idx < m_full_blocks)
              ? (((m_cflag & 1u) != 0u)
                     ? selected[ulong(tg.meta[0]) * qsa.topk + b_idx]
                     : b_idx)
              : (m_cflag >> 1u);
      const uint at = (blk << 2u) + (t_local & 3u);
      const uint lpage =
          (p.page_tokens == 64u) ? (at >> 6u) : (at / p.page_tokens);
      my_phys = pages[lpage];
      if (my_phys == 0xFFFFFFFFu) {
        tok_valid = false;
      } else {
        my_within =
            (p.page_tokens == 64u) ? (at & 63u) : (at - lpage * p.page_tokens);
      }
    }
    if (grp == 0u && v_local == 0u) {
      tg.col_valid[t_local] = tok_valid ? uchar(1u) : uchar(0u);
    }

    // 1. 256-thread cooperative K [16, 256] load (Barrier #1).
    Ops::load_kv(kc, my_phys, my_within, tok_valid, m_kvh, p.key_value_heads,
                 p.page_tokens, grp, t_local, v_local, tg.buf.kv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Q_reg [8, 32] @ K^T [32, 16] -> 2 S tiles + store disjoint tg.s[sg]
    //    (Barrier #2).
    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = s0;
#define QSA_GQA8_QK_STEP(QF, KOFF)                                             \
  do {                                                                         \
    FragT k0, k1;                                                              \
    simdgroup_load(k0, &tg.buf.kv[0u * 256u + sg_col + (KOFF)], 256ul,         \
                   ulong2(0ul, 0ul), true);                                    \
    simdgroup_load(k1, &tg.buf.kv[8u * 256u + sg_col + (KOFF)], 256ul,         \
                   ulong2(0ul, 0ul), true);                                    \
    simdgroup_multiply_accumulate(s0, QF, k0, s0);                             \
    simdgroup_multiply_accumulate(s1, QF, k1, s1);                             \
    simdgroup_barrier(mem_flags::mem_none);                                    \
  } while (0)
    QSA_GQA8_QK_STEP(q0, 0u);
    QSA_GQA8_QK_STEP(q1, 8u);
    QSA_GQA8_QK_STEP(q2, 16u);
    QSA_GQA8_QK_STEP(q3, 24u);
#undef QSA_GQA8_QK_STEP
    simdgroup_store(s0, &tg.s[sg][0u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_store(s1, &tg.s[sg][8u], 16ul, ulong2(0ul, 0ul), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Overlapped 256-thread V [16, 256] load + 8-SG parallel 16-lane
    //    warp-reduce FP32 online softmax (ZERO barrier between them; Barrier #3).
    Ops::load_kv(vc, my_phys, my_within, tok_valid, m_kvh, p.key_value_heads,
                 p.page_tokens, grp, t_local, v_local, tg.buf.kv);
    {
      bool need_r = false;
      if (lane < 16u) {
        const uint col = lane;
        const uint row = sg;
        const bool c_valid = (tg.col_valid[col] != 0u);
        const float acc =
            ((tg.s[0][row * 16u + col] + tg.s[1][row * 16u + col]) +
             (tg.s[2][row * 16u + col] + tg.s[3][row * 16u + col])) +
            ((tg.s[4][row * 16u + col] + tg.s[5][row * 16u + col]) +
             (tg.s[6][row * 16u + col] + tg.s[7][row * 16u + col]));
        const float sv = c_valid ? acc : -INFINITY;
        float tmax = sv;
        tmax = max(tmax, simd_shuffle_xor(tmax, 8u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 4u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 2u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
        const bool has_valid_score = (tmax > -INFINITY);
        const float prev_m = tg.row_m[row];
        const float new_m = has_valid_score ? max(prev_m, tmax) : prev_m;
        const float alpha = (prev_m == -INFINITY || !has_valid_score)
                                ? 0.0f
                                : fast::exp2((prev_m - new_m) * kLog2E);
        const ElemT pv_e = c_valid ? ElemT(fast::exp2((sv - new_m) * kLog2E))
                                   : ElemT(0.0f);
        float psum = float(pv_e);
        psum += simd_shuffle_xor(psum, 8u);
        psum += simd_shuffle_xor(psum, 4u);
        psum += simd_shuffle_xor(psum, 2u);
        psum += simd_shuffle_xor(psum, 1u);
        tg.p[row * 16u + col] = pv_e;
        if (col == 0u) {
          tg.diag[row * 8u + row] =
              (prev_m == -INFINITY || !has_valid_score) ? 1.0f : alpha;
          if (has_valid_score) {
            tg.row_l[row] = fma(tg.row_l[row], alpha, psum);
            tg.row_m[row] = new_m;
          }
          if ((prev_m > -INFINITY) && has_valid_score && (alpha != 1.0f)) {
            need_r = true;
          }
        }
      }
      if (lane == 0u)
        tg.rescale_flags[sg] = need_r ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Diagonal rescale + P@V (`[8, 16] @ [16, 32]`) (Barrier #4).
    if ((tg.rescale_flags[0] | tg.rescale_flags[1] | tg.rescale_flags[2] |
         tg.rescale_flags[3] | tg.rescale_flags[4] | tg.rescale_flags[5] |
         tg.rescale_flags[6] | tg.rescale_flags[7]) != 0u) {
      simdgroup_float8x8 d_alpha;
      const simdgroup_float8x8 zm =
          make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_load(d_alpha, &tg.diag[0], 8ul, ulong2(0ul, 0ul), false);
      simdgroup_multiply_accumulate(o0, d_alpha, o0, zm);
      simdgroup_multiply_accumulate(o1, d_alpha, o1, zm);
      simdgroup_multiply_accumulate(o2, d_alpha, o2, zm);
      simdgroup_multiply_accumulate(o3, d_alpha, o3, zm);
    }
    simdgroup_barrier(mem_flags::mem_none);
    FragT p0, p1;
    simdgroup_load(p0, &tg.p[0u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_load(p1, &tg.p[8u], 16ul, ulong2(0ul, 0ul), false);
#define QSA_GQA8_PV_STEP(OF, VOFF)                                             \
  do {                                                                         \
    FragT v0, v1;                                                              \
    simdgroup_load(v0, &tg.buf.kv[0u * 256u + sg_col + (VOFF)], 256ul,         \
                   ulong2(0ul, 0ul), false);                                   \
    simdgroup_load(v1, &tg.buf.kv[8u * 256u + sg_col + (VOFF)], 256ul,         \
                   ulong2(0ul, 0ul), false);                                   \
    simdgroup_multiply_accumulate(OF, p0, v0, OF);                             \
    simdgroup_multiply_accumulate(OF, p1, v1, OF);                             \
    simdgroup_barrier(mem_flags::mem_none);                                    \
  } while (0)
    QSA_GQA8_PV_STEP(o0, 0u);
    QSA_GQA8_PV_STEP(o1, 8u);
    QSA_GQA8_PV_STEP(o2, 16u);
    QSA_GQA8_PV_STEP(o3, 24u);
#undef QSA_GQA8_PV_STEP
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 1-pass parallel 8-SG Split-Partial epilogue -> pairs directly with
  // `split_merge_f32_hd256` (BF16) or `split_merge_hd256` (Affine4).
  simdgroup_store(o0, &tg.buf.out8[sg_col + 0u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(o1, &tg.buf.out8[sg_col + 8u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(o2, &tg.buf.out8[sg_col + 16u], 256ul, ulong2(0ul, 0ul),
                  false);
  simdgroup_store(o3, &tg.buf.out8[sg_col + 24u], 256ul, ulong2(0ul, 0ul),
                  false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e_t = tg.meta[0];
  const uint head = tg.meta[2] + sg;
  const float den = tg.row_l[sg];
  const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
  threadgroup const float4 *o_src4 =
      reinterpret_cast<threadgroup const float4 *>(tg.buf.out8 + sg * 256u);
  if (DirectWrite) {
    const float4 v0 = o_src4[lane] * inv_den;
    const float4 v1 = o_src4[32u + lane] * inv_den;
    device bfloat4 *o4 = reinterpret_cast<device bfloat4 *>(
        direct_out + (ulong(e_t) * p.query_heads + ulong(head)) * 256ul);
    if (p.gate_token_stride != 0u) {
      device const bfloat4 *g4 = reinterpret_cast<device const bfloat4 *>(
          gate + ulong(e_t) * p.gate_token_stride +
          ulong(head) * p.gate_head_stride);
      const float4 sig0 = 1.0f / (1.0f + exp(-float4(g4[lane])));
      const float4 sig1 = 1.0f / (1.0f + exp(-float4(g4[32u + lane])));
      o4[lane] = bfloat4(float4(bfloat4(v0)) * float4(bfloat4(sig0)));
      o4[32u + lane] = bfloat4(float4(bfloat4(v1)) * float4(bfloat4(sig1)));
    } else {
      o4[lane] = bfloat4(v0);
      o4[32u + lane] = bfloat4(v1);
    }
    return;
  }
  const ulong rec =
      (ulong(e_t) * p.query_heads + ulong(head)) * ulong(split_count) +
      ulong(split);
  const float hm = tg.row_m[sg];
  if (lane == 0u) {
    partial_max_f[rec] = hm;
    partial_sum_f[rec] = den;
  }
  Ops::store_partial(partial_out_h, rec, o_src4, inv_den, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_gqa8_mma_split_partial_affine4_planar_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max_f, device float *partial_sum_f,
    device half *partial_out_h, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaGqa8MmaTgShared<half> tg;
  qsa_gqa8_mma_split_partial_hd256_impl<false, false>(
      q, nullptr, kc, vc, partial_max_f, partial_sum_f, partial_out_h, nullptr,
      pages, selected, p, qsa, tg, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_gqa8_mma_split_partial_bf16_f32_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max_f, device float *partial_sum_f,
    device half *partial_out_h, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaGqa8MmaTgShared<bfloat> tg;
  qsa_gqa8_mma_split_partial_hd256_impl<true, false>(
      q, nullptr, kc, vc, partial_max_f, partial_sum_f, partial_out_h, nullptr,
      pages, selected, p, qsa, tg, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_gqa8_mma_direct_affine4_planar_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaGqa8MmaTgShared<half> tg;
  qsa_gqa8_mma_split_partial_hd256_impl<false, true>(
      q, gate, kc, vc, nullptr, nullptr, nullptr, out, pages, selected, p, qsa,
      tg, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_gqa8_mma_direct_bf16_f32_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaGqa8MmaTgShared<bfloat> tg;
  qsa_gqa8_mma_split_partial_hd256_impl<true, true>(
      q, gate, kc, vc, nullptr, nullptr, nullptr, out, pages, selected, p, qsa,
      tg, tid, lane, sg, g);
}

template <bool IS_BF16_F32, bool DirectWrite = false>
__attribute__((always_inline)) inline void qsa_gqa8_mma_split_partial_tree_hd256_impl(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device float *partial_max_f,
    device float *partial_sum_f, device half *partial_out_h,
    device bfloat *direct_out, device const uint *pages,
    device const uint *selected, device const SpecTreeRow *tree_rows,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa,
    threadgroup QsaGqa8MmaTgShared<typename QsaGqa8Ops<IS_BF16_F32>::ElemT> &tg,
    threadgroup uchar *depth_to_row, uint tid, uint lane, uint sg, uint3 g) {
  using Ops = QsaGqa8Ops<IS_BF16_F32>;
  using ElemT = typename Ops::ElemT;
  using FragT = typename Ops::FragT;

  const uint split = DirectWrite ? 0u : g.x;
  const uint split_count = DirectWrite ? 1u : max(1u, qsa.split_count);
  if (split >= split_count)
    return;

  const uint base_id = g.y;
  const uint t = base_id / p.key_value_heads;
  if (t >= p.tokens)
    return;
  const uint kvh = base_id - t * p.key_value_heads;
  const uint head0 = kvh * 8u;

  const uint d = min(uint(tree_rows[t].depth), 15u);
  const uint end = p.cache_start + d + 1u;
  const uint complete = end >> 2u;
  const uint tail = end & 3u;
  const bool is_sparse = (complete > qsa.topk);
  const uint full_blocks = is_sparse ? qsa.topk : complete;
  const uint total_valid_toks = (full_blocks << 2u) + tail;
  const uint total_tiles = max(1u, (total_valid_toks + 15u) >> 4u);
  const uint active_splits = min(split_count, total_tiles);
  if (split >= active_splits) {
    if (!DirectWrite && tid < 8u) {
      const ulong rec =
          (ulong(t) * p.query_heads + ulong(head0 + tid)) * ulong(split_count) +
          ulong(split);
      partial_max_f[rec] = -INFINITY;
      partial_sum_f[rec] = 0.0f;
    }
    return;
  }

  const uint tile_start =
      DirectWrite ? 0u : ((split * total_tiles) / active_splits);
  const uint tile_end =
      DirectWrite ? total_tiles : (((split + 1u) * total_tiles) / active_splits);

  if (tid < 64u)
    tg.diag[tid] = 0.0f;
  if (tid < 8u) {
    tg.row_m[tid] = -INFINITY;
    tg.row_l[tid] = 0.0f;
  }
  if (tid == 0u) {
    uint cur = t;
    for (int dd = int(d); dd >= 0; --dd) {
      depth_to_row[dd] = uchar(cur);
      cur = uint(tree_rows[cur].parent);
    }
    tg.meta[0] = t;
    tg.meta[1] = kvh;
    tg.meta[2] = head0;
    tg.meta[3] = full_blocks;
    tg.meta[4] = total_valid_toks;
    tg.meta[5] = (complete << 1u) | (is_sparse ? 1u : 0u);
    tg.meta[6] = tile_end;
  }
  {
    const uint r = tid >> 5u;
    const uint v = tid & 31u;
    device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
        q + ulong(t) * p.query_token_stride +
        ulong(head0 + r) * p.query_head_stride);
    Ops::stage_q(q4, tg.buf.kv + r * 256u, v, 0.0625f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_col = sg * 32u;
  FragT q0, q1, q2, q3;
  simdgroup_load(q0, &tg.buf.kv[sg_col + 0u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q1, &tg.buf.kv[sg_col + 8u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q2, &tg.buf.kv[sg_col + 16u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_load(q3, &tg.buf.kv[sg_col + 24u], 256ul, ulong2(0ul, 0ul), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 o1 = o0, o2 = o0, o3 = o0;

  constexpr float kLog2E = 1.4426950408889634f;
  for (uint ti = tile_start; ti < tg.meta[6]; ++ti) {
    const uint grp = tid >> 7u;
    const uint t128 = tid & 127u;
    const uint t_local = t128 >> 3u;
    const uint v_local = t128 & 7u;
    const uint m_kvh = tg.meta[1];
    const uint m_full_blocks = tg.meta[3];
    const uint m_total_valid = tg.meta[4];
    const uint m_cflag = tg.meta[5];
    const uint tile_valid_n = min(16u, m_total_valid - ti * 16u);
    bool tok_valid = (t_local < tile_valid_n);
    uint my_phys = 0u;
    uint my_within = 0u;
    if (tok_valid) {
      const uint b_idx = (ti << 2u) + (t_local >> 2u);
      const uint blk =
          (b_idx < m_full_blocks)
              ? (((m_cflag & 1u) != 0u)
                     ? selected[ulong(tg.meta[0]) * qsa.topk + b_idx]
                     : b_idx)
              : (m_cflag >> 1u);
      const uint logical_pos = (blk << 2u) + (t_local & 3u);
      const uint at =
          (logical_pos < p.cache_start)
              ? logical_pos
              : (p.cache_start + uint(depth_to_row[logical_pos - p.cache_start]));
      const uint lpage =
          (p.page_tokens == 64u) ? (at >> 6u) : (at / p.page_tokens);
      my_phys = pages[lpage];
      if (my_phys == 0xFFFFFFFFu) {
        tok_valid = false;
      } else {
        my_within =
            (p.page_tokens == 64u) ? (at & 63u) : (at - lpage * p.page_tokens);
      }
    }
    if (grp == 0u && v_local == 0u) {
      tg.col_valid[t_local] = tok_valid ? uchar(1u) : uchar(0u);
    }

    Ops::load_kv(kc, my_phys, my_within, tok_valid, m_kvh, p.key_value_heads,
                 p.page_tokens, grp, t_local, v_local, tg.buf.kv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = s0;
#define QSA_GQA8_TREE_QK_STEP(QF, KOFF)                                        \
  do {                                                                         \
    FragT k0, k1;                                                              \
    simdgroup_load(k0, &tg.buf.kv[0u * 256u + sg_col + (KOFF)], 256ul,         \
                   ulong2(0ul, 0ul), true);                                    \
    simdgroup_load(k1, &tg.buf.kv[8u * 256u + sg_col + (KOFF)], 256ul,         \
                   ulong2(0ul, 0ul), true);                                    \
    simdgroup_multiply_accumulate(s0, QF, k0, s0);                             \
    simdgroup_multiply_accumulate(s1, QF, k1, s1);                             \
    simdgroup_barrier(mem_flags::mem_none);                                    \
  } while (0)
    QSA_GQA8_TREE_QK_STEP(q0, 0u);
    QSA_GQA8_TREE_QK_STEP(q1, 8u);
    QSA_GQA8_TREE_QK_STEP(q2, 16u);
    QSA_GQA8_TREE_QK_STEP(q3, 24u);
#undef QSA_GQA8_TREE_QK_STEP
    simdgroup_store(s0, &tg.s[sg][0u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_store(s1, &tg.s[sg][8u], 16ul, ulong2(0ul, 0ul), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Ops::load_kv(vc, my_phys, my_within, tok_valid, m_kvh, p.key_value_heads,
                 p.page_tokens, grp, t_local, v_local, tg.buf.kv);
    {
      bool need_r = false;
      if (lane < 16u) {
        const uint col = lane;
        const uint row = sg;
        const bool c_valid = (tg.col_valid[col] != 0u);
        const float acc =
            ((tg.s[0][row * 16u + col] + tg.s[1][row * 16u + col]) +
             (tg.s[2][row * 16u + col] + tg.s[3][row * 16u + col])) +
            ((tg.s[4][row * 16u + col] + tg.s[5][row * 16u + col]) +
             (tg.s[6][row * 16u + col] + tg.s[7][row * 16u + col]));
        const float sv = c_valid ? acc : -INFINITY;
        float tmax = sv;
        tmax = max(tmax, simd_shuffle_xor(tmax, 8u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 4u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 2u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
        const bool has_valid_score = (tmax > -INFINITY);
        const float prev_m = tg.row_m[row];
        const float new_m = has_valid_score ? max(prev_m, tmax) : prev_m;
        const float alpha = (prev_m == -INFINITY || !has_valid_score)
                                ? 0.0f
                                : fast::exp2((prev_m - new_m) * kLog2E);
        const ElemT pv_e = c_valid ? ElemT(fast::exp2((sv - new_m) * kLog2E))
                                   : ElemT(0.0f);
        float psum = float(pv_e);
        psum += simd_shuffle_xor(psum, 8u);
        psum += simd_shuffle_xor(psum, 4u);
        psum += simd_shuffle_xor(psum, 2u);
        psum += simd_shuffle_xor(psum, 1u);
        tg.p[row * 16u + col] = pv_e;
        if (col == 0u) {
          tg.diag[row * 8u + row] =
              (prev_m == -INFINITY || !has_valid_score) ? 1.0f : alpha;
          if (has_valid_score) {
            tg.row_l[row] = fma(tg.row_l[row], alpha, psum);
            tg.row_m[row] = new_m;
          }
          if ((prev_m > -INFINITY) && has_valid_score && (alpha != 1.0f)) {
            need_r = true;
          }
        }
      }
      if (lane == 0u)
        tg.rescale_flags[sg] = need_r ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((tg.rescale_flags[0] | tg.rescale_flags[1] | tg.rescale_flags[2] |
         tg.rescale_flags[3] | tg.rescale_flags[4] | tg.rescale_flags[5] |
         tg.rescale_flags[6] | tg.rescale_flags[7]) != 0u) {
      simdgroup_float8x8 d_alpha;
      const simdgroup_float8x8 zm =
          make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_load(d_alpha, &tg.diag[0], 8ul, ulong2(0ul, 0ul), false);
      simdgroup_multiply_accumulate(o0, d_alpha, o0, zm);
      simdgroup_multiply_accumulate(o1, d_alpha, o1, zm);
      simdgroup_multiply_accumulate(o2, d_alpha, o2, zm);
      simdgroup_multiply_accumulate(o3, d_alpha, o3, zm);
    }
    simdgroup_barrier(mem_flags::mem_none);
    FragT p0, p1;
    simdgroup_load(p0, &tg.p[0u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_load(p1, &tg.p[8u], 16ul, ulong2(0ul, 0ul), false);
#define QSA_GQA8_TREE_PV_STEP(OF, VOFF)                                        \
  do {                                                                         \
    FragT v0, v1;                                                              \
    simdgroup_load(v0, &tg.buf.kv[0u * 256u + sg_col + (VOFF)], 256ul,         \
                   ulong2(0ul, 0ul), false);                                   \
    simdgroup_load(v1, &tg.buf.kv[8u * 256u + sg_col + (VOFF)], 256ul,         \
                   ulong2(0ul, 0ul), false);                                   \
    simdgroup_multiply_accumulate(OF, p0, v0, OF);                             \
    simdgroup_multiply_accumulate(OF, p1, v1, OF);                             \
    simdgroup_barrier(mem_flags::mem_none);                                    \
  } while (0)
    QSA_GQA8_TREE_PV_STEP(o0, 0u);
    QSA_GQA8_TREE_PV_STEP(o1, 8u);
    QSA_GQA8_TREE_PV_STEP(o2, 16u);
    QSA_GQA8_TREE_PV_STEP(o3, 24u);
#undef QSA_GQA8_TREE_PV_STEP
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(o0, &tg.buf.out8[sg_col + 0u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(o1, &tg.buf.out8[sg_col + 8u], 256ul, ulong2(0ul, 0ul), false);
  simdgroup_store(o2, &tg.buf.out8[sg_col + 16u], 256ul, ulong2(0ul, 0ul),
                  false);
  simdgroup_store(o3, &tg.buf.out8[sg_col + 24u], 256ul, ulong2(0ul, 0ul),
                  false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e_t = tg.meta[0];
  const uint head = tg.meta[2] + sg;
  const float den = tg.row_l[sg];
  const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
  threadgroup const float4 *o_src4 =
      reinterpret_cast<threadgroup const float4 *>(tg.buf.out8 + sg * 256u);
  if (DirectWrite) {
    const float4 v0 = o_src4[lane] * inv_den;
    const float4 v1 = o_src4[32u + lane] * inv_den;
    device bfloat4 *o4 = reinterpret_cast<device bfloat4 *>(
        direct_out + (ulong(e_t) * p.query_heads + ulong(head)) * 256ul);
    if (p.gate_token_stride != 0u) {
      device const bfloat4 *g4 = reinterpret_cast<device const bfloat4 *>(
          gate + ulong(e_t) * p.gate_token_stride +
          ulong(head) * p.gate_head_stride);
      const float4 sig0 = 1.0f / (1.0f + exp(-float4(g4[lane])));
      const float4 sig1 = 1.0f / (1.0f + exp(-float4(g4[32u + lane])));
      o4[lane] = bfloat4(float4(bfloat4(v0)) * float4(bfloat4(sig0)));
      o4[32u + lane] = bfloat4(float4(bfloat4(v1)) * float4(bfloat4(sig1)));
    } else {
      o4[lane] = bfloat4(v0);
      o4[32u + lane] = bfloat4(v1);
    }
    return;
  }
  const ulong rec =
      (ulong(e_t) * p.query_heads + ulong(head)) * ulong(split_count) +
      ulong(split);
  const float hm = tg.row_m[sg];
  if (lane == 0u) {
    partial_max_f[rec] = hm;
    partial_sum_f[rec] = den;
  }
  Ops::store_partial(partial_out_h, rec, o_src4, inv_den, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_gqa8_mma_split_partial_tree_affine4_planar_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max_f, device float *partial_sum_f,
    device half *partial_out_h, device const uint *pages,
    device const uint *selected, device const SpecTreeRow *tree_rows,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaGqa8MmaTgShared<half> tg;
  threadgroup uchar depth_to_row[16];
  qsa_gqa8_mma_split_partial_tree_hd256_impl<false, false>(
      q, nullptr, kc, vc, partial_max_f, partial_sum_f, partial_out_h, nullptr,
      pages, selected, tree_rows, p, qsa, tg, depth_to_row, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_gqa8_mma_split_partial_tree_bf16_f32_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max_f, device float *partial_sum_f,
    device half *partial_out_h, device const uint *pages,
    device const uint *selected, device const SpecTreeRow *tree_rows,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaGqa8MmaTgShared<bfloat> tg;
  threadgroup uchar depth_to_row[16];
  qsa_gqa8_mma_split_partial_tree_hd256_impl<true, false>(
      q, nullptr, kc, vc, partial_max_f, partial_sum_f, partial_out_h, nullptr,
      pages, selected, tree_rows, p, qsa, tg, depth_to_row, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_gqa8_mma_direct_tree_affine4_planar_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, device const SpecTreeRow *tree_rows,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaGqa8MmaTgShared<half> tg;
  threadgroup uchar depth_to_row[16];
  qsa_gqa8_mma_split_partial_tree_hd256_impl<false, true>(
      q, gate, kc, vc, nullptr, nullptr, nullptr, out, pages, selected,
      tree_rows, p, qsa, tg, depth_to_row, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_sparse_attention_gqa8_mma_direct_tree_bf16_f32_hd256(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device const uint *pages,
    device const uint *selected, device const SpecTreeRow *tree_rows,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaGqa8MmaTgShared<bfloat> tg;
  threadgroup uchar depth_to_row[16];
  qsa_gqa8_mma_split_partial_tree_hd256_impl<true, true>(
      q, gate, kc, vc, nullptr, nullptr, nullptr, out, pages, selected,
      tree_rows, p, qsa, tg, depth_to_row, tid, lane, sg, g);
}

// ============================================================================
// [MODEL:Qwen3.8-Flash-Next] Stage 3 WI3.1:
// 12L QSA M=2..8 512-thr (16-SG, <=56 GPR, 0 B spill, 13,552 B SRAM)
// Exact GQA-12 MMA Split-KV (`t_local = sg` 1-to-1 cooperative KV load):
// - `rg=0` (SG 0..7) computes Q heads 0..7 (`[8, 256]`), `rg=1` (SG 8..15)
//   computes Q heads 8..11 (stored in upper 4 rows of `[8, 256]`);
// - Two-phase `tg.s[8][8*16]` reuse + Schedule X (V load overlapped with
//   rg=1 softmax while s0,s1 are dead) keeps <=56 GPR & 13,552 B <= 14.5 KiB.
// - Pairs directly with `qwen4_sparse_attention_split_merge[_f32]_hd256`.
// ============================================================================
template <typename ElemT>
struct QsaGqa12Mma16SgTgShared {
  union {
    ElemT kv[16 * 256];   // 8,192 B: prologue Q, then full K/V [16, 256]
    float out8[8 * 256];  // 8,192 B: epilogue 8-row FP32 staging
  } buf;
  float s[8][8 * 16];     // 4,096 B: two-phase shared S (rg=0 then rg=1)
  ElemT p[2][8 * 16];     //   512 B: softmax P for rg=0 and rg=1
  float diag[2][8 * 8];   //   512 B: diagonal rescale for rg=0 and rg=1
  float row_m[16];        //    64 B
  float row_l[16];        //    64 B
  uint rescale_flags[16]; //    64 B
  uint meta[8];           //    32 B
  uchar col_valid[16];    //    16 B
};
static_assert(sizeof(QsaGqa12Mma16SgTgShared<half>) == 13552u &&
                  sizeof(QsaGqa12Mma16SgTgShared<half>) <= 14848u,
              "QSA GQA-12 16-SG Affine4 SRAM must be <= 14.5 KiB");
static_assert(sizeof(QsaGqa12Mma16SgTgShared<bfloat>) == 13552u &&
                  sizeof(QsaGqa12Mma16SgTgShared<bfloat>) <= 14848u,
              "QSA GQA-12 16-SG BF16 SRAM must be <= 14.5 KiB");

__attribute__((always_inline)) inline void qsa_gqa12_load_aff4_planar_512thr(
    device const uchar *cache, uint phys, uint within, bool tok_valid, uint kvh,
    uint kh, uint page_tokens, uint sg, uint lane, threadgroup half *dst_kv) {
  const uint grp = lane >> 4u;
  const uint v16 = lane & 15u;
  threadgroup half4 *dst_h4 = reinterpret_cast<threadgroup half4 *>(
      dst_kv + sg * 256u + grp * 128u + v16 * 8u);
  if (!tok_valid) {
    dst_h4[0] = half4(0.0h);
    dst_h4[1] = half4(0.0h);
    return;
  }
  device const uchar *codes = nullptr;
  device const QfAffine4VecMeta *meta = nullptr;
  qsa_page_ptrs_hd256<2u>(cache, phys, kvh, kh, page_tokens, codes, meta);
  const half4 hs = half4(meta[within].scale[grp]);
  const half4 hz = half4(meta[within].zero[grp]);
  const uint pk = reinterpret_cast<device const uint *>(
      codes + (ulong(grp) * ulong(page_tokens) + ulong(within)) * 64ul)[v16];
  const ushort lo = ushort(pk & 0xFFFFu);
  const ushort hi = ushort(pk >> 16u);
  dst_h4[0] = fma(half4(ushort4(lo & 15u, (lo >> 4u) & 15u,
                                (lo >> 8u) & 15u, lo >> 12u)),
                  hs, hz);
  dst_h4[1] = fma(half4(ushort4(hi & 15u, (hi >> 4u) & 15u,
                                (hi >> 8u) & 15u, hi >> 12u)),
                  hs, hz);
}

__attribute__((always_inline)) inline void qsa_gqa12_load_bf16_512thr(
    device const uchar *cache, uint phys, uint within, bool tok_valid, uint kvh,
    uint kh, uint page_tokens, uint sg, uint lane,
    threadgroup bfloat *dst_kv) {
  threadgroup uint4 *dst_u4 =
      reinterpret_cast<threadgroup uint4 *>(dst_kv + sg * 256u);
  if (!tok_valid) {
    dst_u4[lane] = uint4(0u);
    return;
  }
  device const uchar *codes = nullptr;
  device const QfAffine4VecMeta *meta = nullptr;
  qsa_page_ptrs_hd256<0u>(cache, phys, kvh, kh, page_tokens, codes, meta);
  device const uint4 *src_u4 = reinterpret_cast<device const uint4 *>(
      reinterpret_cast<device const bfloat *>(codes) +
      (ulong(within) * ulong(kh) + ulong(kvh)) * 256ul);
  dst_u4[lane] = src_u4[lane];
}

template <bool IS_BF16_F32>
struct QsaGqa12Mma16SgOps {
  using ElemT = half;
  using FragT = simdgroup_half8x8;
  __attribute__((always_inline)) static inline void stage_q(
      device const bfloat4 *q4, threadgroup half *dst_row, uint v, float scale) {
    QsaGqa8Ops<false>::stage_q(q4, dst_row, v, scale);
  }
  __attribute__((always_inline)) static inline void load_kv(
      device const uchar *cache, uint phys, uint within, bool tok_valid,
      uint kvh, uint kh, uint page_tokens, uint sg, uint lane,
      threadgroup half *dst_kv) {
    qsa_gqa12_load_aff4_planar_512thr(cache, phys, within, tok_valid, kvh, kh,
                                      page_tokens, sg, lane, dst_kv);
  }
  __attribute__((always_inline)) static inline void store_partial(
      device half *partial_out_h, ulong rec, threadgroup const float4 *o_src4,
      float inv_den, uint lane) {
    QsaGqa8Ops<false>::store_partial(partial_out_h, rec, o_src4, inv_den, lane);
  }
};

template <>
struct QsaGqa12Mma16SgOps<true> {
  using ElemT = bfloat;
  using FragT = simdgroup_bfloat8x8;
  __attribute__((always_inline)) static inline void stage_q(
      device const bfloat4 *q4, threadgroup bfloat *dst_row, uint v,
      float scale) {
    QsaGqa8Ops<true>::stage_q(q4, dst_row, v, scale);
  }
  __attribute__((always_inline)) static inline void load_kv(
      device const uchar *cache, uint phys, uint within, bool tok_valid,
      uint kvh, uint kh, uint page_tokens, uint sg, uint lane,
      threadgroup bfloat *dst_kv) {
    qsa_gqa12_load_bf16_512thr(cache, phys, within, tok_valid, kvh, kh,
                               page_tokens, sg, lane, dst_kv);
  }
  __attribute__((always_inline)) static inline void store_partial(
      device half *partial_out_h, ulong rec, threadgroup const float4 *o_src4,
      float inv_den, uint lane) {
    QsaGqa8Ops<true>::store_partial(partial_out_h, rec, o_src4, inv_den, lane);
  }
};

template <bool IS_BF16_F32>
__attribute__((always_inline)) inline void qsa_gqa12_mma16sg_split_partial_hd256_impl(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max_f, device float *partial_sum_f,
    device half *partial_out_h, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa,
    threadgroup QsaGqa12Mma16SgTgShared<typename QsaGqa12Mma16SgOps<IS_BF16_F32>::ElemT> &tg,
    uint tid, uint lane, uint sg, uint3 g) {
  using Ops = QsaGqa12Mma16SgOps<IS_BF16_F32>;
  using ElemT = typename Ops::ElemT;
  using FragT = typename Ops::FragT;

  const uint split = g.x;
  const uint split_count = max(1u, qsa.split_count);
  if (split >= split_count)
    return;

  const uint base_id = g.y;
  const uint t = base_id / p.key_value_heads;
  if (t >= p.tokens)
    return;
  const uint kvh = base_id - t * p.key_value_heads;
  const uint head0 = kvh * 12u;

  const uint end = p.cache_start + t + 1u;
  const uint complete = end >> 2u;
  const uint tail = end & 3u;
  const bool is_sparse = (complete > qsa.topk);
  const uint full_blocks = is_sparse ? qsa.topk : complete;
  const uint total_valid_toks = (full_blocks << 2u) + tail;
  const uint total_tiles = max(1u, (total_valid_toks + 15u) >> 4u);
  const uint active_splits = min(split_count, total_tiles);
  if (split >= active_splits) {
    if (tid < 12u) {
      const ulong rec =
          (ulong(t) * p.query_heads + ulong(head0 + tid)) * ulong(split_count) +
          ulong(split);
      partial_max_f[rec] = -INFINITY;
      partial_sum_f[rec] = 0.0f;
    }
    return;
  }

  const uint tile_start = (split * total_tiles) / active_splits;
  const uint tile_end = ((split + 1u) * total_tiles) / active_splits;

  if (tid < 128u) {
    const uint d_rg = tid >> 6u;
    const uint d_idx = tid & 63u;
    const uint dr = d_idx >> 3u;
    const uint dc = d_idx & 7u;
    tg.diag[d_rg][d_idx] =
        (d_rg == 1u && dr >= 4u && dr == dc) ? 1.0f : 0.0f;
  }
  if (tid < 64u)
    tg.p[1][64u + tid] = ElemT(0.0f);
  if (tid < 16u) {
    tg.row_m[tid] = -INFINITY;
    tg.row_l[tid] = 0.0f;
    tg.rescale_flags[tid] = 0u;
  }
  if (tid == 0u) {
    tg.meta[0] = t;
    tg.meta[1] = kvh;
    tg.meta[2] = head0;
    tg.meta[3] = full_blocks;
    tg.meta[4] = total_valid_toks;
    tg.meta[5] = (complete << 1u) | (is_sparse ? 1u : 0u);
    tg.meta[6] = tile_end;
  }

  // 512-thr cooperative scaled Q staging ([12, 256], zeroing unused rows 12..15).
  constexpr float kInvSqrt256 = 0.0625f;
  if (sg < 12u) {
    device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
        q + ulong(t) * p.query_token_stride +
        ulong(head0 + sg) * p.query_head_stride);
    Ops::stage_q(q4, tg.buf.kv + sg * 256u, lane, kInvSqrt256);
  } else {
    reinterpret_cast<threadgroup uint4 *>(tg.buf.kv + sg * 256u)[lane] =
        uint4(0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint rg = sg >> 3u;       // 0: heads 0..7, 1: heads 8..11
  const uint col_sg = sg & 7u;    // 0..7 -> 32 head-dim cols/SG
  const uint sg_col = col_sg * 32u;
  FragT q0, q1, q2, q3;
  {
    const uint q_base = (rg * 8u) * 256u + sg_col;
    simdgroup_load(q0, &tg.buf.kv[q_base + 0u], 256ul, ulong2(0ul, 0ul), false);
    simdgroup_load(q1, &tg.buf.kv[q_base + 8u], 256ul, ulong2(0ul, 0ul), false);
    simdgroup_load(q2, &tg.buf.kv[q_base + 16u], 256ul, ulong2(0ul, 0ul), false);
    simdgroup_load(q3, &tg.buf.kv[q_base + 24u], 256ul, ulong2(0ul, 0ul), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 o1 = o0, o2 = o0, o3 = o0;

  constexpr float kLog2E = 1.4426950408889634f;
  const bool pt_pow2 = (p.page_tokens & (p.page_tokens - 1u)) == 0u;
  const uint pt_shift = ctz(p.page_tokens);
  const uint pt_mask = p.page_tokens - 1u;

  for (uint ti = tile_start; ti < tg.meta[6]; ++ti) {
    const uint m_kvh = tg.meta[1];
    const uint m_full_blocks = tg.meta[3];
    const uint m_total_valid = tg.meta[4];
    const uint m_cflag = tg.meta[5];
    const uint tile_valid_n = min(16u, m_total_valid - ti * 16u);
    bool tok_valid = (sg < tile_valid_n);
    uint my_phys = 0u;
    uint my_within = 0u;
    if (tok_valid) {
      const uint b_idx = (ti << 2u) + (sg >> 2u);
      const uint blk =
          (b_idx < m_full_blocks)
              ? (((m_cflag & 1u) != 0u)
                     ? selected[ulong(tg.meta[0]) * qsa.topk + b_idx]
                     : b_idx)
              : (m_cflag >> 1u);
      const uint at = (blk << 2u) + (sg & 3u);
      const uint lpage = pt_pow2 ? (at >> pt_shift) : (at / p.page_tokens);
      my_phys = pages[lpage];
      if (my_phys == 0xFFFFFFFFu) {
        tok_valid = false;
      } else {
        my_within = pt_pow2 ? (at & pt_mask) : (at - lpage * p.page_tokens);
      }
    }
    if (lane == 0u) {
      tg.col_valid[sg] = tok_valid ? uchar(1u) : uchar(0u);
    }

    // 1. 512-thr 1-to-1 cooperative K [16, 256] load (Barrier #1).
    Ops::load_kv(kc, my_phys, my_within, tok_valid, m_kvh, p.key_value_heads,
                 p.page_tokens, sg, lane, tg.buf.kv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. All 16 SGs compute Q_reg [8, 32] @ K^T [32, 16]; rg=0 stores tg.s (Barrier #2).
    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = s0;
#define QSA_GQA12_QK_STEP(QF, KOFF)                                            \
  do {                                                                         \
    FragT k0, k1;                                                              \
    simdgroup_load(k0, &tg.buf.kv[0u * 256u + sg_col + (KOFF)], 256ul,         \
                   ulong2(0ul, 0ul), true);                                    \
    simdgroup_load(k1, &tg.buf.kv[8u * 256u + sg_col + (KOFF)], 256ul,         \
                   ulong2(0ul, 0ul), true);                                    \
    simdgroup_multiply_accumulate(s0, QF, k0, s0);                             \
    simdgroup_multiply_accumulate(s1, QF, k1, s1);                             \
    simdgroup_barrier(mem_flags::mem_none);                                    \
  } while (0)
    QSA_GQA12_QK_STEP(q0, 0u);
    QSA_GQA12_QK_STEP(q1, 8u);
    QSA_GQA12_QK_STEP(q2, 16u);
    QSA_GQA12_QK_STEP(q3, 24u);
#undef QSA_GQA12_QK_STEP
    if (rg == 0u) {
      simdgroup_store(s0, &tg.s[col_sg][0u], 16ul, ulong2(0ul, 0ul), false);
      simdgroup_store(s1, &tg.s[col_sg][8u], 16ul, ulong2(0ul, 0ul), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. rg=0 8-SG parallel softmax over heads 0..7 (Barrier #3).
    if (rg == 0u) {
      bool need_r = false;
      if (lane < 16u) {
        const uint col = lane;
        const uint row = sg;
        const bool c_valid = (tg.col_valid[col] != 0u);
        const float acc =
            ((tg.s[0][row * 16u + col] + tg.s[1][row * 16u + col]) +
             (tg.s[2][row * 16u + col] + tg.s[3][row * 16u + col])) +
            ((tg.s[4][row * 16u + col] + tg.s[5][row * 16u + col]) +
             (tg.s[6][row * 16u + col] + tg.s[7][row * 16u + col]));
        const float sv = c_valid ? acc : -INFINITY;
        float tmax = sv;
        tmax = max(tmax, simd_shuffle_xor(tmax, 8u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 4u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 2u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
        const bool has_valid_score = (tmax > -INFINITY);
        const float prev_m = tg.row_m[row];
        const float new_m = has_valid_score ? max(prev_m, tmax) : prev_m;
        const float alpha = (prev_m == -INFINITY || !has_valid_score)
                                ? 0.0f
                                : fast::exp2((prev_m - new_m) * kLog2E);
        const ElemT pv_e = c_valid ? ElemT(fast::exp2((sv - new_m) * kLog2E))
                                   : ElemT(0.0f);
        float psum = float(pv_e);
        psum += simd_shuffle_xor(psum, 8u);
        psum += simd_shuffle_xor(psum, 4u);
        psum += simd_shuffle_xor(psum, 2u);
        psum += simd_shuffle_xor(psum, 1u);
        tg.p[0][row * 16u + col] = pv_e;
        if (col == 0u) {
          tg.diag[0][row * 8u + row] =
              (prev_m == -INFINITY || !has_valid_score) ? 1.0f : alpha;
          if (has_valid_score) {
            tg.row_l[row] = fma(tg.row_l[row], alpha, psum);
            tg.row_m[row] = new_m;
          }
          if ((prev_m > -INFINITY) && has_valid_score && (alpha != 1.0f)) {
            need_r = true;
          }
        }
      }
      if (lane == 0u)
        tg.rescale_flags[sg] = need_r ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. rg=1 stores s0, s1 -> tg.s (s0, s1 now dead! Barrier #4).
    if (rg == 1u) {
      simdgroup_store(s0, &tg.s[col_sg][0u], 16ul, ulong2(0ul, 0ul), false);
      simdgroup_store(s1, &tg.s[col_sg][8u], 16ul, ulong2(0ul, 0ul), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Overlapped 512-thr V [16, 256] load + rg=1 (SG 8..11) heads 8..11 softmax (Barrier #5).
    Ops::load_kv(vc, my_phys, my_within, tok_valid, m_kvh, p.key_value_heads,
                 p.page_tokens, sg, lane, tg.buf.kv);
    if (sg >= 8u && sg < 12u) {
      bool need_r = false;
      const uint r_loc = sg - 8u;
      if (lane < 16u) {
        const uint col = lane;
        const uint row = sg;
        const bool c_valid = (tg.col_valid[col] != 0u);
        const float acc =
            ((tg.s[0][r_loc * 16u + col] + tg.s[1][r_loc * 16u + col]) +
             (tg.s[2][r_loc * 16u + col] + tg.s[3][r_loc * 16u + col])) +
            ((tg.s[4][r_loc * 16u + col] + tg.s[5][r_loc * 16u + col]) +
             (tg.s[6][r_loc * 16u + col] + tg.s[7][r_loc * 16u + col]));
        const float sv = c_valid ? acc : -INFINITY;
        float tmax = sv;
        tmax = max(tmax, simd_shuffle_xor(tmax, 8u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 4u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 2u));
        tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
        const bool has_valid_score = (tmax > -INFINITY);
        const float prev_m = tg.row_m[row];
        const float new_m = has_valid_score ? max(prev_m, tmax) : prev_m;
        const float alpha = (prev_m == -INFINITY || !has_valid_score)
                                ? 0.0f
                                : fast::exp2((prev_m - new_m) * kLog2E);
        const ElemT pv_e = c_valid ? ElemT(fast::exp2((sv - new_m) * kLog2E))
                                   : ElemT(0.0f);
        float psum = float(pv_e);
        psum += simd_shuffle_xor(psum, 8u);
        psum += simd_shuffle_xor(psum, 4u);
        psum += simd_shuffle_xor(psum, 2u);
        psum += simd_shuffle_xor(psum, 1u);
        tg.p[1][r_loc * 16u + col] = pv_e;
        if (col == 0u) {
          tg.diag[1][r_loc * 8u + r_loc] =
              (prev_m == -INFINITY || !has_valid_score) ? 1.0f : alpha;
          if (has_valid_score) {
            tg.row_l[row] = fma(tg.row_l[row], alpha, psum);
            tg.row_m[row] = new_m;
          }
          if ((prev_m > -INFINITY) && has_valid_score && (alpha != 1.0f)) {
            need_r = true;
          }
        }
      }
      if (lane == 0u)
        tg.rescale_flags[sg] = need_r ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. All 16 SGs diagonal rescale + P @ V (`[8, 16] @ [16, 32]`) (Barrier #6).
    const uint any_r =
        (rg == 0u)
            ? (tg.rescale_flags[0] | tg.rescale_flags[1] | tg.rescale_flags[2] |
               tg.rescale_flags[3] | tg.rescale_flags[4] | tg.rescale_flags[5] |
               tg.rescale_flags[6] | tg.rescale_flags[7])
            : (tg.rescale_flags[8] | tg.rescale_flags[9] | tg.rescale_flags[10] |
               tg.rescale_flags[11]);
    if (any_r != 0u) {
      simdgroup_float8x8 d_alpha;
      const simdgroup_float8x8 zm =
          make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_load(d_alpha, &tg.diag[rg][0], 8ul, ulong2(0ul, 0ul), false);
      simdgroup_multiply_accumulate(o0, d_alpha, o0, zm);
      simdgroup_multiply_accumulate(o1, d_alpha, o1, zm);
      simdgroup_multiply_accumulate(o2, d_alpha, o2, zm);
      simdgroup_multiply_accumulate(o3, d_alpha, o3, zm);
    }
    simdgroup_barrier(mem_flags::mem_none);
    FragT p0, p1;
    simdgroup_load(p0, &tg.p[rg][0u], 16ul, ulong2(0ul, 0ul), false);
    simdgroup_load(p1, &tg.p[rg][8u], 16ul, ulong2(0ul, 0ul), false);
#define QSA_GQA12_PV_STEP(OF, VOFF)                                            \
  do {                                                                         \
    FragT v0, v1;                                                              \
    simdgroup_load(v0, &tg.buf.kv[0u * 256u + sg_col + (VOFF)], 256ul,         \
                   ulong2(0ul, 0ul), false);                                   \
    simdgroup_load(v1, &tg.buf.kv[8u * 256u + sg_col + (VOFF)], 256ul,         \
                   ulong2(0ul, 0ul), false);                                   \
    simdgroup_multiply_accumulate(OF, p0, v0, OF);                             \
    simdgroup_multiply_accumulate(OF, p1, v1, OF);                             \
    simdgroup_barrier(mem_flags::mem_none);                                    \
  } while (0)
    QSA_GQA12_PV_STEP(o0, 0u);
    QSA_GQA12_PV_STEP(o1, 8u);
    QSA_GQA12_PV_STEP(o2, 16u);
    QSA_GQA12_PV_STEP(o3, 24u);
#undef QSA_GQA12_PV_STEP
    if (ti + 1u < tg.meta[6]) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Ensure all SGs finish reading tg.buf.kv before overwriting union with out8.
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e_t = tg.meta[0];
  const uint e_head0 = tg.meta[2];

  // Half 0: heads 0..7
  if (rg == 0u) {
    simdgroup_store(o0, &tg.buf.out8[sg_col + 0u], 256ul, ulong2(0ul, 0ul), false);
    simdgroup_store(o1, &tg.buf.out8[sg_col + 8u], 256ul, ulong2(0ul, 0ul), false);
    simdgroup_store(o2, &tg.buf.out8[sg_col + 16u], 256ul, ulong2(0ul, 0ul), false);
    simdgroup_store(o3, &tg.buf.out8[sg_col + 24u], 256ul, ulong2(0ul, 0ul), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 8u) {
    const uint head = e_head0 + sg;
    const ulong rec =
        (ulong(e_t) * p.query_heads + ulong(head)) * ulong(split_count) +
        ulong(split);
    const float hm = tg.row_m[sg];
    const float den = tg.row_l[sg];
    if (lane == 0u) {
      partial_max_f[rec] = hm;
      partial_sum_f[rec] = den;
    }
    const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
    threadgroup const float4 *o_src4 =
        reinterpret_cast<threadgroup const float4 *>(tg.buf.out8 + sg * 256u);
    Ops::store_partial(partial_out_h, rec, o_src4, inv_den, lane);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Half 1: heads 8..11
  if (rg == 1u) {
    simdgroup_store(o0, &tg.buf.out8[sg_col + 0u], 256ul, ulong2(0ul, 0ul), false);
    simdgroup_store(o1, &tg.buf.out8[sg_col + 8u], 256ul, ulong2(0ul, 0ul), false);
    simdgroup_store(o2, &tg.buf.out8[sg_col + 16u], 256ul, ulong2(0ul, 0ul), false);
    simdgroup_store(o3, &tg.buf.out8[sg_col + 24u], 256ul, ulong2(0ul, 0ul), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 4u) {
    const uint m_h = 8u + sg;
    const uint head = e_head0 + m_h;
    const ulong rec =
        (ulong(e_t) * p.query_heads + ulong(head)) * ulong(split_count) +
        ulong(split);
    const float hm = tg.row_m[m_h];
    const float den = tg.row_l[m_h];
    if (lane == 0u) {
      partial_max_f[rec] = hm;
      partial_sum_f[rec] = den;
    }
    const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
    threadgroup const float4 *o_src4 =
        reinterpret_cast<threadgroup const float4 *>(tg.buf.out8 + sg * 256u);
    Ops::store_partial(partial_out_h, rec, o_src4, inv_den, lane);
  }
}

[[max_total_threads_per_threadgroup(512)]]
kernel void qwen4_sparse_attention_gqa12_mma16sg_split_partial_affine4_planar_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max_f, device float *partial_sum_f,
    device half *partial_out_h, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaGqa12Mma16SgTgShared<half> tg;
  qsa_gqa12_mma16sg_split_partial_hd256_impl<false>(
      q, kc, vc, partial_max_f, partial_sum_f, partial_out_h, pages, selected,
      p, qsa, tg, tid, lane, sg, g);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void qwen4_sparse_attention_gqa12_mma16sg_split_partial_bf16_f32_hd256(
    device const bfloat *q, device const uchar *kc, device const uchar *vc,
    device float *partial_max_f, device float *partial_sum_f,
    device half *partial_out_h, device const uint *pages,
    device const uint *selected, constant QfPagedAttentionParams &p,
    constant QsaSplitParams &qsa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup QsaGqa12Mma16SgTgShared<bfloat> tg;
  qsa_gqa12_mma16sg_split_partial_hd256_impl<true>(
      q, kc, vc, partial_max_f, partial_sum_f, partial_out_h, pages, selected,
      p, qsa, tg, tid, lane, sg, g);
}

// ============================================================================
// [VISION:Qwen-VL] Decode/Verify rope_delta wrappers + Multimodal Prefill MRoPE
// ============================================================================
kernel void qwen4_qk_rope_delta(device bfloat *q, device bfloat *k,
                                device const bfloat *qw,
                                device const bfloat *kw,
                                constant Q4RopeDelta &pd,
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  qwen4_qk_rope_impl(q, k, qw, kw, nullptr, pd.base, partial, inv, vals, tid,
                     lane, sg, g.y, pd.rope_delta);
}

kernel void qwen4_qk_rope_delta_yarn(
    device bfloat *q, device bfloat *k, device const bfloat *qw,
    device const bfloat *kw, device const uchar *yarn_table,
    constant Q4RopeDelta &pd, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  qwen4_qk_rope_impl(q, k, qw, kw, yarn_table, pd.base, partial, inv, vals, tid,
                     lane, sg, g.y, pd.rope_delta);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void qwen4_qk_rope_kv_append_delta(
    device bfloat *q, device bfloat *k, device const bfloat *val_buf,
    device const bfloat *qw, device const bfloat *kw, device uchar *cache_key,
    device uchar *cache_value, device const uint *page_table,
    constant Q4RopeKvDelta &pd, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  threadgroup half meta_sh[8];
  qwen4_qk_rope_kv_append_impl<false, false>(
      q, k, val_buf, qw, kw, cache_key, cache_value, page_table, nullptr,
      nullptr, nullptr, pd.base, partial, inv, vals, meta_sh, tid, lane, sg,
      g.y, pd.rope_delta);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void qwen4_qk_rope_kv_append_delta_yarn(
    device bfloat *q, device bfloat *k, device const bfloat *val_buf,
    device const bfloat *qw, device const bfloat *kw, device uchar *cache_key,
    device uchar *cache_value, device const uint *page_table,
    device const uchar *yarn_table, constant Q4RopeKvDelta &pd,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  threadgroup half meta_sh[8];
  qwen4_qk_rope_kv_append_impl<false, true>(
      q, k, val_buf, qw, kw, cache_key, cache_value, page_table, nullptr,
      nullptr, yarn_table, pd.base, partial, inv, vals, meta_sh, tid, lane, sg,
      g.y, pd.rope_delta);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void qwen4_qk_rope_kv_append_pack_q_delta(
    device bfloat *q, device bfloat *k, device const bfloat *val_buf,
    device const bfloat *qw, device const bfloat *kw, device uchar *cache_key,
    device uchar *cache_value, device const uint *page_table,
    device half *q_half, device float *q_sum, constant Q4RopeKvDelta &pd,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  threadgroup half meta_sh[8];
  qwen4_qk_rope_kv_append_impl<true, false>(
      q, k, val_buf, qw, kw, cache_key, cache_value, page_table, q_half, q_sum,
      nullptr, pd.base, partial, inv, vals, meta_sh, tid, lane, sg, g.y,
      pd.rope_delta);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void qwen4_qk_rope_kv_append_pack_q_delta_yarn(
    device bfloat *q, device bfloat *k, device const bfloat *val_buf,
    device const bfloat *qw, device const bfloat *kw, device uchar *cache_key,
    device uchar *cache_value, device const uint *page_table,
    device half *q_half, device float *q_sum, device const uchar *yarn_table,
    constant Q4RopeKvDelta &pd, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  threadgroup half meta_sh[8];
  qwen4_qk_rope_kv_append_impl<true, true>(
      q, k, val_buf, qw, kw, cache_key, cache_value, page_table, q_half, q_sum,
      yarn_table, pd.base, partial, inv, vals, meta_sh, tid, lane, sg, g.y,
      pd.rope_delta);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_append_pool_delta(
    device const bfloat *qk, device const bfloat *k_weight, device bfloat *raw,
    device bfloat *pooled, constant QsaParamsDelta &pd,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_append_pool_row<false>(qk, k_weight, raw, pooled, nullptr, pd.base, g.y,
                               lane, pd.rope_delta);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_append_pool_delta_yarn(
    device const bfloat *qk, device const bfloat *k_weight, device bfloat *raw,
    device bfloat *pooled, device const uchar *yarn_table,
    constant QsaParamsDelta &pd, uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_append_pool_row<true>(qk, k_weight, raw, pooled, yarn_table, pd.base, g.y,
                              lane, pd.rope_delta);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_delta(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, constant QsaParamsDelta &pd,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  constant QsaParams &p = pd.base;
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) <= p.topk)
      return;
    qsa_norm_rope<false>(qk, q_weight, query, nullptr, p, t * p.nh + local,
                         lane, pd.rope_delta);
  } else {
    qsa_append_pool_row<false>(qk, k_weight, raw, pooled, nullptr, p, t, lane,
                                 pd.rope_delta);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_delta_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, device const uchar *yarn_table,
    constant QsaParamsDelta &pd, uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  constant QsaParams &p = pd.base;
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) <= p.topk)
      return;
    qsa_norm_rope<false>(qk, q_weight, query, yarn_table, p, t * p.nh + local,
                         lane, pd.rope_delta);
  } else {
    qsa_append_pool_row<true>(qk, k_weight, raw, pooled, yarn_table, p, t, lane,
                              pd.rope_delta);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_kv_accel_delta(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, device uint *done_buf, constant QsaParamsDelta &pd,
    constant uint2 &kv_cfg, uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  constant QsaParams &p = pd.base;
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (((kv_cfg.y & 2u) != 0u) && local == 0u && lane == 0u) {
    done_buf[t] = 0u;
  }
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) == 0u)
      return;
    qsa_norm_rope<false>(qk, q_weight, query, nullptr, p, t * p.nh + local,
                         lane, pd.rope_delta);
  } else {
    qsa_append_pool_row<false>(qk, k_weight, raw, pooled, nullptr, p, t, lane,
                                 pd.rope_delta);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_kv_accel_delta_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, device uint *done_buf, device const uchar *yarn_table,
    constant QsaParamsDelta &pd, constant uint2 &kv_cfg,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  constant QsaParams &p = pd.base;
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (((kv_cfg.y & 2u) != 0u) && local == 0u && lane == 0u) {
    done_buf[t] = 0u;
  }
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) == 0u)
      return;
    qsa_norm_rope<false>(qk, q_weight, query, yarn_table, p, t * p.nh + local,
                         lane, pd.rope_delta);
  } else {
    qsa_append_pool_row<true>(qk, k_weight, raw, pooled, yarn_table, p, t, lane,
                              pd.rope_delta);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_multi_scores_delta(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, constant QsaParamsDelta &pd,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_t1_multi_fused_impl<false, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      nullptr, pd.base, tg_q, dummy_hist, dummy_cand, dummy_cnt, dummy_tot,
      dummy_off, dummy_meta, tid, lane, sg, g, tgs, pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_multi_scores_delta_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device const uchar *yarn_table,
    constant QsaParamsDelta &pd, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_t1_multi_fused_impl<true, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      yarn_table, pd.base, tg_q, dummy_hist, dummy_cand, dummy_cnt, dummy_tot,
      dummy_off, dummy_meta, tid, lane, sg, g, tgs, pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_multi_scores_kv_accel_delta(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParamsDelta &pd,
    constant uint2 &kv_cfg, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_t1_multi_fused_kv_accel_impl<false, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr, pages,
      page_scores_u32, nullptr, pd.base, kv_cfg, tg_q, dummy_hist, dummy_cand,
      dummy_cnt, dummy_tot, dummy_off, dummy_meta, tid, lane, sg, g, tgs,
      pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_t1_multi_scores_kv_accel_delta_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParamsDelta &pd, constant uint2 &kv_cfg,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_t1_multi_fused_kv_accel_impl<true, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr, pages,
      page_scores_u32, yarn_table, pd.base, kv_cfg, tg_q, dummy_hist,
      dummy_cand, dummy_cnt, dummy_tot, dummy_off, dummy_meta, tid, lane, sg, g,
      tgs, pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt_multi_scores_delta(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, constant QsaParamsDelta &pd,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup bfloat tg_pv[128];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_bt_multi_fused_impl<false, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      nullptr, pd.base, tg_q, tg_pv, dummy_hist, dummy_cand, dummy_cnt,
      dummy_tot, dummy_off, dummy_meta, tid, lane, sg, g, tgs, pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt_multi_scores_delta_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device const uchar *yarn_table,
    constant QsaParamsDelta &pd, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup bfloat tg_pv[128];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_bt_multi_fused_impl<true, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      yarn_table, pd.base, tg_q, tg_pv, dummy_hist, dummy_cand, dummy_cnt,
      dummy_tot, dummy_off, dummy_meta, tid, lane, sg, g, tgs, pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt_multi_scores_kv_accel_delta(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParamsDelta &pd,
    constant uint2 &kv_cfg, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup bfloat tg_pv[128];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_bt_multi_fused_kv_accel_impl<false, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr, pages,
      page_scores_u32, nullptr, pd.base, kv_cfg, tg_q, tg_pv, dummy_hist,
      dummy_cand, dummy_cnt, dummy_tot, dummy_off, dummy_meta, tid, lane, sg, g,
      tgs, pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt_multi_scores_kv_accel_delta_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParamsDelta &pd, constant uint2 &kv_cfg,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[512];
  threadgroup bfloat tg_pv[128];
  threadgroup atomic_uint dummy_hist[4][256];
  threadgroup uint dummy_cand[1];
  threadgroup atomic_uint dummy_cnt;
  threadgroup uint dummy_tot[2][8];
  threadgroup uint dummy_off[2][8];
  threadgroup uint dummy_meta[1];
  qwen4_index_bt_multi_fused_kv_accel_impl<true, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr, pages,
      page_scores_u32, yarn_table, pd.base, kv_cfg, tg_q, tg_pv, dummy_hist,
      dummy_cand, dummy_cnt, dummy_tot, dummy_off, dummy_meta, tid, lane, sg, g,
      tgs, pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt8_shared_scores_delta(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, constant QsaParamsDelta &pd,
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[8 * 512];
  threadgroup bfloat tg_new_pv[3 * 128];
  qwen4_index_bt8_shared_scores_impl<false, false>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      nullptr, pd.base, uint2(64u, 0u), tg_q, tg_new_pv, lane, sg, g, tgs,
      pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt8_shared_scores_delta_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uchar *yarn_table,
    constant QsaParamsDelta &pd, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[8 * 512];
  threadgroup bfloat tg_new_pv[3 * 128];
  qwen4_index_bt8_shared_scores_impl<true, false>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      yarn_table, pd.base, uint2(64u, 0u), tg_q, tg_new_pv, lane, sg, g, tgs,
      pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt8_shared_scores_kv_accel_delta(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParamsDelta &pd,
    constant uint2 &kv_cfg, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[8 * 512];
  threadgroup bfloat tg_new_pv[3 * 128];
  qwen4_index_bt8_shared_scores_impl<false, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, pages, page_scores_u32,
      nullptr, pd.base, kv_cfg, tg_q, tg_new_pv, lane, sg, g, tgs,
      pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt8_shared_scores_kv_accel_delta_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParamsDelta &pd, constant uint2 &kv_cfg,
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[8 * 512];
  threadgroup bfloat tg_new_pv[3 * 128];
  qwen4_index_bt8_shared_scores_impl<true, true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, pages, page_scores_u32,
      yarn_table, pd.base, kv_cfg, tg_q, tg_new_pv, lane, sg, g, tgs,
      pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt16_shared_scores_delta(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, constant QsaParamsDelta &pd,
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[16 * 512];
  qwen4_index_bt8_shared_scores_impl<false, false, 16u, 0u>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      nullptr, pd.base, uint2(64u, 0u), tg_q, nullptr, lane, sg, g, tgs,
      pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt16_shared_scores_delta_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uchar *yarn_table,
    constant QsaParamsDelta &pd, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[16 * 512];
  qwen4_index_bt8_shared_scores_impl<true, false, 16u, 0u>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, nullptr, nullptr,
      yarn_table, pd.base, uint2(64u, 0u), tg_q, nullptr, lane, sg, g, tgs,
      pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt16_shared_scores_kv_accel_delta(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, constant QsaParamsDelta &pd,
    constant uint2 &kv_cfg, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[16 * 512];
  qwen4_index_bt8_shared_scores_impl<false, true, 16u, 0u>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, pages, page_scores_u32,
      nullptr, pd.base, kv_cfg, tg_q, nullptr, lane, sg, g, tgs,
      pd.rope_delta);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_index_bt16_shared_scores_kv_accel_delta_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device uint *scores_u32, device const uint *pages,
    device atomic_uint *page_scores_u32, device const uchar *yarn_table,
    constant QsaParamsDelta &pd, constant uint2 &kv_cfg,
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]]) {
  threadgroup bfloat tg_q[16 * 512];
  qwen4_index_bt8_shared_scores_impl<true, true, 16u, 0u>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, pages, page_scores_u32,
      yarn_table, pd.base, kv_cfg, tg_q, nullptr, lane, sg, g, tgs,
      pd.rope_delta);
}

// ============================================================================
// [VISION:Qwen-VL] 3D Interleaved MRoPE Prefill Kernels for Qwen4 QKV & Index
// ============================================================================
inline void qwen4_qk_rope_mrope_impl(
    device bfloat *q, device bfloat *k, device const bfloat *qw,
    device const bfloat *kw, device const int *mrope_pos,
    device const uchar *yarn_table, uint4 mrope_cfg, constant Q4Rope &p,
    threadgroup float *partial, threadgroup float &inv,
    threadgroup bfloat *vals, uint tid, uint lane, uint sg, uint row_idx) {
  uint t = row_idx / (p.qh + p.kh), head = row_idx % (p.qh + p.kh);
  if (t >= p.tokens)
    return;
  device bfloat *v =
      head < p.qh ? q + ulong(t) * p.qrow + ulong(head) * p.qhead
                  : k + ulong(t) * p.krow + ulong(head - p.qh) * p.khead;
  device const bfloat *w = head < p.qh ? qw : kw;
  float sum = 0.0f;
  for (uint i = tid * 4u; i < min(p.d, tid * 4u + 4u); ++i) {
    float z = float(v[i]);
    sum = fma(z, z, sum);
  }
  sum = simd_sum(sum);
  if (!lane)
    partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid)
    inv = p.eps < 0
              ? 1.f
              : precise::rsqrt((partial[0] + partial[1]) / float(p.d) + p.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < p.d; i += 64) {
#pragma clang fp contract(off)
    const float w_scale = p.off + float(w[i]);
    vals[i] = p.eps < 0 ? v[i] : bfloat(w_scale * (float(v[i]) * inv));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint global_tok = p.start + t;
  for (uint i = tid; i < p.d; i += 64) {
#pragma clang fp contract(off)
    if (i >= p.rot) {
      v[i] = vals[i];
      continue;
    }
    uint n = p.rot / 2, j = i % n;
    bfloat a_bf = vals[i], b_bf = vals[i < n ? i + n : i - n];
    float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
    if (qwen4_mrope_sincos(yarn_table, mrope_pos, mrope_cfg, global_tok, j,
                           p.rot, p.theta, cs, sn, mscale)) {
      const bfloat c_bf = bfloat(cs * mscale);
      const bfloat s_bf = bfloat(sn * mscale);
      v[i] = a_bf * c_bf + (i < n ? -b_bf : b_bf) * s_bf;
    } else {
      float a = float(a_bf), b = float(b_bf);
      v[i] = bfloat(a * cs + (i < n ? -b : b) * sn);
    }
  }
}

kernel void qwen4_qk_rope_mrope(
    device bfloat *q, device bfloat *k, device const bfloat *qw,
    device const bfloat *kw, device const int *mrope_pos,
    constant uint4 *mrope_cfg, constant Q4Rope &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  qwen4_qk_rope_mrope_impl(q, k, qw, kw, mrope_pos, nullptr, mrope_cfg[0], p,
                           partial, inv, vals, tid, lane, sg, g.y);
}

kernel void qwen4_qk_rope_mrope_yarn(
    device bfloat *q, device bfloat *k, device const bfloat *qw,
    device const bfloat *kw, device const int *mrope_pos,
    device const uchar *yarn_table, constant uint4 *mrope_cfg,
    constant Q4Rope &p, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float partial[2], inv;
  threadgroup bfloat vals[256];
  qwen4_qk_rope_mrope_impl(q, k, qw, kw, mrope_pos, yarn_table, mrope_cfg[0], p,
                           partial, inv, vals, tid, lane, sg, g.y);
}

inline void qsa_norm_rope_mrope_q(device const bfloat *src,
                                  device const bfloat *w, device bfloat *dst,
                                  device const int *mrope_pos,
                                  device const uchar *yarn_table,
                                  uint4 mrope_cfg, constant QsaParams &p,
                                  uint row, uint lane) {
  uint t = row / p.nh;
  if (t >= p.rows)
    return;
  uint pos = p.start + t;
  ulong base = (ulong(t) * (p.nh + 1u) + row % p.nh) * p.d;
  ulong dest = ulong(row) * p.d;
  float ss = 0.0f;
  for (uint d = lane; d < p.d; d += 32u) {
    float v = float(src[base + d]);
    ss = fma(v, v, ss);
  }
  float inv = precise::rsqrt(simd_sum(ss) / float(p.d) + p.eps);
  uint half_dim = p.rotary / 2u;
  for (uint d = lane; d < p.d; d += 32u) {
#pragma clang fp contract(off)
    const float w_scale = 1.f + float(w[d]);
    bfloat a_bf = bfloat(w_scale * (float(src[base + d]) * inv));
    if (d < p.rotary) {
      uint j = d % half_dim, k = d < half_dim ? d + half_dim : d - half_dim;
      const float wk_scale = 1.f + float(w[k]);
      bfloat b_bf = bfloat(wk_scale * (float(src[base + k]) * inv));
      float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
      if (qwen4_mrope_sincos(yarn_table, mrope_pos, mrope_cfg, pos, j,
                             p.rotary, p.theta, cs, sn, mscale)) {
        const bfloat c_bf = bfloat(cs * mscale);
        const bfloat s_bf = bfloat(sn * mscale);
        dst[dest + d] = a_bf * c_bf + (d < half_dim ? -b_bf : b_bf) * s_bf;
      } else {
        float a = float(a_bf), b = float(b_bf);
        dst[dest + d] = bfloat(a * cs + (d < half_dim ? -b : b) * sn);
      }
    } else {
      dst[dest + d] = a_bf;
    }
  }
}

template <bool UseYarn>
inline void qsa_append_pool_row_mrope(
    device const bfloat *qk, device const bfloat *kw, device bfloat *raw,
    device bfloat *pooled, device const int *mrope_pos,
    device const uchar *yarn_table, uint4 mrope_cfg, constant QsaParams &p,
    uint t, uint lane) {
  if (t >= p.rows)
    return;
  const uint cur_pos = p.start + t;
  const uint t_write_start =
      (p.rows > kQsaIndexRawRingTokens) ? (p.rows - kQsaIndexRawRingTokens)
                                        : 0u;
  const uint rem = p.start % p.ratio;
  const uint blk0 = p.start - rem;
  const uint t_pool0 = p.ratio - 1u - rem;
  const bool has_blk0_pool = (rem != 0u) && (t_pool0 < p.rows);
  const bool aliases_blk0 =
      has_blk0_pool && (((cur_pos - blk0) & kQsaIndexRawRingMask) < rem);
  if (t >= t_write_start && !aliases_blk0) {
    const ulong qk_k_base = (ulong(t) * (p.nh + 1u) + p.nh) * p.d;
    const ulong raw_cur_base = ulong(cur_pos & kQsaIndexRawRingMask) * p.d;
    for (uint d = lane; d < p.d; d += 32u) {
      raw[raw_cur_base + d] = qk[qk_k_base + d];
    }
  }
  if (((cur_pos + 1u) % p.ratio) != 0u)
    return;
  const uint blk_pos = cur_pos + 1u - p.ratio;
  const ulong dest = ulong(blk_pos / p.ratio) * p.d;
  float ss = 0.0f;
  for (uint d = lane; d < p.d; d += 32u) {
    const float v = qsa_fused_pool_val(qk, raw, blk_pos, d, p);
    ss = fma(v, v, ss);
  }
  const float inv = precise::rsqrt(simd_sum(ss) / float(p.d) + p.eps);
  const uint half_dim = p.rotary / 2u;
  for (uint d = lane; d < p.d; d += 32u) {
#pragma clang fp contract(off)
    const float w_scale = 1.0f + float(kw[d]);
    const bfloat a_bf =
        bfloat(w_scale * (qsa_fused_pool_val(qk, raw, blk_pos, d, p) * inv));
    if (d < p.rotary) {
      const uint j = d % half_dim;
      const uint k = d < half_dim ? d + half_dim : d - half_dim;
      const float wk_scale = 1.0f + float(kw[k]);
      const bfloat b_bf =
          bfloat(wk_scale * (qsa_fused_pool_val(qk, raw, blk_pos, k, p) * inv));
      float cs = 1.0f, sn = 0.0f, mscale = 1.0f;
      if (qwen4_mrope_sincos(UseYarn ? yarn_table : nullptr, mrope_pos,
                             mrope_cfg, blk_pos, j, p.rotary, p.theta, cs, sn,
                             mscale)) {
        const bfloat c_bf = bfloat(cs * mscale);
        const bfloat s_bf = bfloat(sn * mscale);
        pooled[dest + d] = a_bf * c_bf + (d < half_dim ? -b_bf : b_bf) * s_bf;
      } else {
        const float a = float(a_bf), b = float(b_bf);
        pooled[dest + d] = bfloat(a * cs + (d < half_dim ? -b : b) * sn);
      }
    } else {
      pooled[dest + d] = a_bf;
    }
  }
  if (has_blk0_pool && t == t_pool0) {
    for (uint r = 0u; r < rem; ++r) {
      const uint first_t = (kQsaIndexRawRingTokens - rem) + r;
      if (first_t < p.rows) {
        const uint last_k =
            (p.rows - 1u - first_t) / kQsaIndexRawRingTokens;
        const uint t_alias = first_t + last_k * kQsaIndexRawRingTokens;
        if (t_alias >= t_write_start) {
          const ulong qk_alias_base =
              (ulong(t_alias) * (p.nh + 1u) + p.nh) * p.d;
          const ulong raw_alias_base =
              ulong((p.start + t_alias) & kQsaIndexRawRingMask) * p.d;
          for (uint d = lane; d < p.d; d += 32u) {
            raw[raw_alias_base + d] = qk[qk_alias_base + d];
          }
        }
      }
    }
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_append_pool_mrope(
    device const bfloat *qk, device const bfloat *k_weight, device bfloat *raw,
    device bfloat *pooled, device const int *mrope_pos,
    constant uint4 *mrope_cfg, constant QsaParams &p,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_append_pool_row_mrope<false>(qk, k_weight, raw, pooled, mrope_pos,
                                   nullptr, mrope_cfg[0], p, g.y, lane);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_append_pool_mrope_yarn(
    device const bfloat *qk, device const bfloat *k_weight, device bfloat *raw,
    device bfloat *pooled, device const int *mrope_pos,
    device const uchar *yarn_table, constant uint4 *mrope_cfg,
    constant QsaParams &p, uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  qsa_append_pool_row_mrope<true>(qk, k_weight, raw, pooled, mrope_pos,
                                  yarn_table, mrope_cfg[0], p, g.y, lane);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_mrope(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, device const int *mrope_pos,
    constant uint4 *mrope_cfg, constant QsaParams &p,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) <= p.topk)
      return;
    qsa_norm_rope_mrope_q(qk, q_weight, query, mrope_pos, nullptr, mrope_cfg[0],
                          p, t * p.nh + local, lane);
  } else {
    qsa_append_pool_row_mrope<false>(qk, k_weight, raw, pooled, mrope_pos,
                                     nullptr, mrope_cfg[0], p, t, lane);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_mrope_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, device const int *mrope_pos,
    device const uchar *yarn_table, constant uint4 *mrope_cfg,
    constant QsaParams &p, uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) <= p.topk)
      return;
    qsa_norm_rope_mrope_q(qk, q_weight, query, mrope_pos, yarn_table,
                          mrope_cfg[0], p, t * p.nh + local, lane);
  } else {
    qsa_append_pool_row_mrope<true>(qk, k_weight, raw, pooled, mrope_pos,
                                    yarn_table, mrope_cfg[0], p, t, lane);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_kv_accel_mrope(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, device uint *done_buf, device const int *mrope_pos,
    constant uint4 *mrope_cfg, constant QsaParams &p, constant uint2 &kv_cfg,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (((kv_cfg.y & 2u) != 0u) && local == 0u && lane == 0u) {
    done_buf[t] = 0u;
  }
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) == 0u)
      return;
    qsa_norm_rope_mrope_q(qk, q_weight, query, mrope_pos, nullptr, mrope_cfg[0],
                          p, t * p.nh + local, lane);
  } else {
    qsa_append_pool_row_mrope<false>(qk, k_weight, raw, pooled, mrope_pos,
                                     nullptr, mrope_cfg[0], p, t, lane);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_index_prep_kv_accel_mrope_yarn(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device bfloat *query, device uint *done_buf, device const int *mrope_pos,
    device const uchar *yarn_table, constant uint4 *mrope_cfg,
    constant QsaParams &p, constant uint2 &kv_cfg,
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint stride = p.nh + 1u;
  const uint t = g.y / stride;
  if (t >= p.rows)
    return;
  const uint local = g.y - t * stride;
  if (((kv_cfg.y & 2u) != 0u) && local == 0u && lane == 0u) {
    done_buf[t] = 0u;
  }
  if (local < p.nh) {
    if (((p.start + t + 1u) / p.ratio) == 0u)
      return;
    qsa_norm_rope_mrope_q(qk, q_weight, query, mrope_pos, yarn_table,
                          mrope_cfg[0], p, t * p.nh + local, lane);
  } else {
    qsa_append_pool_row_mrope<true>(qk, k_weight, raw, pooled, mrope_pos,
                                    yarn_table, mrope_cfg[0], p, t, lane);
  }
}
