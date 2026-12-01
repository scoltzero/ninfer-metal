// The index bank uses logical token positions; the main KV bank uses physical
// pages.
struct QsaParams {
  uint rows, start, nh, d, ratio, topk, max_blocks, rotary;
  float eps, theta;
};

kernel void qwen4_index_append(device const bfloat *qk, device bfloat *raw,
                               constant QsaParams &p,
                               uint i [[thread_position_in_grid]]) {
  uint t = i / p.d;
  if (t < p.rows)
    raw[(ulong(p.start) + t) * p.d + i % p.d] =
        qk[(ulong(t) * (p.nh + 1) + p.nh) * p.d + i % p.d];
}

template <bool Pool>
inline float qsa_input(device const bfloat *src, uint base, uint d,
                       const constant QsaParams &p) {
  if (!Pool)
    return float(src[base + d]);
  float sum = 0;
  for (uint k = 0; k < p.ratio; ++k)
    sum += float(src[base + k * p.d + d]);
  return float(bfloat(sum / float(p.ratio)));
}

inline float qwen4_inv_freq(float theta, uint j, uint half_dim) {
  return 1.0f / pow(theta, float(j) / float(half_dim));
}

inline bool qwen4_yarn_sincos(device const uchar *yarn_table, uint pos, uint j,
                              uint rot_dim, float theta, thread float &cs,
                              thread float &sn, thread float &mscale) {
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
  cs = cos(angle);
  sn = sin(angle);
  return false;
}

template <bool Pool>
inline void qsa_norm_rope(device const bfloat *src, device const bfloat *w,
                          device bfloat *dst, device const uchar *yarn_table,
                          constant QsaParams &p, uint row, uint lane) {
  uint t = Pool ? row : row / p.nh;
  if (t >= p.rows)
    return;
  uint pos = p.start + t, base, dest;
  if (Pool) {
    if ((pos + 1) % p.ratio)
      return;
    pos = pos + 1 - p.ratio;
    base = pos * p.d;
    dest = (pos / p.ratio) * p.d;
  } else {
    base = (t * (p.nh + 1) + row % p.nh) * p.d;
    dest = row * p.d;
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
      if (qwen4_yarn_sincos(yarn_table, pos, j, p.rotary, p.theta, cs, sn,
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
            : raw[ulong(pk) * p.d + dim];
    sum += float(v);
  }
  return float(bfloat(sum / float(p.ratio)));
}

template <bool UseYarn>
inline void qsa_append_pool_row(device const bfloat *qk,
                                device const bfloat *kw, device bfloat *raw,
                                device bfloat *pooled,
                                device const uchar *yarn_table,
                                constant QsaParams &p, uint t, uint lane) {
  if (t >= p.rows)
    return;
  const uint cur_pos = p.start + t;
  const ulong qk_k_base = (ulong(t) * (p.nh + 1u) + p.nh) * p.d;
  const ulong raw_cur_base = ulong(cur_pos) * p.d;
  for (uint d = lane; d < p.d; d += 32u) {
    raw[raw_cur_base + d] = qk[qk_k_base + d];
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
      if (qwen4_yarn_sincos(UseYarn ? yarn_table : nullptr, blk_pos, j,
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
  const uint start_b = g.x * num_sg + sg;
  if (start_b >= count)
    return;
  const float div = precise::sqrt(float(p.d));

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
    device float *out_row = scores + ulong(t) * p.max_blocks;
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
        scores[ulong(t) * p.max_blocks + b] = precise::divide(sum, div);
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
      scores[ulong(t) * p.max_blocks + b] = precise::divide(sum, div);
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

  device const float *row = scores + ulong(t) * p.max_blocks;
  device const uint *row_u = reinterpret_cast<device const uint *>(row);
  device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row);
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
        const uint4 kv = row_u4[b4];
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
            &hist_banks[bank][(row_u[tail_b] >> 24u) & 255u], 1u,
            memory_order_relaxed);
      }
    } else {
      const uint prev_shift = shift + 8u;
      for (uint b4 = tid; b4 < count4; b4 += 256u) {
        const uint4 kv = row_u4[b4];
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
        const uint key = row_u[tail_b];
        if ((key >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(key >> shift) & 255u], 1u,
                                    memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread descending-digit prefix scan: tid 0 -> digit 255.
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

    const uint rem = remaining;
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
      kv = row_u4[b0 >> 2u];
    } else {
      if (b0 + 0u < count) kv.x = row_u[b0 + 0u];
      if (b0 + 1u < count) kv.y = row_u[b0 + 1u];
      if (b0 + 2u < count) kv.z = row_u[b0 + 2u];
      if (b0 + 3u < count) kv.w = row_u[b0 + 3u];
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
    for (uint d = tid; d < p.head_dim; d += tg_threads) {
      k_sh[d] = qsa_kv(kc, page, within, kvh, d, p, qsa.z);
      v_sh[d] = qsa_kv(vc, page, within, kvh, d, p, qsa.z);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (head_valid) {
      float dot = 0;
      for (uint j = 0; j < 8; ++j) {
        uint d = lane + j * 32;
        if (d < p.head_dim)
          dot = fma(qr[j], k_sh[d], dot);
      }
      float score = simd_sum(dot) * rsqrt(float(p.head_dim)),
            m = max(hi, score), a = exp(hi - m), b = exp(score - m);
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
    for (uint j = 0; j < 8; ++j) {
      uint d = lane + j * 32;
      if (d < p.head_dim) {
        float sig =
            p.gate_token_stride
                ? 1.f / (1.f + exp(-float(gate[ulong(t) * p.gate_token_stride +
                                               head * p.gate_head_stride + d])))
                : 1.f;
        out[(ulong(t) * p.query_heads + head) * p.head_dim + d] =
            bfloat(float(bfloat(acc[j] / den)) * float(bfloat(sig)));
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
inline void qsa_load_vec_hd256(device const uchar *codes_base,
                               device const QfAffine4VecMeta *meta_base,
                               uint within, uint page_tokens, uint kvh, uint kh,
                               uint lane, thread half4 &out0,
                               thread half4 &out1) {
  if (KV_MODE == 0u) {
    device const bfloat *bf_page =
        reinterpret_cast<device const bfloat *>(codes_base);
    device const bfloat4 *v4 = reinterpret_cast<device const bfloat4 *>(
        bf_page + (ulong(within) * kh + kvh) * 256ul);
    out0 = half4(float4(v4[lane]));
    out1 = half4(float4(v4[32u + lane]));
  } else {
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
}

template <uint KV_MODE, bool SPLIT_MODE>
inline void qsa_attention_hd256_core(
    device const bfloat *q, device const bfloat *gate, device const uchar *kc,
    device const uchar *vc, device bfloat *out, device float *partial_max,
    device float *partial_sum, device half *partial_output,
    device const uint *pages, device const uint *selected,
    constant QfPagedAttentionParams &p, constant QsaSplitParams &qsa, uint lane,
    uint sg, uint3 g) {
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
  constexpr float kLog2E = 1.4426950408889634f;

  // Keep Q pre-scaled by 1/sqrt(256) in half4 for 2x-rate FP16 dot-product FMA
  // (10-bit mantissa > BF16's 7-bit, half the VGPRs of float4, zero inner cvt).
  half4 qh0[3], qh1[3];
  float4 acc0[3], acc1[3];
  float hi[3], den[3];
  for (uint h = 0u; h < 3u; ++h) {
    if (h < active_h) {
      device const bfloat *q_row = q + ulong(t) * p.query_token_stride +
                                   ulong(head0 + h) * p.query_head_stride;
      device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(q_row);
      qh0[h] = half4(float4(q4[lane]) * kInvSqrt256);
      qh1[h] = half4(float4(q4[32u + lane]) * kInvSqrt256);
    } else {
      qh0[h] = half4(0.0h);
      qh1[h] = half4(0.0h);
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

      device const uchar *k_codes = nullptr;
      device const QfAffine4VecMeta *k_meta = nullptr;
      qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, k_codes, k_meta);

      float sc[3][4];
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        half4 k0, k1;
        qsa_load_vec_hd256<KV_MODE>(k_codes, k_meta, within0 + k, p.page_tokens,
                                    kvh, p.key_value_heads, lane, k0, k1);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 3u; ++h) {
          const half4 dp = fma(qh0[h], k0, qh1[h] * k1);
          const float2 dp01 = float2(dp.xy) + float2(dp.zw);
          sc[h][k] = simd_sum(dp01.x + dp01.y);
        }
      }

      float w[3][4];
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 3u; ++h) {
        const float bmax =
            max(max(sc[h][0], sc[h][1]), max(sc[h][2], sc[h][3]));
        const float m = max(hi[h], bmax);
        const float a =
            (hi[h] == -INFINITY) ? 0.0f : fast::exp2((hi[h] - m) * kLog2E);
        const float w0 = fast::exp2((sc[h][0] - m) * kLog2E);
        const float w1 = fast::exp2((sc[h][1] - m) * kLog2E);
        const float w2 = fast::exp2((sc[h][2] - m) * kLog2E);
        const float w3 = fast::exp2((sc[h][3] - m) * kLog2E);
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
        half4 v0_h, v1_h;
        qsa_load_vec_hd256<KV_MODE>(v_codes, v_meta, within0 + k, p.page_tokens,
                                    kvh, p.key_value_heads, lane, v0_h, v1_h);
        const float4 v0 = float4(v0_h);
        const float4 v1 = float4(v1_h);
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
        device const uchar *k_codes = nullptr, *v_codes = nullptr;
        device const QfAffine4VecMeta *k_meta = nullptr, *v_meta = nullptr;
        qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                     p.page_tokens, k_codes, k_meta);
        qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                     p.page_tokens, v_codes, v_meta);
        half4 k0, k1, v0, v1;
        qsa_load_vec_hd256<KV_MODE>(k_codes, k_meta, within, p.page_tokens, kvh,
                                    p.key_value_heads, lane, k0, k1);
        qsa_load_vec_hd256<KV_MODE>(v_codes, v_meta, within, p.page_tokens, kvh,
                                    p.key_value_heads, lane, v0, v1);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 3u; ++h) {
          const half4 dp = fma(qh0[h], k0, qh1[h] * k1);
          const float2 dp01 = float2(dp.xy) + float2(dp.zw);
          const float score = simd_sum(dp01.x + dp01.y);
          const float m = max(hi[h], score);
          const float a =
              (hi[h] == -INFINITY) ? 0.0f : fast::exp2((hi[h] - m) * kLog2E);
          const float b = fast::exp2((score - m) * kLog2E);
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
      device const uchar *k_codes = nullptr, *v_codes = nullptr;
      device const QfAffine4VecMeta *k_meta = nullptr, *v_meta = nullptr;
      qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, k_codes, k_meta);
      qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, v_codes, v_meta);
      half4 k0, k1, v0, v1;
      qsa_load_vec_hd256<KV_MODE>(k_codes, k_meta, within, p.page_tokens, kvh,
                                  p.key_value_heads, lane, k0, k1);
      qsa_load_vec_hd256<KV_MODE>(v_codes, v_meta, within, p.page_tokens, kvh,
                                  p.key_value_heads, lane, v0, v1);
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 3u; ++h) {
        const half4 dp = fma(qh0[h], k0, qh1[h] * k1);
        const float2 dp01 = float2(dp.xy) + float2(dp.zw);
        const float score = simd_sum(dp01.x + dp01.y);
        const float m = max(hi[h], score);
        const float a =
            (hi[h] == -INFINITY) ? 0.0f : fast::exp2((hi[h] - m) * kLog2E);
        const float b = fast::exp2((score - m) * kLog2E);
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
      device half4 *po4 =
          reinterpret_cast<device half4 *>(partial_output + rec * 256ul);
      po4[lane] = half4(acc0[h] * inv_den);
      po4[32u + lane] = half4(acc1[h] * inv_den);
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

  threadgroup float sg_m[4];
  threadgroup float sg_l[4];
  threadgroup float tg_w[256];
  threadgroup float tg_o[4 * 256]; // 4 KiB

  float local_m = -INFINITY;
  for (uint s = tid; s < splits; s += 128u) {
    const float m_s = partial_max[base_rec + s];
    if (m_s > -INFINITY)
      local_m = max(local_m, m_s);
  }
  const float warp_m = simd_max(local_m);
  if (lane == 0u)
    sg_m[sg] = warp_m;
  threadgroup_barrier(mem_flags::mem_threadgroup);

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

// The source first rounds RMS-normalized Q/K to BF16, then rotates half-split
// pairs.
struct Q4Rope {
  uint qh, kh, d, rot, tokens, qrow, qhead, krow, khead, start;
  float eps, theta, off;
};

struct Q4RopeKv {
  uint qh, kh, d, rot, tokens, qrow, qhead, krow, khead, start;
  float eps, theta, off;
  uint vrow, page_tokens, kv_mode, r_stride;
};

inline void qwen4_qk_rope_impl(device bfloat *q, device bfloat *k,
                               device const bfloat *qw, device const bfloat *kw,
                               device const uchar *yarn_table,
                               constant Q4Rope &p, threadgroup float *partial,
                               threadgroup float &inv,
                               threadgroup bfloat *vals, uint tid, uint lane,
                               uint sg, uint row_idx) {
  uint t = row_idx / (p.qh + p.kh), head = row_idx % (p.qh + p.kh);
  if (t >= p.tokens)
    return;
  device bfloat *v = head < p.qh
                         ? q + ulong(t) * p.qrow + head * p.qhead
                         : k + ulong(t) * p.krow + (head - p.qh) * p.khead;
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
    if (qwen4_yarn_sincos(yarn_table, p.start + t, j, p.rot, p.theta, cs, sn,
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
        if (qwen4_yarn_sincos(UseYarn ? yarn_table : nullptr, p.start + t, j,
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
                                       uint lane) {
  const ulong base = ulong(head) * p.d;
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
      if (qwen4_yarn_sincos(UseYarn ? yarn_table : nullptr, p.start, j,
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
      const uint key = as_type<uint>(precise::divide(sum, div));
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

    const uint rem = remaining;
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

// 1-Dispatch Multi-TG Fused T=1 Indexer (ALL context lengths 2K..128K+):
// - Every TG computes `tg_q[4*128]` locally in 1 KiB TG SRAM (0 DRAM round-trip).
// - TG 0 appends `raw[pos]` & `pooled[last_blk]` and scores `last_blk` (0 race!).
// - All `tgs.x` TGs score `0..last_blk-1` in parallel across all GPU cores.
// - Producer-only atomic fan-in (`done_buf[0]` self-resets to 0) elects the last
//   TG to run 256-thread 4-pass radix top-k select (-24 dispatches & -24 barriers
//   across 12 QSA layers, running concurrently with `linear_attn_qkv`).
template <bool UseYarn>
inline void qwen4_index_t1_multi_fused_impl(
    device const bfloat *qk, device const bfloat *q_weight,
    device const bfloat *k_weight, device bfloat *raw, device bfloat *pooled,
    device atomic_uint *scores_u32, device uint *selected,
    device atomic_uint *done_buf, device const uchar *yarn_table,
    constant QsaParams &p, threadgroup bfloat *tg_q,
    threadgroup atomic_uint (&hist_banks)[4][256], threadgroup uint *tg_scores,
    threadgroup uint (&sg_totals)[2][8], threadgroup uint (&sg_offsets)[2][8],
    threadgroup uint *tg_meta, uint tid, uint lane, uint sg, uint3 g,
    uint3 tgs) {
  if (p.rows == 0u)
    return;
  const uint count = (p.start + 1u) / p.ratio;
  if (count <= p.topk) {
    if (g.x == 0u && sg == 0u) {
      qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p, 0u,
                                   lane);
    }
    return;
  }

  if (sg < 4u) {
    qsa_index_query_head_to_tg<UseYarn>(qk, q_weight, tg_q + sg * 128u,
                                        yarn_table, p, sg, lane);
  }
  if (g.x == 0u && sg == 4u) {
    qsa_append_pool_row<UseYarn>(qk, k_weight, raw, pooled, yarn_table, p, 0u,
                                 lane);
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
                            as_type<uint>(precise::divide(sum, div)),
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
                            as_type<uint>(precise::divide(sum, div)),
                            memory_order_relaxed);
    }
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
      tg_meta[1] = 0u; // prefix
      tg_meta[2] = p.topk; // remaining
      tg_meta[3] = 0u; // total_eq
    } else {
      tg_meta[0] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_meta[0] == 0u)
    return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);

  const uint bank = sg & 3u;
  const bool use_tg_scores = (count <= 2048u);
  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint shift = 24u - pass * 8u;
    const uint prev = tg_meta[1];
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
      for (uint b = tid; b < count; b += 256u) {
        const uint key =
            atomic_load_explicit(&scores_u32[b], memory_order_relaxed);
        if (use_tg_scores) {
          tg_scores[b] = key;
        }
        atomic_fetch_add_explicit(&hist_banks[bank][(key >> 24u) & 255u], 1u,
                                  memory_order_relaxed);
      }
    } else {
      const uint prev_shift = shift + 8u;
      for (uint b = tid; b < count; b += 256u) {
        const uint key =
            use_tg_scores
                ? tg_scores[b]
                : atomic_load_explicit(&scores_u32[b], memory_order_relaxed);
        if ((key >> prev_shift) == prev) {
          atomic_fetch_add_explicit(&hist_banks[0][(key >> shift) & 255u], 1u,
                                    memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

    const uint rem = tg_meta[2];
    const uint incl = sg_offsets[0][sg] + sg_incl;
    const uint excl = incl - c;
    if (excl < rem && rem <= incl) {
      tg_meta[1] = (prev << 8u) | digit;
      tg_meta[2] = rem - excl;
      if (pass == 3u)
        tg_meta[3] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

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
        v0 ? (use_tg_scores
                  ? tg_scores[b0 + 0u]
                  : atomic_load_explicit(&scores_u32[b0 + 0u],
                                         memory_order_relaxed))
           : 0u;
    const uint k1 =
        v1 ? (use_tg_scores
                  ? tg_scores[b0 + 1u]
                  : atomic_load_explicit(&scores_u32[b0 + 1u],
                                         memory_order_relaxed))
           : 0u;
    const uint k2 =
        v2 ? (use_tg_scores
                  ? tg_scores[b0 + 2u]
                  : atomic_load_explicit(&scores_u32[b0 + 2u],
                                         memory_order_relaxed))
           : 0u;
    const uint k3 =
        v3 ? (use_tg_scores
                  ? tg_scores[b0 + 3u]
                  : atomic_load_explicit(&scores_u32[b0 + 3u],
                                         memory_order_relaxed))
           : 0u;
    const bool gt0 = v0 && (k0 > thr_key), eq0 = v0 && (k0 == thr_key);
    const bool gt1 = v1 && (k1 > thr_key), eq1 = v1 && (k1 == thr_key);
    const bool gt2 = v2 && (k2 > thr_key), eq2 = v2 && (k2 == thr_key);
    const bool gt3 = v3 && (k3 > thr_key), eq3 = v3 && (k3 == thr_key);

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
  threadgroup uint tg_scores[2048];
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[4];
  qwen4_index_t1_multi_fused_impl<false>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, selected, done_buf,
      nullptr, p, tg_q, hist_banks, tg_scores, sg_totals, sg_offsets, tg_meta,
      tid, lane, sg, g, tgs);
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
  threadgroup uint tg_scores[2048];
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint tg_meta[4];
  qwen4_index_t1_multi_fused_impl<true>(
      qk, q_weight, k_weight, raw, pooled, scores_u32, selected, done_buf,
      yarn_table, p, tg_q, hist_banks, tg_scores, sg_totals, sg_offsets,
      tg_meta, tid, lane, sg, g, tgs);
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

// Multi-TG fused indexer scoring + producer-only fan-in radix selection (>8K).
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
  device atomic_uint *row_u32 = scores_u32 + ulong(t) * p.max_blocks;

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
                              as_type<uint>(precise::divide(sum, div)),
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
                              as_type<uint>(precise::divide(sum, div)),
                              memory_order_relaxed);
      }
    }
  }

  threadgroup uint tg_is_last[1];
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
      tg_is_last[0] = 1u;
    } else {
      tg_is_last[0] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_is_last[0] == 0u)
    return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);

  threadgroup atomic_uint hist_banks[4][256];
  threadgroup uint tg_scores[2048];
  threadgroup uint sg_totals[2][8];
  threadgroup uint sg_offsets[2][8];
  threadgroup uint prefix, remaining, total_eq;
  if (tid == 0u) {
    prefix = 0u;
    remaining = p.topk;
    total_eq = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint bank = sg & 3u;
  const bool use_tg_scores = (count <= 2048u);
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
      for (uint b = tid; b < count; b += 256u) {
        const uint key = atomic_load_explicit(&row_u32[b], memory_order_relaxed);
        if (use_tg_scores) {
          tg_scores[b] = key;
        }
        atomic_fetch_add_explicit(&hist_banks[bank][(key >> 24u) & 255u], 1u,
                                  memory_order_relaxed);
      }
    } else {
      const uint prev_shift = shift + 8u;
      for (uint b = tid; b < count; b += 256u) {
        const uint key =
            use_tg_scores
                ? tg_scores[b]
                : atomic_load_explicit(&row_u32[b], memory_order_relaxed);
        if ((key >> prev_shift) == prev)
          atomic_fetch_add_explicit(&hist_banks[0][(key >> shift) & 255u], 1u,
                                    memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

    const uint rem = remaining;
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
    const bool v0 = (b0 + 0u < count), v1 = (b0 + 1u < count);
    const bool v2 = (b0 + 2u < count), v3 = (b0 + 3u < count);
    const uint k0 =
        v0 ? (use_tg_scores
                  ? tg_scores[b0 + 0u]
                  : atomic_load_explicit(&row_u32[b0 + 0u],
                                         memory_order_relaxed))
           : 0u;
    const uint k1 =
        v1 ? (use_tg_scores
                  ? tg_scores[b0 + 1u]
                  : atomic_load_explicit(&row_u32[b0 + 1u],
                                         memory_order_relaxed))
           : 0u;
    const uint k2 =
        v2 ? (use_tg_scores
                  ? tg_scores[b0 + 2u]
                  : atomic_load_explicit(&row_u32[b0 + 2u],
                                         memory_order_relaxed))
           : 0u;
    const uint k3 =
        v3 ? (use_tg_scores
                  ? tg_scores[b0 + 3u]
                  : atomic_load_explicit(&row_u32[b0 + 3u],
                                         memory_order_relaxed))
           : 0u;
    const bool gt0 = v0 && (k0 > thr_key), eq0 = v0 && (k0 == thr_key);
    const bool gt1 = v1 && (k1 > thr_key), eq1 = v1 && (k1 == thr_key);
    const bool gt2 = v2 && (k2 > thr_key), eq2 = v2 && (k2 == thr_key);
    const bool gt3 = v3 && (k3 > thr_key), eq3 = v3 && (k3 == thr_key);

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
  const bool fast_1sg = (total_blocks <= 1u);

  if (fast_1sg && sg != 0u)
    return;

  constexpr float kInvSqrt256 = 0.0625f;
  constexpr float kLog2E = 1.4426950408889634f;

  device const bfloat *q_row = q + ulong(t) * p.query_token_stride +
                               ulong(head) * p.query_head_stride;
  device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(q_row);
  const half4 qh0 = half4(float4(q4[lane]) * kInvSqrt256);
  const half4 qh1 = half4(float4(q4[32u + lane]) * kInvSqrt256);

  float4 acc0(0.0f), acc1(0.0f);
  float hi = -INFINITY;
  float den = 0.0f;

  device const uint *sel_row =
      is_sparse ? (selected + ulong(t) * qsa.topk) : nullptr;

  if (sg < total_blocks) {
    if (qsa.ratio == 4u && (p.page_tokens & 3u) == 0u) {
      const uint blocks_per_page = p.page_tokens >> 2u;
      for (uint bi = sg; bi < total_blocks; bi += 8u) {
        const uint blk = is_sparse ? sel_row[bi] : bi;
        const uint lpage = blk / blocks_per_page;
        const uint within0 = (blk - lpage * blocks_per_page) << 2u;
        const uint phys = pages[lpage];

        device const uchar *k_codes = nullptr;
        device const QfAffine4VecMeta *k_meta = nullptr;
        qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                     p.page_tokens, k_codes, k_meta);

        float sc[4];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
          half4 k0, k1;
          qsa_load_vec_hd256<KV_MODE>(k_codes, k_meta, within0 + k,
                                      p.page_tokens, kvh, p.key_value_heads,
                                      lane, k0, k1);
          const half4 dp = fma(qh0, k0, qh1 * k1);
          const float2 dp01 = float2(dp.xy) + float2(dp.zw);
          sc[k] = simd_sum(dp01.x + dp01.y);
        }

        const float bmax = max(max(sc[0], sc[1]), max(sc[2], sc[3]));
        const float m = max(hi, bmax);
        const float a =
            (hi == -INFINITY) ? 0.0f : fast::exp2((hi - m) * kLog2E);
        const float w0 = fast::exp2((sc[0] - m) * kLog2E);
        const float w1 = fast::exp2((sc[1] - m) * kLog2E);
        const float w2 = fast::exp2((sc[2] - m) * kLog2E);
        const float w3 = fast::exp2((sc[3] - m) * kLog2E);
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
          half4 v0_h, v1_h;
          qsa_load_vec_hd256<KV_MODE>(v_codes, v_meta, within0 + k,
                                      p.page_tokens, kvh, p.key_value_heads,
                                      lane, v0_h, v1_h);
          acc0 = fma(float4(ws[k]), float4(v0_h), acc0);
          acc1 = fma(float4(ws[k]), float4(v1_h), acc1);
        }
      }
    } else {
      for (uint bi = sg; bi < total_blocks; bi += 8u) {
        const uint blk = is_sparse ? sel_row[bi] : bi;
        const uint tok_base = blk * qsa.ratio;
        for (uint k = 0u; k < qsa.ratio; ++k) {
          const uint at = tok_base + k;
          const uint lpage = at / p.page_tokens;
          const uint within = at - lpage * p.page_tokens;
          const uint phys = pages[lpage];
          device const uchar *k_codes = nullptr, *v_codes = nullptr;
          device const QfAffine4VecMeta *k_meta = nullptr, *v_meta = nullptr;
          qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                       p.page_tokens, k_codes, k_meta);
          qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                       p.page_tokens, v_codes, v_meta);
          half4 k0, k1, v0, v1;
          qsa_load_vec_hd256<KV_MODE>(k_codes, k_meta, within, p.page_tokens,
                                      kvh, p.key_value_heads, lane, k0, k1);
          qsa_load_vec_hd256<KV_MODE>(v_codes, v_meta, within, p.page_tokens,
                                      kvh, p.key_value_heads, lane, v0, v1);
          const half4 dp = fma(qh0, k0, qh1 * k1);
          const float2 dp01 = float2(dp.xy) + float2(dp.zw);
          const float score = simd_sum(dp01.x + dp01.y);
          const float m = max(hi, score);
          const float a =
              (hi == -INFINITY) ? 0.0f : fast::exp2((hi - m) * kLog2E);
          const float b = fast::exp2((score - m) * kLog2E);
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
      device const uchar *k_codes = nullptr, *v_codes = nullptr;
      device const QfAffine4VecMeta *k_meta = nullptr, *v_meta = nullptr;
      qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, k_codes, k_meta);
      qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, v_codes, v_meta);
      half4 k0, k1, v0, v1;
      qsa_load_vec_hd256<KV_MODE>(k_codes, k_meta, within, p.page_tokens, kvh,
                                  p.key_value_heads, lane, k0, k1);
      qsa_load_vec_hd256<KV_MODE>(v_codes, v_meta, within, p.page_tokens, kvh,
                                  p.key_value_heads, lane, v0, v1);
      const half4 dp = fma(qh0, k0, qh1 * k1);
      const float2 dp01 = float2(dp.xy) + float2(dp.zw);
      const float score = simd_sum(dp01.x + dp01.y);
      const float m = max(hi, score);
      const float a =
          (hi == -INFINITY) ? 0.0f : fast::exp2((hi - m) * kLog2E);
      const float b = fast::exp2((score - m) * kLog2E);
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
    const float w =
        (ms > -INFINITY) ? (sg_l[s] * fast::exp2((ms - global_m) * kLog2E))
                         : 0.0f;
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
  constexpr float kLog2E = 1.4426950408889634f;

  half4 qh0[3], qh1[3];
  float4 acc0[3], acc1[3];
  float hi[3], den[3];
  for (uint h = 0u; h < 3u; ++h) {
    if (h < active_h) {
      device const bfloat *q_row = q + ulong(t) * p.query_token_stride +
                                   ulong(head0 + h) * p.query_head_stride;
      device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(q_row);
      qh0[h] = half4(float4(q4[lane]) * kInvSqrt256);
      qh1[h] = half4(float4(q4[32u + lane]) * kInvSqrt256);
    } else {
      qh0[h] = half4(0.0h);
      qh1[h] = half4(0.0h);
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

      device const uchar *k_codes = nullptr;
      device const QfAffine4VecMeta *k_meta = nullptr;
      qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, k_codes, k_meta);

      float sc[3][4];
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        half4 k0, k1;
        qsa_load_vec_hd256<KV_MODE>(k_codes, k_meta, within0 + k, p.page_tokens,
                                    kvh, p.key_value_heads, lane, k0, k1);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 3u; ++h) {
          const half4 dp = fma(qh0[h], k0, qh1[h] * k1);
          const float2 dp01 = float2(dp.xy) + float2(dp.zw);
          sc[h][k] = simd_sum(dp01.x + dp01.y);
        }
      }

      float w[3][4];
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 3u; ++h) {
        const float bmax =
            max(max(sc[h][0], sc[h][1]), max(sc[h][2], sc[h][3]));
        const float m = max(hi[h], bmax);
        const float a =
            (hi[h] == -INFINITY) ? 0.0f : fast::exp2((hi[h] - m) * kLog2E);
        const float w0 = fast::exp2((sc[h][0] - m) * kLog2E);
        const float w1 = fast::exp2((sc[h][1] - m) * kLog2E);
        const float w2 = fast::exp2((sc[h][2] - m) * kLog2E);
        const float w3 = fast::exp2((sc[h][3] - m) * kLog2E);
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
        half4 v0_h, v1_h;
        qsa_load_vec_hd256<KV_MODE>(v_codes, v_meta, within0 + k, p.page_tokens,
                                    kvh, p.key_value_heads, lane, v0_h, v1_h);
        const float4 v0 = float4(v0_h);
        const float4 v1 = float4(v1_h);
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
        device const uchar *k_codes = nullptr, *v_codes = nullptr;
        device const QfAffine4VecMeta *k_meta = nullptr, *v_meta = nullptr;
        qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                     p.page_tokens, k_codes, k_meta);
        qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                     p.page_tokens, v_codes, v_meta);
        half4 k0, k1, v0, v1;
        qsa_load_vec_hd256<KV_MODE>(k_codes, k_meta, within, p.page_tokens, kvh,
                                    p.key_value_heads, lane, k0, k1);
        qsa_load_vec_hd256<KV_MODE>(v_codes, v_meta, within, p.page_tokens, kvh,
                                    p.key_value_heads, lane, v0, v1);
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 3u; ++h) {
          const half4 dp = fma(qh0[h], k0, qh1[h] * k1);
          const float2 dp01 = float2(dp.xy) + float2(dp.zw);
          const float score = simd_sum(dp01.x + dp01.y);
          const float m = max(hi[h], score);
          const float a =
              (hi[h] == -INFINITY) ? 0.0f : fast::exp2((hi[h] - m) * kLog2E);
          const float b = fast::exp2((score - m) * kLog2E);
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
      device const uchar *k_codes = nullptr, *v_codes = nullptr;
      device const QfAffine4VecMeta *k_meta = nullptr, *v_meta = nullptr;
      qsa_page_ptrs_hd256<KV_MODE>(kc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, k_codes, k_meta);
      qsa_page_ptrs_hd256<KV_MODE>(vc, phys, kvh, p.key_value_heads,
                                   p.page_tokens, v_codes, v_meta);
      half4 k0, k1, v0, v1;
      qsa_load_vec_hd256<KV_MODE>(k_codes, k_meta, within, p.page_tokens, kvh,
                                  p.key_value_heads, lane, k0, k1);
      qsa_load_vec_hd256<KV_MODE>(v_codes, v_meta, within, p.page_tokens, kvh,
                                  p.key_value_heads, lane, v0, v1);
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 3u; ++h) {
        const half4 dp = fma(qh0[h], k0, qh1[h] * k1);
        const float2 dp01 = float2(dp.xy) + float2(dp.zw);
        const float score = simd_sum(dp01.x + dp01.y);
        const float m = max(hi[h], score);
        const float a =
            (hi[h] == -INFINITY) ? 0.0f : fast::exp2((hi[h] - m) * kLog2E);
        const float b = fast::exp2((score - m) * kLog2E);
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
    const half4 o0 = half4(acc0[h] * inv_den);
    const half4 o1 = half4(acc1[h] * inv_den);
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
    const float w0 =
        (m0 > -INFINITY) ? (l0 * fast::exp2((m0 - global_m) * kLog2E)) : 0.0f;
    const float w1 =
        (m1 > -INFINITY) ? (l1 * fast::exp2((m1 - global_m) * kLog2E)) : 0.0f;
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
