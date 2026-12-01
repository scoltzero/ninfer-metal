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

kernel void qwen4_index_scores(device const bfloat *query,
                               device const bfloat *pooled,
                               device float *scores, constant QsaParams &p,
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint3 tg_size [[threads_per_threadgroup]],
                               uint3 g [[threadgroup_position_in_grid]]) {
  uint t = g.y, count = (p.start + t + 1) / p.ratio;
  if (t >= p.rows || count <= p.topk)
    return;
  const uint tid = sg * 32u + lane;
  const uint q_elems = p.nh * p.d;
  const uint num_sg = max(1u, tg_size.x >> 5u);
  const float div = precise::sqrt(float(p.d));
  threadgroup bfloat q_sh[2048];
  if (q_elems <= 2048u) {
    device const bfloat *q_row = query + ulong(t) * q_elems;
    for (uint i = tid; i < q_elems; i += tg_size.x)
      q_sh[i] = q_row[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = sg; b < count; b += num_sg) {
      float sum = 0;
      for (uint h = 0; h < p.nh; ++h) {
        float dot = 0;
        for (uint j = lane; j < p.d; j += 32)
          dot = fma(float(q_sh[h * p.d + j]),
                    float(pooled[ulong(b) * p.d + j]), dot);
        sum += max(simd_sum(dot), 0.f);
      }
      if (lane == 0)
        scores[ulong(t) * p.max_blocks + b] = precise::divide(sum, div);
    }
    return;
  }
  for (uint b = sg; b < count; b += num_sg) {
    float sum = 0;
    for (uint h = 0; h < p.nh; ++h) {
      float dot = 0;
      for (uint j = lane; j < p.d; j += 32)
        dot = fma(float(query[(ulong(t) * p.nh + h) * p.d + j]),
                  float(pooled[ulong(b) * p.d + j]), dot);
      sum += max(simd_sum(dot), 0.f);
    }
    if (lane == 0)
      scores[ulong(t) * p.max_blocks + b] = precise::divide(sum, div);
  }
}

// Four most-significant-byte passes on the nonnegative score, then a stable
// descending block-ID tie break matching the reference radix partition.
kernel void qwen4_index_select(device const float *scores,
                               device uint *selected, constant QsaParams &p,
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 g [[threadgroup_position_in_grid]]) {
  uint t = g.y, count = (p.start + t + 1) / p.ratio;
  if (t >= p.rows || count <= p.topk)
    return;
  threadgroup atomic_uint hist[256];
  threadgroup uint prefix, remaining;
  if (tid == 0) {
    prefix = 0;
    remaining = p.topk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const float *row = scores + ulong(t) * p.max_blocks;
  for (uint pass = 0; pass < 4; ++pass) {
    uint shift = 24 - pass * 8, prev = prefix;
    atomic_store_explicit(hist + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < count; b += 256) {
      uint key = as_type<uint>(row[b]);
      if (pass == 0 || (key >> (shift + 8)) == prev)
        atomic_fetch_add_explicit(hist + ((key >> shift) & 255), 1u,
                                  memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      for (int digit = 255; digit >= 0; --digit) {
        uint n = atomic_load_explicit(hist + digit, memory_order_relaxed);
        if (remaining <= n) {
          prefix = (prev << 8) | uint(digit);
          break;
        }
        remaining -= n;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    uint i = p.topk;
    for (uint b = count; b-- > 0;) {
      uint key = as_type<uint>(row[b]);
      if (key > prefix || (key == prefix && remaining)) {
        if (key == prefix)
          --remaining;
        selected[ulong(t) * p.topk + --i] = b;
      }
    }
  }
}

inline float qsa_kv(device const uchar *cache, uint page, uint within,
                    uint head, uint d, constant QfPagedAttentionParams &p,
                    bool affine) {
  if (!affine)
    return float(reinterpret_cast<device const bfloat *>(
        cache)[((ulong(page) * p.page_tokens + within) * p.key_value_heads +
                head) *
                   p.head_dim +
               d]);
  uint gs = min(128u, p.head_dim), group = d / gs, within_group = d % gs;
  ulong codes = ulong(p.page_tokens) * p.head_dim / 2,
        head_bytes = codes + p.page_tokens * 16ul + 32ul;
  device const uchar *base =
      cache + (ulong(page) * p.key_value_heads + head) * head_bytes;
  auto meta =
      reinterpret_cast<device const QfAffine4VecMeta *>(base + codes)[within];
  uint nib = (uint(base[(ulong(group) * p.page_tokens + within) * (gs / 2) +
                        within_group / 2]) >>
              ((within_group & 1) * 4)) &
             15;
  return fma(float(meta.scale[group]), float(nib), float(meta.zero[group]));
}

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

// The source first rounds RMS-normalized Q/K to BF16, then rotates half-split
// pairs.
struct Q4Rope {
  uint qh, kh, d, rot, tokens, qrow, qhead, krow, khead, start;
  float eps, theta, off;
};
inline void qwen4_qk_rope_impl(device bfloat *q, device bfloat *k,
                               device const bfloat *qw, device const bfloat *kw,
                               device const uchar *yarn_table,
                               constant Q4Rope &p,
                               threadgroup float *partial,
                               threadgroup float &inv,
                               threadgroup bfloat *vals,
                               uint tid, uint lane, uint sg, uint row_idx) {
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
