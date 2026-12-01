// Included by qwen_forward.metal so packaged runtimes use the same kernel
// library.
struct HcParams {
  uint rows, h, streams;
  float eps;
};

kernel void qwen4_tile(device const bfloat *x, device bfloat *y,
                       constant HcParams &p,
                       uint i [[thread_position_in_grid]]) {
  const uint w = p.h * p.streams;
  if (i < p.rows * w)
    y[i] = x[(i / w) * p.h + i % p.h];
}

kernel void qwen4_group_norm(device const bfloat *x,
                             device const bfloat *weight, device bfloat *y,
                             constant HcParams &p,
                             uint lane [[thread_index_in_simdgroup]],
                             uint3 g [[threadgroup_position_in_grid]]) {
  if (g.y >= p.rows * p.streams)
    return;
  const uint base = g.y * p.h, wb = (g.y % p.streams) * p.h;
  float ss = 0;
  for (uint j = lane; j < p.h; j += 32) {
    float v = float(x[base + j]);
    ss = fma(v, v, ss);
  }
  const float inv = precise::rsqrt(simd_sum(ss) / float(p.h) + p.eps);
  for (uint j = lane; j < p.h; j += 32) {
#pragma clang fp contract(off)
    const float scale = 1.f + float(weight[wb + j]);
    y[base + j] = bfloat(scale * (float(x[base + j]) * inv));
  }
}

kernel void qwen4_mix_activation(device bfloat *down, constant HcParams &p,
                                 uint i [[thread_position_in_grid]]) {
  if (i < p.rows * p.h) {
    float v = float(bfloat(float(down[i]) / float(p.streams)));
    down[i] = bfloat(v / (1.f + exp(-v)));
  }
}

kernel void qwen4_mix(device const bfloat *up, device const bfloat *normed,
                      device bfloat *out, constant HcParams &p,
                      uint i [[thread_position_in_grid]]) {
  if (i >= p.rows * p.h)
    return;
  uint base = (i / p.h) * p.streams * p.h + i % p.h;
  float sum = 0;
  for (uint s = 0; s < p.streams; ++s) {
    uint j = base + s * p.h;
    bfloat gate = bfloat(1.f / (1.f + exp(-float(up[j]))));
    sum += float(bfloat(float(gate) * float(normed[j])));
  }
  out[i] = bfloat(sum / float(p.streams));
}

kernel void qwen4_inject(device bfloat *hidden, device const bfloat *branch,
                         device const bfloat *raw_gate, constant HcParams &p,
                         uint i [[thread_position_in_grid]]) {
  if (i >= p.rows * p.h * p.streams)
    return;
  uint t = i / (p.h * p.streams);
  float g = float(raw_gate[i / p.h]);
  hidden[i] = bfloat(float(hidden[i]) +
                     float(bfloat(g * float(branch[t * p.h + i % p.h]))));
}

struct PleLookupParams {
  uint rows, heads, width, bits;
  ulong begin, end;
  float weight_scale;
  uint staged;
};
kernel void qwen4_ple_lookup(device const ulong *rows, device const uchar *code,
                             device const bfloat *scales,
                             device const bfloat *biases, device bfloat *out,
                             constant PleLookupParams &p,
                             uint i [[thread_position_in_grid]]) {
  uint r = i / p.width;
  if (r >= p.rows * p.heads)
    return;
  ulong idx = p.staged ? r : rows[r];
  if (idx < p.begin || idx >= p.end)
    return;
  ulong col = i % p.width, j = (idx - p.begin) * p.width + col;
  uint c = p.bits == 4 ? ((code[j / 2] >> ((col & 1) * 4)) & 15) : code[j];
  bfloat val = bfloat(float(c) * float(scales[j / 32]) + float(biases[j / 32]));
  out[i] = bfloat(float(val) * p.weight_scale);
}

kernel void qwen4_ple_gate(device const bfloat *keys,
                           device const bfloat *queries,
                           device const bfloat *values, device bfloat *gated,
                           constant HcParams &p,
                           uint lane [[thread_index_in_simdgroup]],
                           uint3 g [[threadgroup_position_in_grid]]) {
  if (g.y >= p.rows * p.streams)
    return;
  uint base = g.y * p.h, t = g.y / p.streams;
  float sum = 0;
  for (uint j = lane; j < p.h; j += 32)
    sum += float(bfloat(float(keys[base + j]) * float(queries[base + j])));
  float dot = float(bfloat(float(bfloat(simd_sum(sum))) / sqrt(float(p.h))));
  float root = copysign(sqrt(max(abs(dot), 1.e-6f)), dot);
  float gate =
      float(bfloat(1.f / (1.f + exp(-float(bfloat(dot == 0.f ? 0.f : root))))));
  for (uint j = lane; j < p.h; j += 32)
    gated[base + j] = bfloat(gate * float(values[t * p.h + j]));
}

struct PleConvParams {
  uint rows, start, width, taps, dilation, ring;
};
kernel void qwen4_ple_conv(device const bfloat *x, device const bfloat *w,
                           device const bfloat *gated, device bfloat *history,
                           device bfloat *hidden, constant PleConvParams &p,
                           uint c [[thread_position_in_grid]]) {
  if (c >= p.width)
    return;
  for (uint t = 0; t < p.rows; ++t) {
    uint pos = p.start + t, i = t * p.width + c;
    float sum = 0;
    for (uint k = 0; k < p.taps; ++k) {
      uint lag = (p.taps - k - 1) * p.dilation;
      float val =
          lag == 0 ? float(x[i])
                   : (pos >= lag
                          ? float(history[((pos - lag) % p.ring) * p.width + c])
                          : 0.f);
      sum = fma(val, float(w[c * p.taps + k]), sum);
    }
    history[(pos % p.ring) * p.width + c] = x[i];
    float conv = float(bfloat(sum));
    float act = float(bfloat(conv / (1.f + exp(-conv))));
    hidden[i] = bfloat(float(hidden[i]) + float(bfloat(float(gated[i]) + act)));
  }
}

// MTP carries the pre-mixer residual streams between chained draft steps.
struct Q4Stem {
  uint width, rows, mode, streams, base;
};
kernel void qwen4_stem_select(device const bfloat *trunk,
                              device const bfloat *pending,
                              device const bfloat *chain, device bfloat *out,
                              constant Q4Stem &p,
                              uint i [[thread_position_in_grid]]) {
  uint t = i / p.width, j = i % p.width;
  if (t >= p.rows)
    return;
  if (p.mode == 2)
    out[i] = chain[j];
  else if (p.mode == 1 && !t)
    out[i] = pending[j];
  else
    out[i] = trunk[(ulong(p.base) + t - (p.mode == 1)) * p.width + j];
}
struct Q4Stream {
  uint rows, h, streams, stream;
};
kernel void qwen4_stream_get(device const bfloat *all, device bfloat *dest,
                             constant Q4Stream &p,
                             uint i [[thread_position_in_grid]]) {
  if (i < p.rows * p.h)
    dest[i] = all[((i / p.h) * p.streams + p.stream) * p.h + i % p.h];
}
kernel void qwen4_stream_put(device const bfloat *proj,
                             device const bfloat *emb, device bfloat *all,
                             constant Q4Stream &p,
                             uint i [[thread_position_in_grid]]) {
  if (i < p.rows * p.h)
    all[((i / p.h) * p.streams + p.stream) * p.h + i % p.h] =
        bfloat(float(proj[i]) + float(emb[i]));
}

kernel void qwen4_commit_tokens(device const uint *tokens, device uint *history,
                                constant uint2 &p,
                                uint i [[thread_position_in_grid]]) {
  if (i < p.x)
    history[p.y + i] = tokens[i];
}
struct PleHashParams {
  uint rows, start, n, heads, eos;
};
kernel void qwen4_hash(device const uint *history, device const long *mul,
                       device const long *offsets, device const long *sizes,
                       device ulong *indices, constant PleHashParams &p,
                       uint i [[thread_position_in_grid]]) {
  uint heads = (p.n - 1) * p.heads, t = i / heads, head = i % heads;
  if (t >= p.rows)
    return;
  uint pos = p.start + t, order = head / p.heads + 2;
  ulong hash = ulong(history[pos]) * ulong(mul[0]);
  bool at_eos = false;
  for (uint lag = 1; lag < order; ++lag) {
    uint tok = pos >= lag && !at_eos ? history[pos - lag] : p.eos;
    at_eos |= tok == p.eos;
    hash ^= ulong(tok) * ulong(mul[lag]);
  }
  long r = as_type<long>(hash) % sizes[head];
  indices[i] = ulong(offsets[head] + (r < 0 ? r + sizes[head] : r));
}

kernel void qwen4_write_group_norm(device bfloat *x,
                                   device const bfloat *branch,
                                   device const bfloat *inject,
                                   device const bfloat *weight,
                                   device bfloat *y, constant HcParams &p,
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint3 g [[threadgroup_position_in_grid]]) {
  if (g.y >= p.rows * p.streams)
    return;
  uint base = g.y * p.h, t = g.y / p.streams, wb = (g.y % p.streams) * p.h;
  float gate = float(inject[g.y]);
  float ss = 0;
  for (uint j = lane; j < p.h; j += 32) {
    bfloat v = bfloat(float(x[base + j]) +
                      float(bfloat(gate * float(branch[t * p.h + j]))));
    x[base + j] = v;
    ss = fma(float(v), float(v), ss);
  }
  float inv = precise::rsqrt(simd_sum(ss) / float(p.h) + p.eps);
  for (uint j = lane; j < p.h; j += 32) {
#pragma clang fp contract(off)
    const float scale = 1.f + float(weight[wb + j]);
    y[base + j] = bfloat(scale * (float(x[base + j]) * inv));
  }
}

// MLX ranks the BF16 probabilities. Ranking logits directly changes the
// boundary expert when distinct logits map to the same rounded probability.
template <typename Row>
inline void qwen4_route_row(Row row, device uint *ids, device bfloat *weights,
                            constant ForwardRouterParams &p, uint lane,
                            uint output_base) {
  float values[16], hi = -INFINITY, total = 0;
  uint packed[16];
  for (uint j = 0; j < 16; ++j) {
    uint id = j * 32 + lane;
    values[j] = id < p.num_experts ? float(row[id]) : -INFINITY;
    hi = max(hi, values[j]);
  }
  hi = simd_max(hi);
  for (uint j = 0; j < 16; ++j) {
    values[j] = exp(values[j] - hi);
    total += values[j];
  }
  total = simd_sum(total);
  for (uint j = 0; j < 16; ++j) {
    uint id = j * 32 + lane;
    uint bf = as_type<ushort>(bfloat(values[j] / total));
    packed[j] = id < p.num_experts ? (bf << 16) | (id + 1u) : 0;
  }
  float selected[16], den = 0.f;
  uint expert[16];
  for (uint k = 0; k < p.top_k; ++k) {
    uint win = 0;
    for (uint j = 0; j < 16; ++j)
      win = max(win, packed[j]);
    win = simd_max(win);
    uint id = (win & 65535u) - 1u;
    if ((id & 31u) == lane)
      packed[id >> 5] = 0;
    expert[k] = id;
    selected[k] = float(as_type<bfloat>(ushort(win >> 16)));
    den += selected[k];
  }
  if (lane == 0)
    for (uint k = 0; k < p.top_k; ++k) {
      uint dest = output_base + p.top_k - 1 - k;
      ids[dest] = expert[k];
      weights[dest] = bfloat(p.norm_topk_prob ? selected[k] / float(bfloat(den))
                                              : selected[k]);
    }
}
kernel void qwen4_router(device const bfloat *logits, device uint *ids,
                         device bfloat *weights,
                         constant ForwardRouterParams &p,
                         uint lane [[thread_index_in_simdgroup]],
                         uint3 g [[threadgroup_position_in_grid]]) {
  if (g.y < p.rows)
    qwen4_route_row(logits + ulong(g.y) * p.num_experts, ids, weights, p, lane,
                    g.y * p.top_k);
}

kernel void qwen4_injection_weights(device bfloat *gate, constant uint2 &p,
                                    uint i [[thread_position_in_grid]]) {
  if (i < p.x * p.y) {
    const float v = float(bfloat(float(gate[i]) / float(p.y)));
    gate[i] = bfloat(2.f * float(bfloat(1.f / (1.f + exp(-v)))));
  }
}

kernel void qwen4_weight_experts(device bfloat *experts,
                                 device const bfloat *scores, constant uint4 &p,
                                 uint i [[thread_position_in_grid]]) {
  if (i < ulong(p.x) * p.y * p.z)
    experts[i] = bfloat(float(experts[i]) * float(scores[i / p.z]));
}

kernel void qwen4_shared_combine(device const bfloat *experts,
                                 device const bfloat *shared_y,
                                 device const bfloat *shared_gate,
                                 device bfloat *out, constant uint4 &p,
                                 uint i [[thread_position_in_grid]]) {
  if (i >= p.x * p.z)
    return;
  uint t = i / p.z, j = i % p.z;
  float sum = 0;
  for (uint k = 0; k < p.y; ++k)
    sum += float(experts[(ulong(t) * p.y + k) * p.z + j]);
  bfloat g = bfloat(1.f / (1.f + exp(-float(shared_gate[t]))));
  out[i] =
      bfloat(float(bfloat(sum)) + float(bfloat(float(g) * float(shared_y[i]))));
}
