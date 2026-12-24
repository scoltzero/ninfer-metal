// Included by qwen_forward.metal so packaged runtimes use the same kernel
// library.
struct HcParams {
  uint rows, h, streams;
  float eps;
};

struct HcInjectOutParams {
  uint rows, h, streams, inj_off;
};

kernel void qwen4_tile(device const bfloat *x, device bfloat *y,
                       constant HcParams &p,
                       uint i [[thread_position_in_grid]]) {
  const uint w = p.h * p.streams;
  if (i < p.rows * w)
    y[i] = x[(i / w) * p.h + i % p.h];
}

kernel void qwen4_copy_bf16(device const bfloat *src, device bfloat *dst,
                            constant uint2 &p,
                            uint i [[thread_position_in_grid]]) {
  const uint count = p.x * p.y;
  if (i < count)
    dst[i] = src[i];
}

// Supports both legacy 1-SG (tg.x == 32, e.g. MTP) and wide multi-SG
// (tg.x == 256, 8 SGs) dispatches with vectorized bfloat4 loads/stores.
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_group_norm(device const bfloat *x,
                             device const bfloat *weight, device bfloat *y,
                             constant HcParams &p,
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sgi [[simdgroup_index_in_threadgroup]],
                             uint num_sg [[simdgroups_per_threadgroup]],
                             uint3 tg_size [[threads_per_threadgroup]],
                             uint3 g [[threadgroup_position_in_grid]]) {
  if (g.y >= p.rows * p.streams)
    return;
  const uint base = g.y * p.h, wb = (g.y % p.streams) * p.h;
  const uint step = tg_size.x;
  float ss = 0.0f;
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    const device bfloat4 *x4 = reinterpret_cast<const device bfloat4 *>(x + base);
    for (uint j = tid; j < h4; j += step) {
      const float4 v = float4(x4[j]);
      ss = fma(v.x, v.x, ss);
      ss = fma(v.y, v.y, ss);
      ss = fma(v.z, v.z, ss);
      ss = fma(v.w, v.w, ss);
    }
  } else {
    for (uint j = tid; j < p.h; j += step) {
      const float v = float(x[base + j]);
      ss = fma(v, v, ss);
    }
  }
  ss = simd_sum(ss);
  threadgroup float sg_ss[8];
  if (num_sg > 1u) {
    if (lane == 0u)
      sg_ss[sgi] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint k = 0u; k < num_sg; ++k)
      ss += sg_ss[k];
  }
  const float inv = precise::rsqrt(ss / float(p.h) + p.eps);
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    const device bfloat4 *x4 = reinterpret_cast<const device bfloat4 *>(x + base);
    const device bfloat4 *w4 =
        reinterpret_cast<const device bfloat4 *>(weight + wb);
    device bfloat4 *y4 = reinterpret_cast<device bfloat4 *>(y + base);
    for (uint j = tid; j < h4; j += step) {
#pragma clang fp contract(off)
      const float4 scale = 1.f + float4(w4[j]);
      y4[j] = bfloat4(scale * (float4(x4[j]) * inv));
    }
  } else {
    for (uint j = tid; j < p.h; j += step) {
#pragma clang fp contract(off)
      const float scale = 1.f + float(weight[wb + j]);
      y[base + j] = bfloat(scale * (float(x[base + j]) * inv));
    }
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

kernel void qwen4_inject_out(device const bfloat *src,
                             device const bfloat *branch,
                             device const bfloat *raw_gate, device bfloat *dst,
                             constant HcInjectOutParams &p,
                             uint i [[thread_position_in_grid]]) {
  if (i >= p.rows * p.h * p.streams)
    return;
  uint t = i / (p.h * p.streams);
  float g = float(raw_gate[p.inj_off + i / p.h]);
  dst[i] = bfloat(float(src[i]) +
                  float(bfloat(g * float(branch[t * p.h + i % p.h]))));
}

// Single-row last-token HC injection for Layer L-1 M=1 tail pruning (0 B SRAM, 0 B spill).
// Bit-exact (0-ULP) with qwen4_inject_out followed by omlx_m5_forward_last_row:
// reads row r = p.rows - 1 from src [rows, streams, h], branch [rows, h], and
// raw_gate[p.inj_off + r * streams + s], writing row 0 into non-aliasing dst [streams, h].
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_inject_last_row(device const bfloat *src,
                                  device const bfloat *branch,
                                  device const bfloat *raw_gate,
                                  device bfloat *dst,
                                  constant HcInjectOutParams &p,
                                  uint i [[thread_position_in_grid]]) {
  const uint w = p.h * p.streams;
  if (i >= w || p.rows == 0u)
    return;
  const uint r = p.rows - 1u;
  const uint s = i / p.h;
  const uint c = i % p.h;
  const float g = float(raw_gate[p.inj_off + r * p.streams + s]);
  dst[i] = bfloat(float(src[r * w + i]) +
                  float(bfloat(g * float(branch[r * p.h + c]))));
}

// DFlash2 auxiliary feature capture for completed 0-based Qwen4 hyper-connection
// layers (`hidden_states.unflatten(-1, (hc_count, hidden_size)).mean(dim=-2)`):
// averages `hc_hidden` [tokens, streams, hidden] over `streams` in FP32 and
// writes into `features` [tokens, taps, hidden] slice `tap` (0 B SRAM, 0 B spill).
// Dual-model Qwen4 HC geometry coverage:
// - Qwen4-35B-A3B:      h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256, 256x8 MoE, 30L GDN + 10L QSA -> [T, 4, 2048] -> [T, 2048]
// - Qwen3.8-Flash-Next: h=2560, f=640, shared_f=640, hc_count=4, hc_lowrank=320, 512x10 MoE, 36L GDN + 12L QSA -> [T, 4, 2560] -> [T, 2560] (5 taps = 12800)
struct HcCaptureMeanParams {
  uint tokens;
  uint hidden;
  uint streams;
  uint taps;
  uint tap;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_capture_hc_stream_mean(
    device const bfloat *hc_hidden [[buffer(0)]],
    device bfloat *features [[buffer(1)]],
    constant HcCaptureMeanParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  const ulong total = ulong(p.tokens) * p.hidden;
  if (ulong(i) >= total || p.streams == 0u)
    return;
  const uint row = i / p.hidden;
  const uint col = i % p.hidden;
  const ulong base = ulong(row) * p.streams * p.hidden + col;
  float mean = 0.0f;
  if (p.streams == 4u) {
#pragma clang fp contract(off)
    const float s0 = float(hc_hidden[base]);
    const float s1 = float(hc_hidden[base + ulong(p.hidden)]);
    const float s2 = float(hc_hidden[base + 2ul * ulong(p.hidden)]);
    const float s3 = float(hc_hidden[base + 3ul * ulong(p.hidden)]);
    mean = (((s0 + s1) + s2) + s3) * 0.25f;
  } else {
    float sum = 0.0f;
    for (uint s = 0u; s < p.streams; ++s) {
      sum += float(hc_hidden[base + ulong(s) * p.hidden]);
    }
    mean = sum / float(p.streams);
  }
  features[(ulong(row) * p.taps + p.tap) * p.hidden + col] = bfloat(mean);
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

// Single-dispatch resident PLE hash + multi-shard lookup.
// Explicitly binds up to 20 materialized weight segment buffers (<= 40 GiB at
// 2 GiB/segment) so Metal 4 MTLResidencySet and Classic ICB useResource retain
// 100% of shard backing buffers with zero raw-gpuAddress hazards.
struct PleShardDesc {
  ulong first_row;
  ulong end_row;
  ulong code_offset;
  ulong scale_offset;
  ulong bias_offset;
  uint code_seg;
  uint scale_seg;
  uint bias_seg;
  uint pad;
};

struct PleResidentLookupParams {
  uint rows;
  uint start;
  uint n;
  uint heads_per_ngram;
  uint eos;
  uint heads;
  uint width;
  uint bits;
  uint num_shards;
  uint groups_per_head;
  ulong batch_first;
  ulong batch_end;
  float weight_scale;
  uint pad;
};

inline const device uchar *ple_select_seg(
    uint idx, const device uchar *s0, const device uchar *s1,
    const device uchar *s2, const device uchar *s3, const device uchar *s4,
    const device uchar *s5, const device uchar *s6, const device uchar *s7,
    const device uchar *s8, const device uchar *s9, const device uchar *s10,
    const device uchar *s11, const device uchar *s12, const device uchar *s13,
    const device uchar *s14, const device uchar *s15, const device uchar *s16,
    const device uchar *s17, const device uchar *s18, const device uchar *s19) {
  switch (idx) {
  case 0u: return s0;
  case 1u: return s1;
  case 2u: return s2;
  case 3u: return s3;
  case 4u: return s4;
  case 5u: return s5;
  case 6u: return s6;
  case 7u: return s7;
  case 8u: return s8;
  case 9u: return s9;
  case 10u: return s10;
  case 11u: return s11;
  case 12u: return s12;
  case 13u: return s13;
  case 14u: return s14;
  case 15u: return s15;
  case 16u: return s16;
  case 17u: return s17;
  case 18u: return s18;
  default: return s19;
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_ple_hash_lookup_resident(
    device const uint *history [[buffer(0)]],
    device const long *mul [[buffer(1)]],
    device const long *offsets [[buffer(2)]],
    device const long *sizes [[buffer(3)]],
    device const PleShardDesc *shards [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    device const uchar *seg0 [[buffer(6)]],
    device const uchar *seg1 [[buffer(7)]],
    device const uchar *seg2 [[buffer(8)]],
    device const uchar *seg3 [[buffer(9)]],
    device const uchar *seg4 [[buffer(10)]],
    device const uchar *seg5 [[buffer(11)]],
    device const uchar *seg6 [[buffer(12)]],
    device const uchar *seg7 [[buffer(13)]],
    device const uchar *seg8 [[buffer(14)]],
    device const uchar *seg9 [[buffer(15)]],
    device const uchar *seg10 [[buffer(16)]],
    device const uchar *seg11 [[buffer(17)]],
    device const uchar *seg12 [[buffer(18)]],
    device const uchar *seg13 [[buffer(19)]],
    device const uchar *seg14 [[buffer(20)]],
    device const uchar *seg15 [[buffer(21)]],
    device const uchar *seg16 [[buffer(22)]],
    device const uchar *seg17 [[buffer(23)]],
    device const uchar *seg18 [[buffer(24)]],
    device const uchar *seg19 [[buffer(25)]],
    constant PleResidentLookupParams &p [[buffer(26)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint total_groups = p.rows * p.heads * p.groups_per_head;
  if (g.y >= total_groups)
    return;
  const uint g_in_head = g.y % p.groups_per_head;
  const uint th = g.y / p.groups_per_head;
  const uint tok = th / p.heads;
  const uint head = th % p.heads;
  const uint col = g_in_head * 32u + lane;
  if (col >= p.width)
    return;

  const uint pos = p.start + tok;
  const uint order = head / p.heads_per_ngram + 2u;
  ulong hash = ulong(history[pos]) * ulong(mul[0]);
  bool at_eos = false;
  for (uint lag = 1u; lag < order; ++lag) {
    const uint tk = pos >= lag && !at_eos ? history[pos - lag] : p.eos;
    at_eos |= (tk == p.eos);
    hash ^= ulong(tk) * ulong(mul[lag]);
  }
  const long rem = as_type<long>(hash) % sizes[head];
  const ulong idx = ulong(offsets[head] + (rem < 0 ? rem + sizes[head] : rem));
  if (idx < p.batch_first || idx >= p.batch_end)
    return;

  uint lo = 0u, hi = p.num_shards;
  while (lo < hi) {
    const uint mid = (lo + hi) >> 1u;
    if (shards[mid].end_row <= idx)
      lo = mid + 1u;
    else
      hi = mid;
  }
  if (lo >= p.num_shards)
    return;
  const PleShardDesc desc = shards[lo];
  if (idx < desc.first_row || idx >= desc.end_row)
    return;

  const device uchar *code_base =
      ple_select_seg(desc.code_seg, seg0, seg1, seg2, seg3, seg4, seg5, seg6,
                     seg7, seg8, seg9, seg10, seg11, seg12, seg13, seg14, seg15,
                     seg16, seg17, seg18, seg19) +
      desc.code_offset;
  const device bfloat *scale_base = reinterpret_cast<const device bfloat *>(
      ple_select_seg(desc.scale_seg, seg0, seg1, seg2, seg3, seg4, seg5, seg6,
                     seg7, seg8, seg9, seg10, seg11, seg12, seg13, seg14, seg15,
                     seg16, seg17, seg18, seg19) +
      desc.scale_offset);
  const device bfloat *bias_base = reinterpret_cast<const device bfloat *>(
      ple_select_seg(desc.bias_seg, seg0, seg1, seg2, seg3, seg4, seg5, seg6,
                     seg7, seg8, seg9, seg10, seg11, seg12, seg13, seg14, seg15,
                     seg16, seg17, seg18, seg19) +
      desc.bias_offset);

  const ulong j = (idx - desc.first_row) * ulong(p.width) + ulong(col);
  const uint c = p.bits == 4u
                     ? ((uint(code_base[j >> 1u]) >> ((col & 1u) * 4u)) & 15u)
                     : uint(code_base[j]);
  const ulong sb_idx = j >> 5u;
  const bfloat val =
      bfloat(float(c) * float(scale_base[sb_idx]) + float(bias_base[sb_idx]));
  out[(ulong(tok) * p.heads + head) * p.width + col] =
      bfloat(float(val) * p.weight_scale);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_ple_hash_lookup_resident_tree(
    device const uint *history [[buffer(0)]],
    device const long *mul [[buffer(1)]],
    device const long *offsets [[buffer(2)]],
    device const long *sizes [[buffer(3)]],
    device const PleShardDesc *shards [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    device const uchar *seg0 [[buffer(6)]],
    device const uchar *seg1 [[buffer(7)]],
    device const uchar *seg2 [[buffer(8)]],
    device const uchar *seg3 [[buffer(9)]],
    device const uchar *seg4 [[buffer(10)]],
    device const uchar *seg5 [[buffer(11)]],
    device const uchar *seg6 [[buffer(12)]],
    device const uchar *seg7 [[buffer(13)]],
    device const uchar *seg8 [[buffer(14)]],
    device const uchar *seg9 [[buffer(15)]],
    device const uchar *seg10 [[buffer(16)]],
    device const uchar *seg11 [[buffer(17)]],
    device const uchar *seg12 [[buffer(18)]],
    device const uchar *seg13 [[buffer(19)]],
    device const uchar *seg14 [[buffer(20)]],
    device const uchar *seg15 [[buffer(21)]],
    device const uchar *seg16 [[buffer(22)]],
    device const uchar *seg17 [[buffer(23)]],
    device const uchar *seg18 [[buffer(24)]],
    device const uchar *seg19 [[buffer(25)]],
    device const uint *tree_tokens [[buffer(26)]],
    device const SpecTreeRow *tree_rows [[buffer(27)]],
    constant PleResidentLookupParams &p [[buffer(28)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint total_groups = p.rows * p.heads * p.groups_per_head;
  if (g.y >= total_groups)
    return;
  const uint g_in_head = g.y % p.groups_per_head;
  const uint th = g.y / p.groups_per_head;
  const uint tok = th / p.heads;
  const uint head = th % p.heads;
  const uint col = g_in_head * 32u + lane;
  if (col >= p.width)
    return;

  const uint order = head / p.heads_per_ngram + 2u;
  ulong hash = ulong(tree_tokens[tok]) * ulong(mul[0]);
  bool at_eos = false;
  uint cur = tok;
  uint hist_lag = 0u;
  for (uint lag = 1u; lag < order; ++lag) {
    uint tk;
    if (cur > 0u) {
      cur = uint(tree_rows[cur].parent);
      tk = !at_eos ? tree_tokens[cur] : p.eos;
    } else {
      ++hist_lag;
      tk = (p.start >= hist_lag && !at_eos) ? history[p.start - hist_lag] : p.eos;
    }
    at_eos |= (tk == p.eos);
    hash ^= ulong(tk) * ulong(mul[lag]);
  }
  const long rem = as_type<long>(hash) % sizes[head];
  const ulong idx = ulong(offsets[head] + (rem < 0 ? rem + sizes[head] : rem));
  if (idx < p.batch_first || idx >= p.batch_end)
    return;

  uint lo = 0u, hi = p.num_shards;
  while (lo < hi) {
    const uint mid = (lo + hi) >> 1u;
    if (shards[mid].end_row <= idx)
      lo = mid + 1u;
    else
      hi = mid;
  }
  if (lo >= p.num_shards)
    return;
  const PleShardDesc desc = shards[lo];
  if (idx < desc.first_row || idx >= desc.end_row)
    return;

  const device uchar *code_base =
      ple_select_seg(desc.code_seg, seg0, seg1, seg2, seg3, seg4, seg5, seg6,
                     seg7, seg8, seg9, seg10, seg11, seg12, seg13, seg14, seg15,
                     seg16, seg17, seg18, seg19) +
      desc.code_offset;
  const device bfloat *scale_base = reinterpret_cast<const device bfloat *>(
      ple_select_seg(desc.scale_seg, seg0, seg1, seg2, seg3, seg4, seg5, seg6,
                     seg7, seg8, seg9, seg10, seg11, seg12, seg13, seg14, seg15,
                     seg16, seg17, seg18, seg19) +
      desc.scale_offset);
  const device bfloat *bias_base = reinterpret_cast<const device bfloat *>(
      ple_select_seg(desc.bias_seg, seg0, seg1, seg2, seg3, seg4, seg5, seg6,
                     seg7, seg8, seg9, seg10, seg11, seg12, seg13, seg14, seg15,
                     seg16, seg17, seg18, seg19) +
      desc.bias_offset);

  const ulong j = (idx - desc.first_row) * ulong(p.width) + ulong(col);
  const uint c = p.bits == 4u
                     ? ((uint(code_base[j >> 1u]) >> ((col & 1u) * 4u)) & 15u)
                     : uint(code_base[j]);
  const ulong sb_idx = j >> 5u;
  const bfloat val =
      bfloat(float(c) * float(scale_base[sb_idx]) + float(bias_base[sb_idx]));
  out[(ulong(tok) * p.heads + head) * p.width + col] =
      bfloat(float(val) * p.weight_scale);
}

inline float ple_decode_fp8_e4m3fn(uchar b) {
  const uint exp = (uint(b) >> 3u) & 0xFu;
  const uint man = uint(b) & 0x7u;
  if (exp == 0u) {
    const float mag = float(man) * 0.001953125f;
    return (b & 0x80u) ? -mag : mag;
  }
  const uint f32_bits =
      (uint(b & 0x80u) << 24u) | ((exp + 120u) << 23u) | (man << 20u);
  return as_type<float>(f32_bits);
}

inline bfloat ple_unpack_row_elem(const device uchar *row_ptr, uint col,
                                  uint width, uint format_code,
                                  float weight_scale) {
  const uint g = width >> 5u;
  const uint grp = col >> 5u;
  if (format_code == 2u) {
    const uchar q = row_ptr[col];
    const uchar e = row_ptr[width + grp];
    const float sc = as_type<float>(uint(e) << 23u);
    const bfloat val = bfloat(ple_decode_fp8_e4m3fn(q) * sc);
    return bfloat(float(val) * weight_scale);
  }
  if (format_code == 1u) {
    const uint lo4 = (uint(row_ptr[col >> 1u]) >> ((col & 1u) * 4u)) & 15u;
    const uint hi2 =
        (uint(row_ptr[(width >> 1u) + (col >> 2u)]) >> ((col & 3u) * 2u)) & 3u;
    const uint c = lo4 | (hi2 << 4u);
    const device bfloat *scales =
        reinterpret_cast<const device bfloat *>(row_ptr + ((width * 3u) >> 2u));
    const device bfloat *biases = scales + g;
    const bfloat val =
        bfloat(float(c) * float(scales[grp]) + float(biases[grp]));
    return bfloat(float(val) * weight_scale);
  }
  const uint c = (uint(row_ptr[col >> 1u]) >> ((col & 1u) * 4u)) & 15u;
  const device bfloat *scales =
      reinterpret_cast<const device bfloat *>(row_ptr + (width >> 1u));
  const device bfloat *biases = scales + g;
  const bfloat val =
      bfloat(float(c) * float(scales[grp]) + float(biases[grp]));
  return bfloat(float(val) * weight_scale);
}

struct PleInterleavedLookupParams {
  uint rows;
  uint heads;
  uint width;
  uint format_code;
  uint row_bytes;
  float weight_scale;
  uint pad0;
  uint pad1;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_ple_lookup_interleaved(
    device const uchar *data [[buffer(0)]],
    device bfloat *out [[buffer(1)]],
    constant PleInterleavedLookupParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  const uint r = i / p.width;
  if (r >= p.rows * p.heads)
    return;
  const uint col = i % p.width;
  const device uchar *row_ptr = data + ulong(r) * ulong(p.row_bytes);
  out[i] =
      ple_unpack_row_elem(row_ptr, col, p.width, p.format_code, p.weight_scale);
}

struct PleInterleavedShardDesc {
  ulong first_row;
  ulong end_row;
  ulong data_offset;
  uint data_seg;
  uint pad;
};

struct PleInterleavedResidentParams {
  uint rows;
  uint start;
  uint n;
  uint heads_per_ngram;
  uint eos;
  uint heads;
  uint width;
  uint format_code;
  uint row_bytes;
  uint num_shards;
  uint groups_per_head;
  uint pad0;
  ulong batch_first;
  ulong batch_end;
  float weight_scale;
  uint pad1;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_ple_hash_lookup_resident_interleaved(
    device const uint *history [[buffer(0)]],
    device const long *mul [[buffer(1)]],
    device const long *offsets [[buffer(2)]],
    device const long *sizes [[buffer(3)]],
    device const PleInterleavedShardDesc *shards [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    device const uchar *seg0 [[buffer(6)]],
    device const uchar *seg1 [[buffer(7)]],
    device const uchar *seg2 [[buffer(8)]],
    device const uchar *seg3 [[buffer(9)]],
    device const uchar *seg4 [[buffer(10)]],
    device const uchar *seg5 [[buffer(11)]],
    device const uchar *seg6 [[buffer(12)]],
    device const uchar *seg7 [[buffer(13)]],
    device const uchar *seg8 [[buffer(14)]],
    device const uchar *seg9 [[buffer(15)]],
    device const uchar *seg10 [[buffer(16)]],
    device const uchar *seg11 [[buffer(17)]],
    device const uchar *seg12 [[buffer(18)]],
    device const uchar *seg13 [[buffer(19)]],
    device const uchar *seg14 [[buffer(20)]],
    device const uchar *seg15 [[buffer(21)]],
    device const uchar *seg16 [[buffer(22)]],
    device const uchar *seg17 [[buffer(23)]],
    device const uchar *seg18 [[buffer(24)]],
    device const uchar *seg19 [[buffer(25)]],
    constant PleInterleavedResidentParams &p [[buffer(26)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint total_groups = p.rows * p.heads * p.groups_per_head;
  if (g.y >= total_groups)
    return;
  const uint g_in_head = g.y % p.groups_per_head;
  const uint th = g.y / p.groups_per_head;
  const uint tok = th / p.heads;
  const uint head = th % p.heads;
  const uint col = g_in_head * 32u + lane;
  if (col >= p.width)
    return;

  const uint pos = p.start + tok;
  const uint order = head / p.heads_per_ngram + 2u;
  ulong hash = ulong(history[pos]) * ulong(mul[0]);
  bool at_eos = false;
  for (uint lag = 1u; lag < order; ++lag) {
    const uint tk = pos >= lag && !at_eos ? history[pos - lag] : p.eos;
    at_eos |= (tk == p.eos);
    hash ^= ulong(tk) * ulong(mul[lag]);
  }
  const long rem = as_type<long>(hash) % sizes[head];
  const ulong idx = ulong(offsets[head] + (rem < 0 ? rem + sizes[head] : rem));
  if (idx < p.batch_first || idx >= p.batch_end)
    return;

  uint lo = 0u, hi = p.num_shards;
  while (lo < hi) {
    const uint mid = (lo + hi) >> 1u;
    if (shards[mid].end_row <= idx)
      lo = mid + 1u;
    else
      hi = mid;
  }
  if (lo >= p.num_shards)
    return;
  const PleInterleavedShardDesc desc = shards[lo];
  if (idx < desc.first_row || idx >= desc.end_row)
    return;

  const device uchar *data_base =
      ple_select_seg(desc.data_seg, seg0, seg1, seg2, seg3, seg4, seg5, seg6,
                     seg7, seg8, seg9, seg10, seg11, seg12, seg13, seg14, seg15,
                     seg16, seg17, seg18, seg19) +
      desc.data_offset;
  const device uchar *row_ptr =
      data_base + (idx - desc.first_row) * ulong(p.row_bytes);
  out[(ulong(tok) * p.heads + head) * p.width + col] =
      ple_unpack_row_elem(row_ptr, col, p.width, p.format_code, p.weight_scale);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_ple_hash_lookup_resident_interleaved_tree(
    device const uint *history [[buffer(0)]],
    device const long *mul [[buffer(1)]],
    device const long *offsets [[buffer(2)]],
    device const long *sizes [[buffer(3)]],
    device const PleInterleavedShardDesc *shards [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    device const uchar *seg0 [[buffer(6)]],
    device const uchar *seg1 [[buffer(7)]],
    device const uchar *seg2 [[buffer(8)]],
    device const uchar *seg3 [[buffer(9)]],
    device const uchar *seg4 [[buffer(10)]],
    device const uchar *seg5 [[buffer(11)]],
    device const uchar *seg6 [[buffer(12)]],
    device const uchar *seg7 [[buffer(13)]],
    device const uchar *seg8 [[buffer(14)]],
    device const uchar *seg9 [[buffer(15)]],
    device const uchar *seg10 [[buffer(16)]],
    device const uchar *seg11 [[buffer(17)]],
    device const uchar *seg12 [[buffer(18)]],
    device const uchar *seg13 [[buffer(19)]],
    device const uchar *seg14 [[buffer(20)]],
    device const uchar *seg15 [[buffer(21)]],
    device const uchar *seg16 [[buffer(22)]],
    device const uchar *seg17 [[buffer(23)]],
    device const uchar *seg18 [[buffer(24)]],
    device const uchar *seg19 [[buffer(25)]],
    device const uint *tree_tokens [[buffer(26)]],
    device const SpecTreeRow *tree_rows [[buffer(27)]],
    constant PleInterleavedResidentParams &p [[buffer(28)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  const uint total_groups = p.rows * p.heads * p.groups_per_head;
  if (g.y >= total_groups)
    return;
  const uint g_in_head = g.y % p.groups_per_head;
  const uint th = g.y / p.groups_per_head;
  const uint tok = th / p.heads;
  const uint head = th % p.heads;
  const uint col = g_in_head * 32u + lane;
  if (col >= p.width)
    return;

  const uint order = head / p.heads_per_ngram + 2u;
  ulong hash = ulong(tree_tokens[tok]) * ulong(mul[0]);
  bool at_eos = false;
  uint cur = tok;
  uint hist_lag = 0u;
  for (uint lag = 1u; lag < order; ++lag) {
    uint tk;
    if (cur > 0u) {
      cur = uint(tree_rows[cur].parent);
      tk = !at_eos ? tree_tokens[cur] : p.eos;
    } else {
      ++hist_lag;
      tk = (p.start >= hist_lag && !at_eos) ? history[p.start - hist_lag] : p.eos;
    }
    at_eos |= (tk == p.eos);
    hash ^= ulong(tk) * ulong(mul[lag]);
  }
  const long rem = as_type<long>(hash) % sizes[head];
  const ulong idx = ulong(offsets[head] + (rem < 0 ? rem + sizes[head] : rem));
  if (idx < p.batch_first || idx >= p.batch_end)
    return;

  uint lo = 0u, hi = p.num_shards;
  while (lo < hi) {
    const uint mid = (lo + hi) >> 1u;
    if (shards[mid].end_row <= idx)
      lo = mid + 1u;
    else
      hi = mid;
  }
  if (lo >= p.num_shards)
    return;
  const PleInterleavedShardDesc desc = shards[lo];
  if (idx < desc.first_row || idx >= desc.end_row)
    return;

  const device uchar *data_base =
      ple_select_seg(desc.data_seg, seg0, seg1, seg2, seg3, seg4, seg5, seg6,
                     seg7, seg8, seg9, seg10, seg11, seg12, seg13, seg14, seg15,
                     seg16, seg17, seg18, seg19) +
      desc.data_offset;
  const device uchar *row_ptr =
      data_base + (idx - desc.first_row) * ulong(p.row_bytes);
  out[(ulong(tok) * p.heads + head) * p.width + col] =
      ple_unpack_row_elem(row_ptr, col, p.width, p.format_code, p.weight_scale);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_ple_gate(device const bfloat *keys,
                           device const bfloat *queries,
                           device const bfloat *values, device bfloat *gated,
                           constant HcParams &p,
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sgi [[simdgroup_index_in_threadgroup]],
                           uint num_sg [[simdgroups_per_threadgroup]],
                           uint3 tg_size [[threads_per_threadgroup]],
                           uint3 g [[threadgroup_position_in_grid]]) {
  if (g.y >= p.rows * p.streams)
    return;
  const uint base = g.y * p.h, t = g.y / p.streams;
  const uint step = tg_size.x;
  float sum = 0.0f;
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    const device bfloat4 *k4 =
        reinterpret_cast<const device bfloat4 *>(keys + base);
    const device bfloat4 *q4 =
        reinterpret_cast<const device bfloat4 *>(queries + base);
    for (uint j = tid; j < h4; j += step) {
      const bfloat4 prod = bfloat4(float4(k4[j]) * float4(q4[j]));
      const float4 pf = float4(prod);
      sum += (pf.x + pf.y) + (pf.z + pf.w);
    }
  } else {
    for (uint j = tid; j < p.h; j += step)
      sum += float(bfloat(float(keys[base + j]) * float(queries[base + j])));
  }
  sum = simd_sum(sum);
  threadgroup float sg_sum[8];
  if (num_sg > 1u) {
    if (lane == 0u)
      sg_sum[sgi] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (uint k = 0u; k < num_sg; ++k)
      sum += sg_sum[k];
  }
  const float dot_v = float(bfloat(float(bfloat(sum)) / sqrt(float(p.h))));
  const float root = copysign(sqrt(max(abs(dot_v), 1.e-6f)), dot_v);
  const float gate = float(
      bfloat(1.f / (1.f + exp(-float(bfloat(dot_v == 0.f ? 0.f : root))))));
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    const device bfloat4 *v4 =
        reinterpret_cast<const device bfloat4 *>(values + t * p.h);
    device bfloat4 *g4 = reinterpret_cast<device bfloat4 *>(gated + base);
    for (uint j = tid; j < h4; j += step)
      g4[j] = bfloat4(gate * float4(v4[j]));
  } else {
    for (uint j = tid; j < p.h; j += step)
      gated[base + j] = bfloat(gate * float(values[t * p.h + j]));
  }
}

// Fuses ple_norm_key + ple_norm_query + ple_gate + ple_norm_conv into 1
// dispatch (used for T > 1 prefill/verify before qwen4_ple_conv).
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_ple_norm_gate_norm(
    device bfloat *ple_key_inout, device const bfloat *hc_hidden,
    device const bfloat *ple_value, device const bfloat *w_key,
    device const bfloat *w_query, device const bfloat *w_conv,
    device bfloat *conv_in_out, constant HcParams &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint num_sg [[simdgroups_per_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  if (g.y >= p.rows * p.streams)
    return;
  const uint base = g.y * p.h;
  const uint t = g.y / p.streams;
  const uint wb = (g.y % p.streams) * p.h;
  const uint step = tg_size.x;
  threadgroup float sg_a[8];
  threadgroup float sg_b[8];

  // Pass 1: RMS norms for ple_key and hc_hidden.
  float ss_k = 0.0f, ss_q = 0.0f;
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    const device bfloat4 *k4 =
        reinterpret_cast<const device bfloat4 *>(ple_key_inout + base);
    const device bfloat4 *q4 =
        reinterpret_cast<const device bfloat4 *>(hc_hidden + base);
    for (uint j = tid; j < h4; j += step) {
      const float4 kv = float4(k4[j]);
      const float4 qv = float4(q4[j]);
      ss_k = fma(kv.x, kv.x, fma(kv.y, kv.y, fma(kv.z, kv.z, fma(kv.w, kv.w, ss_k))));
      ss_q = fma(qv.x, qv.x, fma(qv.y, qv.y, fma(qv.z, qv.z, fma(qv.w, qv.w, ss_q))));
    }
  } else {
    for (uint j = tid; j < p.h; j += step) {
      const float kv = float(ple_key_inout[base + j]);
      const float qv = float(hc_hidden[base + j]);
      ss_k = fma(kv, kv, ss_k);
      ss_q = fma(qv, qv, ss_q);
    }
  }
  ss_k = simd_sum(ss_k);
  ss_q = simd_sum(ss_q);
  if (num_sg > 1u) {
    if (lane == 0u) {
      sg_a[sgi] = ss_k;
      sg_b[sgi] = ss_q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss_k = 0.0f;
    ss_q = 0.0f;
    for (uint k = 0u; k < num_sg; ++k) {
      ss_k += sg_a[k];
      ss_q += sg_b[k];
    }
  }
  const float inv_k = precise::rsqrt(ss_k / float(p.h) + p.eps);
  const float inv_q = precise::rsqrt(ss_q / float(p.h) + p.eps);

  // Pass 2: Normalized key . query dot product -> gate.
  float dot_sum = 0.0f;
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    const device bfloat4 *k4 =
        reinterpret_cast<const device bfloat4 *>(ple_key_inout + base);
    const device bfloat4 *q4 =
        reinterpret_cast<const device bfloat4 *>(hc_hidden + base);
    const device bfloat4 *wk4 =
        reinterpret_cast<const device bfloat4 *>(w_key + wb);
    const device bfloat4 *wq4 =
        reinterpret_cast<const device bfloat4 *>(w_query + wb);
    for (uint j = tid; j < h4; j += step) {
      bfloat4 kn, qn;
      {
#pragma clang fp contract(off)
        kn = bfloat4((1.f + float4(wk4[j])) * (float4(k4[j]) * inv_k));
        qn = bfloat4((1.f + float4(wq4[j])) * (float4(q4[j]) * inv_q));
      }
      const float4 pf = float4(bfloat4(float4(kn) * float4(qn)));
      dot_sum += (pf.x + pf.y) + (pf.z + pf.w);
    }
  } else {
    for (uint j = tid; j < p.h; j += step) {
      bfloat kn, qn;
      {
#pragma clang fp contract(off)
        kn = bfloat((1.f + float(w_key[wb + j])) *
                    (float(ple_key_inout[base + j]) * inv_k));
        qn = bfloat((1.f + float(w_query[wb + j])) *
                    (float(hc_hidden[base + j]) * inv_q));
      }
      dot_sum += float(bfloat(float(kn) * float(qn)));
    }
  }
  dot_sum = simd_sum(dot_sum);
  if (num_sg > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u)
      sg_a[sgi] = dot_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dot_sum = 0.0f;
    for (uint k = 0u; k < num_sg; ++k)
      dot_sum += sg_a[k];
  }
  const float dot_v = float(bfloat(float(bfloat(dot_sum)) / sqrt(float(p.h))));
  const float root = copysign(sqrt(max(abs(dot_v), 1.e-6f)), dot_v);
  const float gate = float(
      bfloat(1.f / (1.f + exp(-float(bfloat(dot_v == 0.f ? 0.f : root))))));

  // Pass 3: Write gated = gate * ple_value into ple_key_inout and accumulate
  // RMS norm sum for ple_norm_conv.
  float ss_c = 0.0f;
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    const device bfloat4 *v4 =
        reinterpret_cast<const device bfloat4 *>(ple_value + t * p.h);
    device bfloat4 *g4 =
        reinterpret_cast<device bfloat4 *>(ple_key_inout + base);
    for (uint j = tid; j < h4; j += step) {
      const bfloat4 gv = bfloat4(gate * float4(v4[j]));
      g4[j] = gv;
      const float4 gf = float4(gv);
      ss_c = fma(gf.x, gf.x, fma(gf.y, gf.y, fma(gf.z, gf.z, fma(gf.w, gf.w, ss_c))));
    }
  } else {
    for (uint j = tid; j < p.h; j += step) {
      const bfloat gv = bfloat(gate * float(ple_value[t * p.h + j]));
      ple_key_inout[base + j] = gv;
      const float gf = float(gv);
      ss_c = fma(gf, gf, ss_c);
    }
  }
  ss_c = simd_sum(ss_c);
  if (num_sg > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u)
      sg_a[sgi] = ss_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss_c = 0.0f;
    for (uint k = 0u; k < num_sg; ++k)
      ss_c += sg_a[k];
  }
  const float inv_c = precise::rsqrt(ss_c / float(p.h) + p.eps);

  // Pass 4: Write normalized conv input to conv_in_out.
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    const device bfloat4 *g4 =
        reinterpret_cast<const device bfloat4 *>(ple_key_inout + base);
    const device bfloat4 *wc4 =
        reinterpret_cast<const device bfloat4 *>(w_conv + wb);
    device bfloat4 *out4 =
        reinterpret_cast<device bfloat4 *>(conv_in_out + base);
    for (uint j = tid; j < h4; j += step) {
#pragma clang fp contract(off)
      const float4 scale = 1.f + float4(wc4[j]);
      out4[j] = bfloat4(scale * (float4(g4[j]) * inv_c));
    }
  } else {
    for (uint j = tid; j < p.h; j += step) {
#pragma clang fp contract(off)
      const float scale = 1.f + float(w_conv[wb + j]);
      conv_in_out[base + j] =
          bfloat(scale * (float(ple_key_inout[base + j]) * inv_c));
    }
  }
}

struct PleNormGateConvParams {
  uint rows;
  uint start;
  uint h;
  uint streams;
  uint taps;
  uint dilation;
  uint ring;
  float eps;
};

// Single-dispatch T=1 PLE post-projection mega-kernel: fuses ple_norm_key +
// ple_norm_query + ple_gate + ple_norm_conv + ple_conv + residual add into 1
// dispatch with zero intermediate DRAM traffic to hc_up / hc_normed.
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_ple_norm_gate_conv_t1(
    device const bfloat *ple_key, device const bfloat *ple_value,
    device const bfloat *w_key, device const bfloat *w_query,
    device const bfloat *w_conv, device const bfloat *conv_w,
    device bfloat *history, device bfloat *hc_hidden,
    constant PleNormGateConvParams &p,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint num_sg [[simdgroups_per_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  if (p.rows == 0u || g.y >= p.streams)
    return;
  const uint s = g.y;
  const uint base = s * p.h;
  const uint w_total = p.h * p.streams;
  const uint step = tg_size.x;
  threadgroup float sg_a[8];
  threadgroup float sg_b[8];

  // Pass 1: RMS norms for ple_key and hc_hidden.
  float ss_k = 0.0f, ss_q = 0.0f;
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    const device bfloat4 *k4 =
        reinterpret_cast<const device bfloat4 *>(ple_key + base);
    const device bfloat4 *q4 =
        reinterpret_cast<const device bfloat4 *>(hc_hidden + base);
    for (uint j = tid; j < h4; j += step) {
      const float4 kv = float4(k4[j]);
      const float4 qv = float4(q4[j]);
      ss_k = fma(kv.x, kv.x, fma(kv.y, kv.y, fma(kv.z, kv.z, fma(kv.w, kv.w, ss_k))));
      ss_q = fma(qv.x, qv.x, fma(qv.y, qv.y, fma(qv.z, qv.z, fma(qv.w, qv.w, ss_q))));
    }
  } else {
    for (uint j = tid; j < p.h; j += step) {
      const float kv = float(ple_key[base + j]);
      const float qv = float(hc_hidden[base + j]);
      ss_k = fma(kv, kv, ss_k);
      ss_q = fma(qv, qv, ss_q);
    }
  }
  ss_k = simd_sum(ss_k);
  ss_q = simd_sum(ss_q);
  if (num_sg > 1u) {
    if (lane == 0u) {
      sg_a[sgi] = ss_k;
      sg_b[sgi] = ss_q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss_k = 0.0f;
    ss_q = 0.0f;
    for (uint k = 0u; k < num_sg; ++k) {
      ss_k += sg_a[k];
      ss_q += sg_b[k];
    }
  }
  const float inv_k = precise::rsqrt(ss_k / float(p.h) + p.eps);
  const float inv_q = precise::rsqrt(ss_q / float(p.h) + p.eps);

  // Pass 2: Normalized key . query dot -> gate.
  float dot_sum = 0.0f;
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    const device bfloat4 *k4 =
        reinterpret_cast<const device bfloat4 *>(ple_key + base);
    const device bfloat4 *q4 =
        reinterpret_cast<const device bfloat4 *>(hc_hidden + base);
    const device bfloat4 *wk4 =
        reinterpret_cast<const device bfloat4 *>(w_key + base);
    const device bfloat4 *wq4 =
        reinterpret_cast<const device bfloat4 *>(w_query + base);
    for (uint j = tid; j < h4; j += step) {
      bfloat4 kn, qn;
      {
#pragma clang fp contract(off)
        kn = bfloat4((1.f + float4(wk4[j])) * (float4(k4[j]) * inv_k));
        qn = bfloat4((1.f + float4(wq4[j])) * (float4(q4[j]) * inv_q));
      }
      const float4 pf = float4(bfloat4(float4(kn) * float4(qn)));
      dot_sum += (pf.x + pf.y) + (pf.z + pf.w);
    }
  } else {
    for (uint j = tid; j < p.h; j += step) {
      bfloat kn, qn;
      {
#pragma clang fp contract(off)
        kn = bfloat((1.f + float(w_key[base + j])) *
                    (float(ple_key[base + j]) * inv_k));
        qn = bfloat((1.f + float(w_query[base + j])) *
                    (float(hc_hidden[base + j]) * inv_q));
      }
      dot_sum += float(bfloat(float(kn) * float(qn)));
    }
  }
  dot_sum = simd_sum(dot_sum);
  if (num_sg > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u)
      sg_a[sgi] = dot_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dot_sum = 0.0f;
    for (uint k = 0u; k < num_sg; ++k)
      dot_sum += sg_a[k];
  }
  const float dot_v = float(bfloat(float(bfloat(dot_sum)) / sqrt(float(p.h))));
  const float root = copysign(sqrt(max(abs(dot_v), 1.e-6f)), dot_v);
  const float gate = float(
      bfloat(1.f / (1.f + exp(-float(bfloat(dot_v == 0.f ? 0.f : root))))));

  // Pass 3: RMS norm sum over gated = bfloat(gate * ple_value).
  float ss_c = 0.0f;
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    const device bfloat4 *v4 =
        reinterpret_cast<const device bfloat4 *>(ple_value);
    for (uint j = tid; j < h4; j += step) {
      const float4 gf = float4(bfloat4(gate * float4(v4[j])));
      ss_c = fma(gf.x, gf.x, fma(gf.y, gf.y, fma(gf.z, gf.z, fma(gf.w, gf.w, ss_c))));
    }
  } else {
    for (uint j = tid; j < p.h; j += step) {
      const float gf = float(bfloat(gate * float(ple_value[j])));
      ss_c = fma(gf, gf, ss_c);
    }
  }
  ss_c = simd_sum(ss_c);
  if (num_sg > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u)
      sg_a[sgi] = ss_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss_c = 0.0f;
    for (uint k = 0u; k < num_sg; ++k)
      ss_c += sg_a[k];
  }
  const float inv_c = precise::rsqrt(ss_c / float(p.h) + p.eps);

  // Pass 4: Conv1d + history update + SiLU + residual add into hc_hidden.
  const uint pos = p.start;
  const uint hist_write_row = (pos % p.ring) * w_total;
  for (uint j = tid; j < p.h; j += step) {
    const uint c = base + j;
    const bfloat gv = bfloat(gate * float(ple_value[j]));
    bfloat x_c;
    {
#pragma clang fp contract(off)
      const float scale = 1.f + float(w_conv[c]);
      x_c = bfloat(scale * (float(gv) * inv_c));
    }
    float sum = 0.0f;
    for (uint k = 0u; k < p.taps; ++k) {
      const uint lag = (p.taps - k - 1u) * p.dilation;
      const float val =
          lag == 0u
              ? float(x_c)
              : (pos >= lag
                     ? float(history[((pos - lag) % p.ring) * w_total + c])
                     : 0.f);
      sum = fma(val, float(conv_w[c * p.taps + k]), sum);
    }
    history[hist_write_row + c] = x_c;
    const float conv = float(bfloat(sum));
    const float act = float(bfloat(conv / (1.f + exp(-conv))));
    hc_hidden[c] =
        bfloat(float(hc_hidden[c]) + float(bfloat(float(gv) + act)));
  }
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

kernel void qwen4_ple_conv_prefill(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device const bfloat *gated [[buffer(2)]],
    device const bfloat *history [[buffer(3)]],
    device bfloat *hidden [[buffer(4)]],
    constant PleConvParams &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint t = gid.y;
  if (t >= p.rows)
    return;
  const uint pos = p.start + t;
  if ((p.width & 3u) == 0u) {
    const uint w4 = p.width >> 2u;
    const uint c4 = gid.x;
    if (c4 >= w4)
      return;
    const uint c_base = c4 << 2u;
    const ulong i4 = ulong(t) * w4 + c4;
    const device bfloat4 *x4 = reinterpret_cast<const device bfloat4 *>(x);
    const device bfloat4 *hist4 =
        reinterpret_cast<const device bfloat4 *>(history);
    const device bfloat4 *g4 = reinterpret_cast<const device bfloat4 *>(gated);
    device bfloat4 *h4 = reinterpret_cast<device bfloat4 *>(hidden);
    float4 sum = float4(0.0f);
    for (uint k = 0; k < p.taps; ++k) {
      const uint lag = (p.taps - k - 1u) * p.dilation;
      bfloat4 val_bf = bfloat4(bfloat(0.0f));
      if (lag == 0u) {
        val_bf = x4[i4];
      } else if (t >= lag) {
        val_bf = x4[ulong(t - lag) * w4 + c4];
      } else if (pos >= lag) {
        val_bf = hist4[ulong((pos - lag) % p.ring) * w4 + c4];
      }
      const float4 val = float4(val_bf);
      const float4 wk = float4(
          float(w[ulong(c_base + 0u) * p.taps + k]),
          float(w[ulong(c_base + 1u) * p.taps + k]),
          float(w[ulong(c_base + 2u) * p.taps + k]),
          float(w[ulong(c_base + 3u) * p.taps + k]));
      sum = fma(val, wk, sum);
    }
    const float4 conv = float4(bfloat4(sum));
    const float4 act = float4(bfloat4(conv / (1.0f + exp(-conv))));
    const float4 gv = float4(g4[i4]);
    const float4 hv = float4(h4[i4]);
    h4[i4] = bfloat4(hv + float4(bfloat4(gv + act)));
    return;
  }
  const uint c = gid.x;
  if (c >= p.width)
    return;
  const ulong i = ulong(t) * p.width + c;
  float sum = 0.0f;
  for (uint k = 0; k < p.taps; ++k) {
    const uint lag = (p.taps - k - 1u) * p.dilation;
    float val = 0.0f;
    if (lag == 0u) {
      val = float(x[i]);
    } else if (t >= lag) {
      val = float(x[ulong(t - lag) * p.width + c]);
    } else if (pos >= lag) {
      val = float(history[ulong((pos - lag) % p.ring) * p.width + c]);
    }
    sum = fma(val, float(w[ulong(c) * p.taps + k]), sum);
  }
  const float conv = float(bfloat(sum));
  const float act = float(bfloat(conv / (1.0f + exp(-conv))));
  hidden[i] = bfloat(float(hidden[i]) + float(bfloat(float(gated[i]) + act)));
}

kernel void qwen4_ple_conv_commit_history(
    device const bfloat *x [[buffer(0)]],
    device bfloat *history [[buffer(1)]],
    constant PleConvParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint keep = min(p.rows, p.ring);
  const uint r = gid.y;
  if (r >= keep)
    return;
  const uint t_src = p.rows - keep + r;
  const uint pos = p.start + t_src;
  const uint dst_slot = pos % p.ring;
  if ((p.width & 3u) == 0u) {
    const uint w4 = p.width >> 2u;
    if (gid.x >= w4)
      return;
    const device bfloat4 *x4 = reinterpret_cast<const device bfloat4 *>(x);
    device bfloat4 *hist4 = reinterpret_cast<device bfloat4 *>(history);
    hist4[ulong(dst_slot) * w4 + gid.x] = x4[ulong(t_src) * w4 + gid.x];
    return;
  }
  if (gid.x >= p.width)
    return;
  history[ulong(dst_slot) * p.width + gid.x] = x[ulong(t_src) * p.width + gid.x];
}

kernel void qwen4_ple_conv_tree(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device const bfloat *gated [[buffer(2)]],
    device const bfloat *history [[buffer(3)]],
    device bfloat *hidden [[buffer(4)]],
    device bfloat *tree_replay [[buffer(5)]],
    device const SpecTreeRow *tree_rows [[buffer(6)]],
    constant PleConvParams &p [[buffer(7)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= p.width)
    return;
  for (uint t = 0; t < p.rows; ++t) {
    const uint i = t * p.width + c;
    const bfloat x_i = x[i];
    tree_replay[i] = x_i;
    float sum = 0.0f;
    for (uint k = 0; k < p.taps; ++k) {
      const uint lag = (p.taps - k - 1u) * p.dilation;
      float val = 0.0f;
      if (lag == 0u) {
        val = float(x_i);
      } else {
        uint cur = t;
        uint rem = lag;
        while (cur > 0u && rem > 0u) {
          cur = uint(tree_rows[cur].parent);
          --rem;
        }
        if (rem == 0u) {
          val = float(x[cur * p.width + c]);
        } else if (p.start >= rem) {
          val = float(history[((p.start - rem) % p.ring) * p.width + c]);
        }
      }
      sum = fma(val, float(w[c * p.taps + k]), sum);
    }
    const float conv = float(bfloat(sum));
    const float act = float(bfloat(conv / (1.f + exp(-conv))));
    hidden[i] = bfloat(float(hidden[i]) + float(bfloat(float(gated[i]) + act)));
  }
}

struct PleTreeCommitParams {
  uint count;
  uint start;
  uint width;
  uint ring;
  uint slot_offset;
  uint pad;
};

kernel void qwen4_commit_tree_tokens_slot(
    device const uint *tree_tokens [[buffer(0)]],
    device uint *history [[buffer(1)]],
    device const uint *accepted_path_slots [[buffer(2)]],
    constant uint4 &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i < p.x) {
    const uint src_row = accepted_path_slots[p.z + i];
    history[p.y + i] = tree_tokens[src_row];
  }
}

kernel void qwen4_ple_commit_conv_tree_state(
    device const bfloat *tree_replay [[buffer(0)]],
    device bfloat *history [[buffer(1)]],
    device const uint *accepted_path_slots [[buffer(2)]],
    constant PleTreeCommitParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  const ulong total = ulong(p.count) * p.width;
  if (ulong(i) >= total || p.ring == 0u)
    return;
  const uint s = i / p.width;
  const uint c = i % p.width;
  const uint src_row = accepted_path_slots[p.slot_offset + s];
  const uint dst_row = (p.start + s) % p.ring;
  history[ulong(dst_row) * p.width + c] =
      tree_replay[ulong(src_row) * p.width + c];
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

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_write_group_norm(device bfloat *x,
                                   device const bfloat *branch,
                                   device const bfloat *inject,
                                   device const bfloat *weight,
                                   device bfloat *y, constant HcParams &p,
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sgi [[simdgroup_index_in_threadgroup]],
                                   uint num_sg [[simdgroups_per_threadgroup]],
                                   uint3 tg_size [[threads_per_threadgroup]],
                                   uint3 g [[threadgroup_position_in_grid]]) {
  if (g.y >= p.rows * p.streams)
    return;
  const uint base = g.y * p.h, t = g.y / p.streams,
             wb = (g.y % p.streams) * p.h;
  const uint step = tg_size.x;
  const float gate = float(inject[g.y]);
  float ss = 0.0f;
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    device bfloat4 *x4 = reinterpret_cast<device bfloat4 *>(x + base);
    const device bfloat4 *b4 =
        reinterpret_cast<const device bfloat4 *>(branch + t * p.h);
    for (uint j = tid; j < h4; j += step) {
      const bfloat4 xv = x4[j];
      const bfloat4 bv = b4[j];
      const bfloat4 v = bfloat4(
          bfloat(float(xv.x) + float(bfloat(gate * float(bv.x)))),
          bfloat(float(xv.y) + float(bfloat(gate * float(bv.y)))),
          bfloat(float(xv.z) + float(bfloat(gate * float(bv.z)))),
          bfloat(float(xv.w) + float(bfloat(gate * float(bv.w)))));
      x4[j] = v;
      const float4 fv = float4(v);
      ss = fma(fv.x, fv.x, fma(fv.y, fv.y, fma(fv.z, fv.z, fma(fv.w, fv.w, ss))));
    }
  } else {
    for (uint j = tid; j < p.h; j += step) {
      bfloat v = bfloat(float(x[base + j]) +
                        float(bfloat(gate * float(branch[t * p.h + j]))));
      x[base + j] = v;
      ss = fma(float(v), float(v), ss);
    }
  }
  ss = simd_sum(ss);
  threadgroup float sg_ss[8];
  if (num_sg > 1u) {
    if (lane == 0u)
      sg_ss[sgi] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint k = 0u; k < num_sg; ++k)
      ss += sg_ss[k];
  }
  const float inv = precise::rsqrt(ss / float(p.h) + p.eps);
  if ((p.h & 3u) == 0u) {
    const uint h4 = p.h >> 2u;
    const device bfloat4 *x4 =
        reinterpret_cast<const device bfloat4 *>(x + base);
    const device bfloat4 *w4 =
        reinterpret_cast<const device bfloat4 *>(weight + wb);
    device bfloat4 *y4 = reinterpret_cast<device bfloat4 *>(y + base);
    for (uint j = tid; j < h4; j += step) {
#pragma clang fp contract(off)
      const float4 scale = 1.f + float4(w4[j]);
      y4[j] = bfloat4(scale * (float4(x4[j]) * inv));
    }
  } else {
    for (uint j = tid; j < p.h; j += step) {
#pragma clang fp contract(off)
      const float scale = 1.f + float(weight[wb + j]);
      y[base + j] = bfloat(scale * (float(x[base + j]) * inv));
    }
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

// Single-pass 0-ULP fused expert route-score weighting + top-k reduction +
// gated shared-expert combine (eliminates 2x [T, top_k, H] DRAM round-trip).
kernel void qwen4_weighted_shared_combine(device const bfloat *experts,
                                          device const bfloat *scores,
                                          device const bfloat *shared_y,
                                          device const bfloat *shared_gate,
                                          device bfloat *out, constant uint4 &p,
                                          uint i [[thread_position_in_grid]]) {
  if ((p.z & 3u) == 0u) {
    const uint h4 = p.z >> 2u;
    if (i >= p.x * h4)
      return;
    const uint t = i / h4, j4 = i % h4;
    float4 sum = float4(0.0f);
    const device bfloat4 *exp4 = reinterpret_cast<const device bfloat4 *>(experts);
    for (uint k = 0; k < p.y; ++k) {
      const float sc = float(scores[ulong(t) * p.y + k]);
      const bfloat4 ev = exp4[(ulong(t) * p.y + k) * h4 + j4];
      sum += float4(bfloat4(float4(ev) * sc));
    }
    const float g = float(bfloat(1.f / (1.f + exp(-float(shared_gate[t])))));
    const bfloat4 sv = reinterpret_cast<const device bfloat4 *>(shared_y)[i];
    reinterpret_cast<device bfloat4 *>(out)[i] =
        bfloat4(float4(bfloat4(sum)) + float4(bfloat4(float4(sv) * g)));
    return;
  }
  if (i >= p.x * p.z)
    return;
  uint t = i / p.z, j = i % p.z;
  float sum = 0;
  for (uint k = 0; k < p.y; ++k) {
    const float sc = float(scores[ulong(t) * p.y + k]);
    sum += float(bfloat(float(experts[(ulong(t) * p.y + k) * p.z + j]) * sc));
  }
  bfloat g = bfloat(1.f / (1.f + exp(-float(shared_gate[t]))));
  out[i] =
      bfloat(float(bfloat(sum)) + float(bfloat(float(g) * float(shared_y[i]))));
}

kernel void qwen4_weighted_topk_reduce(device const bfloat *experts,
                                       device const bfloat *scores,
                                       device bfloat *out, constant uint4 &p,
                                       uint i [[thread_position_in_grid]]) {
  if ((p.z & 3u) == 0u) {
    const uint h4 = p.z >> 2u;
    if (i >= p.x * h4)
      return;
    const uint t = i / h4, j4 = i % h4;
    float4 sum = float4(0.0f);
    const device bfloat4 *exp4 = reinterpret_cast<const device bfloat4 *>(experts);
    for (uint k = 0; k < p.y; ++k) {
      const float sc = float(scores[ulong(t) * p.y + k]);
      const bfloat4 ev = exp4[(ulong(t) * p.y + k) * h4 + j4];
      sum += float4(bfloat4(float4(ev) * sc));
    }
    reinterpret_cast<device bfloat4 *>(out)[i] = bfloat4(sum);
    return;
  }
  if (i >= p.x * p.z)
    return;
  uint t = i / p.z, j = i % p.z;
  float sum = 0;
  for (uint k = 0; k < p.y; ++k) {
    const float sc = float(scores[ulong(t) * p.y + k]);
    sum += float(bfloat(float(experts[(ulong(t) * p.y + k) * p.z + j]) * sc));
  }
  out[i] = bfloat(sum);
}

// [MODEL:Qwen3.8-Flash-Next] Vectorized bfloat4 unweighted combine/reduce for 0-ULP
// inline_q4_scores W4A8 down_scatter (skips route_scores reload & multiplies).
kernel void qwen4_unweighted_shared_combine(device const bfloat *experts,
                                            device const bfloat *shared_y,
                                            device const bfloat *shared_gate,
                                            device bfloat *out, constant uint4 &p,
                                            uint i [[thread_position_in_grid]]) {
  if ((p.z & 3u) == 0u) {
    const uint h4 = p.z >> 2u;
    if (i >= p.x * h4)
      return;
    const uint t = i / h4, j4 = i % h4;
    float4 sum = float4(0.0f);
    const device bfloat4 *exp4 = reinterpret_cast<const device bfloat4 *>(experts);
    for (uint k = 0; k < p.y; ++k) {
      sum += float4(exp4[(ulong(t) * p.y + k) * h4 + j4]);
    }
    const float g = float(bfloat(1.f / (1.f + exp(-float(shared_gate[t])))));
    const bfloat4 sv = reinterpret_cast<const device bfloat4 *>(shared_y)[i];
    reinterpret_cast<device bfloat4 *>(out)[i] =
        bfloat4(float4(bfloat4(sum)) + float4(bfloat4(float4(sv) * g)));
    return;
  }
  if (i >= p.x * p.z)
    return;
  uint t = i / p.z, j = i % p.z;
  float sum = 0.0f;
  for (uint k = 0; k < p.y; ++k) {
    sum += float(experts[(ulong(t) * p.y + k) * p.z + j]);
  }
  bfloat g = bfloat(1.f / (1.f + exp(-float(shared_gate[t]))));
  out[i] =
      bfloat(float(bfloat(sum)) + float(bfloat(float(g) * float(shared_y[i]))));
}

kernel void qwen4_unweighted_topk_reduce(device const bfloat *experts,
                                         device bfloat *out, constant uint4 &p,
                                         uint i [[thread_position_in_grid]]) {
  if ((p.z & 3u) == 0u) {
    const uint h4 = p.z >> 2u;
    if (i >= p.x * h4)
      return;
    const uint t = i / h4, j4 = i % h4;
    float4 sum = float4(0.0f);
    const device bfloat4 *exp4 = reinterpret_cast<const device bfloat4 *>(experts);
    for (uint k = 0; k < p.y; ++k) {
      sum += float4(exp4[(ulong(t) * p.y + k) * h4 + j4]);
    }
    reinterpret_cast<device bfloat4 *>(out)[i] = bfloat4(sum);
    return;
  }
  if (i >= p.x * p.z)
    return;
  uint t = i / p.z, j = i % p.z;
  float sum = 0.0f;
  for (uint k = 0; k < p.y; ++k) {
    sum += float(experts[(ulong(t) * p.y + k) * p.z + j]);
  }
  out[i] = bfloat(sum);
}
