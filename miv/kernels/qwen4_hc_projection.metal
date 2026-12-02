// Q8/G64 decode specialization of the shipped Qwen4 reference hc_fused down/up
// projections. Supports both oq_rowsplit_k128_v1 and oq_nax_lane_g64_v2 planes
// with 16-byte coalesced uint4 loads and IEEE-754 FP16 (0x6400 | u8) FMA unpack
// while preserving intermediate BF16 rounding and 0-ULP nax_v2 == rowsplit parity.

struct HcProjectionParams {
  uint rows, inject, up_stride, flags;
};

struct HcNormDownParams {
  uint rows;
  uint inject;
  uint deferred;
  uint flags;
  uint inj_in_off;
  uint inj_out_off;
  float eps;
  uint pad;
};

struct HcAllParams {
  uint rows;
  uint inject;
  uint deferred;
  uint flags;
  uint up_stride;
  uint num_tgs;
  uint inj_in_off;
  uint inj_out_off;
  float eps;
  uint sync_slot;
};

// Coalesced 16-byte uint4 Q8 dot over one 16-element pi64 quarter-group in
// oq_nax_lane_g64_v2 layout using IEEE-754 FP16 exponent trick (1024 + u8).
inline float hc_q8_dot16_u4(device const uchar *c_tile, uint rn, uint k_l,
                            thread const float (&xf)[16]) {
  const uint4 cb =
      reinterpret_cast<device const uint4 *>(c_tile + ulong(rn) * 64ul)[k_l];
  float d = 0.0f;
#pragma clang loop unroll(full)
  for (uint w = 0u; w < 4u; ++w) {
    const uint v = cb[w];
    d = fma(xf[w * 4u + 0u],
            float(as_type<half>(ushort(0x6400u | (v & 0xFFu)))), d);
    d = fma(xf[w * 4u + 1u],
            float(as_type<half>(ushort(0x6400u | ((v >> 8u) & 0xFFu)))), d);
    d = fma(xf[w * 4u + 2u],
            float(as_type<half>(ushort(0x6400u | ((v >> 16u) & 0xFFu)))), d);
    d = fma(xf[w * 4u + 3u],
            float(as_type<half>(ushort(0x6400u | (v >> 24u)))), d);
  }
  return d;
}

// Matching oq_rowsplit_k128_v1 Q8 dot in identical pi64 accumulation order for
// exact 0-ULP bit-for-bit parity with oq_nax_lane_g64_v2.
inline float hc_q8_dot16_rowsplit_pi64(device const uchar *w_group, uint k_l,
                                       thread const float (&xf)[16]) {
  device const uint *wu = reinterpret_cast<device const uint *>(w_group);
  float d = 0.0f;
#pragma clang loop unroll(full)
  for (uint w = 0u; w < 4u; ++w) {
    const uint v = wu[w * 4u + k_l];
    d = fma(xf[w * 4u + 0u],
            float(as_type<half>(ushort(0x6400u | (v & 0xFFu)))), d);
    d = fma(xf[w * 4u + 1u],
            float(as_type<half>(ushort(0x6400u | ((v >> 8u) & 0xFFu)))), d);
    d = fma(xf[w * 4u + 2u],
            float(as_type<half>(ushort(0x6400u | ((v >> 16u) & 0xFFu)))), d);
    d = fma(xf[w * 4u + 3u],
            float(as_type<half>(ushort(0x6400u | (v >> 24u)))), d);
  }
  return d;
}

inline float hc_q8_dot4_u8(uint v, float4 x, float d) {
  d = fma(x.x, float(as_type<half>(ushort(0x6400u | (v & 0xFFu)))), d);
  d = fma(x.y, float(as_type<half>(ushort(0x6400u | ((v >> 8u) & 0xFFu)))), d);
  d = fma(x.z, float(as_type<half>(ushort(0x6400u | ((v >> 16u) & 0xFFu)))), d);
  d = fma(x.w, float(as_type<half>(ushort(0x6400u | ((v >> 24u) & 0xFFu)))), d);
  return d;
}

inline float hc_q8_dot16_u4_v4(device const uchar *c_tile, uint rn, uint k_l,
                               float4 xf0, float4 xf1, float4 xf2, float4 xf3) {
  const uint4 cb =
      reinterpret_cast<device const uint4 *>(c_tile + ulong(rn) * 64ul)[k_l];
  float d = hc_q8_dot4_u8(cb.x, xf0, 0.0f);
  d = hc_q8_dot4_u8(cb.y, xf1, d);
  d = hc_q8_dot4_u8(cb.z, xf2, d);
  return hc_q8_dot4_u8(cb.w, xf3, d);
}

inline float hc_q8_dot16_rowsplit_pi64_v4(device const uchar *w_group, uint k_l,
                                          float4 xf0, float4 xf1, float4 xf2,
                                          float4 xf3) {
  device const uint *wu = reinterpret_cast<device const uint *>(w_group);
  float d = hc_q8_dot4_u8(wu[k_l], xf0, 0.0f);
  d = hc_q8_dot4_u8(wu[4u + k_l], xf1, d);
  d = hc_q8_dot4_u8(wu[8u + k_l], xf2, d);
  return hc_q8_dot4_u8(wu[12u + k_l], xf3, d);
}

// Legacy-grid (40/41 TGs x 256 threads) vectorized Q8 down + inject kernel.
// Keeps full ABI compatibility with qwen4_mtp_ops.h and qwen4_primitives.mm
// while using coalesced uint4 loads + 0x6400 FP16-FMA and parallelizing inject
// across all 8 SIMD groups (zero idle SGs).
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_hc_down_inject_q8(
    device const bfloat *xn, device const uchar *down_w,
    device const bfloat *down_s, device const bfloat *down_b,
    device const uchar *inject_w, device const bfloat *inject_s,
    device const bfloat *inject_b, device bfloat *act, device bfloat *inj,
    constant HcProjectionParams &p,
    uint3 group [[threadgroup_position_in_grid]],
    uint simdlane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  constexpr uint K = 10240u, R = 320u, HC = 4u, GS = 64u;
  constexpr uint GROUPS = K / GS;

  const uint tg = group.y;
  const uint row = group.z;
  if (row >= p.rows)
    return;
  const uint sg = sgi;
  const uint lane = simdlane;
  const uint g_sub = lane >> 2u; // 0..7 (8 groups/iter)
  const uint k_l = lane & 3u;    // 0..3 (16 elems = 16B uint4/lane)
  threadgroup float part[8][8];
  device const bfloat *x = xn + ulong(row) * K;

  if (tg < R / 8u) {
    constexpr uint KS = 4u;
    constexpr uint GROUPS_SLICE = GROUPS / KS; // 40 groups = 5 iters of 8
    const uint rg = sg & 1u;
    const uint ks = sg >> 1u;
    const uint out_row = tg * 8u + rg * 4u;
    const ulong tile_n = ulong(out_row >> 4u);
    const uint rn0 = out_row & 15u;
    const uint g_base = ks * GROUPS_SLICE;
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (p.flags & 1u) {
      device const uint *sb_base =
          reinterpret_cast<device const uint *>(down_s) + out_row;
      for (uint blk = 0u; blk < GROUPS_SLICE; blk += 8u) {
        const uint g = g_base + blk + g_sub;
        device const bfloat4 *xb4 =
            reinterpret_cast<device const bfloat4 *>(x + ulong(g) * GS);
        float xf[16];
        float local_sum = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          const float4 fv = float4(xb4[i * 4u + k_l]);
          xf[4u * i + 0u] = fv.x;
          xf[4u * i + 1u] = fv.y;
          xf[4u * i + 2u] = fv.z;
          xf[4u * i + 3u] = fv.w;
          local_sum += (fv.x + fv.y) + (fv.z + fv.w);
        }
        device const uchar *c_tile =
            down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
        const uint4 sb4 =
            *reinterpret_cast<device const uint4 *>(sb_base + ulong(g) * R);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
          const uint sbp = sb4[r];
          const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
          const float bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
          result[r] = fma(sc, hc_q8_dot16_u4(c_tile, rn0 + r, k_l, xf),
                          fma(bi, local_sum, result[r]));
        }
      }
    } else {
      for (uint blk = 0u; blk < GROUPS_SLICE; blk += 8u) {
        const uint g = g_base + blk + g_sub;
        device const bfloat4 *xb4 =
            reinterpret_cast<device const bfloat4 *>(x + ulong(g) * GS);
        float xf[16];
        float local_sum = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          const float4 fv = float4(xb4[i * 4u + k_l]);
          xf[4u * i + 0u] = fv.x;
          xf[4u * i + 1u] = fv.y;
          xf[4u * i + 2u] = fv.z;
          xf[4u * i + 3u] = fv.w;
          local_sum += (fv.x + fv.y) + (fv.z + fv.w);
        }
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
          const ulong row_idx = ulong(out_row + r);
          const float sc = float(down_s[row_idx * GROUPS + g]);
          const float bi = float(down_b[row_idx * GROUPS + g]) - 1024.0f * sc;
          device const uchar *wg = down_w + row_idx * K + ulong(g) * GS;
          result[r] = fma(sc, hc_q8_dot16_rowsplit_pi64(wg, k_l, xf),
                          fma(bi, local_sum, result[r]));
        }
      }
    }
#pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
      const float v = simd_sum(result[r]);
      if (lane == 0u)
        part[ks][rg * 4u + r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u && lane < 4u) {
      const uint r = lane;
      float v = float(bfloat(part[0][sg * 4u + r] + part[1][sg * 4u + r] +
                             part[2][sg * 4u + r] + part[3][sg * 4u + r]));
      v = float(bfloat(v * 0.25f));
      act[ulong(row) * R + tg * 8u + sg * 4u + r] =
          bfloat(v / (1.0f + metal::exp(-v)));
    }
    return;
  }

  if (p.inject == 0u)
    return;
  // Parallelize inject across all 8 SIMD groups (KS = 8, 20 groups/SG).
  constexpr uint KS_I = 8u;
  constexpr uint GROUPS_SLICE_I = GROUPS / KS_I; // 20 groups
  const uint ks = sg;
  const uint g_base = ks * GROUPS_SLICE_I;
  float result[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (p.flags & 2u) {
    constexpr uint PADDED_INJ_N = 16u;
    device const uint *sb_base =
        reinterpret_cast<device const uint *>(inject_s);
    for (uint blk = 0u; blk < GROUPS_SLICE_I; blk += 8u) {
      const uint g_loc = blk + g_sub;
      if (g_loc < GROUPS_SLICE_I) {
        const uint g = g_base + g_loc;
        device const bfloat4 *xb4 =
            reinterpret_cast<device const bfloat4 *>(x + ulong(g) * GS);
        float xf[16];
        float local_sum = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          const float4 fv = float4(xb4[i * 4u + k_l]);
          xf[4u * i + 0u] = fv.x;
          xf[4u * i + 1u] = fv.y;
          xf[4u * i + 2u] = fv.z;
          xf[4u * i + 3u] = fv.w;
          local_sum += (fv.x + fv.y) + (fv.z + fv.w);
        }
        device const uchar *c_tile = inject_w + ulong(g) * 1024ul;
        const uint4 sb4 = *reinterpret_cast<device const uint4 *>(
            sb_base + ulong(g) * PADDED_INJ_N);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < HC; ++r) {
          const uint sbp = sb4[r];
          const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
          const float bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
          result[r] = fma(sc, hc_q8_dot16_u4(c_tile, r, k_l, xf),
                          fma(bi, local_sum, result[r]));
        }
      }
    }
  } else {
    for (uint blk = 0u; blk < GROUPS_SLICE_I; blk += 8u) {
      const uint g_loc = blk + g_sub;
      if (g_loc < GROUPS_SLICE_I) {
        const uint g = g_base + g_loc;
        device const bfloat4 *xb4 =
            reinterpret_cast<device const bfloat4 *>(x + ulong(g) * GS);
        float xf[16];
        float local_sum = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          const float4 fv = float4(xb4[i * 4u + k_l]);
          xf[4u * i + 0u] = fv.x;
          xf[4u * i + 1u] = fv.y;
          xf[4u * i + 2u] = fv.z;
          xf[4u * i + 3u] = fv.w;
          local_sum += (fv.x + fv.y) + (fv.z + fv.w);
        }
#pragma clang loop unroll(full)
        for (uint r = 0u; r < HC; ++r) {
          const float sc = float(inject_s[ulong(r) * GROUPS + g]);
          const float bi = float(inject_b[ulong(r) * GROUPS + g]) - 1024.0f * sc;
          device const uchar *wg = inject_w + ulong(r) * K + ulong(g) * GS;
          result[r] = fma(sc, hc_q8_dot16_rowsplit_pi64(wg, k_l, xf),
                          fma(bi, local_sum, result[r]));
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0u; r < HC; ++r) {
    const float v = simd_sum(result[r]);
    if (lane == 0u)
      part[ks][r] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < HC) {
    const uint r = lane;
    const float sum_all = (part[0][r] + part[1][r]) + (part[2][r] + part[3][r]) +
                          (part[4][r] + part[5][r]) + (part[6][r] + part[7][r]);
    float v = float(bfloat(sum_all));
    v = float(bfloat(v * 0.25f));
    inj[ulong(row) * HC + r] =
        bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
  }
}

// High-occupancy (80 TGs x 256 threads = 8 SGs/core on 80c M5 Ultra) fused
// [optional residual inject] + group RMSNorm + Q8 down projection + Q8 inject
// projection. Eliminates 97 standalone 4-TG group_norm dispatches & ICB
// barriers per token. 2 SGs per stream split Phase 1 RMSNorm in half (10
// bfloat4 loads/lane); in Phase 2 each SG processes 2 rows over 40 groups
// (5 iters of 8 groups) via coalesced 16-byte uint4 loads + 0x6400 FP16-FMA,
// disjointly writes group g == tg*2 + h_half to hc_dst & hc_normed, and TGs
// 0..3 (h_half == 0) fold the 4 inject rows with zero extra tail wave.
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_hc_norm_down_inject_q8_t80(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst, device bfloat *hc_normed,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device bfloat *act, device bfloat *inj_buf,
    constant HcNormDownParams &p,
    uint3 group [[threadgroup_position_in_grid]],
    uint simdlane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  constexpr uint H = 2560u, HC = 4u, K = 10240u, R = 320u, GS = 64u;
  constexpr uint GROUPS = K / GS;
  constexpr uint GROUPS_S = H / GS;

  const uint tg = group.y;
  const uint row = group.z;
  if (row >= p.rows || tg >= R / 4u)
    return;

  const uint s = sgi & 3u;
  const uint h_half = sgi >> 2u;
  const uint lane = simdlane;
  const bool deferred = (p.deferred != 0u);
  const bool do_inj = (p.inject != 0u) && (tg < HC) && (h_half == 0u);

  const ulong row_k = ulong(row) * K;
  const ulong stream_off = row_k + ulong(s) * H;
  device const bfloat4 *x4_p =
      reinterpret_cast<device const bfloat4 *>(hc_src + stream_off);
  device const bfloat4 *d4_p =
      reinterpret_cast<device const bfloat4 *>(delta + ulong(row) * H);
  const float gate =
      deferred ? float(inj_buf[p.inj_in_off + ulong(row) * HC + s]) : 0.0f;

  // Phase 1: Stream s RMSNorm inverse-RMS split across 2 SGs (10 bfloat4/lane).
  float ss = 0.0f;
  for (uint i = h_half * 32u + lane; i < H / 4u; i += 64u) {
    bfloat4 xv = x4_p[i];
    if (deferred) {
      const bfloat4 dv = d4_p[i];
      xv = bfloat4(
          bfloat(float(xv.x) + float(bfloat(gate * float(dv.x)))),
          bfloat(float(xv.y) + float(bfloat(gate * float(dv.y)))),
          bfloat(float(xv.z) + float(bfloat(gate * float(dv.z)))),
          bfloat(float(xv.w) + float(bfloat(gate * float(dv.w)))));
    }
    const float4 fv = float4(xv);
    ss = fma(fv.x, fv.x, ss);
    ss = fma(fv.y, fv.y, ss);
    ss = fma(fv.z, fv.z, ss);
    ss = fma(fv.w, fv.w, ss);
  }
  const float ss_sg = simd_sum(ss);
  threadgroup float ss_sh[4][2];
  if (lane == 0u)
    ss_sh[s][h_half] = ss_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv =
      precise::rsqrt((ss_sh[s][0] + ss_sh[s][1]) / float(H) + p.eps);

  // Phase 2: Stream s normalized values -> 2 down rows (+ 1 inject row for
  // tg < 4, h_half == 0) + disjoint writeback of g == tg*2 + h_half.
  const uint g_sub = lane >> 2u; // 0..7
  const uint k_l = lane & 3u;    // 0..3
  const uint out_row = tg * 4u + h_half * 2u;
  const ulong tile_n = ulong(tg >> 2u);
  const uint rn0 = (tg & 3u) * 4u + h_half * 2u;
  const uint target_g = tg * 2u + h_half;

  device const bfloat *nw_s = nw + ulong(s) * H;
  device const bfloat *src_s = hc_src + stream_off;
  device const bfloat *del_r = delta + ulong(row) * H;
  device bfloat *dst_s = hc_dst + stream_off;
  device bfloat *norm_s = hc_normed + stream_off;

  device const uint *down_sb_base =
      reinterpret_cast<device const uint *>(down_s) + out_row;
  device const uint *inj_sb_base =
      reinterpret_cast<device const uint *>(inject_s) + tg;

  float result0 = 0.0f;
  float result1 = 0.0f;
  float result_inj = 0.0f;

  for (uint blk = 0u; blk < GROUPS_S; blk += 8u) {
    const uint g_loc = blk + g_sub;
    const uint g = s * GROUPS_S + g_loc;
    const uint gb = g_loc * GS;
    device const bfloat4 *sb4 =
        reinterpret_cast<device const bfloat4 *>(src_s + gb);
    device const bfloat4 *db4 =
        reinterpret_cast<device const bfloat4 *>(del_r + gb);
    device const bfloat4 *nb4 =
        reinterpret_cast<device const bfloat4 *>(nw_s + gb);
    const bool write_g = (g == target_g);

    float xf[16];
    float local_sum = 0.0f;
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      const uint idx4 = i * 4u + k_l;
      bfloat4 mv = sb4[idx4];
      if (deferred) {
        const bfloat4 dv = db4[idx4];
        mv = bfloat4(
            bfloat(float(mv.x) + float(bfloat(gate * float(dv.x)))),
            bfloat(float(mv.y) + float(bfloat(gate * float(dv.y)))),
            bfloat(float(mv.z) + float(bfloat(gate * float(dv.z)))),
            bfloat(float(mv.w) + float(bfloat(gate * float(dv.w)))));
      }
      bfloat4 yv;
      {
#pragma clang fp contract(off)
        yv = bfloat4((1.0f + float4(nb4[idx4])) * (float4(mv) * inv));
      }
      if (write_g) {
        if (deferred)
          reinterpret_cast<device bfloat4 *>(dst_s + gb)[idx4] = mv;
        reinterpret_cast<device bfloat4 *>(norm_s + gb)[idx4] = yv;
      }
      const float4 fv = float4(yv);
      xf[4u * i + 0u] = fv.x;
      xf[4u * i + 1u] = fv.y;
      xf[4u * i + 2u] = fv.z;
      xf[4u * i + 3u] = fv.w;
      local_sum += (fv.x + fv.y) + (fv.z + fv.w);
    }

    if (p.flags & 1u) {
      device const uchar *c_tile =
          down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
      const uint2 sb2 =
          *reinterpret_cast<device const uint2 *>(down_sb_base + ulong(g) * R);
      const float sc0 = as_type<float>((sb2.x & 0xFFFFu) << 16u);
      const float bi0 = as_type<float>(sb2.x & 0xFFFF0000u) - 1024.0f * sc0;
      const float sc1 = as_type<float>((sb2.y & 0xFFFFu) << 16u);
      const float bi1 = as_type<float>(sb2.y & 0xFFFF0000u) - 1024.0f * sc1;
      result0 = fma(sc0, hc_q8_dot16_u4(c_tile, rn0, k_l, xf),
                    fma(bi0, local_sum, result0));
      result1 = fma(sc1, hc_q8_dot16_u4(c_tile, rn0 + 1u, k_l, xf),
                    fma(bi1, local_sum, result1));
    } else {
      const ulong s0_idx = ulong(out_row) * GROUPS + ulong(g);
      const ulong s1_idx = s0_idx + GROUPS;
      const float sc0 = float(down_s[s0_idx]);
      const float bi0 = float(down_b[s0_idx]) - 1024.0f * sc0;
      const float sc1 = float(down_s[s1_idx]);
      const float bi1 = float(down_b[s1_idx]) - 1024.0f * sc1;
      device const uchar *wg0 = down_w + ulong(out_row) * K + ulong(g) * GS;
      device const uchar *wg1 = wg0 + K;
      result0 = fma(sc0, hc_q8_dot16_rowsplit_pi64(wg0, k_l, xf),
                    fma(bi0, local_sum, result0));
      result1 = fma(sc1, hc_q8_dot16_rowsplit_pi64(wg1, k_l, xf),
                    fma(bi1, local_sum, result1));
    }

    if (do_inj) {
      if (p.flags & 2u) {
        device const uchar *ci = inject_w + ulong(g) * 1024ul;
        const uint sbi = inj_sb_base[ulong(g) * 16ul];
        const float sci = as_type<float>((sbi & 0xFFFFu) << 16u);
        const float bii = as_type<float>(sbi & 0xFFFF0000u) - 1024.0f * sci;
        result_inj = fma(sci, hc_q8_dot16_u4(ci, tg, k_l, xf),
                         fma(bii, local_sum, result_inj));
      } else {
        const ulong si_idx = ulong(tg) * GROUPS + ulong(g);
        const float sci = float(inject_s[si_idx]);
        const float bii = float(inject_b[si_idx]) - 1024.0f * sci;
        device const uchar *wgi = inject_w + ulong(tg) * K + ulong(g) * GS;
        result_inj = fma(sci, hc_q8_dot16_rowsplit_pi64(wgi, k_l, xf),
                         fma(bii, local_sum, result_inj));
      }
    }
  }

  threadgroup float part[4][5];
  const float r0_sum = simd_sum(result0);
  const float r1_sum = simd_sum(result1);
  if (lane == 0u) {
    part[s][h_half * 2u] = r0_sum;
    part[s][h_half * 2u + 1u] = r1_sum;
  }
  if (do_inj) {
    const float ri_sum = simd_sum(result_inj);
    if (lane == 0u)
      part[s][4] = ri_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgi == 0u && lane < 4u) {
    const uint r = lane;
    float v =
        float(bfloat(part[0][r] + part[1][r] + part[2][r] + part[3][r]));
    v = float(bfloat(v * 0.25f));
    act[ulong(row) * R + tg * 4u + r] = bfloat(v / (1.0f + metal::exp(-v)));
  } else if (p.inject != 0u && tg < HC && sgi == 0u && lane == 4u) {
    float v =
        float(bfloat(part[0][4] + part[1][4] + part[2][4] + part[3][4]));
    v = float(bfloat(v * 0.25f));
    inj_buf[p.inj_out_off + ulong(row) * HC + tg] =
        bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
  }
}

// Legacy-grid (40 TGs x 256 threads) barrier-free coalesced Q8 up + mix kernel.
// Eliminates the catastrophic 800 KB strided access (s = tid & 3) for legacy
// callers (qwen4_mtp_ops.h, qwen4_primitives.mm) using zero-loop parallel
// 5-group kl32 + 16-byte uint4 loads + 0x6400 FP16-FMA, zero TG SRAM, zero
// barriers, and 0-ULP nax_v2 == rowsplit bit-exact parity.
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_hc_up_mix_q8(device const bfloat *xn,
                               device const bfloat *act,
                               device const uchar *up_w,
                               device const bfloat *up_s,
                               device const bfloat *up_b, device bfloat *mixed,
                               constant HcProjectionParams &p,
                               uint3 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint R = 320u, HC = 4u, H = 2560u, K = 10240u, GS_U = 64u;
  constexpr uint GROUPS_R = R / GS_U;

  const uint r = group.z;
  if (r >= p.rows)
    return;

  const uint h_sg = group.y * 64u + sg * 8u;
  const uint g_sub = lane >> 2u; // 0..7 (active 0..4)
  const uint k_l = lane & 3u;
  const ulong tile_h = ulong(h_sg >> 4u);
  const uint rn_base = h_sg & 15u;
  const bool nax_v2 = (p.flags & 4u) != 0u;
  const uint row_bytes = p.up_stride;
  const uint rs_groups = row_bytes / GS_U;

  float xf[16];
  float local_sum = 0.0f;
  if (g_sub < GROUPS_R) {
    device const bfloat4 *ab = reinterpret_cast<device const bfloat4 *>(
        act + ulong(r) * R + ulong(g_sub) * GS_U);
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      const float4 v = float4(ab[i * 4u + k_l]);
      xf[4u * i + 0u] = v.x;
      xf[4u * i + 1u] = v.y;
      xf[4u * i + 2u] = v.z;
      xf[4u * i + 3u] = v.w;
      local_sum += (v.x + v.y) + (v.z + v.w);
    }
  }

  device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);
  device const bfloat *xn_r = xn + ulong(r) * K;
  device bfloat *mixed_r = mixed + ulong(r) * H;

#pragma clang loop unroll(full)
  for (uint half_sub = 0u; half_sub < 2u; ++half_sub) {
    const uint h0 = h_sg + half_sub * 4u;
    const uint rn0 = rn_base + half_sub * 4u;
    float mix_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma clang loop unroll(full)
    for (uint s = 0u; s < HC; ++s) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const uint n0 = s * H + h0;
      if (g_sub < GROUPS_R) {
        if (nax_v2) {
          const ulong tile_n = ulong(s * 160u) + tile_h;
          device const uchar *c_tile =
              up_w + (tile_n * GROUPS_R + ulong(g_sub)) * 1024ul;
          const uint4 sb4 = *reinterpret_cast<device const uint4 *>(
              up_sb + ulong(g_sub) * K + n0);
#pragma clang loop unroll(full)
          for (uint j = 0u; j < 4u; ++j) {
            const uint sb = sb4[j];
            const float sc = as_type<float>((sb & 0xFFFFu) << 16u);
            const float bi = as_type<float>(sb & 0xFFFF0000u) - 1024.0f * sc;
            acc[j] = fma(sc, hc_q8_dot16_u4(c_tile, rn0 + j, k_l, xf),
                         bi * local_sum);
          }
        } else {
#pragma clang loop unroll(full)
          for (uint j = 0u; j < 4u; ++j) {
            const ulong nr = ulong(n0 + j);
            const float sc = float(up_s[nr * rs_groups + g_sub]);
            const float bi = float(up_b[nr * rs_groups + g_sub]) - 1024.0f * sc;
            device const uchar *wg =
                up_w + nr * row_bytes + ulong(g_sub) * GS_U;
            acc[j] = fma(sc, hc_q8_dot16_rowsplit_pi64(wg, k_l, xf),
                         bi * local_sum);
          }
        }
      }
#pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const float sum_v = simd_sum(acc[j]);
        if (lane == 0u) {
          const float u = float(bfloat(sum_v));
          const bfloat g = bfloat(1.0f / (1.0f + metal::exp(-u)));
          mix_acc[j] += float(bfloat(float(g) * float(xn_r[n0 + j])));
        }
      }
    }
    if (lane == 0u) {
#pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j)
        mixed_r[h0 + j] = bfloat(mix_acc[j] * 0.25f);
    }
  }
}

// Peak-bandwidth (640 TGs x 32 threads = 8 independent 1-SG TGs/core on 80c M5
// Ultra) barrier-free coalesced Q8 up + mix kernel. Zero TG SRAM, zero barriers,
// zero loop over K-groups (all 5 groups loaded in parallel across lanes 0..19),
// 16x register reuse of act across 4 rows x 4 streams, 16-byte uint4 loads +
// 0x6400 FP16-FMA (~92.7% of raw DRAM bandwidth ceiling).
[[max_total_threads_per_threadgroup(32)]]
kernel void qwen4_hc_up_mix_q8_t640(device const bfloat *xn,
                                    device const bfloat *act,
                                    device const uchar *up_w,
                                    device const bfloat *up_s,
                                    device const bfloat *up_b,
                                    device bfloat *mixed,
                                    constant HcProjectionParams &p,
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint R = 320u, HC = 4u, H = 2560u, K = 10240u, GS_U = 64u;
  constexpr uint GROUPS_R = R / GS_U;

  const uint r = group.z;
  const uint tg_h = group.y;
  if (r >= p.rows || tg_h >= H / 4u)
    return;

  const uint h0 = tg_h * 4u;
  const uint g_sub = lane >> 2u; // 0..7 (active 0..4)
  const uint k_l = lane & 3u;
  const ulong tile_h = ulong(h0 >> 4u);
  const uint rn0 = h0 & 15u;
  const bool nax_v2 = (p.flags & 4u) != 0u;
  const uint row_bytes = p.up_stride;
  const uint rs_groups = row_bytes / GS_U;

  float xf[16];
  float local_sum = 0.0f;
  if (g_sub < GROUPS_R) {
    device const bfloat4 *ab = reinterpret_cast<device const bfloat4 *>(
        act + ulong(r) * R + ulong(g_sub) * GS_U);
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      const float4 v = float4(ab[i * 4u + k_l]);
      xf[4u * i + 0u] = v.x;
      xf[4u * i + 1u] = v.y;
      xf[4u * i + 2u] = v.z;
      xf[4u * i + 3u] = v.w;
      local_sum += (v.x + v.y) + (v.z + v.w);
    }
  }

  device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);
  device const bfloat *xn_r = xn + ulong(r) * K;
  device bfloat *mixed_r = mixed + ulong(r) * H;
  float mix_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma clang loop unroll(full)
  for (uint s = 0u; s < HC; ++s) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint n0 = s * H + h0;
    if (g_sub < GROUPS_R) {
      if (nax_v2) {
        const ulong tile_n = ulong(s * 160u) + tile_h;
        device const uchar *c_tile =
            up_w + (tile_n * GROUPS_R + ulong(g_sub)) * 1024ul;
        const uint4 sb4 = *reinterpret_cast<device const uint4 *>(
            up_sb + ulong(g_sub) * K + n0);
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          const uint sb = sb4[j];
          const float sc = as_type<float>((sb & 0xFFFFu) << 16u);
          const float bi = as_type<float>(sb & 0xFFFF0000u) - 1024.0f * sc;
          acc[j] = fma(sc, hc_q8_dot16_u4(c_tile, rn0 + j, k_l, xf),
                       bi * local_sum);
        }
      } else {
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          const ulong nr = ulong(n0 + j);
          const float sc = float(up_s[nr * rs_groups + g_sub]);
          const float bi = float(up_b[nr * rs_groups + g_sub]) - 1024.0f * sc;
          device const uchar *wg = up_w + nr * row_bytes + ulong(g_sub) * GS_U;
          acc[j] = fma(sc, hc_q8_dot16_rowsplit_pi64(wg, k_l, xf),
                       bi * local_sum);
        }
      }
    }
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float sum_v = simd_sum(acc[j]);
      if (lane == 0u) {
        const float u = float(bfloat(sum_v));
        const bfloat g = bfloat(1.0f / (1.0f + metal::exp(-u)));
        mix_acc[j] += float(bfloat(float(g) * float(xn_r[n0 + j])));
      }
    }
  }
  if (lane == 0u) {
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j)
      mixed_r[h0 + j] = bfloat(mix_acc[j] * 0.25f);
  }
}

// 1-Dispatch Fused Mega-Kernel: [optional deferred residual inject] + group
// RMSNorm + Q8 down projection + Q8 inject projection + device-scope atomic
// grid barrier + Q8 up projection + stream mix (+ disjoint hc_dst writeback).
// Eliminates ALL 97 internal Hyper-Connection ICB memory barriers per token
// (and 97 barriers in T=1..8 MTP verify + 3 barriers/step in MTP draft!).
//
// Deadlock-free invariant: callers MUST launch grid_y = num_tgs * 8, grid_z = 1
// with 1 <= num_tgs <= min(physical_gpu_cores, 80) and TG=(32, 8, 1) (256
// threads, 1.0 KiB static TG SRAM) so every threadgroup in the grid is 100%
// simultaneously resident on every Apple Silicon GPU (M4 8c/10c .. M5 Ultra 80c).
//
// Cross-TG sync protocol: 2-word generation barrier {arrived, gen} per 64B slot
// (sync_buf[sync_slot * 16 + 0..1]). Every TG loads cur_gen BEFORE arriving,
// arrives via atomic_fetch_add, and the unique last TG resets arrived = 0 before
// advancing gen = cur_gen + 1. All cross-TG payload (act_u32[rows * 160]) uses
// explicit device atomics + device-scope seq_cst fences so zero stale L1 data
// or ABA races can occur across 97 calls inside a single ICB or repeated replays.
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_hc_all_q8(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, constant HcAllParams &p,
    uint3 group [[threadgroup_position_in_grid]],
    uint simdlane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  constexpr uint H = 2560u, HC = 4u, K = 10240u, R = 320u, GS = 64u;
  constexpr uint GROUPS = K / GS;
  constexpr uint GROUPS_S = H / GS;
  constexpr uint GROUPS_R = R / GS;
  constexpr uint MAX_ROWS = 8u;
  constexpr uint NUM_BLKS = 80u;

  const uint tg = group.y;
  const uint num_tgs = p.num_tgs;
  const uint rows = p.rows;
  if (rows == 0u || rows > MAX_ROWS || num_tgs == 0u || tg >= num_tgs)
    return;

  const uint lane = simdlane;
  const uint tid = sgi * 32u + lane;
  const uint s = sgi & 3u;
  const uint h_half = sgi >> 2u;
  const uint g_sub = lane >> 2u; // 0..7
  const uint k_l = lane & 3u;    // 0..3
  const bool deferred = (p.deferred != 0u);

  threadgroup float ss_sh[4][2];
  threadgroup float inv_sh[MAX_ROWS][4];
  threadgroup float gate_sh[MAX_ROWS][4];
  threadgroup float part[4][6];
  threadgroup uint act_packed_sh[R / 2u];

  // Phase 1a: Stream RMSNorm inverse-RMS for all rows (<= 8 rows).
  float inv_row0 = 0.0f;
  float gate_row0 = 0.0f;
  for (uint row = 0u; row < rows; ++row) {
    const ulong row_k = ulong(row) * K;
    const ulong stream_off = row_k + ulong(s) * H;
    device const bfloat4 *x4_p =
        reinterpret_cast<device const bfloat4 *>(hc_src + stream_off);
    device const bfloat4 *d4_p =
        reinterpret_cast<device const bfloat4 *>(delta + ulong(row) * H);
    const float gate =
        deferred ? float(inj_buf[p.inj_in_off + ulong(row) * HC + s]) : 0.0f;
    if (row == 0u)
      gate_row0 = gate;

    float ss = 0.0f;
    for (uint i = h_half * 32u + lane; i < H / 4u; i += 64u) {
      bfloat4 xv = x4_p[i];
      if (deferred) {
        const bfloat4 dv = d4_p[i];
        xv = bfloat4(
            bfloat(float(xv.x) + float(bfloat(gate * float(dv.x)))),
            bfloat(float(xv.y) + float(bfloat(gate * float(dv.y)))),
            bfloat(float(xv.z) + float(bfloat(gate * float(dv.z)))),
            bfloat(float(xv.w) + float(bfloat(gate * float(dv.w)))));
      }
      const float4 fv = float4(xv);
      ss = fma(fv.x, fv.x, ss);
      ss = fma(fv.y, fv.y, ss);
      ss = fma(fv.z, fv.z, ss);
      ss = fma(fv.w, fv.w, ss);
    }
    const float ss_sg = simd_sum(ss);
    if (lane == 0u) {
      ss_sh[s][h_half] = ss_sg;
      if (h_half == 0u)
        gate_sh[row][s] = gate;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_r =
        precise::rsqrt((ss_sh[s][0] + ss_sh[s][1]) / float(H) + p.eps);
    if (row == 0u)
      inv_row0 = inv_r;
    if (h_half == 0u && lane == 0u) {
      inv_sh[row][s] = inv_r;
    }
    if (rows > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Phase 1b: Q8 down projection (+ balanced split Q8 inject for r_blk < 4).
  {
    for (uint r_blk = tg; r_blk < NUM_BLKS; r_blk += num_tgs) {
      const uint out_row = r_blk * 4u + h_half * 2u;
      const ulong tile_n = ulong(r_blk >> 2u);
      const uint rn0 = (r_blk & 3u) * 4u + h_half * 2u;
      const bool do_inj_blk = (p.inject != 0u) && (r_blk < HC);

      for (uint row = 0u; row < rows; ++row) {
        const ulong stream_off = ulong(row) * K + ulong(s) * H;
        const ulong del_off = ulong(row) * H;
        const ulong nw_off = ulong(s) * H;
        const float gate = (row == 0u) ? gate_row0 : gate_sh[row][s];
        const float inv = (row == 0u) ? inv_row0 : inv_sh[row][s];

        float result0 = 0.0f;
        float result1 = 0.0f;
        float result_inj = 0.0f;

        for (uint blk = 0u; blk < GROUPS_S; blk += 8u) {
          const uint g_loc = blk + g_sub;
          const uint g = s * GROUPS_S + g_loc;
          const uint gb = g_loc * GS;
          device const bfloat4 *sb4 =
              reinterpret_cast<device const bfloat4 *>(hc_src + stream_off + gb);
          device const bfloat4 *nb4 =
              reinterpret_cast<device const bfloat4 *>(nw + nw_off + gb);
          device const bfloat4 *db4 =
              reinterpret_cast<device const bfloat4 *>(delta + del_off + gb);

          auto load_norm_v4 = [&](uint i) -> float4 {
            const uint idx4 = i * 4u + k_l;
            bfloat4 mv = sb4[idx4];
            if (deferred) {
              const bfloat4 dv = db4[idx4];
              mv = bfloat4(
                  bfloat(float(mv.x) + float(bfloat(gate * float(dv.x)))),
                  bfloat(float(mv.y) + float(bfloat(gate * float(dv.y)))),
                  bfloat(float(mv.z) + float(bfloat(gate * float(dv.z)))),
                  bfloat(float(mv.w) + float(bfloat(gate * float(dv.w)))));
            }
            bfloat4 yv;
            {
#pragma clang fp contract(off)
              yv = bfloat4((1.0f + float4(nb4[idx4])) * (float4(mv) * inv));
            }
            return float4(yv);
          };
          const float4 xf0 = load_norm_v4(0u);
          const float4 xf1 = load_norm_v4(1u);
          const float4 xf2 = load_norm_v4(2u);
          const float4 xf3 = load_norm_v4(3u);
          const float local_sum =
              ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
              ((xf1.x + xf1.y) + (xf1.z + xf1.w)) +
              ((xf2.x + xf2.y) + (xf2.z + xf2.w)) +
              ((xf3.x + xf3.y) + (xf3.z + xf3.w));

          if (p.flags & 1u) {
            device const uchar *c_tile =
                down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
            const uint2 sb2 = *reinterpret_cast<device const uint2 *>(
                reinterpret_cast<device const uint *>(down_s) + out_row +
                ulong(g) * R);
            const float sc0 = as_type<float>((sb2.x & 0xFFFFu) << 16u);
            const float bi0 =
                as_type<float>(sb2.x & 0xFFFF0000u) - 1024.0f * sc0;
            const float sc1 = as_type<float>((sb2.y & 0xFFFFu) << 16u);
            const float bi1 =
                as_type<float>(sb2.y & 0xFFFF0000u) - 1024.0f * sc1;
            result0 = fma(sc0, hc_q8_dot16_u4_v4(c_tile, rn0, k_l, xf0, xf1, xf2, xf3),
                          fma(bi0, local_sum, result0));
            result1 = fma(sc1, hc_q8_dot16_u4_v4(c_tile, rn0 + 1u, k_l, xf0, xf1, xf2, xf3),
                          fma(bi1, local_sum, result1));
          } else {
            const ulong s0_idx = ulong(out_row) * GROUPS + ulong(g);
            const ulong s1_idx = s0_idx + GROUPS;
            const float sc0 = float(down_s[s0_idx]);
            const float bi0 = float(down_b[s0_idx]) - 1024.0f * sc0;
            const float sc1 = float(down_s[s1_idx]);
            const float bi1 = float(down_b[s1_idx]) - 1024.0f * sc1;
            device const uchar *wg0 =
                down_w + ulong(out_row) * K + ulong(g) * GS;
            device const uchar *wg1 = wg0 + K;
            result0 = fma(sc0, hc_q8_dot16_rowsplit_pi64_v4(wg0, k_l, xf0, xf1, xf2, xf3),
                          fma(bi0, local_sum, result0));
            result1 = fma(sc1, hc_q8_dot16_rowsplit_pi64_v4(wg1, k_l, xf0, xf1, xf2, xf3),
                          fma(bi1, local_sum, result1));
          }

          if (do_inj_blk && ((h_half == 0u) ? (blk < 24u) : (blk >= 24u))) {
            if (p.flags & 2u) {
              device const uchar *ci = inject_w + ulong(g) * 1024ul;
              const uint sbi =
                  reinterpret_cast<device const uint *>(inject_s)[ulong(g) * 16ul + r_blk];
              const float sci = as_type<float>((sbi & 0xFFFFu) << 16u);
              const float bii =
                  as_type<float>(sbi & 0xFFFF0000u) - 1024.0f * sci;
              result_inj = fma(sci, hc_q8_dot16_u4_v4(ci, r_blk, k_l, xf0, xf1, xf2, xf3),
                               fma(bii, local_sum, result_inj));
            } else {
              const ulong si_idx = ulong(r_blk) * GROUPS + ulong(g);
              const float sci = float(inject_s[si_idx]);
              const float bii = float(inject_b[si_idx]) - 1024.0f * sci;
              device const uchar *wgi =
                  inject_w + ulong(r_blk) * K + ulong(g) * GS;
              result_inj = fma(sci, hc_q8_dot16_rowsplit_pi64_v4(wgi, k_l, xf0, xf1, xf2, xf3),
                               fma(bii, local_sum, result_inj));
            }
          }
        }

        const float r0_sum = simd_sum(result0);
        const float r1_sum = simd_sum(result1);
        if (lane == 0u) {
          part[s][h_half * 2u] = r0_sum;
          part[s][h_half * 2u + 1u] = r1_sum;
        }
        if (do_inj_blk) {
          const float ri_sum = simd_sum(result_inj);
          if (lane == 0u)
            part[s][4u + h_half] = ri_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
          if (lane < 2u) {
            const uint r0 = lane * 2u;
            const uint r1 = r0 + 1u;
            float v0 = float(bfloat(part[0][r0] + part[1][r0] + part[2][r0] +
                                    part[3][r0]));
            v0 = float(bfloat(v0 * 0.25f));
            const bfloat a0 = bfloat(v0 / (1.0f + metal::exp(-v0)));
            float v1 = float(bfloat(part[0][r1] + part[1][r1] + part[2][r1] +
                                    part[3][r1]));
            v1 = float(bfloat(v1 * 0.25f));
            const bfloat a1 = bfloat(v1 / (1.0f + metal::exp(-v1)));
            const uint packed =
                uint(as_type<ushort>(a0)) | (uint(as_type<ushort>(a1)) << 16u);
            atomic_store_explicit(
                &act_u32[ulong(row) * 160ul + r_blk * 2u + lane], packed,
                memory_order_relaxed);
          } else if (do_inj_blk && lane == 2u) {
            const float s0 = part[0][4] + part[0][5];
            const float s1 = part[1][4] + part[1][5];
            const float s2 = part[2][4] + part[2][5];
            const float s3 = part[3][4] + part[3][5];
            float v = float(bfloat(s0 + s1 + s2 + s3));
            v = float(bfloat(v * 0.25f));
            inj_buf[p.inj_out_off + ulong(row) * HC + r_blk] =
                bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
          }
        }
        if (row + 1u < rows || r_blk + num_tgs < NUM_BLKS) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  }

  // Device-scope self-resetting generation grid barrier.
  threadgroup_barrier(mem_flags::mem_device);
  if (num_tgs > 1u) {
    if (sgi == 0u && lane == 0u) {
      device atomic_uint *slot_p = sync_buf + ulong(p.sync_slot) * 16ul;
      const uint cur_gen =
          atomic_load_explicit(&slot_p[1], memory_order_relaxed);
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                          thread_scope_device);
      const uint prev =
          atomic_fetch_add_explicit(&slot_p[0], 1u, memory_order_relaxed);
      if (prev == num_tgs - 1u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
        atomic_store_explicit(&slot_p[0], 0u, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
        atomic_store_explicit(&slot_p[1], cur_gen + 1u, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
      } else {
        while (atomic_load_explicit(&slot_p[1], memory_order_relaxed) ==
               cur_gen) {
          // Device-scope volatile atomic load (air.atomic.global.load scope=device)
          // observes cur_gen + 1 without flooding SLC with seq_cst fences per spin.
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  // Phase 2: Load act_u32[320] (640 B) once into TG SRAM -> registers, stream
  // Q8 up_mix at full DRAM BW, and disjointly persist hc_dst when deferred.
  {
    const bool nax_v2 = (p.flags & 4u) != 0u;
    const uint row_bytes = p.up_stride;
    const uint rs_groups = row_bytes / GS;
    device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);

    for (uint row = 0u; row < rows; ++row) {
      if (tid < R / 2u) {
        act_packed_sh[tid] = atomic_load_explicit(
            &act_u32[ulong(row) * 160ul + tid], memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float4 xf0 = float4(0.0f), xf1 = float4(0.0f), xf2 = float4(0.0f),
             xf3 = float4(0.0f);
      float local_sum = 0.0f;
      if (g_sub < GROUPS_R) {
        const uint base_u = g_sub * 32u + k_l * 2u;
        auto unpack4 = [&](uint i) -> float4 {
          const uint p0 = act_packed_sh[base_u + i * 8u + 0u];
          const uint p1 = act_packed_sh[base_u + i * 8u + 1u];
          return float4(as_type<float>((p0 & 0xFFFFu) << 16u),
                        as_type<float>(p0 & 0xFFFF0000u),
                        as_type<float>((p1 & 0xFFFFu) << 16u),
                        as_type<float>(p1 & 0xFFFF0000u));
        };
        xf0 = unpack4(0u);
        xf1 = unpack4(1u);
        xf2 = unpack4(2u);
        xf3 = unpack4(3u);
        local_sum = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
                    ((xf1.x + xf1.y) + (xf1.z + xf1.w)) +
                    ((xf2.x + xf2.y) + (xf2.z + xf2.w)) +
                    ((xf3.x + xf3.y) + (xf3.z + xf3.w));
      }

      const ulong row_k = ulong(row) * K;
      const ulong row_h = ulong(row) * H;

      for (uint u_blk = tg; u_blk < NUM_BLKS; u_blk += num_tgs) {
        const uint h0 = (u_blk * 8u + sgi) * 4u;
        const ulong tile_h = ulong(h0 >> 4u);
        const uint rn0 = h0 & 15u;
        float mix_v = 0.0f;
        const float dv_f =
            (deferred && lane < 4u) ? float(delta[row_h + h0 + lane]) : 0.0f;

#pragma clang loop unroll(full)
        for (uint st = 0u; st < HC; ++st) {
          float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
          const uint n0 = st * H + h0;
          if (g_sub < GROUPS_R) {
            if (nax_v2) {
              const ulong tile_n = ulong(st * 160u) + tile_h;
              device const uchar *c_tile =
                  up_w + (tile_n * GROUPS_R + ulong(g_sub)) * 1024ul;
              const uint4 sb4 = *reinterpret_cast<device const uint4 *>(
                  up_sb + ulong(g_sub) * K + n0);
              {
                const float sc = as_type<float>((sb4.x & 0xFFFFu) << 16u);
                const float bi = as_type<float>(sb4.x & 0xFFFF0000u) - 1024.0f * sc;
                acc0 = fma(sc, hc_q8_dot16_u4_v4(c_tile, rn0 + 0u, k_l, xf0, xf1, xf2, xf3),
                           bi * local_sum);
              }
              {
                const float sc = as_type<float>((sb4.y & 0xFFFFu) << 16u);
                const float bi = as_type<float>(sb4.y & 0xFFFF0000u) - 1024.0f * sc;
                acc1 = fma(sc, hc_q8_dot16_u4_v4(c_tile, rn0 + 1u, k_l, xf0, xf1, xf2, xf3),
                           bi * local_sum);
              }
              {
                const float sc = as_type<float>((sb4.z & 0xFFFFu) << 16u);
                const float bi = as_type<float>(sb4.z & 0xFFFF0000u) - 1024.0f * sc;
                acc2 = fma(sc, hc_q8_dot16_u4_v4(c_tile, rn0 + 2u, k_l, xf0, xf1, xf2, xf3),
                           bi * local_sum);
              }
              {
                const float sc = as_type<float>((sb4.w & 0xFFFFu) << 16u);
                const float bi = as_type<float>(sb4.w & 0xFFFF0000u) - 1024.0f * sc;
                acc3 = fma(sc, hc_q8_dot16_u4_v4(c_tile, rn0 + 3u, k_l, xf0, xf1, xf2, xf3),
                           bi * local_sum);
              }
            } else {
              auto rs_row = [&](uint j) -> float {
                const ulong nr = ulong(n0 + j);
                const float sc = float(up_s[nr * rs_groups + g_sub]);
                const float bi =
                    float(up_b[nr * rs_groups + g_sub]) - 1024.0f * sc;
                device const uchar *wg =
                    up_w + nr * row_bytes + ulong(g_sub) * GS;
                return fma(sc, hc_q8_dot16_rowsplit_pi64_v4(wg, k_l, xf0, xf1, xf2, xf3),
                           bi * local_sum);
              };
              acc0 = rs_row(0u);
              acc1 = rs_row(1u);
              acc2 = rs_row(2u);
              acc3 = rs_row(3u);
            }
          }
          acc0 = simd_sum(acc0);
          acc1 = simd_sum(acc1);
          acc2 = simd_sum(acc2);
          acc3 = simd_sum(acc3);
          if (lane < 4u) {
            const uint col = h0 + lane;
            const ulong elem_off = row_k + ulong(st) * H + col;
            bfloat mv = hc_src[elem_off];
            if (deferred) {
              mv = bfloat(float(mv) +
                          float(bfloat(gate_sh[row][st] * dv_f)));
              hc_dst[elem_off] = mv;
            }
            const float wv = float(nw[ulong(st) * H + col]);
            bfloat yv;
            {
#pragma clang fp contract(off)
              yv = bfloat((1.0f + wv) * (float(mv) * inv_sh[row][st]));
            }
            const float u_raw = (lane == 0u)
                                    ? acc0
                                    : ((lane == 1u)
                                           ? acc1
                                           : ((lane == 2u) ? acc2 : acc3));
            const float u = float(bfloat(u_raw));
            const bfloat g = bfloat(1.0f / (1.0f + metal::exp(-u)));
            mix_v += float(bfloat(float(g) * float(yv)));
          }
        }
        if (lane < 4u) {
          mixed[row_h + h0 + lane] = bfloat(mix_v * 0.25f);
        }
      }
      if (row + 1u < rows) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

struct HcNormGroup4 {
  float4 xf0;
  float4 xf1;
  float4 xf2;
  float4 xf3;
  float local_sum;
};

inline __attribute__((always_inline)) float4
hc_load_norm_v4(device const bfloat4 *sb4, device const bfloat4 *db4,
                device const bfloat4 *nb4, uint idx4, bool deferred, float gate,
                float inv) {
  bfloat4 mv = sb4[idx4];
  if (deferred) {
    const bfloat4 dv = db4[idx4];
    mv = bfloat4(
        bfloat(float(mv.x) + float(bfloat(gate * float(dv.x)))),
        bfloat(float(mv.y) + float(bfloat(gate * float(dv.y)))),
        bfloat(float(mv.z) + float(bfloat(gate * float(dv.z)))),
        bfloat(float(mv.w) + float(bfloat(gate * float(dv.w)))));
  }
  bfloat4 yv;
  {
#pragma clang fp contract(off)
    yv = bfloat4((1.0f + float4(nb4[idx4])) * (float4(mv) * inv));
  }
  return float4(yv);
}

inline __attribute__((always_inline)) HcNormGroup4
hc_load_norm_group4(device const bfloat *hc_src, device const bfloat *delta,
                    device const bfloat *nw, ulong stream_off, uint g_loc,
                    uint k_l, bool deferred, float gate, float inv) {
  constexpr uint GS = 64u;
  const uint gb = g_loc * GS;
  device const bfloat4 *sb4 =
      reinterpret_cast<device const bfloat4 *>(hc_src + stream_off + gb);
  device const bfloat4 *nb4 =
      reinterpret_cast<device const bfloat4 *>(nw + stream_off + gb);
  device const bfloat4 *db4 =
      reinterpret_cast<device const bfloat4 *>(delta + gb);
  HcNormGroup4 out;
  out.xf0 = hc_load_norm_v4(sb4, db4, nb4, 0u + k_l, deferred, gate, inv);
  out.xf1 = hc_load_norm_v4(sb4, db4, nb4, 4u + k_l, deferred, gate, inv);
  out.xf2 = hc_load_norm_v4(sb4, db4, nb4, 8u + k_l, deferred, gate, inv);
  out.xf3 = hc_load_norm_v4(sb4, db4, nb4, 12u + k_l, deferred, gate, inv);
  out.local_sum = ((out.xf0.x + out.xf0.y) + (out.xf0.z + out.xf0.w)) +
                  ((out.xf1.x + out.xf1.y) + (out.xf1.z + out.xf1.w)) +
                  ((out.xf2.x + out.xf2.y) + (out.xf2.z + out.xf2.w)) +
                  ((out.xf3.x + out.xf3.y) + (out.xf3.z + out.xf3.w));
  return out;
}

inline __attribute__((always_inline)) float
hc_rowsplit_down_row(device const uchar *down_w, device const bfloat *down_s,
                     device const bfloat *down_b, uint row_idx, uint g,
                     uint k_l, float4 xf0, float4 xf1, float4 xf2, float4 xf3,
                     float local_sum) {
  constexpr uint K = 10240u, GS = 64u, GROUPS = K / GS;
  const ulong row_i = ulong(row_idx);
  const ulong s_idx = row_i * GROUPS + ulong(g);
  const float sc = float(down_s[s_idx]);
  const float bi = float(down_b[s_idx]) - 1024.0f * sc;
  device const uchar *wg = down_w + row_i * K + ulong(g) * GS;
  return fma(sc, hc_q8_dot16_rowsplit_pi64_v4(wg, k_l, xf0, xf1, xf2, xf3),
             bi * local_sum);
}

inline __attribute__((always_inline)) float4
hc_unpack_act4(threadgroup const uint *act_sh, uint base_u) {
  const uint p0 = act_sh[base_u + 0u];
  const uint p1 = act_sh[base_u + 1u];
  return float4(as_type<float>((p0 & 0xFFFFu) << 16u),
                as_type<float>(p0 & 0xFFFF0000u),
                as_type<float>((p1 & 0xFFFFu) << 16u),
                as_type<float>(p1 & 0xFFFF0000u));
}

inline half4 hc_unpack_q8_h4(uint v) {
  return half4(as_type<half>(ushort(0x6400u | (v & 0xFFu))),
               as_type<half>(ushort(0x6400u | ((v >> 8u) & 0xFFu))),
               as_type<half>(ushort(0x6400u | ((v >> 16u) & 0xFFu))),
               as_type<half>(ushort(0x6400u | (v >> 24u))));
}

inline float hc_dot4_h4(float4 x, half4 w, float d) {
  d = fma(x.x, float(w.x), d);
  d = fma(x.y, float(w.y), d);
  d = fma(x.z, float(w.z), d);
  return fma(x.w, float(w.w), d);
}

inline __attribute__((always_inline)) void
hc_bt_accum_row(threadgroup const uint *act_row, uint base_u, half4 w0,
                half4 w1, half4 w2, half4 w3, float sc, float bi, uint g,
                thread float &acc_r, thread float &acc2_r) {
  const float4 xf0 = hc_unpack_act4(act_row, base_u + 0u);
  const float4 xf1 = hc_unpack_act4(act_row, base_u + 8u);
  const float4 xf2 = hc_unpack_act4(act_row, base_u + 16u);
  const float4 xf3 = hc_unpack_act4(act_row, base_u + 24u);
  const float local_sum = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
                          ((xf1.x + xf1.y) + (xf1.z + xf1.w)) +
                          ((xf2.x + xf2.y) + (xf2.z + xf2.w)) +
                          ((xf3.x + xf3.y) + (xf3.z + xf3.w));
  float d = hc_dot4_h4(xf0, w0, 0.0f);
  d = hc_dot4_h4(xf1, w1, d);
  d = hc_dot4_h4(xf2, w2, d);
  d = hc_dot4_h4(xf3, w3, d);
  float gv = fma(sc, d, bi * local_sum);
  gv += simd_shuffle_xor(gv, 1u);
  gv += simd_shuffle_xor(gv, 2u);
  if (g == 0u) {
    acc_r = gv;
  } else if (g == 1u) {
    acc_r += gv;
  } else if (g == 2u) {
    acc2_r = gv;
  } else if (g == 3u) {
    acc_r += (acc2_r + gv);
  } else {
    acc_r += gv;
  }
}

inline __attribute__((always_inline)) void
hc_bt_emit_row(device const bfloat *xn, device bfloat *mixed, uint r,
               uint out_row, uint h_base, uint k_l, uint lane, float acc_r) {
  constexpr uint H = 2560u, K = 10240u;
  float term = 0.0f;
  if (k_l == 0u) {
    const float u = float(bfloat(acc_r));
    const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
    term = float(bfloat(float(g_val) * float(xn[ulong(r) * K + out_row])));
  }
  const float t1 = simd_shuffle_down(term, 8u);
  const float t2 = simd_shuffle_down(term, 16u);
  const float t3 = simd_shuffle_down(term, 24u);
  const float mix_v = ((term + t1) + t2) + t3;
  const float mix_dh1 = simd_shuffle_down(mix_v, 4u);
  if (lane == 0u) {
    reinterpret_cast<device bfloat2 *>(mixed + ulong(r) * H)[h_base >> 1u] =
        bfloat2(bfloat(mix_v * 0.25f), bfloat(mix_dh1 * 0.25f));
  }
}

// Weight-reuse (T = 2..8) Q8 up + mix kernel for MTP verify / B=4.
// Grid: {32, (H / 8) * 4, 1} = 320 TGs x 128 threads (4 SGs/TG, 2 h-cols/SG),
// independent of rows. Stages BF16 act [rows, 320] in <= 5.0 KiB TG SRAM and
// reads up_w [10240, 320] ONCE across all rows with 100.0% active SIMD lanes
// (q_id = st * 2 + dh in 0..7, k_l = lane & 3 in 0..3), 2-shuffle quartet
// reduction, parallel 8-lane epilogue, and 0-ULP nax_v2 == rowsplit parity.
[[max_total_threads_per_threadgroup(128)]]
kernel void qwen4_hc_up_mix_q8_bt(device const bfloat *xn,
                                  device const bfloat *act,
                                  device const uchar *up_w,
                                  device const bfloat *up_s,
                                  device const bfloat *up_b,
                                  device bfloat *mixed,
                                  constant HcProjectionParams &p,
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint R = 320u, H = 2560u, K = 10240u, GS_U = 64u;
  constexpr uint GROUPS_R = R / GS_U;
  constexpr uint MAX_ROWS = 8u;

  const uint rows = p.rows;
  const uint tg_h = group.y;
  if (rows == 0u || rows > MAX_ROWS || tg_h >= H / 8u)
    return;

  const uint tid = sg * 32u + lane;
  threadgroup uint act_sh[MAX_ROWS][R / 2u];
  for (uint r = 0u; r < rows; ++r) {
    device const uint *act_r =
        reinterpret_cast<device const uint *>(act + ulong(r) * R);
    act_sh[r][tid] = act_r[tid];
    if (tid < (R / 2u - 128u)) {
      act_sh[r][128u + tid] = act_r[128u + tid];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint h_base = tg_h * 8u + sg * 2u;
  const uint q_id = lane >> 2u; // 0..7: 4 streams x 2 h-cols
  const uint st = q_id >> 1u;   // 0..3
  const uint dh = q_id & 1u;    // 0..1
  const uint k_l = lane & 3u;   // 0..3
  const uint h_col = h_base + dh;
  const uint out_row = st * H + h_col;

  const bool nax_v2 = (p.flags & 4u) != 0u;
  const uint row_bytes = p.up_stride;
  const uint rs_groups = row_bytes / GS_U;
  const ulong tile_n = ulong(st * 160u) + ulong(h_base >> 4u);
  const uint rn = (h_base & 15u) + dh;
  device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

  for (uint g = 0u; g < GROUPS_R; ++g) {
    uint4 cb;
    float sc, bi;
    if (nax_v2) {
      device const uchar *c_tile =
          up_w + (tile_n * GROUPS_R + ulong(g)) * 1024ul;
      cb = reinterpret_cast<device const uint4 *>(c_tile + ulong(rn) * 64ul)[k_l];
      const uint sbp = up_sb[ulong(g) * K + out_row];
      sc = as_type<float>((sbp & 0xFFFFu) << 16u);
      bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
    } else {
      const ulong nr = ulong(out_row);
      sc = float(up_s[nr * rs_groups + g]);
      bi = float(up_b[nr * rs_groups + g]) - 1024.0f * sc;
      device const uint *wu = reinterpret_cast<device const uint *>(
          up_w + nr * row_bytes + ulong(g) * GS_U);
      cb = uint4(wu[k_l], wu[4u + k_l], wu[8u + k_l], wu[12u + k_l]);
    }
    const half4 w0 = hc_unpack_q8_h4(cb.x);
    const half4 w1 = hc_unpack_q8_h4(cb.y);
    const half4 w2 = hc_unpack_q8_h4(cb.z);
    const half4 w3 = hc_unpack_q8_h4(cb.w);
    const uint base_u = g * 32u + k_l * 2u;

    hc_bt_accum_row(act_sh[0], base_u, w0, w1, w2, w3, sc, bi, g, a0, b0);
    if (rows > 1u)
      hc_bt_accum_row(act_sh[1], base_u, w0, w1, w2, w3, sc, bi, g, a1, b1);
    if (rows > 2u)
      hc_bt_accum_row(act_sh[2], base_u, w0, w1, w2, w3, sc, bi, g, a2, b2);
    if (rows > 3u)
      hc_bt_accum_row(act_sh[3], base_u, w0, w1, w2, w3, sc, bi, g, a3, b3);
    if (rows > 4u)
      hc_bt_accum_row(act_sh[4], base_u, w0, w1, w2, w3, sc, bi, g, a4, b4);
    if (rows > 5u)
      hc_bt_accum_row(act_sh[5], base_u, w0, w1, w2, w3, sc, bi, g, a5, b5);
    if (rows > 6u)
      hc_bt_accum_row(act_sh[6], base_u, w0, w1, w2, w3, sc, bi, g, a6, b6);
    if (rows > 7u)
      hc_bt_accum_row(act_sh[7], base_u, w0, w1, w2, w3, sc, bi, g, a7, b7);
  }

  hc_bt_emit_row(xn, mixed, 0u, out_row, h_base, k_l, lane, a0);
  if (rows > 1u)
    hc_bt_emit_row(xn, mixed, 1u, out_row, h_base, k_l, lane, a1);
  if (rows > 2u)
    hc_bt_emit_row(xn, mixed, 2u, out_row, h_base, k_l, lane, a2);
  if (rows > 3u)
    hc_bt_emit_row(xn, mixed, 3u, out_row, h_base, k_l, lane, a3);
  if (rows > 4u)
    hc_bt_emit_row(xn, mixed, 4u, out_row, h_base, k_l, lane, a4);
  if (rows > 5u)
    hc_bt_emit_row(xn, mixed, 5u, out_row, h_base, k_l, lane, a5);
  if (rows > 6u)
    hc_bt_emit_row(xn, mixed, 6u, out_row, h_base, k_l, lane, a6);
  if (rows > 7u)
    hc_bt_emit_row(xn, mixed, 7u, out_row, h_base, k_l, lane, a7);
}

// High-occupancy (80 TGs x 512 threads = 16 SGs/core on 80c M5 Ultra,
// 10 TGs x 512 threads on M4) T == 1 fused 1-dispatch HC mega-kernel.
// Achieves 100.0% active SIMD lanes (0 dead lanes) in BOTH Phase 1b and
// Phase 2, exact BF16 activations (zero lossy int8 act quant), 1,056 B TG SRAM,
// 0 B register spill, 0-ULP nax_v2 == rowsplit parity, and <= 1 BF16 ULP vs
// t80+t640. Supports both out-of-place and in-place hc_dst when deferred.
[[max_total_threads_per_threadgroup(512)]]
kernel void qwen4_hc_all_q8_t512(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, constant HcAllParams &p,
    uint3 group [[threadgroup_position_in_grid]],
    uint simdlane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  constexpr uint H = 2560u, HC = 4u, K = 10240u, R = 320u, GS = 64u;
  constexpr uint GROUPS = K / GS;
  constexpr uint GROUPS_S = H / GS;
  constexpr uint GROUPS_R = R / GS;
  constexpr uint NUM_BLKS = 80u;

  const uint tg = group.y;
  const uint num_tgs = p.num_tgs;
  if (p.rows != 1u || num_tgs == 0u || tg >= num_tgs)
    return;

  const uint lane = simdlane;
  const uint tid = sgi * 32u + lane;
  const uint s = sgi & 3u;     // 0..3: HC stream
  const uint k_q = sgi >> 2u;  // 0..3: 4 SGs per stream
  const bool deferred = (p.deferred != 0u);

  threadgroup float ss_sh[4][4];
  threadgroup float inv_sh[4];
  threadgroup float gate_sh[4];
  threadgroup float part[5][16];
  threadgroup uint act_packed_sh[R / 2u];

  // Phase 1a: Stream RMSNorm inverse-RMS across 4 SGs/stream (5 bfloat4/lane).
  const ulong stream_off = ulong(s) * H;
  device const bfloat4 *x4_p =
      reinterpret_cast<device const bfloat4 *>(hc_src + stream_off);
  device const bfloat4 *d4_p =
      reinterpret_cast<device const bfloat4 *>(delta);
  const float gate = deferred ? float(inj_buf[p.inj_in_off + s]) : 0.0f;

  float ss = 0.0f;
#pragma clang loop unroll(full)
  for (uint iter = 0u; iter < 5u; ++iter) {
    const uint i = iter * 128u + k_q * 32u + lane;
    bfloat4 xv = x4_p[i];
    if (deferred) {
      const bfloat4 dv = d4_p[i];
      xv = bfloat4(
          bfloat(float(xv.x) + float(bfloat(gate * float(dv.x)))),
          bfloat(float(xv.y) + float(bfloat(gate * float(dv.y)))),
          bfloat(float(xv.z) + float(bfloat(gate * float(dv.z)))),
          bfloat(float(xv.w) + float(bfloat(gate * float(dv.w)))));
    }
    const float4 fv = float4(xv);
    ss = fma(fv.x, fv.x, ss);
    ss = fma(fv.y, fv.y, ss);
    ss = fma(fv.z, fv.z, ss);
    ss = fma(fv.w, fv.w, ss);
  }
  const float ss_sg = simd_sum(ss);
  if (lane == 0u) {
    ss_sh[s][k_q] = ss_sg;
    if (k_q == 0u)
      gate_sh[s] = gate;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = precise::rsqrt(
      ((ss_sh[s][0] + ss_sh[s][1]) + (ss_sh[s][2] + ss_sh[s][3])) / float(H) +
      p.eps);
  if (k_q == 0u && lane == 0u) {
    inv_sh[s] = inv;
  }

  // Phase 1b: Q8 down projection (+ inject on r_blk < 4), 100% active lanes.
  // 16 SGs = 4 streams x 4 k_q slices (10 groups/SG):
  //   Step 0: 8 groups/SG (g_loc = k_q*8 + (lane>>2)), 4 rows/lane (32/32 lanes)
  //   Step 1: 2 groups/SG (g_loc = 32 + k_q*2 + (lane>>4)), 1 row/lane
  //           (dr = (lane>>2)&3, k_l = lane&3) (32/32 lanes).
  {
    const uint g_sub = lane >> 2u; // 0..7
    const uint k_l = lane & 3u;    // 0..3
    const uint half_g = lane >> 4u;
    const uint dr = (lane >> 2u) & 3u;
    device const uint *down_sb = reinterpret_cast<device const uint *>(down_s);
    device const uint *inj_sb = reinterpret_cast<device const uint *>(inject_s);

    for (uint r_blk = tg; r_blk < NUM_BLKS; r_blk += num_tgs) {
      const uint r_base = r_blk * 4u;
      const ulong tile_n = ulong(r_blk >> 2u);
      const uint rn0 = (r_blk & 3u) * 4u;
      const bool do_inj_blk = (p.inject != 0u) && (r_blk < HC);

      float res0 = 0.0f, res1 = 0.0f, res2 = 0.0f, res3 = 0.0f;
      float res_inj = 0.0f;

      // Step 0: groups [0..31] of stream s (8 groups/SG, all 4 rows per lane).
      {
        const uint g_loc = k_q * 8u + g_sub;
        const uint g = s * GROUPS_S + g_loc;
        const HcNormGroup4 ng = hc_load_norm_group4(
            hc_src, delta, nw, stream_off, g_loc, k_l, deferred, gate, inv);
        const float4 xf0 = ng.xf0, xf1 = ng.xf1, xf2 = ng.xf2, xf3 = ng.xf3;
        const float local_sum = ng.local_sum;

        if (p.flags & 1u) {
          device const uchar *c_tile =
              down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
          const uint4 sb4 = *reinterpret_cast<device const uint4 *>(
              down_sb + ulong(g) * R + r_base);
          {
            const float sc = as_type<float>((sb4.x & 0xFFFFu) << 16u);
            const float bi = as_type<float>(sb4.x & 0xFFFF0000u) - 1024.0f * sc;
            res0 = fma(sc, hc_q8_dot16_u4_v4(c_tile, rn0 + 0u, k_l, xf0, xf1, xf2, xf3),
                       bi * local_sum);
          }
          {
            const float sc = as_type<float>((sb4.y & 0xFFFFu) << 16u);
            const float bi = as_type<float>(sb4.y & 0xFFFF0000u) - 1024.0f * sc;
            res1 = fma(sc, hc_q8_dot16_u4_v4(c_tile, rn0 + 1u, k_l, xf0, xf1, xf2, xf3),
                       bi * local_sum);
          }
          {
            const float sc = as_type<float>((sb4.z & 0xFFFFu) << 16u);
            const float bi = as_type<float>(sb4.z & 0xFFFF0000u) - 1024.0f * sc;
            res2 = fma(sc, hc_q8_dot16_u4_v4(c_tile, rn0 + 2u, k_l, xf0, xf1, xf2, xf3),
                       bi * local_sum);
          }
          {
            const float sc = as_type<float>((sb4.w & 0xFFFFu) << 16u);
            const float bi = as_type<float>(sb4.w & 0xFFFF0000u) - 1024.0f * sc;
            res3 = fma(sc, hc_q8_dot16_u4_v4(c_tile, rn0 + 3u, k_l, xf0, xf1, xf2, xf3),
                       bi * local_sum);
          }
        } else {
          res0 = hc_rowsplit_down_row(down_w, down_s, down_b, r_base + 0u, g,
                                      k_l, xf0, xf1, xf2, xf3, local_sum);
          res1 = hc_rowsplit_down_row(down_w, down_s, down_b, r_base + 1u, g,
                                      k_l, xf0, xf1, xf2, xf3, local_sum);
          res2 = hc_rowsplit_down_row(down_w, down_s, down_b, r_base + 2u, g,
                                      k_l, xf0, xf1, xf2, xf3, local_sum);
          res3 = hc_rowsplit_down_row(down_w, down_s, down_b, r_base + 3u, g,
                                      k_l, xf0, xf1, xf2, xf3, local_sum);
        }

        if (do_inj_blk) {
          if (p.flags & 2u) {
            device const uchar *ci = inject_w + ulong(g) * 1024ul;
            const uint sbi = inj_sb[ulong(g) * 16ul + r_blk];
            const float sci = as_type<float>((sbi & 0xFFFFu) << 16u);
            const float bii =
                as_type<float>(sbi & 0xFFFF0000u) - 1024.0f * sci;
            res_inj = fma(sci, hc_q8_dot16_u4_v4(ci, r_blk, k_l, xf0, xf1, xf2, xf3),
                          bii * local_sum);
          } else {
            const ulong si_idx = ulong(r_blk) * GROUPS + ulong(g);
            const float sci = float(inject_s[si_idx]);
            const float bii = float(inject_b[si_idx]) - 1024.0f * sci;
            device const uchar *wgi =
                inject_w + ulong(r_blk) * K + ulong(g) * GS;
            res_inj = fma(sci, hc_q8_dot16_rowsplit_pi64_v4(wgi, k_l, xf0, xf1, xf2, xf3),
                          bii * local_sum);
          }
        }
      }

      // Step 1: remaining groups [32..39] of stream s (2 groups/SG, 1 row/lane).
      {
        const uint g_loc = 32u + k_q * 2u + half_g;
        const uint g = s * GROUPS_S + g_loc;
        const HcNormGroup4 ng = hc_load_norm_group4(
            hc_src, delta, nw, stream_off, g_loc, k_l, deferred, gate, inv);
        const float4 xf0 = ng.xf0, xf1 = ng.xf1, xf2 = ng.xf2, xf3 = ng.xf3;
        const float local_sum = ng.local_sum;

        float tail_v = 0.0f;
        if (p.flags & 1u) {
          device const uchar *c_tile =
              down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
          const uint sbp = down_sb[ulong(g) * R + r_base + dr];
          const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
          const float bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
          tail_v = fma(sc, hc_q8_dot16_u4_v4(c_tile, rn0 + dr, k_l, xf0, xf1, xf2, xf3),
                       bi * local_sum);
        } else {
          const ulong row_i = ulong(r_base + dr);
          const ulong s_idx = row_i * GROUPS + ulong(g);
          const float sc = float(down_s[s_idx]);
          const float bi = float(down_b[s_idx]) - 1024.0f * sc;
          device const uchar *wg = down_w + row_i * K + ulong(g) * GS;
          tail_v = fma(sc, hc_q8_dot16_rowsplit_pi64_v4(wg, k_l, xf0, xf1, xf2, xf3),
                       bi * local_sum);
        }
        res0 += (dr == 0u) ? tail_v : 0.0f;
        res1 += (dr == 1u) ? tail_v : 0.0f;
        res2 += (dr == 2u) ? tail_v : 0.0f;
        res3 += (dr == 3u) ? tail_v : 0.0f;

        if (do_inj_blk && dr == 0u) {
          if (p.flags & 2u) {
            device const uchar *ci = inject_w + ulong(g) * 1024ul;
            const uint sbi = inj_sb[ulong(g) * 16ul + r_blk];
            const float sci = as_type<float>((sbi & 0xFFFFu) << 16u);
            const float bii =
                as_type<float>(sbi & 0xFFFF0000u) - 1024.0f * sci;
            res_inj += fma(sci, hc_q8_dot16_u4_v4(ci, r_blk, k_l, xf0, xf1, xf2, xf3),
                           bii * local_sum);
          } else {
            const ulong si_idx = ulong(r_blk) * GROUPS + ulong(g);
            const float sci = float(inject_s[si_idx]);
            const float bii = float(inject_b[si_idx]) - 1024.0f * sci;
            device const uchar *wgi =
                inject_w + ulong(r_blk) * K + ulong(g) * GS;
            res_inj += fma(sci, hc_q8_dot16_rowsplit_pi64_v4(wgi, k_l, xf0, xf1, xf2, xf3),
                           bii * local_sum);
          }
        }
      }

      const float r0_sum = simd_sum(res0);
      const float r1_sum = simd_sum(res1);
      const float r2_sum = simd_sum(res2);
      const float r3_sum = simd_sum(res3);
      if (lane == 0u) {
        part[0][sgi] = r0_sum;
        part[1][sgi] = r1_sum;
        part[2][sgi] = r2_sum;
        part[3][sgi] = r3_sum;
      }
      if (do_inj_blk) {
        const float ri_sum = simd_sum(res_inj);
        if (lane == 0u)
          part[4][sgi] = ri_sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sgi == 0u) {
        auto sum16 = [&](uint slot) -> float {
          const float s0 = (part[slot][0] + part[slot][4]) +
                           (part[slot][8] + part[slot][12]);
          const float s1 = (part[slot][1] + part[slot][5]) +
                           (part[slot][9] + part[slot][13]);
          const float s2 = (part[slot][2] + part[slot][6]) +
                           (part[slot][10] + part[slot][14]);
          const float s3 = (part[slot][3] + part[slot][7]) +
                           (part[slot][11] + part[slot][15]);
          return (s0 + s1) + (s2 + s3);
        };
        if (lane < 2u) {
          const uint r0 = lane * 2u;
          const uint r1 = r0 + 1u;
          float v0 = float(bfloat(sum16(r0)));
          v0 = float(bfloat(v0 * 0.25f));
          const bfloat a0 = bfloat(v0 / (1.0f + metal::exp(-v0)));
          float v1 = float(bfloat(sum16(r1)));
          v1 = float(bfloat(v1 * 0.25f));
          const bfloat a1 = bfloat(v1 / (1.0f + metal::exp(-v1)));
          const uint packed =
              uint(as_type<ushort>(a0)) | (uint(as_type<ushort>(a1)) << 16u);
          atomic_store_explicit(&act_u32[r_blk * 2u + lane], packed,
                                memory_order_relaxed);
        } else if (do_inj_blk && lane == 2u) {
          float v = float(bfloat(sum16(4u)));
          v = float(bfloat(v * 0.25f));
          inj_buf[p.inj_out_off + r_blk] =
              bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
        }
      }
      if (r_blk + num_tgs < NUM_BLKS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Device-scope self-resetting generation grid barrier (all 512 threads).
  threadgroup_barrier(mem_flags::mem_device);
  if (num_tgs > 1u) {
    if (sgi == 0u && lane == 0u) {
      device atomic_uint *slot_p = sync_buf + ulong(p.sync_slot) * 16ul;
      const uint cur_gen =
          atomic_load_explicit(&slot_p[1], memory_order_relaxed);
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                          thread_scope_device);
      const uint prev =
          atomic_fetch_add_explicit(&slot_p[0], 1u, memory_order_relaxed);
      if (prev == num_tgs - 1u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
        atomic_store_explicit(&slot_p[0], 0u, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
        atomic_store_explicit(&slot_p[1], cur_gen + 1u, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
      } else {
        while (atomic_load_explicit(&slot_p[1], memory_order_relaxed) ==
               cur_gen) {
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  // Phase 2: Load act_u32[160] (640 B BF16 pairs) into TG SRAM, execute Q8
  // up_mix with 100.0% active SIMD lanes (q_id = st*2 + dh, k_l = lane&3),
  // 2-shuffle quartet reduction, parallel 8-lane epilogue + disjoint hc_dst.
  {
    if (tid < R / 2u) {
      act_packed_sh[tid] =
          atomic_load_explicit(&act_u32[tid], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool nax_v2 = (p.flags & 4u) != 0u;
    const uint row_bytes = p.up_stride;
    const uint rs_groups = row_bytes / GS;
    device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);

    const uint q_id = lane >> 2u; // 0..7: 4 streams x 2 h-cols
    const uint st = q_id >> 1u;   // 0..3
    const uint dh = q_id & 1u;    // 0..1
    const uint k_l = lane & 3u;   // 0..3
    const float inv_st = inv_sh[st];
    const float gate_st = gate_sh[st];

    for (uint u_blk = tg; u_blk < NUM_BLKS; u_blk += num_tgs) {
      const uint h_base = u_blk * 32u + sgi * 2u;
      const uint h_col = h_base + dh;
      const uint out_row = st * H + h_col;
      const ulong tile_n = ulong(st * 160u) + ulong(h_base >> 4u);
      const uint rn = (h_base & 15u) + dh;

      float acc = 0.0f;
#pragma clang loop unroll(full)
      for (uint g = 0u; g < GROUPS_R; ++g) {
        const uint base_u = g * 32u + k_l * 2u;
        const float4 xf0 = hc_unpack_act4(act_packed_sh, base_u + 0u);
        const float4 xf1 = hc_unpack_act4(act_packed_sh, base_u + 8u);
        const float4 xf2 = hc_unpack_act4(act_packed_sh, base_u + 16u);
        const float4 xf3 = hc_unpack_act4(act_packed_sh, base_u + 24u);
        const float local_sum =
            ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
            ((xf1.x + xf1.y) + (xf1.z + xf1.w)) +
            ((xf2.x + xf2.y) + (xf2.z + xf2.w)) +
            ((xf3.x + xf3.y) + (xf3.z + xf3.w));
        if (nax_v2) {
          device const uchar *c_tile =
              up_w + (tile_n * GROUPS_R + ulong(g)) * 1024ul;
          const uint sbp = up_sb[ulong(g) * K + out_row];
          const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
          const float bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
          acc += fma(sc, hc_q8_dot16_u4_v4(c_tile, rn, k_l, xf0, xf1, xf2, xf3),
                     bi * local_sum);
        } else {
          const ulong nr = ulong(out_row);
          const float sc = float(up_s[nr * rs_groups + g]);
          const float bi = float(up_b[nr * rs_groups + g]) - 1024.0f * sc;
          device const uchar *wg = up_w + nr * row_bytes + ulong(g) * GS;
          acc += fma(sc, hc_q8_dot16_rowsplit_pi64_v4(wg, k_l, xf0, xf1, xf2, xf3),
                     bi * local_sum);
        }
      }

      acc += simd_shuffle_xor(acc, 1u);
      acc += simd_shuffle_xor(acc, 2u);

      float term = 0.0f;
      if (k_l == 0u) {
        bfloat mv = hc_src[out_row];
        if (deferred) {
          mv = bfloat(float(mv) +
                      float(bfloat(gate_st * float(delta[h_col]))));
          hc_dst[out_row] = mv;
        }
        const float wv = float(nw[out_row]);
        bfloat yv;
        {
#pragma clang fp contract(off)
          yv = bfloat((1.0f + wv) * (float(mv) * inv_st));
        }
        const float u = float(bfloat(acc));
        const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
        term = float(bfloat(float(g_val) * float(yv)));
      }
      term += simd_shuffle_xor(term, 8u);
      term += simd_shuffle_xor(term, 16u);
      const float term_dh1 = simd_shuffle_down(term, 4u);
      if (lane == 0u) {
        reinterpret_cast<device bfloat2 *>(mixed)[h_base >> 1u] =
            bfloat2(bfloat(term * 0.25f), bfloat(term_dh1 * 0.25f));
      }
    }
  }
}
