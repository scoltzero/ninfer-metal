// ============================================================================
// [MODEL:Qwen4-35B-A3B] Physically Isolated <H = 2048u, R = 256u> 4-Stream
// Hyper-Connection Projection Kernels (*_h2048_r256).
//
// Included by qwen_forward.metal immediately after qwen4_hc_projection.metal.
// Keeping <H = 2560u, R = 320u> (Qwen3.8-Flash-Next) verbatim in
// qwen4_hc_projection.metal guarantees zero codegen/accuracy drift on
// Flash-Next while exposing all 19 dedicated *_h2048_r256 kernels for
// Qwen4-35B-A3B (64->80 TG split + t<=64 8-row bt).
// ============================================================================

namespace qwen4_hc_h2048 {

template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_down_inject_q8_tpl(
    device const bfloat *xn, device const uchar *down_w,
    device const bfloat *down_s, device const bfloat *down_b,
    device const uchar *inject_w, device const bfloat *inject_s,
    device const bfloat *inject_b, device bfloat *act, device bfloat *inj,
    constant HcProjectionParams &p,
    threadgroup float (&part)[8][8],
    uint3 group,
    uint simdlane,
    uint sgi) {
  constexpr uint HC = 4u, K = H * HC, GS = 64u;
  constexpr uint GROUPS = K / GS;

  const uint tg = group.y;
  const uint row = group.z;
  if (row >= p.rows)
    return;
  const uint sg = sgi;
  const uint lane = simdlane;
  const uint g_sub = lane >> 2u; // 0..7 (8 groups/iter)
  const uint k_l = lane & 3u;    // 0..3 (16 elems = 16B uint4/lane)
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
template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_norm_down_inject_q8_t80_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst, device bfloat *hc_normed,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device bfloat *act, device bfloat *inj_buf,
    constant HcNormDownParams &p,
    threadgroup float (&ss_sh)[4][2],
    threadgroup float (&part)[4][5],
    uint3 group,
    uint simdlane,
    uint sgi) {
  constexpr uint HC = 4u, K = H * HC, GS = 64u;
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
template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_up_mix_q8_tpl(device const bfloat *xn,
                               device const bfloat *act,
                               device const uchar *up_w,
                               device const bfloat *up_s,
                               device const bfloat *up_b, device bfloat *mixed,
                               constant HcProjectionParams &p,
                               uint3 group,
                               uint lane,
                               uint sg) {
  constexpr uint HC = 4u, K = H * HC, GS_U = 64u;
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
          const ulong tile_n = ulong(s * (H / 16u)) + tile_h;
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
template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_up_mix_q8_t640_tpl(device const bfloat *xn,
                                    device const bfloat *act,
                                    device const uchar *up_w,
                                    device const bfloat *up_s,
                                    device const bfloat *up_b,
                                    device bfloat *mixed,
                                    constant HcProjectionParams &p,
                                    uint3 group,
                                    uint lane) {
  constexpr uint HC = 4u, K = H * HC, GS_U = 64u;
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
        const ulong tile_n = ulong(s * (H / 16u)) + tile_h;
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

// Fast 4-way dr-group broadcast using 3 compile-time-constant simd_shuffle_xor
// butterfly ops (0 B extra SRAM, 2.5x faster on AGX than 4 dynamic simd_shuffle).
inline __attribute__((always_inline)) void
hc_bcast_dr4_xor(bfloat4 yv, uint dr, thread float4 &x0, thread float4 &x1,
                 thread float4 &x2, thread float4 &x3) {
  const uint2 p0 = as_type<uint2>(yv);
  const uint2 p1 = simd_shuffle_xor(p0, ushort(4u));
  const uint2 p2 = simd_shuffle_xor(p0, ushort(8u));
  const uint2 p3 = simd_shuffle_xor(p0, ushort(12u));
  const uint2 a = (dr & 1u) ? p1 : p0;
  const uint2 b = (dr & 1u) ? p0 : p1;
  const uint2 c = (dr & 1u) ? p3 : p2;
  const uint2 d = (dr & 1u) ? p2 : p3;
  x0 = float4(as_type<bfloat4>((dr & 2u) ? c : a));
  x1 = float4(as_type<bfloat4>((dr & 2u) ? d : b));
  x2 = float4(as_type<bfloat4>((dr & 2u) ? a : c));
  x3 = float4(as_type<bfloat4>((dr & 2u) ? b : d));
}

// Parallel 4-way dr-distributed Q8 dot over one 4-element quarter-lane
// (lane16 = (dr << 2) | k_l holds elements g*64 + dr*16 + k_l*4 + 0..3).
// Eliminates hc_bcast_dr4_xor and local_sum shuffles on inject, gives 100%
// lane utilization (4x less ALU) and bit-exact 0-ULP nax_v2 == rowsplit parity.
template <uint K>
inline __attribute__((always_inline)) float
hc_q8_inject_dot4_dr(device const uchar *inject_w, device const bfloat *inject_s,
                     device const bfloat *inject_b, uint row_idx, uint g,
                     uint dr, uint k_l, bool inj_nax_v2, float4 xf_raw,
                     float res_inj) {
  constexpr uint GS = 64u, GROUPS = K / GS;
  const float lsum = (xf_raw.x + xf_raw.y) + (xf_raw.z + xf_raw.w);
  uint u;
  float sci, bii;
  if (inj_nax_v2) {
    device const uchar *ci = inject_w + ulong(g) * 1024ul;
    u = reinterpret_cast<device const uint *>(
        ci + ulong(row_idx) * 64ul)[k_l * 4u + dr];
    const uint sbi = reinterpret_cast<device const uint *>(
        inject_s)[ulong(g) * 16ul + row_idx];
    sci = as_type<float>((sbi & 0xFFFFu) << 16u);
    bii = as_type<float>(sbi & 0xFFFF0000u) - 1024.0f * sci;
  } else {
    const ulong si_idx = ulong(row_idx) * GROUPS + ulong(g);
    sci = float(inject_s[si_idx]);
    bii = float(inject_b[si_idx]) - 1024.0f * sci;
    device const uint *wu = reinterpret_cast<device const uint *>(
        inject_w + ulong(row_idx) * K + ulong(g) * GS);
    u = wu[dr * 4u + k_l];
  }
  return res_inj + fma(sci, hc_q8_dot4_u8(u, xf_raw, 0.0f), bii * lsum);
}

// Coherent ABA-safe {arrived, gen} cross-TG device grid barrier for 1-dispatch
// HC kernels. When AllSgsWrote == false (Phase 1b -> Phase 2, where only
// sgi == 0u writes cross-TG payload act_u32 via device-coherent atomic stores),
// sgi == 0u orders its lanes with a lightweight simdgroup_barrier instead of a
// full 512-thread pre-barrier TG flush; when AllSgsWrote == true (Phase 1a ->
// Phase 1b in bt_t512 where all 16 SGs write coherent(device) hc_normed/hc_fwht),
// all SGs flush before lane 0 arrives. The last TG cuts critical-path cross-die
// device fences from 4 -> 2 (or native acq_rel/release/acquire atomics on Metal
// 4.1+ when __HAVE_PARTIAL_ORDER_ATOMIC__ is defined), and the trailing
// mem_device | mem_threadgroup barrier publishes both cross-TG payload and TG
// SRAM (such as lut2[256]).
template <bool AllSgsWrote = false>
inline __attribute__((always_inline)) void
hc_grid_barrier(device atomic_uint *sync_buf, uint sync_slot, uint num_tgs,
                uint sgi, uint lane) {
  if (AllSgsWrote && num_tgs > 1u) {
    threadgroup_barrier(mem_flags::mem_device);
  }
  if (num_tgs > 1u) {
    if (sgi == 0u) {
      if (!AllSgsWrote) {
        simdgroup_barrier(mem_flags::mem_device);
      }
      if (lane == 0u) {
        device atomic_uint *slot_p = sync_buf + ulong(sync_slot) * 16ul;
        const uint cur_gen =
            atomic_load_explicit(&slot_p[1], memory_order_relaxed);
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
        const uint prev = atomic_fetch_add_explicit(
            &slot_p[0], 1u, memory_order_acq_rel, mem_flags::mem_device);
        if (prev == num_tgs - 1u) {
          atomic_store_explicit(&slot_p[0], 0u, memory_order_relaxed);
          atomic_store_explicit(&slot_p[1], cur_gen + 1u, memory_order_release,
                                mem_flags::mem_device);
        } else {
          while (atomic_load_explicit(&slot_p[1], memory_order_relaxed) ==
                 cur_gen) {
          }
          (void)atomic_load_explicit(&slot_p[1], memory_order_acquire,
                                     mem_flags::mem_device);
        }
#else
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                            thread_scope_device);
        const uint prev =
            atomic_fetch_add_explicit(&slot_p[0], 1u, memory_order_relaxed);
        if (prev == num_tgs - 1u) {
          atomic_store_explicit(&slot_p[0], 0u, memory_order_relaxed);
          atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                              thread_scope_device);
          atomic_store_explicit(&slot_p[1], cur_gen + 1u, memory_order_relaxed);
        } else {
          while (atomic_load_explicit(&slot_p[1], memory_order_relaxed) ==
                 cur_gen) {
          }
          atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                              thread_scope_device);
        }
#endif
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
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
template <uint R> struct HcAllQ8Smem {
  float ss_sh[4][2];
  float inv_sh[8u][4];
  float gate_sh[8u][4];
  float part[4][6];
  uint act_packed_sh[R / 2u];
};

template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_all_q8_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, constant HcAllParams &p,
    threadgroup HcAllQ8Smem<R> &smem,
    uint3 group,
    uint simdlane,
    uint sgi) {
  constexpr uint HC = 4u, K = H * HC, GS = 64u;
  constexpr uint GROUPS = K / GS;
  constexpr uint GROUPS_S = H / GS;
  constexpr uint GROUPS_R = R / GS;
  constexpr uint MAX_ROWS = 8u;
  constexpr uint NUM_BLKS = R / 4u;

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

  threadgroup auto &ss_sh = smem.ss_sh;
  threadgroup auto &inv_sh = smem.inv_sh;
  threadgroup auto &gate_sh = smem.gate_sh;
  threadgroup auto &part = smem.part;
  threadgroup uint *act_packed_sh = smem.act_packed_sh;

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

          constexpr uint INJ_HALF_BLK = ((GROUPS_S / 8u + 1u) / 2u) * 8u;
          if (do_inj_blk && ((h_half == 0u) ? (blk < INJ_HALF_BLK) : (blk >= INJ_HALF_BLK))) {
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
                &act_u32[ulong(row) * ulong(R / 2u) + r_blk * 2u + lane], packed,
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
  hc_grid_barrier(sync_buf, p.sync_slot, num_tgs, sgi, lane);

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
            &act_u32[ulong(row) * ulong(R / 2u) + tid], memory_order_relaxed);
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
              const ulong tile_n = ulong(st * (H / 16u)) + tile_h;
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

inline __attribute__((always_inline)) bfloat4
hc_load_norm_bf4(device const bfloat4 *sb4, device const bfloat4 *db4,
                 device const bfloat4 *nb4, uint idx4, bool deferred,
                 float gate, float inv) {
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
  return yv;
}

template <uint K>
inline __attribute__((always_inline)) float
hc_rowsplit_down_row(device const uchar *down_w, device const bfloat *down_s,
                     device const bfloat *down_b, uint row_idx, uint g,
                     uint k_l, float4 xf0, float4 xf1, float4 xf2, float4 xf3,
                     float local_sum) {
  constexpr uint GS = 64u, GROUPS = K / GS;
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

template <uint K>
inline __attribute__((always_inline)) void
hc_bt_stage_row(device const bfloat *xn, threadgroup float (&mix_sh)[8][4][8],
                uint r, uint st, uint dh, uint out_row, uint k_l, float acc_r) {
  if (k_l == 0u) {
    const float u = float(bfloat(acc_r));
    const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
    mix_sh[r][st][dh] =
        float(bfloat(float(g_val) * float(xn[ulong(r) * K + out_row])));
  }
}

// Weight-reuse (T = 2..8) Q8 up + mix kernel for MTP verify / B=4.
// Grid: {32, (H / 8) * 4, 1} = 320 TGs x 128 threads (4 SGs/TG, 8 h-cols/TG),
// independent of rows. Stages BF16 act [rows, 320] in 5.0 KiB TG SRAM (aliased
// with epilogue mix_sh[8][4][8]) and reads up_w [10240, 320] ONCE across all
// rows with stream-homogeneous coalescing: st = sg (0..3, 1 SG per stream),
// dh = lane >> 2 (8 contiguous rows of ONE BN=16 c_tile = 512 B half-tile +
// 32 B up_sb per SIMD32), k_l = lane & 3, exact t640 group-tree & stream-sum
// order (0-ULP vs t640, 0-ULP nax_v2 == rowsplit, 0 AIR allocas / 0 B spill).
template <uint R> union HcUpMixBtSmem {
  uint act_sh[8u][R / 2u];
  float mix_sh[8u][4][8];
};

template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_up_mix_q8_bt_tpl(device const bfloat *xn,
                                  device const bfloat *act,
                                  device const uchar *up_w,
                                  device const bfloat *up_s,
                                  device const bfloat *up_b,
                                  device bfloat *mixed,
                                  constant HcProjectionParams &p,
                                  threadgroup HcUpMixBtSmem<R> &tg_mem,
                                  uint3 group,
                                  uint lane,
                                  uint sg) {
  constexpr uint K = H * 4u, GS_U = 64u;
  constexpr uint GROUPS_R = R / GS_U;
  constexpr uint MAX_ROWS = 8u;

  const uint rows = p.rows;
  const uint tg_h = group.y;
  if (rows == 0u || rows > MAX_ROWS || tg_h >= H / 8u)
    return;

  const uint tid = sg * 32u + lane;
  for (uint r = 0u; r < rows; ++r) {
    device const uint *act_r =
        reinterpret_cast<device const uint *>(act + ulong(r) * R);
    tg_mem.act_sh[r][tid] = act_r[tid];
    if (R > 256u && tid < (R / 2u - 128u)) {
      tg_mem.act_sh[r][128u + tid] = act_r[128u + tid];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Stream-homogeneous SIMD32 mapping: all 32 lanes read 1 contiguous 512 B
  // half-tile of ONE BN=16 c_tile and 32 B of up_sb from a single HC stream.
  const uint h_base = tg_h * 8u;
  const uint st = sg;         // 0..3: 1 SG per HC stream
  const uint dh = lane >> 2u; // 0..7: 8 contiguous rows in c_tile
  const uint k_l = lane & 3u; // 0..3: 4 contiguous uint4s = 64 B line
  const uint h_col = h_base + dh;
  const uint out_row = st * H + h_col;

  const bool nax_v2 = (p.flags & 4u) != 0u;
  const uint row_bytes = p.up_stride;
  const uint rs_groups = row_bytes / GS_U;
  const ulong tile_n = ulong(st * (H / 16u)) + ulong(tg_h >> 1u);
  const uint rn = ((tg_h & 1u) * 8u) + dh;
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

    hc_bt_accum_row(tg_mem.act_sh[0], base_u, w0, w1, w2, w3, sc, bi, g, a0, b0);
    if (rows > 1u)
      hc_bt_accum_row(tg_mem.act_sh[1], base_u, w0, w1, w2, w3, sc, bi, g, a1, b1);
    if (rows > 2u)
      hc_bt_accum_row(tg_mem.act_sh[2], base_u, w0, w1, w2, w3, sc, bi, g, a2, b2);
    if (rows > 3u)
      hc_bt_accum_row(tg_mem.act_sh[3], base_u, w0, w1, w2, w3, sc, bi, g, a3, b3);
    if (rows > 4u)
      hc_bt_accum_row(tg_mem.act_sh[4], base_u, w0, w1, w2, w3, sc, bi, g, a4, b4);
    if (rows > 5u)
      hc_bt_accum_row(tg_mem.act_sh[5], base_u, w0, w1, w2, w3, sc, bi, g, a5, b5);
    if (rows > 6u)
      hc_bt_accum_row(tg_mem.act_sh[6], base_u, w0, w1, w2, w3, sc, bi, g, a6, b6);
    if (rows > 7u)
      hc_bt_accum_row(tg_mem.act_sh[7], base_u, w0, w1, w2, w3, sc, bi, g, a7, b7);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  hc_bt_stage_row<K>(xn, tg_mem.mix_sh, 0u, st, dh, out_row, k_l, a0);
  if (rows > 1u)
    hc_bt_stage_row<K>(xn, tg_mem.mix_sh, 1u, st, dh, out_row, k_l, a1);
  if (rows > 2u)
    hc_bt_stage_row<K>(xn, tg_mem.mix_sh, 2u, st, dh, out_row, k_l, a2);
  if (rows > 3u)
    hc_bt_stage_row<K>(xn, tg_mem.mix_sh, 3u, st, dh, out_row, k_l, a3);
  if (rows > 4u)
    hc_bt_stage_row<K>(xn, tg_mem.mix_sh, 4u, st, dh, out_row, k_l, a4);
  if (rows > 5u)
    hc_bt_stage_row<K>(xn, tg_mem.mix_sh, 5u, st, dh, out_row, k_l, a5);
  if (rows > 6u)
    hc_bt_stage_row<K>(xn, tg_mem.mix_sh, 6u, st, dh, out_row, k_l, a6);
  if (rows > 7u)
    hc_bt_stage_row<K>(xn, tg_mem.mix_sh, 7u, st, dh, out_row, k_l, a7);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lane < 8u) {
    if (sg < rows) {
      const float mix_v =
          ((tg_mem.mix_sh[sg][0][lane] + tg_mem.mix_sh[sg][1][lane]) +
           tg_mem.mix_sh[sg][2][lane]) +
          tg_mem.mix_sh[sg][3][lane];
      mixed[ulong(sg) * H + h_base + lane] = bfloat(mix_v * 0.25f);
    }
    if (sg + 4u < rows) {
      const uint r2 = sg + 4u;
      const float mix_v =
          ((tg_mem.mix_sh[r2][0][lane] + tg_mem.mix_sh[r2][1][lane]) +
           tg_mem.mix_sh[r2][2][lane]) +
          tg_mem.mix_sh[r2][3][lane];
      mixed[ulong(r2) * H + h_base + lane] = bfloat(mix_v * 0.25f);
    }
  }
}

// High-occupancy (80 TGs x 512 threads = 16 SGs/core on 80c M5 Ultra,
// 10 TGs x 512 threads on M4) T == 1 fused 1-dispatch HC mega-kernel.
// Achieves 100.0% active SIMD lanes and coalesced tile reads in BOTH Phase 1b
// (5 iters x 2 adjacent K-groups x 4 contiguous rows) and Phase 2 (stream-
// homogeneous st = sgi >> 2, 8 contiguous rows of ONE BN=16 c_tile = 512 B
// half-tile + 32 B up_sb per SIMD32, 512 B mix_sh stream reduction), exact
// BF16 activations, 1,184 B TG SRAM, 0 AIR allocas / 0 B spill, 0-ULP
// nax_v2 == rowsplit parity, and <= 1 BF16 ULP vs t80+t640.
template <uint R> struct HcAllQ8T512Smem {
  union {
    struct {
      float ss_sh[4][4];
      float part[5][16];
    } p1;
    float mix_sh[4][32];
  } sh;
  float inv_sh[4];
  float gate_sh[4];
  uint act_packed_sh[R / 2u];
};

template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_all_q8_t512_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, constant HcAllParams &p,
    threadgroup HcAllQ8T512Smem<R> &smem,
    uint3 group,
    uint simdlane,
    uint sgi) {
  constexpr uint HC = 4u, K = H * HC, GS = 64u;
  constexpr uint GROUPS = K / GS;
  constexpr uint GROUPS_S = H / GS;
  constexpr uint GROUPS_R = R / GS;
  constexpr uint NUM_BLKS = R / 4u;

  const uint tg = group.y;
  const uint num_tgs = p.num_tgs;
  if (p.rows != 1u || num_tgs == 0u || tg >= num_tgs)
    return;

  const uint lane = simdlane;
  const uint tid = sgi * 32u + lane;
  const uint s = sgi & 3u;     // 0..3: HC stream
  const uint k_q = sgi >> 2u;  // 0..3: 4 SGs per stream
  const bool deferred = (p.deferred != 0u);

  threadgroup auto &sh = smem.sh;
  threadgroup float *inv_sh = smem.inv_sh;
  threadgroup float *gate_sh = smem.gate_sh;
  threadgroup uint *act_packed_sh = smem.act_packed_sh;

  // Phase 1a: Stream RMSNorm inverse-RMS across 4 SGs/stream (5 bfloat4/lane).
  const ulong stream_off = ulong(s) * H;
  device const bfloat4 *x4_p =
      reinterpret_cast<device const bfloat4 *>(hc_src + stream_off);
  device const bfloat4 *d4_p =
      reinterpret_cast<device const bfloat4 *>(delta);
  const float gate = deferred ? float(inj_buf[p.inj_in_off + s]) : 0.0f;

  float ss = 0.0f;
#pragma clang loop unroll(full)
  for (uint iter = 0u; iter < (H / 512u); ++iter) {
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
    sh.p1.ss_sh[s][k_q] = ss_sg;
    if (k_q == 0u)
      gate_sh[s] = gate;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = precise::rsqrt(
      ((sh.p1.ss_sh[s][0] + sh.p1.ss_sh[s][1]) +
       (sh.p1.ss_sh[s][2] + sh.p1.ss_sh[s][3])) /
          float(H) +
      p.eps);
  if (k_q == 0u && lane == 0u) {
    inv_sh[s] = inv;
  }

  // Phase 1b: Q8 down projection (+ inject on r_blk < 4), 100% active lanes.
  // 16 SGs = 4 streams x 4 k_q slices (10 contiguous K-groups/SG):
  //   5 iters x 2 adjacent K-groups (g_pair = lane >> 4) x 4 contiguous rows
  //   (dr = (lane >> 2) & 3) x 4 contiguous uint4s (k_l = lane & 3).
  // Cuts down_w / down_sb scatter 4x (2 adjacent tiles/SG vs 8) and uses 1
  // row accumulator register + 3-shuffle reduction across all 4 rows.
  {
    const uint g_pair = lane >> 4u;    // 0..1: 2 adjacent K-groups
    const uint dr = (lane >> 2u) & 3u; // 0..3: 4 contiguous rows in c_tile
    const uint k_l = lane & 3u;        // 0..3: 4 contiguous uint4s = 64 B line
    const uint lane16 = lane & 15u;
    const bool inj_nax_v2 = (p.flags & 2u) != 0u;
    device const uint *down_sb = reinterpret_cast<device const uint *>(down_s);

    if (R == 256u) {
      const uint total_blks = max(NUM_BLKS, min(num_tgs, R / 2u));
      const uint split4 = (R / 2u) - total_blks;
      const uint inj_blk0 = total_blks - HC;
      for (uint blk = tg; blk < total_blks; blk += num_tgs) {
        const bool has_p1 = (blk < split4);
        const uint p0 = has_p1 ? (blk * 2u) : (split4 + blk);
        const uint r_base = p0 * 2u;
        const uint dr_eff = has_p1 ? dr : (dr & 1u);
        const ulong tile_n = ulong(r_base >> 4u);
        const uint rn = (r_base & 15u) + dr_eff;
        const uint r_row = r_base + dr_eff;
        const bool do_inj_blk = (p.inject != 0u) && (blk >= inj_blk0);
        const uint inj_row = blk - inj_blk0;

        float res = 0.0f;
        float res_inj = 0.0f;

        for (uint it = 0u; it < (GROUPS_S / 8u); ++it) {
          const uint g_loc = k_q * (GROUPS_S / 4u) + it * 2u + g_pair;
          const uint g = s * GROUPS_S + g_loc;
          const uint gb = g_loc * GS;
          device const bfloat4 *sb4 = reinterpret_cast<device const bfloat4 *>(
              hc_src + stream_off + gb);
          device const bfloat4 *nb4 =
              reinterpret_cast<device const bfloat4 *>(nw + stream_off + gb);
          device const bfloat4 *db4 =
              reinterpret_cast<device const bfloat4 *>(delta + gb);
          const bfloat4 yv_me =
              hc_load_norm_bf4(sb4, db4, nb4, lane16, deferred, gate, inv);
          const float4 xf_me = float4(yv_me);
          if (do_inj_blk) {
            res_inj = hc_q8_inject_dot4_dr<K>(inject_w, inject_s, inject_b,
                                              inj_row, g, dr, k_l, inj_nax_v2,
                                              xf_me, res_inj);
          }
          float4 xf0, xf1, xf2, xf3;
          hc_bcast_dr4_xor(yv_me, dr, xf0, xf1, xf2, xf3);
          float local_sum = (xf_me.x + xf_me.y) + (xf_me.z + xf_me.w);
          local_sum += simd_shuffle_xor(local_sum, 4u);
          local_sum += simd_shuffle_xor(local_sum, 8u);

          if (p.flags & 1u) {
            device const uchar *c_tile =
                down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
            const uint sbp = down_sb[ulong(g) * R + r_row];
            const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
            const float bi =
                as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
            res += fma(sc,
                       hc_q8_dot16_u4_v4(c_tile, rn, k_l, xf0, xf1, xf2, xf3),
                       bi * local_sum);
          } else {
            res += hc_rowsplit_down_row<K>(down_w, down_s, down_b, r_row, g,
                                           k_l, xf0, xf1, xf2, xf3, local_sum);
          }
        }

        res += simd_shuffle_xor(res, 1u);
        res += simd_shuffle_xor(res, 2u);
        res += simd_shuffle_xor(res, 16u);
        if (g_pair == 0u && k_l == 0u) {
          sh.p1.part[dr][sgi] = res;
        }
        if (do_inj_blk) {
          const float ri_sum = simd_sum(res_inj);
          if (lane == 0u)
            sh.p1.part[4][sgi] = ri_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
          auto sum16 = [&](uint slot) -> float {
            const float s0 = (sh.p1.part[slot][0] + sh.p1.part[slot][4]) +
                             (sh.p1.part[slot][8] + sh.p1.part[slot][12]);
            const float s1 = (sh.p1.part[slot][1] + sh.p1.part[slot][5]) +
                             (sh.p1.part[slot][9] + sh.p1.part[slot][13]);
            const float s2 = (sh.p1.part[slot][2] + sh.p1.part[slot][6]) +
                             (sh.p1.part[slot][10] + sh.p1.part[slot][14]);
            const float s3 = (sh.p1.part[slot][3] + sh.p1.part[slot][7]) +
                             (sh.p1.part[slot][11] + sh.p1.part[slot][15]);
            return (s0 + s1) + (s2 + s3);
          };
          if (lane < (has_p1 ? 2u : 1u)) {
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
            atomic_store_explicit(&act_u32[p0 + lane], packed,
                                  memory_order_relaxed);
          } else if (do_inj_blk && lane == 2u) {
            float v = float(bfloat(sum16(4u)));
            v = float(bfloat(v * 0.25f));
            inj_buf[p.inj_out_off + inj_row] =
                bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
          }
        }
        if (blk + num_tgs < total_blks) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    } else {
      for (uint r_blk = tg; r_blk < NUM_BLKS; r_blk += num_tgs) {
        const uint r_base = r_blk * 4u;
        const ulong tile_n = ulong(r_blk >> 2u);
        const uint rn = (r_blk & 3u) * 4u + dr;
        const bool do_inj_blk = (p.inject != 0u) && (r_blk < HC);

        float res = 0.0f;
        float res_inj = 0.0f;

        for (uint it = 0u; it < (GROUPS_S / 8u); ++it) {
          const uint g_loc = k_q * (GROUPS_S / 4u) + it * 2u + g_pair;
          const uint g = s * GROUPS_S + g_loc;
          const uint gb = g_loc * GS;
          device const bfloat4 *sb4 = reinterpret_cast<device const bfloat4 *>(
              hc_src + stream_off + gb);
          device const bfloat4 *nb4 =
              reinterpret_cast<device const bfloat4 *>(nw + stream_off + gb);
          device const bfloat4 *db4 =
              reinterpret_cast<device const bfloat4 *>(delta + gb);
          // Cooperative 16-lane coalesced group load (1 bfloat4/lane, 0..15) +
          // compile-time-constant butterfly XOR broadcast across dr = 0..3 (0
          // dynamic simd_shuffle, 2.5x faster on AGX).
          const bfloat4 yv_me =
              hc_load_norm_bf4(sb4, db4, nb4, lane16, deferred, gate, inv);
          const float4 xf_me = float4(yv_me);
          if (do_inj_blk) {
            res_inj = hc_q8_inject_dot4_dr<K>(inject_w, inject_s, inject_b,
                                              r_blk, g, dr, k_l, inj_nax_v2,
                                              xf_me, res_inj);
          }
          float4 xf0, xf1, xf2, xf3;
          hc_bcast_dr4_xor(yv_me, dr, xf0, xf1, xf2, xf3);
          float local_sum = (xf_me.x + xf_me.y) + (xf_me.z + xf_me.w);
          local_sum += simd_shuffle_xor(local_sum, 4u);
          local_sum += simd_shuffle_xor(local_sum, 8u);

          if (p.flags & 1u) {
            device const uchar *c_tile =
                down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
            const uint sbp = down_sb[ulong(g) * R + r_base + dr];
            const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
            const float bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
            res += fma(sc, hc_q8_dot16_u4_v4(c_tile, rn, k_l, xf0, xf1, xf2, xf3),
                       bi * local_sum);
          } else {
            res += hc_rowsplit_down_row<K>(down_w, down_s, down_b, r_base + dr,
                                           g, k_l, xf0, xf1, xf2, xf3,
                                           local_sum);
          }
        }

        // 3-shuffle reduction across k_l (0..3) and g_pair (0..1) for all 4 rows.
        res += simd_shuffle_xor(res, 1u);
        res += simd_shuffle_xor(res, 2u);
        res += simd_shuffle_xor(res, 16u);
        if (g_pair == 0u && k_l == 0u) {
          sh.p1.part[dr][sgi] = res;
        }
        if (do_inj_blk) {
          const float ri_sum = simd_sum(res_inj);
          if (lane == 0u)
            sh.p1.part[4][sgi] = ri_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
          auto sum16 = [&](uint slot) -> float {
            const float s0 = (sh.p1.part[slot][0] + sh.p1.part[slot][4]) +
                             (sh.p1.part[slot][8] + sh.p1.part[slot][12]);
            const float s1 = (sh.p1.part[slot][1] + sh.p1.part[slot][5]) +
                             (sh.p1.part[slot][9] + sh.p1.part[slot][13]);
            const float s2 = (sh.p1.part[slot][2] + sh.p1.part[slot][6]) +
                             (sh.p1.part[slot][10] + sh.p1.part[slot][14]);
            const float s3 = (sh.p1.part[slot][3] + sh.p1.part[slot][7]) +
                             (sh.p1.part[slot][11] + sh.p1.part[slot][15]);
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
  }

  // Device-scope self-resetting generation grid barrier (all 512 threads).
  hc_grid_barrier(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  // Phase 2: Load act_u32[160] (640 B BF16 pairs) into TG SRAM, execute Q8
  // up_mix with stream-homogeneous coalescing: st = sgi >> 2 (4 SGs/stream),
  // sg_sub = sgi & 3, dh = lane >> 2 (8 contiguous rows of ONE BN=16 c_tile =
  // 512 B half-tile + 32 B up_sb per SIMD32), k_l = lane & 3, 2-shuffle
  // quartet reduction, coalesced hc_dst writeback, and 512 B mix_sh[4][32]
  // stream reduction + 64 B coalesced mixed[32] store.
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

    const uint st = sgi >> 2u;    // 0..3: 4 SGs per stream
    const uint sg_sub = sgi & 3u; // 0..3: 4 x 8-col slices = 32 h-cols/u_blk
    const uint dh = lane >> 2u;   // 0..7: 8 contiguous rows in c_tile
    const uint k_l = lane & 3u;   // 0..3: 4 contiguous uint4s = 64 B line
    const uint local_h = sg_sub * 8u + dh;
    const float inv_st = inv_sh[st];
    const float gate_st = gate_sh[st];

    if (R == 256u) {
      for (uint s8_base = tg; s8_base < (H / 8u); s8_base += num_tgs * 4u) {
        const uint slice8 = s8_base + sg_sub * num_tgs;
        const bool active_s8 = (slice8 < (H / 8u));
        const uint h_sg_base = slice8 * 8u;
        const uint h_col = h_sg_base + dh;
        const uint out_row = st * H + h_col;
        const ulong tile_n = ulong(st * (H / 16u)) + ulong(slice8 >> 1u);
        const uint rn = (slice8 & 1u) * 8u + dh;

        float acc = 0.0f;
        if (active_s8) {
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
              const float bi =
                  as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
              acc += fma(sc,
                         hc_q8_dot16_u4_v4(c_tile, rn, k_l, xf0, xf1, xf2, xf3),
                         bi * local_sum);
            } else {
              const ulong nr = ulong(out_row);
              const float sc = float(up_s[nr * rs_groups + g]);
              const float bi = float(up_b[nr * rs_groups + g]) - 1024.0f * sc;
              device const uchar *wg = up_w + nr * row_bytes + ulong(g) * GS;
              acc += fma(
                  sc, hc_q8_dot16_rowsplit_pi64_v4(wg, k_l, xf0, xf1, xf2, xf3),
                  bi * local_sum);
            }
          }
          acc += simd_shuffle_xor(acc, 1u);
          acc += simd_shuffle_xor(acc, 2u);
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
            sh.mix_sh[st][local_h] = float(bfloat(float(g_val) * float(yv)));
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
          const uint s8_out = s8_base + (lane >> 3u) * num_tgs;
          if (s8_out < (H / 8u)) {
            const float mix_v =
                ((sh.mix_sh[0][lane] + sh.mix_sh[1][lane]) +
                 sh.mix_sh[2][lane]) +
                sh.mix_sh[3][lane];
            mixed[s8_out * 8u + (lane & 7u)] = bfloat(mix_v * 0.25f);
          }
        }
        if (s8_base + num_tgs * 4u < (H / 8u)) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    } else {
      for (uint u_blk = tg; u_blk < NUM_BLKS; u_blk += num_tgs) {
        const uint h_sg_base = u_blk * 32u + sg_sub * 8u;
        const uint h_col = h_sg_base + dh;
        const uint out_row = st * H + h_col;
        const ulong tile_n = ulong(st * (H / 16u)) + ulong(h_sg_base >> 4u);
        const uint rn = (h_sg_base & 15u) + dh;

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
            acc += fma(sc,
                       hc_q8_dot16_rowsplit_pi64_v4(wg, k_l, xf0, xf1, xf2, xf3),
                       bi * local_sum);
          }
        }

        acc += simd_shuffle_xor(acc, 1u);
        acc += simd_shuffle_xor(acc, 2u);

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
          sh.mix_sh[st][local_h] = float(bfloat(float(g_val) * float(yv)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
          const float mix_v =
              ((sh.mix_sh[0][lane] + sh.mix_sh[1][lane]) + sh.mix_sh[2][lane]) +
              sh.mix_sh[3][lane];
          mixed[u_blk * 32u + lane] = bfloat(mix_v * 0.25f);
        }
        if (u_blk + num_tgs < NUM_BLKS) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  }
}

// ============================================================================
// Stage-2 P3a / Stage-2b: Mixed Q8 / MIVFP4e-Gauss (+ FWHT-64) HC Kernels
// ============================================================================
// Independent per-matrix format/FWHT flags (HcAllParams / HcNormDownParams /
// HcDownBtParams / HcProjectionParams `flags` field, backwards-compatible):
//   bit 0 (0x01): down   is Q8 oq_nax_lane_g64_v2 (when bit 3 == 0)
//   bit 1 (0x02): inject is Q8 oq_nax_lane_g64_v2 (else Q8 rowsplit)
//   bit 2 (0x04): up     is Q8 oq_nax_lane_g64_v2 (when bit 4 == 0)
//   bit 3 (0x08): down   is MIVFP4-gauss mivfp4_nax_lane_g64_v2 (512 B tiles)
//   bit 4 (0x10): up     is MIVFP4-gauss mivfp4_nax_lane_g64_v2 (512 B tiles)
//   bit 5 (0x20): down   applies exact FWHT-64 on normalized input
//   bit 6 (0x40): up     applies exact FWHT-64 on act_out [320] in TG SRAM
// Strictly preserves exact BF16-rounded float4 activations (no int8 act quant).
// Uses 1 KiB threadgroup half2 lut2[256] (empirically 2.8x faster than AGX
// dynamic simd_shuffle and 2.3x faster than register ALU) and fast hardware
// butterfly simd_shuffle_xor(..., CONST) broadcasts (2.5x faster than dynamic
// simd_shuffle(pk, base_lane + k)).

inline __attribute__((always_inline)) void
hc_mivfp4_init_lut2_gauss(threadgroup half2 *lut2, uint tid, uint stride) {
  for (uint idx = tid; idx < 256u; idx += stride) {
    lut2[idx] = half2(
        half(omlx_m5_mivfp4_decode_unit_f32<1u>(idx & 0xFu)),
        half(omlx_m5_mivfp4_decode_unit_f32<1u>(idx >> 4u)));
  }
}

inline __attribute__((always_inline)) half4 hc_mivfp4_decode_u4_h4(uint ms_u) {
  return as_type<half4>(ushort4(
             0x6400u | ((ms_u >> 16u) & 0xFu),
             0x6400u | ((ms_u >> 20u) & 0xFu),
             0x6400u | ((ms_u >> 24u) & 0xFu),
             0x6400u | ((ms_u >> 28u) & 0xFu))) -
         half4(1024.0h);
}

// Coalesced 8-byte uint2 MIVFP4-gauss dot over one 16-element pi64
// quarter-group in mivfp4_nax_lane_g64_v2 layout (512 B BN=16 tile, 0-ULP
// identical to pretiled_mivfp4_dot16_f32_lut_v2 in row_exact.metal).
inline __attribute__((always_inline)) float
hc_mivfp4_dot16_f32_lut_v2(uint2 cw, uint ms_u, float4 x0, float4 x1, float4 x2,
                           float4 x3, threadgroup const half2 *lut2) {
  const half4 uh = hc_mivfp4_decode_u4_h4(ms_u);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = float(uh.x) *
            fma(x0.w, float(p1.y),
                fma(x0.z, float(p1.x),
                    fma(x0.y, float(p0.y), x0.x * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(float(uh.y),
          fma(x1.w, float(p1.y),
              fma(x1.z, float(p1.x),
                  fma(x1.y, float(p0.y), x1.x * float(p0.x)))),
          d);
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(float(uh.z),
          fma(x2.w, float(p1.y),
              fma(x2.z, float(p1.x),
                  fma(x2.y, float(p0.y), x2.x * float(p0.x)))),
          d);
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  return fma(float(uh.w),
             fma(x3.w, float(p1.y),
                 fma(x3.z, float(p1.x),
                     fma(x3.y, float(p0.y), x3.x * float(p0.x)))),
             d);
}

// 16-lane aligned subgroup FWHT-64 (4 elements/lane: lane16 = (dr << 2) | k_l
// holds x[g*64 + dr*16 + k_l*4 + 0..3]). Executes exact 6-stage butterfly in
// stage order (bits 0,1,2,3,4,5) * 0.125f, matching omlx_m5_fwht64_sg32 to
// 0-ULP with 3.3x less ALU and 2x fewer shuffles than post-broadcast sub4.
inline __attribute__((always_inline)) float4
hc_fwht64_sub16_f4(float4 x, uint lane) {
  x = float4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
  x = float4(x.xy + x.zw, x.xy - x.zw);
  const float s1 = ((lane & 1u) == 0u) ? 1.0f : -1.0f;
  const float s2 = ((lane & 2u) == 0u) ? 1.0f : -1.0f;
  const float s4 = ((lane & 4u) == 0u) ? 1.0f : -1.0f;
  const float s8 = ((lane & 8u) == 0u) ? 1.0f : -1.0f;
  x = fma(s1, x, simd_shuffle_xor(x, ushort(1u)));
  x = fma(s2, x, simd_shuffle_xor(x, ushort(2u)));
  x = fma(s4, x, simd_shuffle_xor(x, ushort(4u)));
  x = fma(s8, x, simd_shuffle_xor(x, ushort(8u)));
  return x * 0.125f;
}

template <uint R>
struct HcAllMivfp4Smem {
  union {
    struct {
      float ss_sh[4][4];
      float part[5][16];
    } p1;
    float mix_sh[4][32];
  } sh;
  float inv_sh[4];
  float gate_sh[4];
  uint act_packed_sh[R / 2u];
  half2 lut2[256];
};

// Templated high-occupancy (80 TGs x 512 threads = 16 SGs/core on 80c M5 Ultra)
// T == 1 1-dispatch MIVFP4e-Gauss (+ FWHT-64) HC mega-kernel.
// PureMivfp4Fwht=true specializes the 100% P3 hot path (flags == 0x7A: MIVFP4+
// FWHT64 down & up, Q8-nax inject) with 0 runtime format branches and minimum
// register footprint; PureMivfp4Fwht=false supports all 128 mixed combos.
// [MODEL:Qwen4-35B-A3B] Mode 0 = Mixed general, Mode 1 = Pure MIVFP4+FWHT64,
// Mode 2 = Mixed (MIVFP4+FWHT64 down, Q8 oq_nax_lane_g64_v2 no-FWHT up) for 48/81 HC modules.
inline __attribute__((always_inline)) void
hc_q8_up_act_dot16_u4_streamed(device const uchar *c_tile, uint rn, uint k_l,
                               threadgroup const uint *act_packed_sh,
                               uint base_u, float sc, float bi,
                               thread float &acc) {
  const uint4 cb =
      reinterpret_cast<device const uint4 *>(c_tile + ulong(rn) * 64ul)[k_l];
  float d = 0.0f;
  float lsum = 0.0f;
#pragma clang loop unroll(full)
  for (uint w = 0u; w < 4u; ++w) {
    const float4 xf = hc_unpack_act4(act_packed_sh, base_u + w * 8u);
    const float s = (xf.x + xf.y) + (xf.z + xf.w);
    lsum = (w == 0u) ? s : (lsum + s);
    const uint v = cb[w];
    d = fma(xf.x, float(as_type<half>(ushort(0x6400u | (v & 0xFFu)))), d);
    d = fma(xf.y, float(as_type<half>(ushort(0x6400u | ((v >> 8u) & 0xFFu)))), d);
    d = fma(xf.z, float(as_type<half>(ushort(0x6400u | ((v >> 16u) & 0xFFu)))), d);
    d = fma(xf.w, float(as_type<half>(ushort(0x6400u | (v >> 24u)))), d);
  }
  acc += fma(sc, d, bi * lsum);
}

template <uint H, uint R, int Mode, bool EmitTap = false>
inline __attribute__((always_inline)) void hc_all_mivfp4_t512_impl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, constant HcAllParams &p,
    threadgroup HcAllMivfp4Smem<R> &smem, uint3 group, uint simdlane, uint sgi,
    device bfloat *tap_dst = nullptr) {
  constexpr uint HC = 4u, K = H * HC, GS = 64u;
  constexpr uint GROUPS = K / GS;
  constexpr uint GROUPS_S = H / GS;
  constexpr uint GROUPS_R = R / GS;
  constexpr uint NUM_BLKS = R / 4u;

  const uint tg = group.y;
  const uint num_tgs = p.num_tgs;
  if (p.rows != 1u || num_tgs == 0u || tg >= num_tgs)
    return;

  const uint lane = simdlane;
  const uint tid = sgi * 32u + lane;
  const uint s = sgi & 3u;     // 0..3: HC stream
  const uint k_q = sgi >> 2u;  // 0..3: 4 SGs per stream
  const bool deferred = (p.deferred != 0u);
  const bool down_mivfp4 = (Mode >= 1) ? true : ((p.flags & 8u) != 0u);
  const bool up_mivfp4 = (Mode == 1) ? true : ((Mode == 2) ? false : ((p.flags & 16u) != 0u));
  const bool down_fwht = (Mode >= 1) ? true : ((p.flags & 32u) != 0u);
  const bool up_fwht = (Mode == 1) ? true : ((Mode == 2) ? false : ((p.flags & 64u) != 0u));
  if (Mode >= 1) {
    (void)down_b;
    (void)up_b;
  }

  threadgroup auto &sh = smem.sh;
  threadgroup float *inv_sh = smem.inv_sh;
  threadgroup float *gate_sh = smem.gate_sh;
  threadgroup uint *act_packed_sh = smem.act_packed_sh;
  threadgroup half2 *lut2 = smem.lut2;

  // Populate 1 KiB MIVFP4-gauss LUT once (1 store for tid < 256), published by
  // Phase 1a's existing threadgroup_barrier with 0 extra barrier overhead.
  if (Mode >= 1 || down_mivfp4 || up_mivfp4) {
    hc_mivfp4_init_lut2_gauss(lut2, tid, 512u);
  }

  // Phase 1a: Stream RMSNorm inverse-RMS across 4 SGs/stream (5 bfloat4/lane).
  const ulong stream_off = ulong(s) * H;
  device const bfloat4 *x4_p =
      reinterpret_cast<device const bfloat4 *>(hc_src + stream_off);
  device const bfloat4 *d4_p =
      reinterpret_cast<device const bfloat4 *>(delta);
  const float gate = deferred ? float(inj_buf[p.inj_in_off + s]) : 0.0f;

  float ss = 0.0f;
#pragma clang loop unroll(full)
  for (uint iter = 0u; iter < (H / 512u); ++iter) {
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
    sh.p1.ss_sh[s][k_q] = ss_sg;
    if (k_q == 0u)
      gate_sh[s] = gate;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = precise::rsqrt(
      ((sh.p1.ss_sh[s][0] + sh.p1.ss_sh[s][1]) +
       (sh.p1.ss_sh[s][2] + sh.p1.ss_sh[s][3])) /
          float(H) +
      p.eps);
  if (k_q == 0u && lane == 0u) {
    inv_sh[s] = inv;
  }

  // Phase 1b: Mixed MIVFP4(+FWHT64)/Q8 down + Q8 inject, 100% active lanes.
  {
    const uint g_pair = lane >> 4u;    // 0..1: 2 adjacent K-groups
    const uint dr = (lane >> 2u) & 3u; // 0..3: 4 contiguous rows in c_tile
    const uint k_l = lane & 3u;        // 0..3: 4 contiguous quartets
    const uint lane16 = lane & 15u;
    // [MODEL:Qwen4-35B-A3B] Real Qwen4-35B-A3B-MIVFP4e stores 4-row block_inject_weight as oq_rowsplit_k128_v1 (flags bit 1 == 0).
    const bool inj_nax_v2 = (p.flags & 2u) != 0u;
    device const uint *down_sb = reinterpret_cast<device const uint *>(down_s);

    if (R == 256u) {
      const uint total_blks = max(NUM_BLKS, min(num_tgs, R / 2u));
      const uint split4 = (R / 2u) - total_blks;
      const uint inj_blk0 = total_blks - HC;
      for (uint blk = tg; blk < total_blks; blk += num_tgs) {
        const bool has_p1 = (blk < split4);
        const uint p0 = has_p1 ? (blk * 2u) : (split4 + blk);
        const uint r_base = p0 * 2u;
        const uint dr_eff = has_p1 ? dr : (dr & 1u);
        const ulong tile_n = ulong(r_base >> 4u);
        const uint rn = (r_base & 15u) + dr_eff;
        const uint r_row = r_base + dr_eff;
        const bool do_inj_blk = (p.inject != 0u) && (blk >= inj_blk0);
        const uint inj_row = blk - inj_blk0;

        float res = 0.0f;
        float res_inj = 0.0f;

        for (uint it = 0u; it < (GROUPS_S / 8u); ++it) {
          const uint g_loc = k_q * (GROUPS_S / 4u) + it * 2u + g_pair;
          const uint g = s * GROUPS_S + g_loc;
          const uint gb = g_loc * GS;
          device const bfloat4 *sb4 = reinterpret_cast<device const bfloat4 *>(
              hc_src + stream_off + gb);
          device const bfloat4 *nb4 =
              reinterpret_cast<device const bfloat4 *>(nw + stream_off + gb);
          device const bfloat4 *db4 =
              reinterpret_cast<device const bfloat4 *>(delta + gb);
          uint2 dn_cw = uint2(0u);
          uint dn_ms = 0u;
          if (down_mivfp4) {
            device const uchar *c_tile =
                down_w + (tile_n * GROUPS + ulong(g)) * 512ul;
            dn_cw = reinterpret_cast<device const uint2 *>(
                c_tile + ulong(rn) * 32ul)[k_l];
            dn_ms = down_sb[ulong(g) * R + r_row];
          }
          const bfloat4 yv_me =
              hc_load_norm_bf4(sb4, db4, nb4, lane16, deferred, gate, inv);

          if (do_inj_blk) {
            res_inj = hc_q8_inject_dot4_dr<K>(inject_w, inject_s, inject_b,
                                              inj_row, g, dr, k_l, inj_nax_v2,
                                              float4(yv_me), res_inj);
          }

          const bfloat4 yv_dn =
              down_fwht ? bfloat4(hc_fwht64_sub16_f4(float4(yv_me), lane))
                        : yv_me;
          float4 xf0, xf1, xf2, xf3;
          hc_bcast_dr4_xor(yv_dn, dr, xf0, xf1, xf2, xf3);

          if (Mode >= 1) {
            const float sc = as_type<float>((dn_ms & 0xFFFFu) << 16u);
            res = fma(sc,
                      hc_mivfp4_dot16_f32_lut_v2(dn_cw, dn_ms, xf0, xf1, xf2,
                                                 xf3, lut2),
                      res);
          } else if (down_mivfp4) {
            const float sc = as_type<float>((dn_ms & 0xFFFFu) << 16u);
            res = fma(sc,
                      hc_mivfp4_dot16_f32_lut_v2(dn_cw, dn_ms, xf0, xf1, xf2,
                                                 xf3, lut2),
                      res);
          } else {
            const float4 xf_dn = float4(yv_dn);
            float local_sum = (xf_dn.x + xf_dn.y) + (xf_dn.z + xf_dn.w);
            local_sum += simd_shuffle_xor(local_sum, 4u);
            local_sum += simd_shuffle_xor(local_sum, 8u);
            if (p.flags & 1u) {
              device const uchar *c_tile =
                  down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
              const uint sbp = down_sb[ulong(g) * R + r_row];
              const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
              const float bi =
                  as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
              res += fma(
                  sc, hc_q8_dot16_u4_v4(c_tile, rn, k_l, xf0, xf1, xf2, xf3),
                  bi * local_sum);
            } else {
              res += hc_rowsplit_down_row<K>(down_w, down_s, down_b, r_row, g,
                                             k_l, xf0, xf1, xf2, xf3,
                                             local_sum);
            }
          }
        }

        res += simd_shuffle_xor(res, 1u);
        res += simd_shuffle_xor(res, 2u);
        res += simd_shuffle_xor(res, 16u);
        if (g_pair == 0u && k_l == 0u) {
          sh.p1.part[dr][sgi] = res;
        }
        if (do_inj_blk) {
          const float ri_sum = simd_sum(res_inj);
          if (lane == 0u)
            sh.p1.part[4][sgi] = ri_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
          auto sum16 = [&](uint slot) -> float {
            const float s0 = (sh.p1.part[slot][0] + sh.p1.part[slot][4]) +
                             (sh.p1.part[slot][8] + sh.p1.part[slot][12]);
            const float s1 = (sh.p1.part[slot][1] + sh.p1.part[slot][5]) +
                             (sh.p1.part[slot][9] + sh.p1.part[slot][13]);
            const float s2 = (sh.p1.part[slot][2] + sh.p1.part[slot][6]) +
                             (sh.p1.part[slot][10] + sh.p1.part[slot][14]);
            const float s3 = (sh.p1.part[slot][3] + sh.p1.part[slot][7]) +
                             (sh.p1.part[slot][11] + sh.p1.part[slot][15]);
            return (s0 + s1) + (s2 + s3);
          };
          if (lane < (has_p1 ? 2u : 1u)) {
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
            atomic_store_explicit(&act_u32[p0 + lane], packed,
                                  memory_order_relaxed);
          } else if (do_inj_blk && lane == 2u) {
            float v = float(bfloat(sum16(4u)));
            v = float(bfloat(v * 0.25f));
            inj_buf[p.inj_out_off + inj_row] =
                bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
          }
        }
        if (blk + num_tgs < total_blks) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    } else {
      for (uint r_blk = tg; r_blk < NUM_BLKS; r_blk += num_tgs) {
        const uint r_base = r_blk * 4u;
        const ulong tile_n = ulong(r_blk >> 2u);
        const uint rn = (r_blk & 3u) * 4u + dr;
        const bool do_inj_blk = (p.inject != 0u) && (r_blk < HC);

        float res = 0.0f;
        float res_inj = 0.0f;

        for (uint it = 0u; it < (GROUPS_S / 8u); ++it) {
          const uint g_loc = k_q * (GROUPS_S / 4u) + it * 2u + g_pair;
          const uint g = s * GROUPS_S + g_loc;
          const uint gb = g_loc * GS;
          device const bfloat4 *sb4 = reinterpret_cast<device const bfloat4 *>(
              hc_src + stream_off + gb);
          device const bfloat4 *nb4 =
              reinterpret_cast<device const bfloat4 *>(nw + stream_off + gb);
          device const bfloat4 *db4 =
              reinterpret_cast<device const bfloat4 *>(delta + gb);
          // Hoist MIVFP4 down_w/down_sb loads ahead of norm/FWHT so DRAM latency
          // overlaps with hc_load_norm_bf4 + hc_fwht64_sub16_f4.
          uint2 dn_cw = uint2(0u);
          uint dn_ms = 0u;
          if (down_mivfp4) {
            device const uchar *c_tile =
                down_w + (tile_n * GROUPS + ulong(g)) * 512ul;
            dn_cw = reinterpret_cast<device const uint2 *>(
                c_tile + ulong(rn) * 32ul)[k_l];
            dn_ms = down_sb[ulong(g) * R + r_base + dr];
          }
          const bfloat4 yv_me =
              hc_load_norm_bf4(sb4, db4, nb4, lane16, deferred, gate, inv);

          // Parallel 4-way dr-distributed Q8 inject (0 broadcast shuffles, 4x
          // less ALU, eliminates TGs 0..3 pre-barrier straggler tax).
          if (do_inj_blk) {
            res_inj = hc_q8_inject_dot4_dr<K>(inject_w, inject_s, inject_b,
                                              r_blk, g, dr, k_l, inj_nax_v2,
                                              float4(yv_me), res_inj);
          }

          // Exact cooperative 16-lane FWHT-64 (when down_fwht) + BF16 rounding,
          // followed by fast 3-op hardware butterfly XOR broadcast across dr=0..3.
          const bfloat4 yv_dn =
              down_fwht ? bfloat4(hc_fwht64_sub16_f4(float4(yv_me), lane))
                        : yv_me;
          float4 xf0, xf1, xf2, xf3;
          hc_bcast_dr4_xor(yv_dn, dr, xf0, xf1, xf2, xf3);

          if (Mode >= 1) {
            const float sc = as_type<float>((dn_ms & 0xFFFFu) << 16u);
            res = fma(sc,
                      hc_mivfp4_dot16_f32_lut_v2(dn_cw, dn_ms, xf0, xf1, xf2,
                                                 xf3, lut2),
                      res);
          } else if (down_mivfp4) {
            const float sc = as_type<float>((dn_ms & 0xFFFFu) << 16u);
            res = fma(sc,
                      hc_mivfp4_dot16_f32_lut_v2(dn_cw, dn_ms, xf0, xf1, xf2,
                                                 xf3, lut2),
                      res);
          } else {
            const float4 xf_dn = float4(yv_dn);
            float local_sum = (xf_dn.x + xf_dn.y) + (xf_dn.z + xf_dn.w);
            local_sum += simd_shuffle_xor(local_sum, 4u);
            local_sum += simd_shuffle_xor(local_sum, 8u);
            if (p.flags & 1u) {
              device const uchar *c_tile =
                  down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
              const uint sbp = down_sb[ulong(g) * R + r_base + dr];
              const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
              const float bi =
                  as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
              res += fma(
                  sc, hc_q8_dot16_u4_v4(c_tile, rn, k_l, xf0, xf1, xf2, xf3),
                  bi * local_sum);
            } else {
              res += hc_rowsplit_down_row<K>(down_w, down_s, down_b,
                                             r_base + dr, g, k_l, xf0, xf1, xf2,
                                             xf3, local_sum);
            }
          }
        }

        res += simd_shuffle_xor(res, 1u);
        res += simd_shuffle_xor(res, 2u);
        res += simd_shuffle_xor(res, 16u);
        if (g_pair == 0u && k_l == 0u) {
          sh.p1.part[dr][sgi] = res;
        }
        if (do_inj_blk) {
          const float ri_sum = simd_sum(res_inj);
          if (lane == 0u)
            sh.p1.part[4][sgi] = ri_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
          auto sum16 = [&](uint slot) -> float {
            const float s0 = (sh.p1.part[slot][0] + sh.p1.part[slot][4]) +
                             (sh.p1.part[slot][8] + sh.p1.part[slot][12]);
            const float s1 = (sh.p1.part[slot][1] + sh.p1.part[slot][5]) +
                             (sh.p1.part[slot][9] + sh.p1.part[slot][13]);
            const float s2 = (sh.p1.part[slot][2] + sh.p1.part[slot][6]) +
                             (sh.p1.part[slot][10] + sh.p1.part[slot][14]);
            const float s3 = (sh.p1.part[slot][3] + sh.p1.part[slot][7]) +
                             (sh.p1.part[slot][11] + sh.p1.part[slot][15]);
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
  }

  // Device-scope self-resetting generation grid barrier (all 512 threads).
  hc_grid_barrier(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  // Phase 2: Load act_u32[160] (5 SGs x 32 lanes = 5 groups of 64), apply
  // optional FWHT-64 ONCE in TG SRAM, then run stream-homogeneous MIVFP4 / Q8
  // up_mix + coalesced hc_dst writeback + 512 B mix_sh[4][32] reduction.
  {
    if (sgi < GROUPS_R) {
      uint pk = atomic_load_explicit(&act_u32[tid], memory_order_relaxed);
      if (Mode != 2) {
        if (up_fwht) {
          float v0 = as_type<float>((pk & 0xFFFFu) << 16u);
          float v1 = as_type<float>(pk & 0xFFFF0000u);
          omlx_m5_fwht64_sg32(v0, v1, lane);
          pk = uint(as_type<ushort>(bfloat(v0))) |
               (uint(as_type<ushort>(bfloat(v1))) << 16u);
        }
      }
      act_packed_sh[tid] = pk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool up_nax_v2 = (Mode == 2) ? true : ((p.flags & 4u) != 0u);
    const uint row_bytes = p.up_stride;
    const uint rs_groups = row_bytes / GS;
    device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);

    const uint st = sgi >> 2u;    // 0..3: 4 SGs per stream
    const uint sg_sub = sgi & 3u; // 0..3: 4 x 8-col slices = 32 h-cols/u_blk
    const uint dh = lane >> 2u;   // 0..7: 8 contiguous rows in c_tile
    const uint k_l = lane & 3u;   // 0..3: 4 contiguous quartets
    const uint local_h = sg_sub * 8u + dh;
    const float inv_st = inv_sh[st];
    const float gate_st = gate_sh[st];

    if (R == 256u) {
      for (uint s8_base = tg; s8_base < (H / 8u); s8_base += num_tgs * 4u) {
        const uint slice8 = s8_base + sg_sub * num_tgs;
        const bool active_s8 = (slice8 < (H / 8u));
        const uint h_sg_base = slice8 * 8u;
        const uint h_col = h_sg_base + dh;
        const uint out_row = st * H + h_col;
        const ulong tile_n = ulong(st * (H / 16u)) + ulong(slice8 >> 1u);
        const uint rn = (slice8 & 1u) * 8u + dh;

        float acc = 0.0f;
        if (active_s8) {
          if (Mode == 2) {
#pragma clang loop unroll(full)
            for (uint g = 0u; g < GROUPS_R; ++g) {
              const uint base_u = g * 32u + k_l * 2u;
              device const uchar *c_tile =
                  up_w + (tile_n * GROUPS_R + ulong(g)) * 1024ul;
              const uint sbp = up_sb[ulong(g) * K + out_row];
              const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
              const float bi =
                  as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
              hc_q8_up_act_dot16_u4_streamed(c_tile, rn, k_l, act_packed_sh,
                                             base_u, sc, bi, acc);
            }
          } else if (Mode == 1) {
#pragma clang loop unroll(full)
            for (uint g = 0u; g < GROUPS_R; ++g) {
              const uint base_u = g * 32u + k_l * 2u;
              const float4 xf0 = hc_unpack_act4(act_packed_sh, base_u + 0u);
              const float4 xf1 = hc_unpack_act4(act_packed_sh, base_u + 8u);
              const float4 xf2 = hc_unpack_act4(act_packed_sh, base_u + 16u);
              const float4 xf3 = hc_unpack_act4(act_packed_sh, base_u + 24u);
              device const uchar *c_tile =
                  up_w + (tile_n * GROUPS_R + ulong(g)) * 512ul;
              const uint2 cw = reinterpret_cast<device const uint2 *>(
                  c_tile + ulong(rn) * 32ul)[k_l];
              const uint ms = up_sb[ulong(g) * K + out_row];
              const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
              acc = fma(
                  sc,
                  hc_mivfp4_dot16_f32_lut_v2(cw, ms, xf0, xf1, xf2, xf3, lut2),
                  acc);
            }
          } else if (up_mivfp4) {
#pragma clang loop unroll(full)
            for (uint g = 0u; g < GROUPS_R; ++g) {
              const uint base_u = g * 32u + k_l * 2u;
              const float4 xf0 = hc_unpack_act4(act_packed_sh, base_u + 0u);
              const float4 xf1 = hc_unpack_act4(act_packed_sh, base_u + 8u);
              const float4 xf2 = hc_unpack_act4(act_packed_sh, base_u + 16u);
              const float4 xf3 = hc_unpack_act4(act_packed_sh, base_u + 24u);
              device const uchar *c_tile =
                  up_w + (tile_n * GROUPS_R + ulong(g)) * 512ul;
              const uint2 cw = reinterpret_cast<device const uint2 *>(
                  c_tile + ulong(rn) * 32ul)[k_l];
              const uint ms = up_sb[ulong(g) * K + out_row];
              const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
              acc = fma(
                  sc,
                  hc_mivfp4_dot16_f32_lut_v2(cw, ms, xf0, xf1, xf2, xf3, lut2),
                  acc);
            }
          } else {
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
              if (up_nax_v2) {
                device const uchar *c_tile =
                    up_w + (tile_n * GROUPS_R + ulong(g)) * 1024ul;
                const uint sbp = up_sb[ulong(g) * K + out_row];
                const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
                const float bi =
                    as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
                acc += fma(
                    sc, hc_q8_dot16_u4_v4(c_tile, rn, k_l, xf0, xf1, xf2, xf3),
                    bi * local_sum);
              } else {
                const ulong nr = ulong(out_row);
                const float sc = float(up_s[nr * rs_groups + g]);
                const float bi =
                    float(up_b[nr * rs_groups + g]) - 1024.0f * sc;
                device const uchar *wg = up_w + nr * row_bytes + ulong(g) * GS;
                acc += fma(sc,
                           hc_q8_dot16_rowsplit_pi64_v4(wg, k_l, xf0, xf1, xf2,
                                                        xf3),
                           bi * local_sum);
              }
            }
          }
          acc += simd_shuffle_xor(acc, 1u);
          acc += simd_shuffle_xor(acc, 2u);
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
            sh.mix_sh[st][local_h] = float(bfloat(float(g_val) * float(yv)));
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
          const uint s8_out = s8_base + (lane >> 3u) * num_tgs;
          if (s8_out < (H / 8u)) {
            const float mix_v =
                ((sh.mix_sh[0][lane] + sh.mix_sh[1][lane]) +
                 sh.mix_sh[2][lane]) +
                sh.mix_sh[3][lane];
            const uint col = s8_out * 8u + (lane & 7u);
            const bfloat out_bf = bfloat(mix_v * 0.25f);
            mixed[col] = out_bf;
            if (EmitTap) {
              if ((p.flags & 0x8000u) != 0u) {
                const uint tap_idx = p.flags >> 24u;
                tap_dst[ulong(tap_idx) * H + col] = out_bf;
              }
            }
          }
        }
        if (s8_base + num_tgs * 4u < (H / 8u)) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    } else {
      for (uint u_blk = tg; u_blk < NUM_BLKS; u_blk += num_tgs) {
        const uint h_sg_base = u_blk * 32u + sg_sub * 8u;
        const uint h_col = h_sg_base + dh;
        const uint out_row = st * H + h_col;
        const ulong tile_n = ulong(st * (H / 16u)) + ulong(h_sg_base >> 4u);
        const uint rn = (h_sg_base & 15u) + dh;

        float acc = 0.0f;
        if (up_mivfp4) {
#pragma clang loop unroll(full)
          for (uint g = 0u; g < GROUPS_R; ++g) {
            const uint base_u = g * 32u + k_l * 2u;
            const float4 xf0 = hc_unpack_act4(act_packed_sh, base_u + 0u);
            const float4 xf1 = hc_unpack_act4(act_packed_sh, base_u + 8u);
            const float4 xf2 = hc_unpack_act4(act_packed_sh, base_u + 16u);
            const float4 xf3 = hc_unpack_act4(act_packed_sh, base_u + 24u);
            device const uchar *c_tile =
                up_w + (tile_n * GROUPS_R + ulong(g)) * 512ul;
            const uint2 cw = reinterpret_cast<device const uint2 *>(
                c_tile + ulong(rn) * 32ul)[k_l];
            const uint ms = up_sb[ulong(g) * K + out_row];
            const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
            acc = fma(sc,
                      hc_mivfp4_dot16_f32_lut_v2(cw, ms, xf0, xf1, xf2, xf3,
                                                 lut2),
                      acc);
          }
        } else if (Mode != 1) {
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
            if (up_nax_v2) {
              device const uchar *c_tile =
                  up_w + (tile_n * GROUPS_R + ulong(g)) * 1024ul;
              const uint sbp = up_sb[ulong(g) * K + out_row];
              const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
              const float bi =
                  as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
              acc += fma(
                  sc, hc_q8_dot16_u4_v4(c_tile, rn, k_l, xf0, xf1, xf2, xf3),
                  bi * local_sum);
            } else {
              const ulong nr = ulong(out_row);
              const float sc = float(up_s[nr * rs_groups + g]);
              const float bi = float(up_b[nr * rs_groups + g]) - 1024.0f * sc;
              device const uchar *wg = up_w + nr * row_bytes + ulong(g) * GS;
              acc += fma(
                  sc, hc_q8_dot16_rowsplit_pi64_v4(wg, k_l, xf0, xf1, xf2, xf3),
                  bi * local_sum);
            }
          }
        }

        acc += simd_shuffle_xor(acc, 1u);
        acc += simd_shuffle_xor(acc, 2u);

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
          sh.mix_sh[st][local_h] = float(bfloat(float(g_val) * float(yv)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
          const float mix_v =
              ((sh.mix_sh[0][lane] + sh.mix_sh[1][lane]) + sh.mix_sh[2][lane]) +
              sh.mix_sh[3][lane];
          const uint col = u_blk * 32u + lane;
          const bfloat out_bf = bfloat(mix_v * 0.25f);
          mixed[col] = out_bf;
          if (EmitTap) {
            if ((p.flags & 0x8000u) != 0u) {
              const uint tap_idx = p.flags >> 24u;
              tap_dst[ulong(tap_idx) * H + col] = out_bf;
            }
          }
        }
        if (u_blk + num_tgs < NUM_BLKS) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  }
}

template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_all_mivfp4_t512_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, constant HcAllParams &p,
    threadgroup HcAllMivfp4Smem<R> &smem,
    uint3 group,
    uint simdlane,
    uint sgi) {
  hc_all_mivfp4_t512_impl<H, R, 0>(hc_src, delta, nw, hc_dst, down_w, down_s,
                                   down_b, inject_w, inject_s, inject_b, up_w,
                                   up_s, up_b, act_u32, inj_buf, mixed, sync_buf,
                                   p, smem, group, simdlane, sgi);
}

template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_all_mivfp4_fwht_t512_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, constant HcAllParams &p,
    threadgroup HcAllMivfp4Smem<R> &smem,
    uint3 group,
    uint simdlane,
    uint sgi) {
  hc_all_mivfp4_t512_impl<H, R, 1>(hc_src, delta, nw, hc_dst, down_w, down_s,
                                   down_b, inject_w, inject_s, inject_b, up_w,
                                   up_s, up_b, act_u32, inj_buf, mixed, sync_buf,
                                   p, smem, group, simdlane, sgi);
}

template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_all_mivfp4_down_q8_up_t512_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, constant HcAllParams &p,
    threadgroup HcAllMivfp4Smem<R> &smem,
    uint3 group,
    uint simdlane,
    uint sgi) {
  hc_all_mivfp4_t512_impl<H, R, 2>(hc_src, delta, nw, hc_dst, down_w, down_s,
                                   down_b, inject_w, inject_s, inject_b, up_w,
                                   up_s, up_b, act_u32, inj_buf, mixed, sync_buf,
                                   p, smem, group, simdlane, sgi);
}

template <uint H, uint R, int Mode>
inline __attribute__((always_inline)) void qwen4_hc_all_mivfp4_tap_t512_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, device bfloat *tap_dst,
    constant HcAllParams &p,
    threadgroup HcAllMivfp4Smem<R> &smem,
    uint3 group,
    uint simdlane,
    uint sgi) {
  hc_all_mivfp4_t512_impl<H, R, Mode, true>(
      hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s,
      inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf, p, smem,
      group, simdlane, sgi, tap_dst);
}

// High-occupancy (80 * T TGs x 256 threads) fused [optional deferred inject] +
// group RMSNorm + mixed MIVFP4(+FWHT64)/Q8 down + Q8 inject (T == 1 fallback
// when t512 is disabled). Uses 1-cycle simd_shuffle LUT16 (112 B SRAM, 0 B LUT
// SRAM, 0 AIR allocas / 0 B spill).
template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_norm_down_inject_mivfp4_t80_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst, device bfloat *hc_normed,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device bfloat *act, device bfloat *inj_buf,
    constant HcNormDownParams &p,
    threadgroup half2 (&lut2)[256],
    threadgroup float (&ss_sh)[4][2],
    threadgroup float (&part)[4][5],
    uint3 group,
    uint simdlane,
    uint sgi) {
  constexpr uint HC = 4u, K = H * HC, GS = 64u;
  constexpr uint GROUPS = K / GS;
  constexpr uint GROUPS_S = H / GS;

  const uint tg = group.y;
  const uint row = group.z;
  if (row >= p.rows || tg >= R / 4u)
    return;

  const uint s = sgi & 3u;
  const uint h_half = sgi >> 2u;
  const uint lane = simdlane;
  const uint tid = sgi * 32u + lane;
  const bool deferred = (p.deferred != 0u);
  const bool do_inj = (p.inject != 0u) && (tg < HC) && (h_half == 0u);
  const bool down_mivfp4 = (p.flags & 8u) != 0u;
  const bool down_fwht = (p.flags & 32u) != 0u;

  if (down_mivfp4) {
    hc_mivfp4_init_lut2_gauss(lut2, tid, 256u);
  }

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
  if (lane == 0u)
    ss_sh[s][h_half] = ss_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv =
      precise::rsqrt((ss_sh[s][0] + ss_sh[s][1]) / float(H) + p.eps);

  // Phase 2: Normalized values -> disjoint hc_dst/hc_normed writeback -> Q8
  // inject (un-rotated) -> optional FWHT-64 -> mixed MIVFP4/Q8 down dot.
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

    auto load_norm_write = [&](uint i) -> float4 {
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
      return float4(yv);
    };

    float4 xf0 = load_norm_write(0u);
    float4 xf1 = load_norm_write(1u);
    float4 xf2 = load_norm_write(2u);
    float4 xf3 = load_norm_write(3u);

    float local_sum = 0.0f;
    if (!down_mivfp4 || do_inj) {
      local_sum = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
                  ((xf1.x + xf1.y) + (xf1.z + xf1.w)) +
                  ((xf2.x + xf2.y) + (xf2.z + xf2.w)) +
                  ((xf3.x + xf3.y) + (xf3.z + xf3.w));
    }

    if (do_inj) {
      if (p.flags & 2u) {
        device const uchar *ci = inject_w + ulong(g) * 1024ul;
        const uint sbi = inj_sb_base[ulong(g) * 16ul];
        const float sci = as_type<float>((sbi & 0xFFFFu) << 16u);
        const float bii = as_type<float>(sbi & 0xFFFF0000u) - 1024.0f * sci;
        result_inj =
            fma(sci, hc_q8_dot16_u4_v4(ci, tg, k_l, xf0, xf1, xf2, xf3),
                fma(bii, local_sum, result_inj));
      } else {
        const ulong si_idx = ulong(tg) * GROUPS + ulong(g);
        const float sci = float(inject_s[si_idx]);
        const float bii = float(inject_b[si_idx]) - 1024.0f * sci;
        device const uchar *wgi = inject_w + ulong(tg) * K + ulong(g) * GS;
        result_inj = fma(
            sci, hc_q8_dot16_rowsplit_pi64_v4(wgi, k_l, xf0, xf1, xf2, xf3),
            fma(bii, local_sum, result_inj));
      }
    }

    if (down_fwht) {
      omlx_m5_fwht64_sub4_pi64_noscale(xf0, xf1, xf2, xf3, lane);
      xf0 = float4(bfloat4(xf0 * 0.125f));
      xf1 = float4(bfloat4(xf1 * 0.125f));
      xf2 = float4(bfloat4(xf2 * 0.125f));
      xf3 = float4(bfloat4(xf3 * 0.125f));
      if (!down_mivfp4) {
        local_sum = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
                    ((xf1.x + xf1.y) + (xf1.z + xf1.w)) +
                    ((xf2.x + xf2.y) + (xf2.z + xf2.w)) +
                    ((xf3.x + xf3.y) + (xf3.z + xf3.w));
      }
    }

    if (down_mivfp4) {
      device const uchar *c_tile =
          down_w + (tile_n * GROUPS + ulong(g)) * 512ul;
      const uint2 cw0 =
          reinterpret_cast<device const uint2 *>(c_tile + ulong(rn0) * 32ul)[k_l];
      const uint2 cw1 = reinterpret_cast<device const uint2 *>(
          c_tile + ulong(rn0 + 1u) * 32ul)[k_l];
      const uint2 ms2 =
          *reinterpret_cast<device const uint2 *>(down_sb_base + ulong(g) * R);
      const float sc0 = as_type<float>((ms2.x & 0xFFFFu) << 16u);
      const float sc1 = as_type<float>((ms2.y & 0xFFFFu) << 16u);
      result0 = fma(sc0,
                    hc_mivfp4_dot16_f32_lut_v2(cw0, ms2.x, xf0, xf1, xf2, xf3,
                                               lut2),
                    result0);
      result1 = fma(sc1,
                    hc_mivfp4_dot16_f32_lut_v2(cw1, ms2.y, xf0, xf1, xf2, xf3,
                                               lut2),
                    result1);
    } else if (p.flags & 1u) {
      device const uchar *c_tile =
          down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
      const uint2 sb2 =
          *reinterpret_cast<device const uint2 *>(down_sb_base + ulong(g) * R);
      const float sc0 = as_type<float>((sb2.x & 0xFFFFu) << 16u);
      const float bi0 = as_type<float>(sb2.x & 0xFFFF0000u) - 1024.0f * sc0;
      const float sc1 = as_type<float>((sb2.y & 0xFFFFu) << 16u);
      const float bi1 = as_type<float>(sb2.y & 0xFFFF0000u) - 1024.0f * sc1;
      result0 = fma(sc0, hc_q8_dot16_u4_v4(c_tile, rn0, k_l, xf0, xf1, xf2, xf3),
                    fma(bi0, local_sum, result0));
      result1 =
          fma(sc1, hc_q8_dot16_u4_v4(c_tile, rn0 + 1u, k_l, xf0, xf1, xf2, xf3),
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
      result0 =
          fma(sc0, hc_q8_dot16_rowsplit_pi64_v4(wg0, k_l, xf0, xf1, xf2, xf3),
              fma(bi0, local_sum, result0));
      result1 =
          fma(sc1, hc_q8_dot16_rowsplit_pi64_v4(wg1, k_l, xf0, xf1, xf2, xf3),
              fma(bi1, local_sum, result1));
    }
  }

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

inline __attribute__((always_inline)) void
hc_bt_accum_row_nobias(threadgroup const uint *act_row, uint base_u, half4 w0,
                       half4 w1, half4 w2, half4 w3, float sc, uint g,
                       thread float &acc_r, thread float &acc2_r) {
  const float4 xf0 = hc_unpack_act4(act_row, base_u + 0u);
  const float4 xf1 = hc_unpack_act4(act_row, base_u + 8u);
  const float4 xf2 = hc_unpack_act4(act_row, base_u + 16u);
  const float4 xf3 = hc_unpack_act4(act_row, base_u + 24u);
  float d = hc_dot4_h4(xf0, w0, 0.0f);
  d = hc_dot4_h4(xf1, w1, d);
  d = hc_dot4_h4(xf2, w2, d);
  d = hc_dot4_h4(xf3, w3, d);
  float gv = sc * d;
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

// Weight-reuse (T = 1..16 via group.z chunks of <= 8 rows) mixed
// MIVFP4(+FWHT64) / Q8 up + mix kernel for MTP verify / B=4 / T=9..16.
// Grid: {32, (H / 8) * 4, ceil(rows / 8)} = 320 * chunks TGs x 128 threads.
// Cooperatively stages & optionally FWHT-64-rotates act [chunk_rows, 320] ONCE
// in TG SRAM (5,120 B total, 0 B LUT SRAM via 1-cycle simd_shuffle LUT16),
// unpacks exact integer uh*cb into half4 w0..w3 (0-ULP exact in FP16), and
// streams 512 B MIVFP4 tiles ONCE across up to 8 rows with 0 B register spill.
template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_up_mix_mivfp4_bt_tpl(device const bfloat *xn,
                                      device const bfloat *act,
                                      device const uchar *up_w,
                                      device const bfloat *up_s,
                                      device const bfloat *up_b,
                                      device bfloat *mixed,
                                      constant HcProjectionParams &p,
                                      threadgroup half2 (&lut2)[256],
                                      threadgroup HcUpMixBtSmem<R> &tg_mem,
                                      uint3 group,
                                      uint lane,
                                      uint sg) {
  constexpr uint K = H * 4u, GS_U = 64u;
  constexpr uint GROUPS_R = R / GS_U;
  constexpr uint MAX_ROWS = 8u;

  const uint row_base = group.z * MAX_ROWS;
  const uint tg_h = group.y;
  if (row_base >= p.rows || tg_h >= H / 8u)
    return;
  const uint rows = min(MAX_ROWS, p.rows - row_base);

  const uint tid = sg * 32u + lane;
  const bool up_mivfp4 = (p.flags & 16u) != 0u;
  const bool up_fwht = (p.flags & 64u) != 0u;
  const bool up_nax_v2 = (p.flags & 4u) != 0u;

  if (up_mivfp4) {
    hc_mivfp4_init_lut2_gauss(lut2, tid, 128u);
  }

  // Cooperatively load & optionally FWHT-64-rotate all rows * 5 groups of act.
  device const bfloat *act_chunk = act + ulong(row_base) * R;
  const uint total_g = rows * GROUPS_R;
  uint r_st = 0u;
  uint g_st = sg;
  for (uint rg = sg; rg < total_g; rg += 4u) {
    uint pk = reinterpret_cast<device const uint *>(
        act_chunk + ulong(r_st) * R)[g_st * 32u + lane];
    if (up_fwht) {
      float v0 = as_type<float>((pk & 0xFFFFu) << 16u);
      float v1 = as_type<float>(pk & 0xFFFF0000u);
      omlx_m5_fwht64_sg32(v0, v1, lane);
      pk = uint(as_type<ushort>(bfloat(v0))) |
           (uint(as_type<ushort>(bfloat(v1))) << 16u);
    }
    tg_mem.act_sh[r_st][g_st * 32u + lane] = pk;
    g_st += 4u;
    if (g_st >= GROUPS_R) {
      g_st -= GROUPS_R;
      r_st += 1u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Stream-homogeneous SIMD32 mapping: st = sg, dh = lane >> 2, k_l = lane & 3.
  const uint h_base = tg_h * 8u;
  const uint st = sg;         // 0..3: 1 SG per HC stream
  const uint dh = lane >> 2u; // 0..7: 8 contiguous rows in c_tile
  const uint k_l = lane & 3u; // 0..3: 4 contiguous quartets
  const uint h_col = h_base + dh;
  const uint out_row = st * H + h_col;

  const uint row_bytes = p.up_stride;
  const uint rs_groups = row_bytes / GS_U;
  const ulong tile_n = ulong(st * (H / 16u)) + ulong(tg_h >> 1u);
  const uint rn = ((tg_h & 1u) * 8u) + dh;
  device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

  for (uint g = 0u; g < GROUPS_R; ++g) {
    half4 w0, w1, w2, w3;
    float sc, bi;
    if (up_mivfp4) {
      device const uchar *c_tile =
          up_w + (tile_n * GROUPS_R + ulong(g)) * 512ul;
      const uint2 cw =
          reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
      const uint ms = up_sb[ulong(g) * K + out_row];
      sc = as_type<float>((ms & 0xFFFFu) << 16u);
      bi = 0.0f;
      const half4 uh = hc_mivfp4_decode_u4_h4(ms);
      w0 = half4(lut2[cw.x & 0xFFu], lut2[(cw.x >> 8u) & 0xFFu]) * uh.x;
      w1 = half4(lut2[(cw.x >> 16u) & 0xFFu], lut2[cw.x >> 24u]) * uh.y;
      w2 = half4(lut2[cw.y & 0xFFu], lut2[(cw.y >> 8u) & 0xFFu]) * uh.z;
      w3 = half4(lut2[(cw.y >> 16u) & 0xFFu], lut2[cw.y >> 24u]) * uh.w;
    } else {
      uint4 cb;
      if (up_nax_v2) {
        device const uchar *c_tile =
            up_w + (tile_n * GROUPS_R + ulong(g)) * 1024ul;
        cb = reinterpret_cast<device const uint4 *>(
            c_tile + ulong(rn) * 64ul)[k_l];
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
      w0 = hc_unpack_q8_h4(cb.x);
      w1 = hc_unpack_q8_h4(cb.y);
      w2 = hc_unpack_q8_h4(cb.z);
      w3 = hc_unpack_q8_h4(cb.w);
    }
    const uint base_u = g * 32u + k_l * 2u;

    if (up_mivfp4) {
      hc_bt_accum_row_nobias(tg_mem.act_sh[0], base_u, w0, w1, w2, w3, sc, g,
                             a0, b0);
      if (rows > 1u)
        hc_bt_accum_row_nobias(tg_mem.act_sh[1], base_u, w0, w1, w2, w3, sc, g,
                               a1, b1);
      if (rows > 2u)
        hc_bt_accum_row_nobias(tg_mem.act_sh[2], base_u, w0, w1, w2, w3, sc, g,
                               a2, b2);
      if (rows > 3u)
        hc_bt_accum_row_nobias(tg_mem.act_sh[3], base_u, w0, w1, w2, w3, sc, g,
                               a3, b3);
      if (rows > 4u)
        hc_bt_accum_row_nobias(tg_mem.act_sh[4], base_u, w0, w1, w2, w3, sc, g,
                               a4, b4);
      if (rows > 5u)
        hc_bt_accum_row_nobias(tg_mem.act_sh[5], base_u, w0, w1, w2, w3, sc, g,
                               a5, b5);
      if (rows > 6u)
        hc_bt_accum_row_nobias(tg_mem.act_sh[6], base_u, w0, w1, w2, w3, sc, g,
                               a6, b6);
      if (rows > 7u)
        hc_bt_accum_row_nobias(tg_mem.act_sh[7], base_u, w0, w1, w2, w3, sc, g,
                               a7, b7);
    } else {
      hc_bt_accum_row(tg_mem.act_sh[0], base_u, w0, w1, w2, w3, sc, bi, g, a0,
                      b0);
      if (rows > 1u)
        hc_bt_accum_row(tg_mem.act_sh[1], base_u, w0, w1, w2, w3, sc, bi, g, a1,
                        b1);
      if (rows > 2u)
        hc_bt_accum_row(tg_mem.act_sh[2], base_u, w0, w1, w2, w3, sc, bi, g, a2,
                        b2);
      if (rows > 3u)
        hc_bt_accum_row(tg_mem.act_sh[3], base_u, w0, w1, w2, w3, sc, bi, g, a3,
                        b3);
      if (rows > 4u)
        hc_bt_accum_row(tg_mem.act_sh[4], base_u, w0, w1, w2, w3, sc, bi, g, a4,
                        b4);
      if (rows > 5u)
        hc_bt_accum_row(tg_mem.act_sh[5], base_u, w0, w1, w2, w3, sc, bi, g, a5,
                        b5);
      if (rows > 6u)
        hc_bt_accum_row(tg_mem.act_sh[6], base_u, w0, w1, w2, w3, sc, bi, g, a6,
                        b6);
      if (rows > 7u)
        hc_bt_accum_row(tg_mem.act_sh[7], base_u, w0, w1, w2, w3, sc, bi, g, a7,
                        b7);
    }
  }

  device const bfloat *xn_chunk = xn + ulong(row_base) * K;
  device bfloat *mixed_chunk = mixed + ulong(row_base) * H;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  hc_bt_stage_row<K>(xn_chunk, tg_mem.mix_sh, 0u, st, dh, out_row, k_l, a0);
  if (rows > 1u)
    hc_bt_stage_row<K>(xn_chunk, tg_mem.mix_sh, 1u, st, dh, out_row, k_l, a1);
  if (rows > 2u)
    hc_bt_stage_row<K>(xn_chunk, tg_mem.mix_sh, 2u, st, dh, out_row, k_l, a2);
  if (rows > 3u)
    hc_bt_stage_row<K>(xn_chunk, tg_mem.mix_sh, 3u, st, dh, out_row, k_l, a3);
  if (rows > 4u)
    hc_bt_stage_row<K>(xn_chunk, tg_mem.mix_sh, 4u, st, dh, out_row, k_l, a4);
  if (rows > 5u)
    hc_bt_stage_row<K>(xn_chunk, tg_mem.mix_sh, 5u, st, dh, out_row, k_l, a5);
  if (rows > 6u)
    hc_bt_stage_row<K>(xn_chunk, tg_mem.mix_sh, 6u, st, dh, out_row, k_l, a6);
  if (rows > 7u)
    hc_bt_stage_row<K>(xn_chunk, tg_mem.mix_sh, 7u, st, dh, out_row, k_l, a7);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lane < 8u) {
    if (sg < rows) {
      const float mix_v =
          ((tg_mem.mix_sh[sg][0][lane] + tg_mem.mix_sh[sg][1][lane]) +
           tg_mem.mix_sh[sg][2][lane]) +
          tg_mem.mix_sh[sg][3][lane];
      mixed_chunk[ulong(sg) * H + h_base + lane] = bfloat(mix_v * 0.25f);
    }
    if (sg + 4u < rows) {
      const uint r2 = sg + 4u;
      const float mix_v =
          ((tg_mem.mix_sh[r2][0][lane] + tg_mem.mix_sh[r2][1][lane]) +
           tg_mem.mix_sh[r2][2][lane]) +
          tg_mem.mix_sh[r2][3][lane];
      mixed_chunk[ulong(r2) * H + h_base + lane] = bfloat(mix_v * 0.25f);
    }
  }
}

// Stage-2b 1-pass [optional deferred inject] + stream RMSNorm + optional 1x
// FWHT-64 for T = 1..16. Grid: {32, 8 * 4, rows} = 4 * T TGs x 256 threads
// (1 TG per (row, stream), 32 B TG SRAM, 0 AIR allocas). Keeps all 5 bfloat2
// values per lane in registers across the RMSNorm barrier (single read of
// hc_src/delta/nw) and runs FWHT-64 EXACTLY 1x instead of 80x in t80.
template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_write_norm_fwht_t_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst, device bfloat *hc_normed,
    device bfloat *hc_normed_fwht, device const bfloat *inj_buf,
    constant HcNormFwhtParams &p,
    threadgroup float (&ss_sh)[8],
    uint3 group,
    uint lane,
    uint sgi) {
  constexpr uint HC = 4u, K = H * HC;

  const uint s = group.y;
  const uint row = group.z;
  if (row >= p.rows || s >= HC)
    return;

  const bool deferred = (p.deferred != 0u);
  const bool do_fwht = (p.do_fwht != 0u);
  const float gate =
      deferred ? float(inj_buf[p.inj_in_off + ulong(row) * HC + s]) : 0.0f;

  const ulong row_k = ulong(row) * K;
  const ulong stream_off = row_k + ulong(s) * H;
  device const bfloat2 *src2 =
      reinterpret_cast<device const bfloat2 *>(hc_src + stream_off);
  device const bfloat2 *del2 =
      reinterpret_cast<device const bfloat2 *>(delta + ulong(row) * H);
  device const bfloat2 *nw2 =
      reinterpret_cast<device const bfloat2 *>(nw + ulong(s) * H);
  device bfloat2 *dst2 =
      reinterpret_cast<device bfloat2 *>(hc_dst + stream_off);
  device bfloat2 *norm2 =
      reinterpret_cast<device bfloat2 *>(hc_normed + stream_off);
  device bfloat2 *fwht2 =
      reinterpret_cast<device bfloat2 *>(hc_normed_fwht + stream_off);

  auto load_apply_write = [&](uint iter, thread float &ss) -> bfloat2 {
    const uint idx2 = (iter * 8u + sgi) * 32u + lane;
    bfloat2 mv = src2[idx2];
    if (deferred) {
      const bfloat2 dv = del2[idx2];
      mv = bfloat2(bfloat(float(mv.x) + float(bfloat(gate * float(dv.x)))),
                   bfloat(float(mv.y) + float(bfloat(gate * float(dv.y)))));
      dst2[idx2] = mv;
    }
    const float2 fv = float2(mv);
    ss = fma(fv.x, fv.x, ss);
    ss = fma(fv.y, fv.y, ss);
    return mv;
  };

  float ss = 0.0f;
  const bfloat2 mv0 = load_apply_write(0u, ss);
  const bfloat2 mv1 = load_apply_write(1u, ss);
  const bfloat2 mv2 = load_apply_write(2u, ss);
  const bfloat2 mv3 = load_apply_write(3u, ss);
  const bfloat2 mv4 = (H > 2048u) ? load_apply_write(4u, ss) : bfloat2(0.0bf);

  const float ss_sg = simd_sum(ss);
  if (lane == 0u)
    ss_sh[sgi] = ss_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ss_tot =
      ((ss_sh[0] + ss_sh[1]) + (ss_sh[2] + ss_sh[3])) +
      ((ss_sh[4] + ss_sh[5]) + (ss_sh[6] + ss_sh[7]));
  const float inv = precise::rsqrt(ss_tot / float(H) + p.eps);

  auto norm_and_fwht = [&](uint iter, bfloat2 mv) {
    const uint idx2 = (iter * 8u + sgi) * 32u + lane;
    const float2 wv = float2(nw2[idx2]);
    bfloat2 yv;
    {
#pragma clang fp contract(off)
      yv = bfloat2(bfloat((1.0f + wv.x) * (float(mv.x) * inv)),
                   bfloat((1.0f + wv.y) * (float(mv.y) * inv)));
    }
    norm2[idx2] = yv;
    if (do_fwht) {
      float v0 = float(yv.x);
      float v1 = float(yv.y);
      omlx_m5_fwht64_sg32(v0, v1, lane);
      fwht2[idx2] = bfloat2(bfloat(v0), bfloat(v1));
    }
  };
  norm_and_fwht(0u, mv0);
  norm_and_fwht(1u, mv1);
  norm_and_fwht(2u, mv2);
  norm_and_fwht(3u, mv3);
  if (H > 2048u) {
    norm_and_fwht(4u, mv4);
  }
}

// Zero-shuffle direct L1-broadcast row accumulators for down_inject_mivfp4_bt:
// all 4 dr lanes read the exact same 128 B cache line from L2/L1-hot x_down /
// x_raw (0 simd_shuffle stalls across all <= 8 rows!).
inline __attribute__((always_inline)) void
hc_down_bt_accum_row_nobias(device const bfloat *x_row_g, uint k_l, half4 w0,
                            half4 w1, half4 w2, half4 w3, float sc,
                            thread float &acc_r) {
  device const bfloat4 *sb4 = reinterpret_cast<device const bfloat4 *>(x_row_g);
  float d = hc_dot4_h4(float4(sb4[0u * 4u + k_l]), w0, 0.0f);
  d = hc_dot4_h4(float4(sb4[1u * 4u + k_l]), w1, d);
  d = hc_dot4_h4(float4(sb4[2u * 4u + k_l]), w2, d);
  d = hc_dot4_h4(float4(sb4[3u * 4u + k_l]), w3, d);
  acc_r = fma(sc, d, acc_r);
}

inline __attribute__((always_inline)) void
hc_down_bt_accum_row_q8(device const bfloat *x_row_g, uint k_l, half4 w0,
                        half4 w1, half4 w2, half4 w3, float sc, float bi,
                        thread float &acc_r) {
  device const bfloat4 *sb4 = reinterpret_cast<device const bfloat4 *>(x_row_g);
  const float4 xf0 = float4(sb4[0u * 4u + k_l]);
  const float4 xf1 = float4(sb4[1u * 4u + k_l]);
  const float4 xf2 = float4(sb4[2u * 4u + k_l]);
  const float4 xf3 = float4(sb4[3u * 4u + k_l]);
  const float local_sum =
      ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
      ((xf1.x + xf1.y) + (xf1.z + xf1.w)) +
      ((xf2.x + xf2.y) + (xf2.z + xf2.w)) +
      ((xf3.x + xf3.y) + (xf3.z + xf3.w));
  float d = hc_dot4_h4(xf0, w0, 0.0f);
  d = hc_dot4_h4(xf1, w1, d);
  d = hc_dot4_h4(xf2, w2, d);
  d = hc_dot4_h4(xf3, w3, d);
  acc_r += fma(sc, d, bi * local_sum);
}

// Stage-2b weight-reuse (T = 1..16 via group.z chunks of <= 8 rows) mixed
// MIVFP4 / Q8 down + Q8 inject kernel.
// Grid: {32, (R / 4) * 16, ceil(rows / 8)} = 80 * chunks TGs x 512 threads
// (16 SGs/core on 80c M5 Ultra). Reads & lut2-decodes down_w ONCE per chunk of
// up to 8 rows (4x DRAM + decode savings at T = 4!), uses zero-shuffle direct
// L1-broadcast reads of pre-FWHT64 x_down, 3,072 B TG SRAM, and 0 AIR allocas.
template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_down_inject_mivfp4_bt_tpl(
    device const bfloat *x_down, device const bfloat *x_raw,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device bfloat *act, device bfloat *inj_buf, constant HcDownBtParams &p,
    threadgroup half2 (&lut2)[256],
    threadgroup float (&part)[8u][4][16],
    uint3 group,
    uint lane,
    uint sgi) {
  constexpr uint HC = 4u, K = H * HC, GS = 64u;
  constexpr uint GROUPS = K / GS;
  constexpr uint GROUPS_S = H / GS;
  constexpr uint MAX_ROWS = 8u;

  const uint row_base = group.z * MAX_ROWS;
  const uint tg = group.y;
  if (row_base >= p.rows || tg >= R / 4u)
    return;
  const uint rows = min(MAX_ROWS, p.rows - row_base);

  const uint tid = sgi * 32u + lane;
  const uint s = sgi & 3u;           // 0..3: HC stream
  const uint k_q = sgi >> 2u;        // 0..3: 4 SGs per stream
  const uint g_pair = lane >> 4u;    // 0..1: 2 adjacent K-groups
  const uint dr = (lane >> 2u) & 3u; // 0..3: 4 contiguous rows in c_tile
  const uint k_l = lane & 3u;        // 0..3: 4 contiguous quartets

  const uint r_base = tg * 4u;
  const ulong tile_n = ulong(tg >> 2u);
  const uint rn = (tg & 3u) * 4u + dr;
  const bool down_mivfp4 = (p.flags & 8u) != 0u;
  const bool down_nax_v2 = (p.flags & 1u) != 0u;

  if (down_mivfp4) {
    hc_mivfp4_init_lut2_gauss(lut2, tid, 512u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device const uint *down_sb = reinterpret_cast<device const uint *>(down_s);
  device const bfloat *x_dn_chunk = x_down + ulong(row_base) * K;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  for (uint it = 0u; it < (GROUPS_S / 8u); ++it) {
    const uint g_loc = k_q * (GROUPS_S / 4u) + it * 2u + g_pair;
    const uint g = s * GROUPS_S + g_loc;
    const ulong g_off = ulong(s) * H + ulong(g_loc) * GS;

    half4 w0, w1, w2, w3;
    float sc = 0.0f, bi = 0.0f;
    if (down_mivfp4) {
      device const uchar *c_tile =
          down_w + (tile_n * GROUPS + ulong(g)) * 512ul;
      const uint2 cw =
          reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
      const uint ms = down_sb[ulong(g) * R + r_base + dr];
      sc = as_type<float>((ms & 0xFFFFu) << 16u);
      const half4 uh = hc_mivfp4_decode_u4_h4(ms);
      w0 = half4(lut2[cw.x & 0xFFu], lut2[(cw.x >> 8u) & 0xFFu]) * uh.x;
      w1 = half4(lut2[(cw.x >> 16u) & 0xFFu], lut2[cw.x >> 24u]) * uh.y;
      w2 = half4(lut2[cw.y & 0xFFu], lut2[(cw.y >> 8u) & 0xFFu]) * uh.z;
      w3 = half4(lut2[(cw.y >> 16u) & 0xFFu], lut2[cw.y >> 24u]) * uh.w;
    } else {
      uint4 cb;
      if (down_nax_v2) {
        device const uchar *c_tile =
            down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
        cb = reinterpret_cast<device const uint4 *>(
            c_tile + ulong(rn) * 64ul)[k_l];
        const uint sbp = down_sb[ulong(g) * R + r_base + dr];
        sc = as_type<float>((sbp & 0xFFFFu) << 16u);
        bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
      } else {
        const ulong nr = ulong(r_base + dr);
        sc = float(down_s[nr * GROUPS + ulong(g)]);
        bi = float(down_b[nr * GROUPS + ulong(g)]) - 1024.0f * sc;
        device const uint *wu = reinterpret_cast<device const uint *>(
            down_w + nr * K + ulong(g) * GS);
        cb = uint4(wu[k_l], wu[4u + k_l], wu[8u + k_l], wu[12u + k_l]);
      }
      w0 = hc_unpack_q8_h4(cb.x);
      w1 = hc_unpack_q8_h4(cb.y);
      w2 = hc_unpack_q8_h4(cb.z);
      w3 = hc_unpack_q8_h4(cb.w);
    }

    if (down_mivfp4) {
      hc_down_bt_accum_row_nobias(x_dn_chunk + g_off, k_l, w0, w1, w2, w3, sc,
                                  a0);
      if (rows > 1u)
        hc_down_bt_accum_row_nobias(x_dn_chunk + 1ul * K + g_off, k_l, w0, w1,
                                    w2, w3, sc, a1);
      if (rows > 2u)
        hc_down_bt_accum_row_nobias(x_dn_chunk + 2ul * K + g_off, k_l, w0, w1,
                                    w2, w3, sc, a2);
      if (rows > 3u)
        hc_down_bt_accum_row_nobias(x_dn_chunk + 3ul * K + g_off, k_l, w0, w1,
                                    w2, w3, sc, a3);
      if (rows > 4u)
        hc_down_bt_accum_row_nobias(x_dn_chunk + 4ul * K + g_off, k_l, w0, w1,
                                    w2, w3, sc, a4);
      if (rows > 5u)
        hc_down_bt_accum_row_nobias(x_dn_chunk + 5ul * K + g_off, k_l, w0, w1,
                                    w2, w3, sc, a5);
      if (rows > 6u)
        hc_down_bt_accum_row_nobias(x_dn_chunk + 6ul * K + g_off, k_l, w0, w1,
                                    w2, w3, sc, a6);
      if (rows > 7u)
        hc_down_bt_accum_row_nobias(x_dn_chunk + 7ul * K + g_off, k_l, w0, w1,
                                    w2, w3, sc, a7);
    } else {
      hc_down_bt_accum_row_q8(x_dn_chunk + g_off, k_l, w0, w1, w2, w3, sc, bi,
                              a0);
      if (rows > 1u)
        hc_down_bt_accum_row_q8(x_dn_chunk + 1ul * K + g_off, k_l, w0, w1, w2,
                                w3, sc, bi, a1);
      if (rows > 2u)
        hc_down_bt_accum_row_q8(x_dn_chunk + 2ul * K + g_off, k_l, w0, w1, w2,
                                w3, sc, bi, a2);
      if (rows > 3u)
        hc_down_bt_accum_row_q8(x_dn_chunk + 3ul * K + g_off, k_l, w0, w1, w2,
                                w3, sc, bi, a3);
      if (rows > 4u)
        hc_down_bt_accum_row_q8(x_dn_chunk + 4ul * K + g_off, k_l, w0, w1, w2,
                                w3, sc, bi, a4);
      if (rows > 5u)
        hc_down_bt_accum_row_q8(x_dn_chunk + 5ul * K + g_off, k_l, w0, w1, w2,
                                w3, sc, bi, a5);
      if (rows > 6u)
        hc_down_bt_accum_row_q8(x_dn_chunk + 6ul * K + g_off, k_l, w0, w1, w2,
                                w3, sc, bi, a6);
      if (rows > 7u)
        hc_down_bt_accum_row_q8(x_dn_chunk + 7ul * K + g_off, k_l, w0, w1, w2,
                                w3, sc, bi, a7);
    }
  }

  auto stage_down = [&](uint r, float val) {
    val += simd_shuffle_xor(val, 1u);
    val += simd_shuffle_xor(val, 2u);
    val += simd_shuffle_xor(val, 16u);
    if (g_pair == 0u && k_l == 0u) {
      part[r][dr][sgi] = val;
    }
  };
  stage_down(0u, a0);
  if (rows > 1u)
    stage_down(1u, a1);
  if (rows > 2u)
    stage_down(2u, a2);
  if (rows > 3u)
    stage_down(3u, a3);
  if (rows > 4u)
    stage_down(4u, a4);
  if (rows > 5u)
    stage_down(5u, a5);
  if (rows > 6u)
    stage_down(6u, a6);
  if (rows > 7u)
    stage_down(7u, a7);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgi == 0u) {
    const uint r = lane >> 2u;   // 0..7
    const uint dr_o = lane & 3u; // 0..3
    if (r < rows) {
      const float s0 = (part[r][dr_o][0] + part[r][dr_o][4]) +
                       (part[r][dr_o][8] + part[r][dr_o][12]);
      const float s1 = (part[r][dr_o][1] + part[r][dr_o][5]) +
                       (part[r][dr_o][9] + part[r][dr_o][13]);
      const float s2 = (part[r][dr_o][2] + part[r][dr_o][6]) +
                       (part[r][dr_o][10] + part[r][dr_o][14]);
      const float s3 = (part[r][dr_o][3] + part[r][dr_o][7]) +
                       (part[r][dr_o][11] + part[r][dr_o][15]);
      float v = float(bfloat((s0 + s1) + (s2 + s3)));
      v = float(bfloat(v * 0.25f));
      act[ulong(row_base + r) * R + r_base + dr_o] =
          bfloat(v / (1.0f + metal::exp(-v)));
    }
  }

  // Q8 unrotated inject on the 4 TGs with tg < 4; runs after down reduction so
  // registers and part[r][0][sgi] are reused with 0 register-pressure penalty.
  if (p.inject != 0u && tg < HC) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool inj_nax_v2 = (p.flags & 2u) != 0u;
    device const uint *inj_sb =
        reinterpret_cast<device const uint *>(inject_s);
    device const bfloat *x_raw_chunk = x_raw + ulong(row_base) * K;

    float i0 = 0.0f, i1 = 0.0f, i2 = 0.0f, i3 = 0.0f;
    float i4 = 0.0f, i5 = 0.0f, i6 = 0.0f, i7 = 0.0f;

    if (dr == 0u) {
      for (uint it = 0u; it < (GROUPS_S / 8u); ++it) {
        const uint g_loc = k_q * (GROUPS_S / 4u) + it * 2u + g_pair;
        const uint g = s * GROUPS_S + g_loc;
        const ulong g_off = ulong(s) * H + ulong(g_loc) * GS;

        uint4 cb;
        float sci = 0.0f, bii = 0.0f;
        if (inj_nax_v2) {
          device const uchar *ci = inject_w + ulong(g) * 1024ul;
          cb = reinterpret_cast<device const uint4 *>(
              ci + ulong(tg) * 64ul)[k_l];
          const uint sbi = inj_sb[ulong(g) * 16ul + tg];
          sci = as_type<float>((sbi & 0xFFFFu) << 16u);
          bii = as_type<float>(sbi & 0xFFFF0000u) - 1024.0f * sci;
        } else {
          const ulong si_idx = ulong(tg) * GROUPS + ulong(g);
          sci = float(inject_s[si_idx]);
          bii = float(inject_b[si_idx]) - 1024.0f * sci;
          device const uint *wu = reinterpret_cast<device const uint *>(
              inject_w + ulong(tg) * K + ulong(g) * GS);
          cb = uint4(wu[k_l], wu[4u + k_l], wu[8u + k_l], wu[12u + k_l]);
        }
        const half4 iw0 = hc_unpack_q8_h4(cb.x);
        const half4 iw1 = hc_unpack_q8_h4(cb.y);
        const half4 iw2 = hc_unpack_q8_h4(cb.z);
        const half4 iw3 = hc_unpack_q8_h4(cb.w);

        hc_down_bt_accum_row_q8(x_raw_chunk + g_off, k_l, iw0, iw1, iw2, iw3,
                                sci, bii, i0);
        if (rows > 1u)
          hc_down_bt_accum_row_q8(x_raw_chunk + 1ul * K + g_off, k_l, iw0, iw1,
                                  iw2, iw3, sci, bii, i1);
        if (rows > 2u)
          hc_down_bt_accum_row_q8(x_raw_chunk + 2ul * K + g_off, k_l, iw0, iw1,
                                  iw2, iw3, sci, bii, i2);
        if (rows > 3u)
          hc_down_bt_accum_row_q8(x_raw_chunk + 3ul * K + g_off, k_l, iw0, iw1,
                                  iw2, iw3, sci, bii, i3);
        if (rows > 4u)
          hc_down_bt_accum_row_q8(x_raw_chunk + 4ul * K + g_off, k_l, iw0, iw1,
                                  iw2, iw3, sci, bii, i4);
        if (rows > 5u)
          hc_down_bt_accum_row_q8(x_raw_chunk + 5ul * K + g_off, k_l, iw0, iw1,
                                  iw2, iw3, sci, bii, i5);
        if (rows > 6u)
          hc_down_bt_accum_row_q8(x_raw_chunk + 6ul * K + g_off, k_l, iw0, iw1,
                                  iw2, iw3, sci, bii, i6);
        if (rows > 7u)
          hc_down_bt_accum_row_q8(x_raw_chunk + 7ul * K + g_off, k_l, iw0, iw1,
                                  iw2, iw3, sci, bii, i7);
      }
    }

    auto stage_inj = [&](uint r, float val) {
      val += simd_shuffle_xor(val, 1u);
      val += simd_shuffle_xor(val, 2u);
      val += simd_shuffle_xor(val, 16u);
      if (lane == 0u) {
        part[r][0][sgi] = val;
      }
    };
    stage_inj(0u, i0);
    if (rows > 1u)
      stage_inj(1u, i1);
    if (rows > 2u)
      stage_inj(2u, i2);
    if (rows > 3u)
      stage_inj(3u, i3);
    if (rows > 4u)
      stage_inj(4u, i4);
    if (rows > 5u)
      stage_inj(5u, i5);
    if (rows > 6u)
      stage_inj(6u, i6);
    if (rows > 7u)
      stage_inj(7u, i7);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgi == 0u && lane < rows) {
      const uint r = lane;
      const float s0 = (part[r][0][0] + part[r][0][4]) +
                       (part[r][0][8] + part[r][0][12]);
      const float s1 = (part[r][0][1] + part[r][0][5]) +
                       (part[r][0][9] + part[r][0][13]);
      const float s2 = (part[r][0][2] + part[r][0][6]) +
                       (part[r][0][10] + part[r][0][14]);
      const float s3 = (part[r][0][3] + part[r][0][7]) +
                       (part[r][0][11] + part[r][0][15]);
      float v = float(bfloat((s0 + s1) + (s2 + s3)));
      v = float(bfloat(v * 0.25f));
      inj_buf[p.inj_out_off + ulong(row_base + r) * HC + tg] =
          bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
    }
  }
}

// Stage-2b 1-dispatch prefill fused Q8 inject ([T, 10240] @ [4, 10240]^T +
// 2 * sigmoid(0.25 * v)) for T > 16 when down.has_fwht64() != inj.has_fwht64().
// Avoids both redundant 20 MiB W4A8 a8_qa re-quantization AND affine_nax xsum
// AND standalone qwen4_injection_weights dispatch. Grid: {32, 4, T}, 64 B SRAM.
template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_inject_prefill_q8_tpl(
    device const bfloat *hc_normed, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device bfloat *hc_inject, constant HcInjectPrefillParams &p,
    threadgroup float (&part)[4u][4],
    uint3 group,
    uint lane,
    uint sgi) {
  constexpr uint HC = 4u, K = H * HC, GS = 64u;
  constexpr uint GROUPS = K / GS;
  constexpr uint GROUPS_S = H / GS;

  const uint row = group.z;
  if (row >= p.rows)
    return;

  const uint s = sgi;                // 0..3: HC stream
  const uint g_pair = lane >> 4u;    // 0..1: 2 adjacent K-groups
  const uint dr = (lane >> 2u) & 3u; // 0..3: 4 injection output rows
  const uint k_l = lane & 3u;        // 0..3: 4 contiguous quartets
  const uint lane16 = lane & 15u;
  const bool inj_nax_v2 = (p.flags & 2u) != 0u;

  device const uint *inj_sb = reinterpret_cast<device const uint *>(inject_s);
  device const bfloat *x_stream = hc_normed + ulong(row) * K + ulong(s) * H;

  float res = 0.0f;
  for (uint it = 0u; it < (GROUPS_S / 2u); ++it) {
    const uint g_loc = it * 2u + g_pair;
    const uint g = s * GROUPS_S + g_loc;
    const bfloat4 x_me = reinterpret_cast<device const bfloat4 *>(
        x_stream + ulong(g_loc) * GS)[lane16];
    const float4 xf_me = float4(x_me);
    float local_sum = (xf_me.x + xf_me.y) + (xf_me.z + xf_me.w);
    local_sum += simd_shuffle_xor(local_sum, 4u);
    local_sum += simd_shuffle_xor(local_sum, 8u);
    float4 xf0, xf1, xf2, xf3;
    hc_bcast_dr4_xor(x_me, dr, xf0, xf1, xf2, xf3);

    if (inj_nax_v2) {
      device const uchar *ci = inject_w + ulong(g) * 1024ul;
      const uint sbi = inj_sb[ulong(g) * 16ul + dr];
      const float sci = as_type<float>((sbi & 0xFFFFu) << 16u);
      const float bii = as_type<float>(sbi & 0xFFFF0000u) - 1024.0f * sci;
      res += fma(sci, hc_q8_dot16_u4_v4(ci, dr, k_l, xf0, xf1, xf2, xf3),
                 bii * local_sum);
    } else {
      const ulong si_idx = ulong(dr) * GROUPS + ulong(g);
      const float sci = float(inject_s[si_idx]);
      const float bii = float(inject_b[si_idx]) - 1024.0f * sci;
      device const uchar *wgi = inject_w + ulong(dr) * K + ulong(g) * GS;
      res += fma(sci,
                 hc_q8_dot16_rowsplit_pi64_v4(wgi, k_l, xf0, xf1, xf2, xf3),
                 bii * local_sum);
    }
  }

  res += simd_shuffle_xor(res, 1u);
  res += simd_shuffle_xor(res, 2u);
  res += simd_shuffle_xor(res, 16u);
  if (g_pair == 0u && k_l == 0u) {
    part[dr][sgi] = res;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgi == 0u && lane < HC) {
    float v = float(bfloat((part[lane][0] + part[lane][1]) +
                           (part[lane][2] + part[lane][3])));
    v = float(bfloat(v * 0.25f));
    hc_inject[ulong(row) * HC + lane] =
        bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
  }
}

// ============================================================================
// [MODEL:Qwen4-35B-A3B] 1-Pass Register-Resident Prefill [Write+]GroupNorm +
// 4-Row Q8 Injection + GS64 INT8 Quantization (H = 2048, HC = 4, 320 B SRAM,
// 0 B spill). Eliminates both the 64 MiB hc_hidden device re-read inside
// group_norm_a8_g64 AND the standalone qwen4_hc_inject_prefill_q8 dispatch's
// 64 MiB hc_normed DRAM read (-10.0 GiB DRAM traffic / 4K tokens across 80 HC
// layers, -80 dispatches / chunk).
// ============================================================================
struct HcGroupNormInjectA8Params {
  uint rows;  // word 0 (dynamic token patch)
  uint mp;    // word 1 (w4a8_nax_mp(t))
  float eps;  // word 2
  uint flags; // word 3: bit 0 = fwht64, bit 1 = inj_nax_v2, bit 2 = do_inject
};

struct HcGroupNormInjectA8Smem {
  float sg_ss[4][4];     // 64 B
  float inj_part[4][16]; // 256 B
};

inline __attribute__((always_inline)) void hc_quantize_pair_a8_g64(
    float2 fo, uint lane, device char *qa_grp, device float *sa_dst,
    device float *ra_dst) {
  const float amax = simd_max(fmax(fabs(fo.x), fabs(fo.y)));
  const float sa = amax * (1.0f / 127.0f);
  const float inv_sa = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int q0 = int(clamp(rint(fo.x * inv_sa), -127.0f, 127.0f));
  const int q1 = int(clamp(rint(fo.y * inv_sa), -127.0f, 127.0f));
  reinterpret_cast<device char2 *>(qa_grp)[lane] =
      char2(char(q0), char(q1));
  const int r_sum = simd_sum(q0 + q1);
  if (lane == 0u) {
    *sa_dst = sa;
    *ra_dst = float(r_sum);
  }
}

template <uint K>
inline __attribute__((always_inline)) void hc_accum_inj4_pair_q8(
    float y0, float y1, uint g_idx, uint lane, uint nax_ush_base,
    bool inj_nax_v2, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    thread float &ir0, thread float &ir1, thread float &ir2,
    thread float &ir3) {
  constexpr uint GROUPS = K / 64u;
  const float y_lsum = y0 + y1;
  if (inj_nax_v2) {
    device const uint *inj_sb = reinterpret_cast<device const uint *>(inject_s);
    device const uchar *ci = inject_w + ulong(g_idx) * 1024ul;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
      const uint sbi = inj_sb[ulong(g_idx) * 16ul + r];
      const float sci = as_type<float>((sbi & 0xFFFFu) << 16u);
      const float bii = as_type<float>(sbi & 0xFFFF0000u) - 1024.0f * sci;
      const ushort uw = reinterpret_cast<device const ushort *>(
          ci + ulong(r) * 64ul)[nax_ush_base];
      const float w0 = float(as_type<half>(ushort(0x6400u | (uw & 0xFFu))));
      const float w1 = float(as_type<half>(ushort(0x6400u | (uw >> 8u))));
      const float contrib = fma(sci, fma(y0, w0, y1 * w1), bii * y_lsum);
      if (r == 0u) ir0 += contrib;
      else if (r == 1u) ir1 += contrib;
      else if (r == 2u) ir2 += contrib;
      else ir3 += contrib;
    }
  } else {
#pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
      const ulong si_idx = ulong(r) * GROUPS + ulong(g_idx);
      const float sci = float(inject_s[si_idx]);
      const float bii = float(inject_b[si_idx]) - 1024.0f * sci;
      const ushort uw = reinterpret_cast<device const ushort *>(
          inject_w + ulong(r) * K + ulong(g_idx) * 64ul)[lane];
      const float w0 = float(as_type<half>(ushort(0x6400u | (uw & 0xFFu))));
      const float w1 = float(as_type<half>(ushort(0x6400u | (uw >> 8u))));
      const float contrib = fma(sci, fma(y0, w0, y1 * w1), bii * y_lsum);
      if (r == 0u) ir0 += contrib;
      else if (r == 1u) ir1 += contrib;
      else if (r == 2u) ir2 += contrib;
      else ir3 += contrib;
    }
  }
}

inline __attribute__((always_inline)) bfloat2 hc_gn_load_elem_ro(
    device const bfloat2 *x2, uint idx2, thread float &ss) {
  const bfloat2 xv = x2[idx2];
  const float2 fv = float2(xv);
  ss = fma(fv.x, fv.x, fma(fv.y, fv.y, ss));
  return xv;
}

inline __attribute__((always_inline)) bfloat2 hc_gn_load_elem_rw(
    device bfloat2 *x2, device const bfloat2 *b2, uint idx2, float gate,
    thread float &ss) {
  bfloat2 xv = x2[idx2];
  const bfloat2 bv = b2[idx2];
  xv = bfloat2(bfloat(float(xv.x) + float(bfloat(gate * float(bv.x)))),
               bfloat(float(xv.y) + float(bfloat(gate * float(bv.y)))));
  x2[idx2] = xv;
  const float2 fv = float2(xv);
  ss = fma(fv.x, fv.x, fma(fv.y, fv.y, ss));
  return xv;
}

inline __attribute__((always_inline)) bfloat2 hc_gn_dispatch_load(
    device const bfloat *x, ulong st_base, device const bfloat *branch,
    ulong br_base, uint idx2, float gate, thread float &ss) {
  (void)branch;
  (void)br_base;
  (void)gate;
  return hc_gn_load_elem_ro(
      reinterpret_cast<device const bfloat2 *>(x + st_base), idx2, ss);
}

inline __attribute__((always_inline)) bfloat2 hc_gn_dispatch_load(
    device bfloat *x, ulong st_base, device const bfloat *branch,
    ulong br_base, uint idx2, float gate, thread float &ss) {
  return hc_gn_load_elem_rw(
      reinterpret_cast<device bfloat2 *>(x + st_base),
      reinterpret_cast<device const bfloat2 *>(branch + br_base), idx2, gate,
      ss);
}

template <uint H, bool Deferred, typename XPtr>
inline __attribute__((always_inline)) void
qwen4_hc_group_norm_inject_a8_g64_tpl(
    XPtr x, device const bfloat *branch, device bfloat *hc_inject,
    device const bfloat *weight, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device bfloat *y, device char *qa_out, device float *sa_out,
    device float *ra_out, constant HcGroupNormInjectA8Params &p,
    threadgroup HcGroupNormInjectA8Smem &smem, uint3 group, uint lane,
    uint sgi) {
  static_assert(H == 2048u, "HcGroupNormInjectA8 specialized for H == 2048");
  constexpr uint HC = 4u, K = H * HC, GROUPS_S = H / 64u;

  const uint row = group.z;
  if (row >= p.mp)
    return;

  const uint s = sgi >> 2u;   // 0..3: HC stream
  const uint k_q = sgi & 3u;  // 0..3: 4 SGs per stream (8 groups of 64/SG)
  const uint gl_base = k_q * 8u;

  if (row >= p.rows) {
#pragma clang loop unroll(full)
    for (uint it = 0u; it < 8u; ++it) {
      const uint g_idx = s * GROUPS_S + gl_base + it;
      const ulong col_off = ulong(row) * ulong(K) + ulong(g_idx) * 64ul;
      reinterpret_cast<device char2 *>(qa_out + col_off)[lane] = char2(0);
      if (lane == 0u) {
        sa_out[ulong(g_idx) * ulong(p.mp) + row] = 0.0f;
        ra_out[ulong(g_idx) * ulong(p.mp) + row] = 0.0f;
      }
    }
    return;
  }

  const ulong st_base = ulong(row) * ulong(K) + ulong(s) * ulong(H);
  const ulong br_base = ulong(row) * ulong(H);
  const float gate =
      Deferred ? float(hc_inject[ulong(row) * HC + s]) : 0.0f;
  float ss = 0.0f;

  auto load_one = [&](uint it) -> bfloat2 {
    const uint idx2 = (gl_base + it) * 32u + lane;
    return hc_gn_dispatch_load(x, st_base, branch, br_base, idx2, gate, ss);
  };

  const bfloat2 xv0 = load_one(0u);
  const bfloat2 xv1 = load_one(1u);
  const bfloat2 xv2 = load_one(2u);
  const bfloat2 xv3 = load_one(3u);
  const bfloat2 xv4 = load_one(4u);
  const bfloat2 xv5 = load_one(5u);
  const bfloat2 xv6 = load_one(6u);
  const bfloat2 xv7 = load_one(7u);

  const float ss_sg = simd_sum(ss);
  if (lane == 0u) {
    smem.sg_ss[s][k_q] = ss_sg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv = precise::rsqrt(
      ((smem.sg_ss[s][0] + smem.sg_ss[s][1]) +
       (smem.sg_ss[s][2] + smem.sg_ss[s][3])) /
          float(H) +
      p.eps);

  const bool do_fwht = (p.flags & 1u) != 0u;
  const bool inj_nax_v2 = (p.flags & 2u) != 0u;
  const bool do_inject = (p.flags & 4u) != 0u;
  const uint q4_idx = lane >> 1u;
  const uint nax_ush_base =
      (((q4_idx & 3u) * 4u) + (q4_idx >> 2u)) * 2u + (lane & 1u);

  device const bfloat2 *nw2 =
      reinterpret_cast<device const bfloat2 *>(weight + ulong(s) * ulong(H));
  device bfloat2 *y2 = reinterpret_cast<device bfloat2 *>(y + st_base);
  float ir0 = 0.0f, ir1 = 0.0f, ir2 = 0.0f, ir3 = 0.0f;

  auto norm_inj_quant_one = [&](uint it, bfloat2 xv) {
    const uint gl = gl_base + it;
    const uint idx2 = gl * 32u + lane;
    const uint g_idx = s * GROUPS_S + gl;
    const bfloat2 wv2 = nw2[idx2];
    bfloat2 yv2;
    {
#pragma clang fp contract(off)
      const float2 scale2 = 1.0f + float2(wv2);
      yv2 = bfloat2(scale2 * (float2(xv) * inv));
    }
    y2[idx2] = yv2;
    const float y0 = float(yv2.x);
    const float y1 = float(yv2.y);
    if (do_inject) {
      hc_accum_inj4_pair_q8<K>(y0, y1, g_idx, lane, nax_ush_base, inj_nax_v2,
                               inject_w, inject_s, inject_b, ir0, ir1, ir2,
                               ir3);
    }
    float v0 = y0;
    float v1 = y1;
    if (do_fwht) {
      omlx_m5_fwht64_sg32(v0, v1, lane);
    }
    const ulong qa_off = ulong(row) * ulong(K) + ulong(g_idx) * 64ul;
    hc_quantize_pair_a8_g64(float2(v0, v1), lane, qa_out + qa_off,
                            sa_out + ulong(g_idx) * ulong(p.mp) + row,
                            ra_out + ulong(g_idx) * ulong(p.mp) + row);
  };

  norm_inj_quant_one(0u, xv0);
  norm_inj_quant_one(1u, xv1);
  norm_inj_quant_one(2u, xv2);
  norm_inj_quant_one(3u, xv3);
  norm_inj_quant_one(4u, xv4);
  norm_inj_quant_one(5u, xv5);
  norm_inj_quant_one(6u, xv6);
  norm_inj_quant_one(7u, xv7);

  if (do_inject) {
    const float s_ir0 = simd_sum(ir0);
    const float s_ir1 = simd_sum(ir1);
    const float s_ir2 = simd_sum(ir2);
    const float s_ir3 = simd_sum(ir3);
    if (lane == 0u) {
      smem.inj_part[0][sgi] = s_ir0;
      smem.inj_part[1][sgi] = s_ir1;
      smem.inj_part[2][sgi] = s_ir2;
      smem.inj_part[3][sgi] = s_ir3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u && lane < HC) {
      const float st0 = (smem.inj_part[lane][0] + smem.inj_part[lane][1]) +
                        (smem.inj_part[lane][2] + smem.inj_part[lane][3]);
      const float st1 = (smem.inj_part[lane][4] + smem.inj_part[lane][5]) +
                        (smem.inj_part[lane][6] + smem.inj_part[lane][7]);
      const float st2 = (smem.inj_part[lane][8] + smem.inj_part[lane][9]) +
                        (smem.inj_part[lane][10] + smem.inj_part[lane][11]);
      const float st3 = (smem.inj_part[lane][12] + smem.inj_part[lane][13]) +
                        (smem.inj_part[lane][14] + smem.inj_part[lane][15]);
      float v = float(bfloat((st0 + st1) + (st2 + st3)));
      v = float(bfloat(v * 0.25f));
      hc_inject[ulong(row) * HC + lane] =
          bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
    }
  }
}

// ============================================================================
// Stage-3 P4b + Pulled-Forward P5c:
// 1. 1-Dispatch Weight-Reusing T = 1..5 HC Mega-Kernels (512 thr/TG, 80 TGs on
//    80c M5 Ultra, 10 TGs on M4):
//      - qwen4_hc_all_mivfp4_fwht_bt_t512 (zero-branch P3 hot path, 0x7A)
//      - qwen4_hc_all_mivfp4_bt_t512      (all 128 mixed Q8/MIVFP4+FWHT combos)
//      - qwen4_hc_all_q8_bt_t512          (zero-branch Q8 v1 / MTP Q8, 0 B LUT)
//    Eliminates 194 dispatches & 194 UltraFusion barriers on verify_t4 while
//    reading down_w, inject_w, nw, and up_w ONCE across all rows in 1..5.
// 2. Spin-Free High-Occupancy T == 1 A/B Pair (OMLX_M5_HC_MODE=split_hiocc):
//      - qwen4_hc_norm_down_inject_mivfp4_t160 (160 TGs x 256 thr, 0 shuffles)
//      - qwen4_hc_up_mix_mivfp4_t320           (320 TGs x 128 thr, 1,664 B SRAM)
// ============================================================================

// [MODEL:Qwen4-35B-A3B] Expand H=2048, R=256 HcAllBtSmem to MAX_ROWS=8 for DFlash2 K=7 verify (M=8 rows):
// storing BF16-rounded mix_sh as bfloat keeps sizeof(HcAllBtSmem<256>) = 2,048 B + 4,096 B = 6,144 B
// (+1,024 B lut2 = 7,168 B <= 8,192 B, 0-ULP bit-exact, 0 B spill).
template <uint R>
struct HcAllBtSmem {
  union {
    float p1a_ss[16];
    float part[8][4][16];
    bfloat mix_sh[8][4][32];
  } sh;
  uint act_packed_sh[8][R / 2u];
};

inline __attribute__((always_inline)) bfloat2
hc_all_bt_p1a_load_add(device const bfloat2 *src2, device const bfloat2 *del2,
                       device bfloat2 *dst2, uint idx2, bool deferred,
                       float gate, thread float &ss) {
  bfloat2 mv = src2[idx2];
  if (deferred) {
    const bfloat2 dv = del2[idx2];
    mv = bfloat2(bfloat(float(mv.x) + float(bfloat(gate * float(dv.x)))),
                 bfloat(float(mv.y) + float(bfloat(gate * float(dv.y)))));
    dst2[idx2] = mv;
  }
  const float2 fv = float2(mv);
  ss = fma(fv.x, fv.x, ss);
  ss = fma(fv.y, fv.y, ss);
  return mv;
}

inline __attribute__((always_inline)) void
hc_all_bt_p1a_norm_fwht(device const bfloat2 *nw2,
                        device coherent(device) bfloat2 *norm2,
                        device coherent(device) bfloat2 *fwht2, uint idx2,
                        uint lane, bfloat2 mv, float inv, bool do_fwht) {
  const float2 wv = float2(nw2[idx2]);
  bfloat2 yv;
  {
#pragma clang fp contract(off)
    yv = bfloat2(bfloat((1.0f + wv.x) * (float(mv.x) * inv)),
                 bfloat((1.0f + wv.y) * (float(mv.y) * inv)));
  }
  norm2[idx2] = yv;
  if (do_fwht) {
    float v0 = float(yv.x);
    float v1 = float(yv.y);
    omlx_m5_fwht64_sg32(v0, v1, lane);
    fwht2[idx2] = bfloat2(bfloat(v0), bfloat(v1));
  }
}

template <int Mode>
inline __attribute__((always_inline)) void hc_all_bt_down_accum_coh(
    device coherent(device) const bfloat *x_row_g, uint lane16, uint dr,
    bool down_mivfp4, half4 w0, half4 w1, half4 w2, half4 w3, float sc,
    float bi, thread float &ar) {
  const bfloat4 yv =
      reinterpret_cast<device coherent(device) const bfloat4 *>(x_row_g)[lane16];
  const uint2 p0 = as_type<uint2>(yv);
  const uint2 p1 = simd_shuffle_xor(p0, ushort(4u));
  const uint2 a = (dr & 1u) ? p1 : p0;
  const uint2 b = (dr & 1u) ? p0 : p1;
  const uint2 p2 = simd_shuffle_xor(p0, ushort(8u));
  const uint2 p3 = simd_shuffle_xor(p0, ushort(12u));
  const uint2 c = (dr & 1u) ? p3 : p2;
  const uint2 e = (dr & 1u) ? p2 : p3;
  float d = hc_dot4_h4(float4(as_type<bfloat4>((dr & 2u) ? c : a)), w0, 0.0f);
  d = hc_dot4_h4(float4(as_type<bfloat4>((dr & 2u) ? e : b)), w1, d);
  d = hc_dot4_h4(float4(as_type<bfloat4>((dr & 2u) ? a : c)), w2, d);
  d = hc_dot4_h4(float4(as_type<bfloat4>((dr & 2u) ? b : e)), w3, d);
  if (Mode >= 2) {
    ar = fma(sc, d, ar);
  } else if (Mode >= 1 && down_mivfp4) {
    ar = fma(sc, d, ar);
  } else {
    const float4 xf_dn = float4(yv);
    float lsum = (xf_dn.x + xf_dn.y) + (xf_dn.z + xf_dn.w);
    lsum += simd_shuffle_xor(lsum, 4u);
    lsum += simd_shuffle_xor(lsum, 8u);
    ar += fma(sc, d, bi * lsum);
  }
}

inline __attribute__((always_inline)) void hc_all_bt_inj_accum_coh(
    device coherent(device) const bfloat *x_raw_g, uint lane16, half4 iw_h4,
    float sci, float bii, thread float &ir) {
  const float4 xf_raw = float4(
      reinterpret_cast<device coherent(device) const bfloat4 *>(x_raw_g)[lane16]);
  const float lsum_i = (xf_raw.x + xf_raw.y) + (xf_raw.z + xf_raw.w);
  ir += fma(sci, hc_dot4_h4(xf_raw, iw_h4, 0.0f), bii * lsum_i);
}

inline __attribute__((always_inline)) void
hc_all_bt_up_accum_miv(threadgroup const uint *act_row, uint base_u, half4 w0,
                       half4 w1, half4 w2, half4 w3, float sc,
                       thread float &acc_r) {
  float d = hc_dot4_h4(hc_unpack_act4(act_row, base_u + 0u), w0, 0.0f);
  d = hc_dot4_h4(hc_unpack_act4(act_row, base_u + 8u), w1, d);
  d = hc_dot4_h4(hc_unpack_act4(act_row, base_u + 16u), w2, d);
  d = hc_dot4_h4(hc_unpack_act4(act_row, base_u + 24u), w3, d);
  acc_r = fma(sc, d, acc_r);
}

inline __attribute__((always_inline)) void
hc_all_bt_up_accum_q8(threadgroup const uint *act_row, uint base_u, half4 w0,
                      half4 w1, half4 w2, half4 w3, float sc, float bi,
                      thread float &acc_r) {
  float4 xf = hc_unpack_act4(act_row, base_u + 0u);
  float lsum = (xf.x + xf.y) + (xf.z + xf.w);
  float d = hc_dot4_h4(xf, w0, 0.0f);
  xf = hc_unpack_act4(act_row, base_u + 8u);
  lsum += (xf.x + xf.y) + (xf.z + xf.w);
  d = hc_dot4_h4(xf, w1, d);
  xf = hc_unpack_act4(act_row, base_u + 16u);
  lsum += (xf.x + xf.y) + (xf.z + xf.w);
  d = hc_dot4_h4(xf, w2, d);
  xf = hc_unpack_act4(act_row, base_u + 24u);
  lsum += (xf.x + xf.y) + (xf.z + xf.w);
  d = hc_dot4_h4(xf, w3, d);
  acc_r += fma(sc, d, bi * lsum);
}

template <uint R>
inline __attribute__((always_inline)) void
hc_all_bt_stage_dn(threadgroup HcAllBtSmem<R> &smem, uint r, uint dr, uint sgi,
                   uint g_pair, uint k_l, float val) {
  val += simd_shuffle_xor(val, 1u);
  val += simd_shuffle_xor(val, 2u);
  val += simd_shuffle_xor(val, 16u);
  if (g_pair == 0u && k_l == 0u) {
    smem.sh.part[r][dr][sgi] = val;
  }
}

template <uint R>
inline __attribute__((always_inline)) void
hc_all_bt_stage_inj(threadgroup HcAllBtSmem<R> &smem, uint r, uint sgi, uint lane,
                    float val) {
  const float iv = simd_sum(val);
  if (lane == 0u) {
    smem.sh.part[r][0][sgi] = iv;
  }
}

template <uint R>
inline __attribute__((always_inline)) float
hc_all_bt_sum16(threadgroup const HcAllBtSmem<R> &smem, uint r, uint slot) {
  const float s0 =
      (smem.sh.part[r][slot][0] + smem.sh.part[r][slot][4]) +
      (smem.sh.part[r][slot][8] + smem.sh.part[r][slot][12]);
  const float s1 =
      (smem.sh.part[r][slot][1] + smem.sh.part[r][slot][5]) +
      (smem.sh.part[r][slot][9] + smem.sh.part[r][slot][13]);
  const float s2 =
      (smem.sh.part[r][slot][2] + smem.sh.part[r][slot][6]) +
      (smem.sh.part[r][slot][10] + smem.sh.part[r][slot][14]);
  const float s3 =
      (smem.sh.part[r][slot][3] + smem.sh.part[r][slot][7]) +
      (smem.sh.part[r][slot][11] + smem.sh.part[r][slot][15]);
  return (s0 + s1) + (s2 + s3);
}

template <uint K, uint R>
inline __attribute__((always_inline)) void
hc_all_bt_stage_mix(device coherent(device) const bfloat *hc_normed,
                    threadgroup HcAllBtSmem<R> &smem, uint r, uint st,
                    uint out_row, uint local_h, float acc_r) {
  const bfloat yv = hc_normed[ulong(r) * K + out_row];
  const float u = float(bfloat(acc_r));
  const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
  smem.sh.mix_sh[r][st][local_h] = bfloat(float(g_val) * float(yv));
}

// Mode: 0 = PureQ8 (0 B LUT SRAM), 1 = Mixed MIVFP4/Q8, 2 = PureMivfp4Fwht (0x7A)
// 1-Dispatch 3-Phase Weight-Reusing Mega-Kernel for T = 1..5:
//   Phase 1a: Write hc_dst (when deferred), hc_normed, and (when down_fwht)
//             hc_fwht ONCE across rows * 4 stream-rows (80x less FWHT-64 & norm
//             work than per-r_blk recomputation!), using coherent(device) stores.
//   Grid Barrier #1 (AllSgsWrote=true): Publishes hc_normed/hc_fwht + lut2[256].
//   Phase 1b: Stream down_w ONCE across rows in 1..5 with 0 FWHT-64, 0 norm,
//             0 live inject registers (only a0..a4 + w0..w3 + sc), and 4x less
//             coherent L2 traffic via 1-load/lane + 3-op hc_bcast_dr4_xor. On
//             r_blk < 4, runs 100%-lane dr-parallel Q8 inject AFTER act_u32
//             writeback (reusing a0..a4 regs & part[r][0][sgi]).
//   Grid Barrier #2 (AllSgsWrote=false): Lightweight sgi==0u barrier for act_u32.
//   Phase 2:  Pre-rotate act_u32[rows, 320] in TG SRAM, stream up_w ONCE across
//             rows in 1..5, read 1 coherent BF16 hc_normed per col, and write
//             mixed[rows, 2560].
// [MODEL:Qwen4-35B-A3B] Mode 3 = Mixed (MIVFP4+FWHT64 down, Q8 oq_nax_lane_g64_v2 no-FWHT up) for 48/81 HC modules.
template <uint H, uint R, int Mode, bool EmitTap = false>
inline __attribute__((always_inline)) void hc_all_bt_t512_impl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, device coherent(device) bfloat *hc_normed,
    device coherent(device) bfloat *hc_fwht, constant HcAllParams &p,
    threadgroup HcAllBtSmem<R> &smem, threadgroup half2 *lut2, uint3 group,
    uint simdlane, uint sgi, device bfloat *tap_dst = nullptr) {
  constexpr uint HC = 4u, K = H * HC, GS = 64u;
  constexpr uint GROUPS = K / GS;
  constexpr uint GROUPS_S = H / GS;
  constexpr uint GROUPS_R = R / GS;
  constexpr uint NUM_BLKS = R / 4u;
  // [MODEL:Qwen4-35B-A3B] Support up to M=8 verify rows in 1-dispatch bt_t512 for DFlash2 K=7.
  constexpr uint MAX_ROWS = 8u;

  const uint tg = group.y;
  const uint num_tgs = p.num_tgs;
  const uint rows = p.rows;
  if (rows == 0u || rows > MAX_ROWS || num_tgs == 0u || tg >= num_tgs)
    return;

  const uint lane = simdlane;
  const uint tid = sgi * 32u + lane;
  const uint s = sgi & 3u;    // 0..3: HC stream
  const uint k_q = sgi >> 2u; // 0..3: 4 SGs per stream
  const bool deferred = (p.deferred != 0u);
  const bool down_mivfp4 =
      (Mode >= 2) ? true : ((Mode == 0) ? false : ((p.flags & 8u) != 0u));
  const bool up_mivfp4 =
      (Mode == 2) ? true
                  : ((Mode == 0 || Mode == 3) ? false : ((p.flags & 16u) != 0u));
  const bool down_fwht =
      (Mode >= 2) ? true : ((Mode == 0) ? false : ((p.flags & 32u) != 0u));
  const bool up_fwht =
      (Mode == 2) ? true
                  : ((Mode == 0 || Mode == 3) ? false : ((p.flags & 64u) != 0u));
  if (Mode >= 2) {
    (void)down_b;
    (void)up_b;
  }
  // [MODEL:Qwen4-35B-A3B] Read inj_nax_v2 from p.flags bit 1 instead of hardcoding true in Mode == 2.
  const bool inj_nax_v2 = (p.flags & 2u) != 0u;

  if (Mode >= 1 && (Mode >= 2 || down_mivfp4 || up_mivfp4)) {
    hc_mivfp4_init_lut2_gauss(lut2, tid, 512u);
  }

  // Phase 1a: Compute hc_dst (deferred), hc_normed, and optional FWHT-64
  // hc_fwht EXACTLY ONCE per (row, stream) across all 512 threads/TG (40 groups
  // of 64 elements = 2..3 groups/SG, 0 redundant FWHT-64 in Phase 1b!).
  const uint total_sr = rows * HC;
  for (uint sr = tg; sr < total_sr; sr += num_tgs) {
    const uint r = sr >> 2u;
    const uint st = sr & 3u;
    const ulong st_off = ulong(r) * K + ulong(st) * H;
    const ulong nw_off = ulong(st) * H;
    device const bfloat2 *src2 =
        reinterpret_cast<device const bfloat2 *>(hc_src + st_off);
    device const bfloat2 *del2 =
        reinterpret_cast<device const bfloat2 *>(delta + ulong(r) * H);
    device const bfloat2 *nw2 =
        reinterpret_cast<device const bfloat2 *>(nw + nw_off);
    device bfloat2 *dst2 = reinterpret_cast<device bfloat2 *>(hc_dst + st_off);
    device coherent(device) bfloat2 *norm2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_normed + st_off);
    device coherent(device) bfloat2 *fwht2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_fwht + st_off);
    const float gate =
        deferred ? float(inj_buf[p.inj_in_off + ulong(r) * HC + st]) : 0.0f;

    const uint idx0 = sgi * 32u + lane;
    const uint idx1 = (sgi + 16u) * 32u + lane;
    const uint idx2 = (sgi + 32u) * 32u + lane;
    float ss = 0.0f;
    const bfloat2 mv0 =
        hc_all_bt_p1a_load_add(src2, del2, dst2, idx0, deferred, gate, ss);
    const bfloat2 mv1 =
        hc_all_bt_p1a_load_add(src2, del2, dst2, idx1, deferred, gate, ss);
    bfloat2 mv2 = bfloat2(0.0bf);
    if (H > 2048u && sgi < ((H - 2048u) / 64u)) {
      mv2 = hc_all_bt_p1a_load_add(src2, del2, dst2, idx2, deferred, gate, ss);
    }
    const float ss_sg = simd_sum(ss);
    if (lane == 0u) {
      smem.sh.p1a_ss[sgi] = ss_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ss0 = (smem.sh.p1a_ss[0] + smem.sh.p1a_ss[1]) +
                      (smem.sh.p1a_ss[2] + smem.sh.p1a_ss[3]);
    const float ss1 = (smem.sh.p1a_ss[4] + smem.sh.p1a_ss[5]) +
                      (smem.sh.p1a_ss[6] + smem.sh.p1a_ss[7]);
    const float ss2 = (smem.sh.p1a_ss[8] + smem.sh.p1a_ss[9]) +
                      (smem.sh.p1a_ss[10] + smem.sh.p1a_ss[11]);
    const float ss3 = (smem.sh.p1a_ss[12] + smem.sh.p1a_ss[13]) +
                      (smem.sh.p1a_ss[14] + smem.sh.p1a_ss[15]);
    const float inv =
        precise::rsqrt(((ss0 + ss1) + (ss2 + ss3)) / float(H) + p.eps);

    const bool do_fwht = (Mode >= 1) && down_fwht;
    hc_all_bt_p1a_norm_fwht(nw2, norm2, fwht2, idx0, lane, mv0, inv, do_fwht);
    hc_all_bt_p1a_norm_fwht(nw2, norm2, fwht2, idx1, lane, mv1, inv, do_fwht);
    if (H > 2048u && sgi < ((H - 2048u) / 64u)) {
      hc_all_bt_p1a_norm_fwht(nw2, norm2, fwht2, idx2, lane, mv2, inv, do_fwht);
    }
    if (sr + num_tgs < total_sr) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Coherent grid barrier #1: publishes all 16 SGs' hc_normed/hc_fwht writes
  // AND lut2[256] across all num_tgs TGs.
  hc_grid_barrier<true>(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  // Phase 1b: Weight-reusing down (+ post-down 100%-lane dr-parallel inject on
  // r_blk < 4) across rows in 1..5. Each down_w tile is loaded & decoded ONCE;
  // zero FWHT-64, zero RMSNorm, zero live inject regs during down loop!
  {
    const uint g_pair = lane >> 4u;    // 0..1: 2 adjacent K-groups
    const uint dr = (lane >> 2u) & 3u; // 0..3: 4 contiguous rows in c_tile
    const uint k_l = lane & 3u;        // 0..3: 4 contiguous quartets
    const uint lane16 = lane & 15u;
    const bool down_nax_v2 = (p.flags & 1u) != 0u;
    device const uint *down_sb = reinterpret_cast<device const uint *>(down_s);
    device const uint *inj_sb = reinterpret_cast<device const uint *>(inject_s);
    device coherent(device) const bfloat *x_dn =
        (Mode >= 1 && down_fwht) ? hc_fwht : hc_normed;

    // [MODEL:Qwen4-35B-A3B] Run 4-row Q8 inject BEFORE down loop so inject_w/s/b/inj_buf
    // (8 pointer GPRs) die completely before down_w + up_w loops, while TGs 64..67 still
    // execute inject 100% concurrently alongside TGs 0..63 running down on >=68-TG grids.
    const bool parallel_inj_tgs = (R == 256u) && (num_tgs >= (NUM_BLKS + HC));
    if (p.inject != 0u) {
      const uint inj_tg0 = parallel_inj_tgs ? NUM_BLKS : 0u;
      if (tg >= inj_tg0) {
        for (uint inj_row = tg - inj_tg0; inj_row < HC; inj_row += num_tgs) {
          float i0 = 0.0f, i1 = 0.0f, i2 = 0.0f, i3 = 0.0f, i4 = 0.0f,
                i5 = 0.0f, i6 = 0.0f, i7 = 0.0f;
          for (uint it = 0u; it < (GROUPS_S / 8u); ++it) {
            const uint g_loc = k_q * (GROUPS_S / 4u) + it * 2u + g_pair;
            const uint g = s * GROUPS_S + g_loc;
            const ulong g_off = ulong(s) * H + ulong(g_loc) * GS;
            uint iw_u;
            float sci, bii;
            if (inj_nax_v2) {
              device const uchar *ci = inject_w + ulong(g) * 1024ul;
              iw_u = reinterpret_cast<device const uint *>(
                  ci + ulong(inj_row) * 64ul)[k_l * 4u + dr];
              const uint sbi = inj_sb[ulong(g) * 16ul + inj_row];
              sci = as_type<float>((sbi & 0xFFFFu) << 16u);
              bii = as_type<float>(sbi & 0xFFFF0000u) - 1024.0f * sci;
            } else {
              const ulong si_idx = ulong(inj_row) * GROUPS + ulong(g);
              sci = float(inject_s[si_idx]);
              bii = float(inject_b[si_idx]) - 1024.0f * sci;
              device const uint *wu = reinterpret_cast<device const uint *>(
                  inject_w + ulong(inj_row) * K + ulong(g) * GS);
              iw_u = wu[lane16];
            }
            const half4 iw_h4 = hc_unpack_q8_h4(iw_u);
            hc_all_bt_inj_accum_coh(hc_normed + g_off, lane16, iw_h4, sci, bii,
                                    i0);
            if (rows > 1u)
              hc_all_bt_inj_accum_coh(hc_normed + 1ul * K + g_off, lane16,
                                      iw_h4, sci, bii, i1);
            if (rows > 2u)
              hc_all_bt_inj_accum_coh(hc_normed + 2ul * K + g_off, lane16,
                                      iw_h4, sci, bii, i2);
            if (rows > 3u)
              hc_all_bt_inj_accum_coh(hc_normed + 3ul * K + g_off, lane16,
                                      iw_h4, sci, bii, i3);
            if (rows > 4u)
              hc_all_bt_inj_accum_coh(hc_normed + 4ul * K + g_off, lane16,
                                      iw_h4, sci, bii, i4);
            if (rows > 5u)
              hc_all_bt_inj_accum_coh(hc_normed + 5ul * K + g_off, lane16,
                                      iw_h4, sci, bii, i5);
            if (rows > 6u)
              hc_all_bt_inj_accum_coh(hc_normed + 6ul * K + g_off, lane16,
                                      iw_h4, sci, bii, i6);
            if (rows > 7u)
              hc_all_bt_inj_accum_coh(hc_normed + 7ul * K + g_off, lane16,
                                      iw_h4, sci, bii, i7);
          }
          hc_all_bt_stage_inj(smem, 0u, sgi, lane, i0);
          if (rows > 1u)
            hc_all_bt_stage_inj(smem, 1u, sgi, lane, i1);
          if (rows > 2u)
            hc_all_bt_stage_inj(smem, 2u, sgi, lane, i2);
          if (rows > 3u)
            hc_all_bt_stage_inj(smem, 3u, sgi, lane, i3);
          if (rows > 4u)
            hc_all_bt_stage_inj(smem, 4u, sgi, lane, i4);
          if (rows > 5u)
            hc_all_bt_stage_inj(smem, 5u, sgi, lane, i5);
          if (rows > 6u)
            hc_all_bt_stage_inj(smem, 6u, sgi, lane, i6);
          if (rows > 7u)
            hc_all_bt_stage_inj(smem, 7u, sgi, lane, i7);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sgi == 0u && lane < rows) {
            float v = float(bfloat(hc_all_bt_sum16(smem, lane, 0u)));
            v = float(bfloat(v * 0.25f));
            inj_buf[p.inj_out_off + ulong(lane) * HC + inj_row] =
                bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
          }
          if (!parallel_inj_tgs) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }
    }

    for (uint r_blk = tg; r_blk < NUM_BLKS; r_blk += num_tgs) {
      const uint r_base = r_blk * 4u;
      const ulong tile_n = ulong(r_blk >> 2u);
      const uint rn = (r_blk & 3u) * 4u + dr;

      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f,
            a6 = 0.0f, a7 = 0.0f;

      for (uint it = 0u; it < (GROUPS_S / 8u); ++it) {
        const uint g_loc = k_q * (GROUPS_S / 4u) + it * 2u + g_pair;
        const uint g = s * GROUPS_S + g_loc;
        const ulong g_off = ulong(s) * H + ulong(g_loc) * GS;

        half4 w0, w1, w2, w3;
        float sc = 0.0f, bi = 0.0f;
        if (Mode >= 2) {
          device const uchar *c_tile =
              down_w + (tile_n * GROUPS + ulong(g)) * 512ul;
          const uint2 cw = reinterpret_cast<device const uint2 *>(
              c_tile + ulong(rn) * 32ul)[k_l];
          const uint ms = down_sb[ulong(g) * R + r_base + dr];
          sc = as_type<float>((ms & 0xFFFFu) << 16u);
          const half4 uh = hc_mivfp4_decode_u4_h4(ms);
          w0 = half4(lut2[cw.x & 0xFFu], lut2[(cw.x >> 8u) & 0xFFu]) * uh.x;
          w1 = half4(lut2[(cw.x >> 16u) & 0xFFu], lut2[cw.x >> 24u]) * uh.y;
          w2 = half4(lut2[cw.y & 0xFFu], lut2[(cw.y >> 8u) & 0xFFu]) * uh.z;
          w3 = half4(lut2[(cw.y >> 16u) & 0xFFu], lut2[cw.y >> 24u]) * uh.w;
        } else if (Mode == 1 && down_mivfp4) {
          device const uchar *c_tile =
              down_w + (tile_n * GROUPS + ulong(g)) * 512ul;
          const uint2 cw = reinterpret_cast<device const uint2 *>(
              c_tile + ulong(rn) * 32ul)[k_l];
          const uint ms = down_sb[ulong(g) * R + r_base + dr];
          sc = as_type<float>((ms & 0xFFFFu) << 16u);
          const half4 uh = hc_mivfp4_decode_u4_h4(ms);
          w0 = half4(lut2[cw.x & 0xFFu], lut2[(cw.x >> 8u) & 0xFFu]) * uh.x;
          w1 = half4(lut2[(cw.x >> 16u) & 0xFFu], lut2[cw.x >> 24u]) * uh.y;
          w2 = half4(lut2[cw.y & 0xFFu], lut2[(cw.y >> 8u) & 0xFFu]) * uh.z;
          w3 = half4(lut2[(cw.y >> 16u) & 0xFFu], lut2[cw.y >> 24u]) * uh.w;
        } else {
          uint4 cb;
          if (down_nax_v2) {
            device const uchar *c_tile =
                down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
            cb = reinterpret_cast<device const uint4 *>(
                c_tile + ulong(rn) * 64ul)[k_l];
            const uint sbp = down_sb[ulong(g) * R + r_base + dr];
            sc = as_type<float>((sbp & 0xFFFFu) << 16u);
            bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
          } else {
            const ulong nr = ulong(r_base + dr);
            sc = float(down_s[nr * GROUPS + ulong(g)]);
            bi = float(down_b[nr * GROUPS + ulong(g)]) - 1024.0f * sc;
            device const uint *wu = reinterpret_cast<device const uint *>(
                down_w + nr * K + ulong(g) * GS);
            cb = uint4(wu[k_l], wu[4u + k_l], wu[8u + k_l], wu[12u + k_l]);
          }
          w0 = hc_unpack_q8_h4(cb.x);
          w1 = hc_unpack_q8_h4(cb.y);
          w2 = hc_unpack_q8_h4(cb.z);
          w3 = hc_unpack_q8_h4(cb.w);
        }

        hc_all_bt_down_accum_coh<Mode>(x_dn + g_off, lane16, dr, down_mivfp4,
                                       w0, w1, w2, w3, sc, bi, a0);
        if (rows > 1u)
          hc_all_bt_down_accum_coh<Mode>(x_dn + 1ul * K + g_off, lane16, dr,
                                         down_mivfp4, w0, w1, w2, w3, sc, bi,
                                         a1);
        if (rows > 2u)
          hc_all_bt_down_accum_coh<Mode>(x_dn + 2ul * K + g_off, lane16, dr,
                                         down_mivfp4, w0, w1, w2, w3, sc, bi,
                                         a2);
        if (rows > 3u)
          hc_all_bt_down_accum_coh<Mode>(x_dn + 3ul * K + g_off, lane16, dr,
                                         down_mivfp4, w0, w1, w2, w3, sc, bi,
                                         a3);
        if (rows > 4u)
          hc_all_bt_down_accum_coh<Mode>(x_dn + 4ul * K + g_off, lane16, dr,
                                         down_mivfp4, w0, w1, w2, w3, sc, bi,
                                         a4);
        if (rows > 5u)
          hc_all_bt_down_accum_coh<Mode>(x_dn + 5ul * K + g_off, lane16, dr,
                                         down_mivfp4, w0, w1, w2, w3, sc, bi,
                                         a5);
        if (rows > 6u)
          hc_all_bt_down_accum_coh<Mode>(x_dn + 6ul * K + g_off, lane16, dr,
                                         down_mivfp4, w0, w1, w2, w3, sc, bi,
                                         a6);
        if (rows > 7u)
          hc_all_bt_down_accum_coh<Mode>(x_dn + 7ul * K + g_off, lane16, dr,
                                         down_mivfp4, w0, w1, w2, w3, sc, bi,
                                         a7);
      }

      hc_all_bt_stage_dn(smem, 0u, dr, sgi, g_pair, k_l, a0);
      if (rows > 1u)
        hc_all_bt_stage_dn(smem, 1u, dr, sgi, g_pair, k_l, a1);
      if (rows > 2u)
        hc_all_bt_stage_dn(smem, 2u, dr, sgi, g_pair, k_l, a2);
      if (rows > 3u)
        hc_all_bt_stage_dn(smem, 3u, dr, sgi, g_pair, k_l, a3);
      if (rows > 4u)
        hc_all_bt_stage_dn(smem, 4u, dr, sgi, g_pair, k_l, a4);
      if (rows > 5u)
        hc_all_bt_stage_dn(smem, 5u, dr, sgi, g_pair, k_l, a5);
      if (rows > 6u)
        hc_all_bt_stage_dn(smem, 6u, dr, sgi, g_pair, k_l, a6);
      if (rows > 7u)
        hc_all_bt_stage_dn(smem, 7u, dr, sgi, g_pair, k_l, a7);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sgi == 0u && lane < rows * 2u) {
        const uint r = lane >> 1u;
        const uint pair = lane & 1u;
        const uint r0 = pair * 2u;
        const uint r1 = r0 + 1u;
        float v0 = float(bfloat(hc_all_bt_sum16(smem, r, r0)));
        v0 = float(bfloat(v0 * 0.25f));
        const bfloat ao0 = bfloat(v0 / (1.0f + metal::exp(-v0)));
        float v1 = float(bfloat(hc_all_bt_sum16(smem, r, r1)));
        v1 = float(bfloat(v1 * 0.25f));
        const bfloat ao1 = bfloat(v1 / (1.0f + metal::exp(-v1)));
        const uint packed =
            uint(as_type<ushort>(ao0)) | (uint(as_type<ushort>(ao1)) << 16u);
        atomic_store_explicit(
            &act_u32[ulong(r) * ulong(R / 2u) + r_blk * 2u + pair], packed,
            memory_order_relaxed);
      }

      if (r_blk + num_tgs < NUM_BLKS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Coherent grid barrier #2: publishes act_u32 across all rows simultaneously.
  hc_grid_barrier<false>(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  // Phase 2: Cooperatively load & optionally FWHT-64-rotate act_u32[rows, R/2]
  // into TG SRAM (<= 4,096 B), then stream up_w ONCE across all rows in 1..8
  // reading coherent hc_normed directly (0 hc_src/delta/nw/hc_dst work!).
  {
    const uint total_g = rows * GROUPS_R;
    for (uint rg = sgi; rg < total_g; rg += 16u) {
      const uint r_st = (GROUPS_R == 4u) ? (rg >> 2u) : ((rg * 13u) >> 6u);
      const uint g_st = rg - r_st * GROUPS_R;
      uint pk = atomic_load_explicit(
          &act_u32[ulong(r_st) * ulong(R / 2u) + g_st * 32u + lane],
          memory_order_relaxed);
      if (Mode == 1 || Mode == 2) {
        if (up_fwht) {
          float v0 = as_type<float>((pk & 0xFFFFu) << 16u);
          float v1 = as_type<float>(pk & 0xFFFF0000u);
          omlx_m5_fwht64_sg32(v0, v1, lane);
          pk = uint(as_type<ushort>(bfloat(v0))) |
               (uint(as_type<ushort>(bfloat(v1))) << 16u);
        }
      }
      smem.act_packed_sh[r_st][g_st * 32u + lane] = pk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool up_nax_v2 = (Mode == 3) ? true : ((p.flags & 4u) != 0u);
    const uint row_bytes = p.up_stride;
    const uint rs_groups = row_bytes / GS;
    device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);

    const uint st = sgi >> 2u;    // 0..3: 4 SGs per stream
    const uint sg_sub = sgi & 3u; // 0..3: 4 x 8-col slices = 32 h-cols/u_blk
    const uint dh = lane >> 2u;   // 0..7: 8 contiguous rows in c_tile
    const uint k_l = lane & 3u;   // 0..3: 4 contiguous quartets
    const uint local_h = sg_sub * 8u + dh;

    if (R == 256u) {
      for (uint s8_base = tg; s8_base < (H / 8u); s8_base += num_tgs * 4u) {
        const uint slice8 = s8_base + sg_sub * num_tgs;
        const bool active_s8 = (slice8 < (H / 8u));
        const uint h_sg_base = slice8 * 8u;
        const uint h_col = h_sg_base + dh;
        const uint out_row = st * H + h_col;
        const ulong tile_n = ulong(st * (H / 16u)) + ulong(slice8 >> 1u);
        const uint rn = (slice8 & 1u) * 8u + dh;

        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f,
              u6 = 0.0f, u7 = 0.0f;
        if (active_s8) {
          for (uint g = 0u; g < GROUPS_R; ++g) {
            half4 w0, w1, w2, w3;
            float sc = 0.0f, bi = 0.0f;
            if (Mode == 2) {
              device const uchar *c_tile =
                  up_w + (tile_n * GROUPS_R + ulong(g)) * 512ul;
              const uint2 cw = reinterpret_cast<device const uint2 *>(
                  c_tile + ulong(rn) * 32ul)[k_l];
              const uint ms = up_sb[ulong(g) * K + out_row];
              sc = as_type<float>((ms & 0xFFFFu) << 16u);
              const half4 uh = hc_mivfp4_decode_u4_h4(ms);
              w0 = half4(lut2[cw.x & 0xFFu], lut2[(cw.x >> 8u) & 0xFFu]) * uh.x;
              w1 = half4(lut2[(cw.x >> 16u) & 0xFFu], lut2[cw.x >> 24u]) * uh.y;
              w2 = half4(lut2[cw.y & 0xFFu], lut2[(cw.y >> 8u) & 0xFFu]) * uh.z;
              w3 = half4(lut2[(cw.y >> 16u) & 0xFFu], lut2[cw.y >> 24u]) * uh.w;
            } else if (Mode == 3) {
              device const uchar *c_tile =
                  up_w + (tile_n * GROUPS_R + ulong(g)) * 1024ul;
              const uint4 cb = reinterpret_cast<device const uint4 *>(
                  c_tile + ulong(rn) * 64ul)[k_l];
              const uint sbp = up_sb[ulong(g) * K + out_row];
              sc = as_type<float>((sbp & 0xFFFFu) << 16u);
              bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
              w0 = hc_unpack_q8_h4(cb.x);
              w1 = hc_unpack_q8_h4(cb.y);
              w2 = hc_unpack_q8_h4(cb.z);
              w3 = hc_unpack_q8_h4(cb.w);
            } else if (Mode == 1 && up_mivfp4) {
              device const uchar *c_tile =
                  up_w + (tile_n * GROUPS_R + ulong(g)) * 512ul;
              const uint2 cw = reinterpret_cast<device const uint2 *>(
                  c_tile + ulong(rn) * 32ul)[k_l];
              const uint ms = up_sb[ulong(g) * K + out_row];
              sc = as_type<float>((ms & 0xFFFFu) << 16u);
              const half4 uh = hc_mivfp4_decode_u4_h4(ms);
              w0 = half4(lut2[cw.x & 0xFFu], lut2[(cw.x >> 8u) & 0xFFu]) * uh.x;
              w1 = half4(lut2[(cw.x >> 16u) & 0xFFu], lut2[cw.x >> 24u]) * uh.y;
              w2 = half4(lut2[cw.y & 0xFFu], lut2[(cw.y >> 8u) & 0xFFu]) * uh.z;
              w3 = half4(lut2[(cw.y >> 16u) & 0xFFu], lut2[cw.y >> 24u]) * uh.w;
            } else {
              uint4 cb;
              if (up_nax_v2) {
                device const uchar *c_tile =
                    up_w + (tile_n * GROUPS_R + ulong(g)) * 1024ul;
                cb = reinterpret_cast<device const uint4 *>(
                    c_tile + ulong(rn) * 64ul)[k_l];
                const uint sbp = up_sb[ulong(g) * K + out_row];
                sc = as_type<float>((sbp & 0xFFFFu) << 16u);
                bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
              } else {
                const ulong nr = ulong(out_row);
                sc = float(up_s[nr * rs_groups + g]);
                bi = float(up_b[nr * rs_groups + g]) - 1024.0f * sc;
                device const uint *wu = reinterpret_cast<device const uint *>(
                    up_w + nr * row_bytes + ulong(g) * GS);
                cb = uint4(wu[k_l], wu[4u + k_l], wu[8u + k_l], wu[12u + k_l]);
              }
              w0 = hc_unpack_q8_h4(cb.x);
              w1 = hc_unpack_q8_h4(cb.y);
              w2 = hc_unpack_q8_h4(cb.z);
              w3 = hc_unpack_q8_h4(cb.w);
            }
            const uint base_u = g * 32u + k_l * 2u;
            if (Mode == 2) {
              hc_all_bt_up_accum_miv(smem.act_packed_sh[0], base_u, w0, w1, w2,
                                     w3, sc, u0);
              if (rows > 1u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[1], base_u, w0, w1,
                                       w2, w3, sc, u1);
              if (rows > 2u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[2], base_u, w0, w1,
                                       w2, w3, sc, u2);
              if (rows > 3u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[3], base_u, w0, w1,
                                       w2, w3, sc, u3);
              if (rows > 4u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[4], base_u, w0, w1,
                                       w2, w3, sc, u4);
              if (rows > 5u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[5], base_u, w0, w1,
                                       w2, w3, sc, u5);
              if (rows > 6u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[6], base_u, w0, w1,
                                       w2, w3, sc, u6);
              if (rows > 7u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[7], base_u, w0, w1,
                                       w2, w3, sc, u7);
            } else if (Mode == 3 || Mode == 0) {
              hc_all_bt_up_accum_q8(smem.act_packed_sh[0], base_u, w0, w1, w2,
                                    w3, sc, bi, u0);
              if (rows > 1u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[1], base_u, w0, w1, w2,
                                      w3, sc, bi, u1);
              if (rows > 2u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[2], base_u, w0, w1, w2,
                                      w3, sc, bi, u2);
              if (rows > 3u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[3], base_u, w0, w1, w2,
                                      w3, sc, bi, u3);
              if (rows > 4u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[4], base_u, w0, w1, w2,
                                      w3, sc, bi, u4);
              if (rows > 5u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[5], base_u, w0, w1, w2,
                                      w3, sc, bi, u5);
              if (rows > 6u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[6], base_u, w0, w1, w2,
                                      w3, sc, bi, u6);
              if (rows > 7u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[7], base_u, w0, w1, w2,
                                      w3, sc, bi, u7);
            } else if (up_mivfp4) {
              hc_all_bt_up_accum_miv(smem.act_packed_sh[0], base_u, w0, w1, w2,
                                     w3, sc, u0);
              if (rows > 1u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[1], base_u, w0, w1,
                                       w2, w3, sc, u1);
              if (rows > 2u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[2], base_u, w0, w1,
                                       w2, w3, sc, u2);
              if (rows > 3u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[3], base_u, w0, w1,
                                       w2, w3, sc, u3);
              if (rows > 4u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[4], base_u, w0, w1,
                                       w2, w3, sc, u4);
              if (rows > 5u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[5], base_u, w0, w1,
                                       w2, w3, sc, u5);
              if (rows > 6u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[6], base_u, w0, w1,
                                       w2, w3, sc, u6);
              if (rows > 7u)
                hc_all_bt_up_accum_miv(smem.act_packed_sh[7], base_u, w0, w1,
                                       w2, w3, sc, u7);
            } else {
              hc_all_bt_up_accum_q8(smem.act_packed_sh[0], base_u, w0, w1, w2,
                                    w3, sc, bi, u0);
              if (rows > 1u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[1], base_u, w0, w1, w2,
                                      w3, sc, bi, u1);
              if (rows > 2u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[2], base_u, w0, w1, w2,
                                      w3, sc, bi, u2);
              if (rows > 3u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[3], base_u, w0, w1, w2,
                                      w3, sc, bi, u3);
              if (rows > 4u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[4], base_u, w0, w1, w2,
                                      w3, sc, bi, u4);
              if (rows > 5u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[5], base_u, w0, w1, w2,
                                      w3, sc, bi, u5);
              if (rows > 6u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[6], base_u, w0, w1, w2,
                                      w3, sc, bi, u6);
              if (rows > 7u)
                hc_all_bt_up_accum_q8(smem.act_packed_sh[7], base_u, w0, w1, w2,
                                      w3, sc, bi, u7);
            }
          }

          u0 += simd_shuffle_xor(u0, 1u);
          u0 += simd_shuffle_xor(u0, 2u);
          if (rows > 1u) {
            u1 += simd_shuffle_xor(u1, 1u);
            u1 += simd_shuffle_xor(u1, 2u);
          }
          if (rows > 2u) {
            u2 += simd_shuffle_xor(u2, 1u);
            u2 += simd_shuffle_xor(u2, 2u);
          }
          if (rows > 3u) {
            u3 += simd_shuffle_xor(u3, 1u);
            u3 += simd_shuffle_xor(u3, 2u);
          }
          if (rows > 4u) {
            u4 += simd_shuffle_xor(u4, 1u);
            u4 += simd_shuffle_xor(u4, 2u);
          }
          if (rows > 5u) {
            u5 += simd_shuffle_xor(u5, 1u);
            u5 += simd_shuffle_xor(u5, 2u);
          }
          if (rows > 6u) {
            u6 += simd_shuffle_xor(u6, 1u);
            u6 += simd_shuffle_xor(u6, 2u);
          }
          if (rows > 7u) {
            u7 += simd_shuffle_xor(u7, 1u);
            u7 += simd_shuffle_xor(u7, 2u);
          }

          if (k_l == 0u) {
            hc_all_bt_stage_mix<K, R>(hc_normed, smem, 0u, st, out_row, local_h,
                                      u0);
            if (rows > 1u)
              hc_all_bt_stage_mix<K, R>(hc_normed, smem, 1u, st, out_row,
                                        local_h, u1);
            if (rows > 2u)
              hc_all_bt_stage_mix<K, R>(hc_normed, smem, 2u, st, out_row,
                                        local_h, u2);
            if (rows > 3u)
              hc_all_bt_stage_mix<K, R>(hc_normed, smem, 3u, st, out_row,
                                        local_h, u3);
            if (rows > 4u)
              hc_all_bt_stage_mix<K, R>(hc_normed, smem, 4u, st, out_row,
                                        local_h, u4);
            if (rows > 5u)
              hc_all_bt_stage_mix<K, R>(hc_normed, smem, 5u, st, out_row,
                                        local_h, u5);
            if (rows > 6u)
              hc_all_bt_stage_mix<K, R>(hc_normed, smem, 6u, st, out_row,
                                        local_h, u6);
            if (rows > 7u)
              hc_all_bt_stage_mix<K, R>(hc_normed, smem, 7u, st, out_row,
                                        local_h, u7);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi < rows) {
          const uint s8_out = s8_base + (lane >> 3u) * num_tgs;
          if (s8_out < (H / 8u)) {
            const float mix_v = ((float(smem.sh.mix_sh[sgi][0][lane]) +
                                  float(smem.sh.mix_sh[sgi][1][lane])) +
                                 float(smem.sh.mix_sh[sgi][2][lane])) +
                                float(smem.sh.mix_sh[sgi][3][lane]);
            const uint col = s8_out * 8u + (lane & 7u);
            const bfloat out_bf = bfloat(mix_v * 0.25f);
            mixed[ulong(sgi) * H + col] = out_bf;
            if (EmitTap) {
              if ((p.flags & 0x8000u) != 0u) {
                const uint num_taps = (p.flags >> 16u) & 0xFFu;
                const uint tap_idx = p.flags >> 24u;
                tap_dst[(ulong(sgi) * ulong(num_taps) + ulong(tap_idx)) * H +
                        col] = out_bf;
              }
            }
          }
        }
        if (s8_base + num_tgs * 4u < (H / 8u)) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    } else {
      for (uint u_blk = tg; u_blk < NUM_BLKS; u_blk += num_tgs) {
        const uint h_sg_base = u_blk * 32u + sg_sub * 8u;
        const uint h_col = h_sg_base + dh;
        const uint out_row = st * H + h_col;
        const ulong tile_n = ulong(st * (H / 16u)) + ulong(h_sg_base >> 4u);
        const uint rn = (h_sg_base & 15u) + dh;

        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f,
              u6 = 0.0f, u7 = 0.0f;

        for (uint g = 0u; g < GROUPS_R; ++g) {
          half4 w0, w1, w2, w3;
          float sc = 0.0f, bi = 0.0f;
          if (Mode >= 1 && up_mivfp4) {
            device const uchar *c_tile =
                up_w + (tile_n * GROUPS_R + ulong(g)) * 512ul;
            const uint2 cw = reinterpret_cast<device const uint2 *>(
                c_tile + ulong(rn) * 32ul)[k_l];
            const uint ms = up_sb[ulong(g) * K + out_row];
            sc = as_type<float>((ms & 0xFFFFu) << 16u);
            const half4 uh = hc_mivfp4_decode_u4_h4(ms);
            w0 = half4(lut2[cw.x & 0xFFu], lut2[(cw.x >> 8u) & 0xFFu]) * uh.x;
            w1 = half4(lut2[(cw.x >> 16u) & 0xFFu], lut2[cw.x >> 24u]) * uh.y;
            w2 = half4(lut2[cw.y & 0xFFu], lut2[(cw.y >> 8u) & 0xFFu]) * uh.z;
            w3 = half4(lut2[(cw.y >> 16u) & 0xFFu], lut2[cw.y >> 24u]) * uh.w;
          } else if (Mode != 2) {
            uint4 cb;
            if (up_nax_v2) {
              device const uchar *c_tile =
                  up_w + (tile_n * GROUPS_R + ulong(g)) * 1024ul;
              cb = reinterpret_cast<device const uint4 *>(
                  c_tile + ulong(rn) * 64ul)[k_l];
              const uint sbp = up_sb[ulong(g) * K + out_row];
              sc = as_type<float>((sbp & 0xFFFFu) << 16u);
              bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
            } else {
              const ulong nr = ulong(out_row);
              sc = float(up_s[nr * rs_groups + g]);
              bi = float(up_b[nr * rs_groups + g]) - 1024.0f * sc;
              device const uint *wu = reinterpret_cast<device const uint *>(
                  up_w + nr * row_bytes + ulong(g) * GS);
              cb = uint4(wu[k_l], wu[4u + k_l], wu[8u + k_l], wu[12u + k_l]);
            }
            w0 = hc_unpack_q8_h4(cb.x);
            w1 = hc_unpack_q8_h4(cb.y);
            w2 = hc_unpack_q8_h4(cb.z);
            w3 = hc_unpack_q8_h4(cb.w);
          }
          const uint base_u = g * 32u + k_l * 2u;
          if (Mode >= 1 && up_mivfp4) {
            hc_all_bt_up_accum_miv(smem.act_packed_sh[0], base_u, w0, w1, w2,
                                   w3, sc, u0);
            if (rows > 1u)
              hc_all_bt_up_accum_miv(smem.act_packed_sh[1], base_u, w0, w1, w2,
                                     w3, sc, u1);
            if (rows > 2u)
              hc_all_bt_up_accum_miv(smem.act_packed_sh[2], base_u, w0, w1, w2,
                                     w3, sc, u2);
            if (rows > 3u)
              hc_all_bt_up_accum_miv(smem.act_packed_sh[3], base_u, w0, w1, w2,
                                     w3, sc, u3);
            if (rows > 4u)
              hc_all_bt_up_accum_miv(smem.act_packed_sh[4], base_u, w0, w1, w2,
                                     w3, sc, u4);
            if (rows > 5u)
              hc_all_bt_up_accum_miv(smem.act_packed_sh[5], base_u, w0, w1, w2,
                                     w3, sc, u5);
            if (rows > 6u)
              hc_all_bt_up_accum_miv(smem.act_packed_sh[6], base_u, w0, w1, w2,
                                     w3, sc, u6);
            if (rows > 7u)
              hc_all_bt_up_accum_miv(smem.act_packed_sh[7], base_u, w0, w1, w2,
                                     w3, sc, u7);
          } else if (Mode != 2) {
            hc_all_bt_up_accum_q8(smem.act_packed_sh[0], base_u, w0, w1, w2, w3,
                                  sc, bi, u0);
            if (rows > 1u)
              hc_all_bt_up_accum_q8(smem.act_packed_sh[1], base_u, w0, w1, w2,
                                    w3, sc, bi, u1);
            if (rows > 2u)
              hc_all_bt_up_accum_q8(smem.act_packed_sh[2], base_u, w0, w1, w2,
                                    w3, sc, bi, u2);
            if (rows > 3u)
              hc_all_bt_up_accum_q8(smem.act_packed_sh[3], base_u, w0, w1, w2,
                                    w3, sc, bi, u3);
            if (rows > 4u)
              hc_all_bt_up_accum_q8(smem.act_packed_sh[4], base_u, w0, w1, w2,
                                    w3, sc, bi, u4);
            if (rows > 5u)
              hc_all_bt_up_accum_q8(smem.act_packed_sh[5], base_u, w0, w1, w2,
                                    w3, sc, bi, u5);
            if (rows > 6u)
              hc_all_bt_up_accum_q8(smem.act_packed_sh[6], base_u, w0, w1, w2,
                                    w3, sc, bi, u6);
            if (rows > 7u)
              hc_all_bt_up_accum_q8(smem.act_packed_sh[7], base_u, w0, w1, w2,
                                    w3, sc, bi, u7);
          }
        }

        u0 += simd_shuffle_xor(u0, 1u);
        u0 += simd_shuffle_xor(u0, 2u);
        if (rows > 1u) {
          u1 += simd_shuffle_xor(u1, 1u);
          u1 += simd_shuffle_xor(u1, 2u);
        }
        if (rows > 2u) {
          u2 += simd_shuffle_xor(u2, 1u);
          u2 += simd_shuffle_xor(u2, 2u);
        }
        if (rows > 3u) {
          u3 += simd_shuffle_xor(u3, 1u);
          u3 += simd_shuffle_xor(u3, 2u);
        }
        if (rows > 4u) {
          u4 += simd_shuffle_xor(u4, 1u);
          u4 += simd_shuffle_xor(u4, 2u);
        }
        if (rows > 5u) {
          u5 += simd_shuffle_xor(u5, 1u);
          u5 += simd_shuffle_xor(u5, 2u);
        }
        if (rows > 6u) {
          u6 += simd_shuffle_xor(u6, 1u);
          u6 += simd_shuffle_xor(u6, 2u);
        }
        if (rows > 7u) {
          u7 += simd_shuffle_xor(u7, 1u);
          u7 += simd_shuffle_xor(u7, 2u);
        }

        if (k_l == 0u) {
          hc_all_bt_stage_mix<K, R>(hc_normed, smem, 0u, st, out_row, local_h,
                                    u0);
          if (rows > 1u)
            hc_all_bt_stage_mix<K, R>(hc_normed, smem, 1u, st, out_row, local_h,
                                      u1);
          if (rows > 2u)
            hc_all_bt_stage_mix<K, R>(hc_normed, smem, 2u, st, out_row, local_h,
                                      u2);
          if (rows > 3u)
            hc_all_bt_stage_mix<K, R>(hc_normed, smem, 3u, st, out_row, local_h,
                                      u3);
          if (rows > 4u)
            hc_all_bt_stage_mix<K, R>(hc_normed, smem, 4u, st, out_row, local_h,
                                      u4);
          if (rows > 5u)
            hc_all_bt_stage_mix<K, R>(hc_normed, smem, 5u, st, out_row, local_h,
                                      u5);
          if (rows > 6u)
            hc_all_bt_stage_mix<K, R>(hc_normed, smem, 6u, st, out_row, local_h,
                                      u6);
          if (rows > 7u)
            hc_all_bt_stage_mix<K, R>(hc_normed, smem, 7u, st, out_row, local_h,
                                      u7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi < rows) {
          const float mix_v =
              ((float(smem.sh.mix_sh[sgi][0][lane]) +
                float(smem.sh.mix_sh[sgi][1][lane])) +
               float(smem.sh.mix_sh[sgi][2][lane])) +
              float(smem.sh.mix_sh[sgi][3][lane]);
          const uint col = u_blk * 32u + lane;
          const bfloat out_bf = bfloat(mix_v * 0.25f);
          mixed[ulong(sgi) * H + col] = out_bf;
          if (EmitTap) {
            if ((p.flags & 0x8000u) != 0u) {
              const uint num_taps = (p.flags >> 16u) & 0xFFu;
              const uint tap_idx = p.flags >> 24u;
              tap_dst[(ulong(sgi) * ulong(num_taps) + ulong(tap_idx)) * H +
                      col] = out_bf;
            }
          }
        }
        if (u_blk + num_tgs < NUM_BLKS) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  }
}

template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_all_mivfp4_down_q8_up_bt_t512_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, device coherent(device) bfloat *hc_normed,
    device coherent(device) bfloat *hc_fwht, constant HcAllParams &p,
    threadgroup HcAllBtSmem<R> &smem,
    threadgroup half2 (&lut2)[256],
    uint3 group,
    uint simdlane,
    uint sgi) {
  hc_all_bt_t512_impl<H, R, 3>(hc_src, delta, nw, hc_dst, down_w, down_s, down_b,
                               inject_w, inject_s, inject_b, up_w, up_s, up_b,
                               act_u32, inj_buf, mixed, sync_buf, hc_normed,
                               hc_fwht, p, smem, lut2, group, simdlane, sgi);
}

template <uint H, uint R, int Mode>
inline __attribute__((always_inline)) void qwen4_hc_all_mivfp4_tap_bt_t512_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, device coherent(device) bfloat *hc_normed,
    device coherent(device) bfloat *hc_fwht, device bfloat *tap_dst,
    constant HcAllParams &p,
    threadgroup HcAllBtSmem<R> &smem,
    threadgroup half2 (&lut2)[256],
    uint3 group,
    uint simdlane,
    uint sgi) {
  hc_all_bt_t512_impl<H, R, Mode, true>(
      hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s,
      inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, p, smem, lut2, group, simdlane, sgi, tap_dst);
}

template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_all_mivfp4_fwht_bt_t512_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, device coherent(device) bfloat *hc_normed,
    device coherent(device) bfloat *hc_fwht, constant HcAllParams &p,
    threadgroup HcAllBtSmem<R> &smem,
    threadgroup half2 (&lut2)[256],
    uint3 group,
    uint simdlane,
    uint sgi) {
  hc_all_bt_t512_impl<H, R, 2>(hc_src, delta, nw, hc_dst, down_w, down_s, down_b,
                         inject_w, inject_s, inject_b, up_w, up_s, up_b,
                         act_u32, inj_buf, mixed, sync_buf, hc_normed, hc_fwht,
                         p, smem, lut2, group, simdlane, sgi);
}

template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_all_mivfp4_bt_t512_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, device coherent(device) bfloat *hc_normed,
    device coherent(device) bfloat *hc_fwht, constant HcAllParams &p,
    threadgroup HcAllBtSmem<R> &smem,
    threadgroup half2 (&lut2)[256],
    uint3 group,
    uint simdlane,
    uint sgi) {
  hc_all_bt_t512_impl<H, R, 1>(hc_src, delta, nw, hc_dst, down_w, down_s, down_b,
                         inject_w, inject_s, inject_b, up_w, up_s, up_b,
                         act_u32, inj_buf, mixed, sync_buf, hc_normed, hc_fwht,
                         p, smem, lut2, group, simdlane, sgi);
}

template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_all_q8_bt_t512_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device atomic_uint *act_u32,
    device bfloat *inj_buf, device bfloat *mixed,
    device atomic_uint *sync_buf, device coherent(device) bfloat *hc_normed,
    device coherent(device) bfloat *hc_fwht, constant HcAllParams &p,
    threadgroup HcAllBtSmem<R> &smem,
    uint3 group,
    uint simdlane,
    uint sgi) {
  hc_all_bt_t512_impl<H, R, 0>(hc_src, delta, nw, hc_dst, down_w, down_s, down_b,
                         inject_w, inject_s, inject_b, up_w, up_s, up_b,
                         act_u32, inj_buf, mixed, sync_buf, hc_normed, hc_fwht,
                         p, smem, nullptr, group, simdlane, sgi);
}

// Spin-free high-occupancy Phase 1 (OMLX_M5_HC_MODE=split_hiocc):
// 160 TGs x 256 threads (2 TGs/core = 16 SGs/core on 80c M5 Ultra, 0 spin-wait).
// Each TG computes 2 down rows (+ 1 inject row for tg < 4) using zero-shuffle
// dr-direct MIVFP4(+FWHT64) / Q8 dot4 and disjointly writes group g == tg
// (1-to-1 across 160 TGs -> 0 duplicate writes) to hc_dst & hc_normed.
template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_norm_down_inject_mivfp4_t160_tpl(
    device const bfloat *hc_src, device const bfloat *delta,
    device const bfloat *nw, device bfloat *hc_dst, device bfloat *hc_normed,
    device const uchar *down_w, device const bfloat *down_s,
    device const bfloat *down_b, device const uchar *inject_w,
    device const bfloat *inject_s, device const bfloat *inject_b,
    device bfloat *act, device bfloat *inj_buf,
    constant HcNormDownParams &p,
    threadgroup half2 (&lut2)[256],
    threadgroup float (&ss_sh)[4][2],
    threadgroup float (&part)[3][8],
    uint3 group,
    uint simdlane,
    uint sgi) {
  constexpr uint HC = 4u, K = H * HC, GS = 64u;
  constexpr uint GROUPS = K / GS;
  constexpr uint GROUPS_S = H / GS;

  const uint tg = group.y;
  const uint row = group.z;
  if (row >= p.rows || tg >= R / 2u)
    return;

  const uint s = sgi & 3u;
  const uint k_h = sgi >> 2u;
  const uint lane = simdlane;
  const uint tid = sgi * 32u + lane;
  const bool deferred = (p.deferred != 0u);
  const bool do_inj = (p.inject != 0u) && (tg < HC);
  const bool down_mivfp4 = (p.flags & 8u) != 0u;
  const bool down_fwht = (p.flags & 32u) != 0u;
  const bool down_nax_v2 = (p.flags & 1u) != 0u;
  const bool inj_nax_v2 = (p.flags & 2u) != 0u;

  if (down_mivfp4) {
    hc_mivfp4_init_lut2_gauss(lut2, tid, 256u);
  }

  const ulong row_k = ulong(row) * K;
  const ulong stream_off = row_k + ulong(s) * H;
  device const bfloat4 *x4_p =
      reinterpret_cast<device const bfloat4 *>(hc_src + stream_off);
  device const bfloat4 *d4_p =
      reinterpret_cast<device const bfloat4 *>(delta + ulong(row) * H);
  const float gate =
      deferred ? float(inj_buf[p.inj_in_off + ulong(row) * HC + s]) : 0.0f;

  float ss = 0.0f;
  for (uint i = k_h * 32u + lane; i < H / 4u; i += 64u) {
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
  if (lane == 0u)
    ss_sh[s][k_h] = ss_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv =
      precise::rsqrt((ss_sh[s][0] + ss_sh[s][1]) / float(H) + p.eps);

  const uint g_pair = lane >> 4u;    // 0..1: 2 adjacent K-groups
  const uint dr = (lane >> 2u) & 3u; // 0..3: quarter inside group
  const uint k_l = lane & 3u;        // 0..3: quartet inside quarter
  const uint lane16 = lane & 15u;
  const uint r_base = tg * 2u;
  const ulong tile_n = ulong(tg >> 3u);
  const uint rn0 = (tg & 7u) * 2u;
  const uint dr_slot = k_l * 4u + dr;
  const uint u_shift = 16u + dr * 4u;

  device const bfloat *nw_s = nw + ulong(s) * H;
  device const bfloat *src_s = hc_src + stream_off;
  device const bfloat *del_r = delta + ulong(row) * H;
  device bfloat *dst_s = hc_dst + stream_off;
  device bfloat *norm_s = hc_normed + stream_off;
  device const uint *down_sb_base =
      reinterpret_cast<device const uint *>(down_s) + r_base;

  float res0 = 0.0f;
  float res1 = 0.0f;
  float res_inj = 0.0f;

  for (uint it = 0u; it < (GROUPS_S / 4u); ++it) {
    const uint g_loc = k_h * (GROUPS_S / 2u) + it * 2u + g_pair;
    const uint g = s * GROUPS_S + g_loc;
    const uint gb = g_loc * GS;
    device const bfloat4 *sb4 =
        reinterpret_cast<device const bfloat4 *>(src_s + gb);
    device const bfloat4 *db4 =
        reinterpret_cast<device const bfloat4 *>(del_r + gb);
    device const bfloat4 *nb4 =
        reinterpret_cast<device const bfloat4 *>(nw_s + gb);

    bfloat4 mv = sb4[lane16];
    if (deferred) {
      const bfloat4 dv = db4[lane16];
      mv = bfloat4(
          bfloat(float(mv.x) + float(bfloat(gate * float(dv.x)))),
          bfloat(float(mv.y) + float(bfloat(gate * float(dv.y)))),
          bfloat(float(mv.z) + float(bfloat(gate * float(dv.z)))),
          bfloat(float(mv.w) + float(bfloat(gate * float(dv.w)))));
    }
    bfloat4 yv_me;
    {
#pragma clang fp contract(off)
      yv_me = bfloat4((1.0f + float4(nb4[lane16])) * (float4(mv) * inv));
    }
    if (g == tg) {
      if (deferred)
        reinterpret_cast<device bfloat4 *>(dst_s + gb)[lane16] = mv;
      reinterpret_cast<device bfloat4 *>(norm_s + gb)[lane16] = yv_me;
    }

    if (do_inj) {
      res_inj = hc_q8_inject_dot4_dr<K>(inject_w, inject_s, inject_b, tg, g, dr,
                                     k_l, inj_nax_v2, float4(yv_me), res_inj);
    }

    const bfloat4 yv_dn =
        down_fwht ? bfloat4(hc_fwht64_sub16_f4(float4(yv_me), lane)) : yv_me;
    const float4 xf_dn = float4(yv_dn);

    if (down_mivfp4) {
      device const uchar *c_tile =
          down_w + (tile_n * GROUPS + ulong(g)) * 512ul;
      const ushort cw0 = reinterpret_cast<device const ushort *>(
          c_tile + ulong(rn0) * 32ul)[dr_slot];
      const ushort cw1 = reinterpret_cast<device const ushort *>(
          c_tile + ulong(rn0 + 1u) * 32ul)[dr_slot];
      const uint2 ms2 =
          *reinterpret_cast<device const uint2 *>(down_sb_base + ulong(g) * R);
      const float sc0 =
          as_type<float>((ms2.x & 0xFFFFu) << 16u) *
          float((ms2.x >> u_shift) & 0xFu);
      const float sc1 =
          as_type<float>((ms2.y & 0xFFFFu) << 16u) *
          float((ms2.y >> u_shift) & 0xFu);
      const half2 p0_0 = lut2[cw0 & 0xFFu];
      const half2 p1_0 = lut2[cw0 >> 8u];
      res0 = fma(sc0,
                 fma(xf_dn.w, float(p1_0.y),
                     fma(xf_dn.z, float(p1_0.x),
                         fma(xf_dn.y, float(p0_0.y), xf_dn.x * float(p0_0.x)))),
                 res0);
      const half2 p0_1 = lut2[cw1 & 0xFFu];
      const half2 p1_1 = lut2[cw1 >> 8u];
      res1 = fma(sc1,
                 fma(xf_dn.w, float(p1_1.y),
                     fma(xf_dn.z, float(p1_1.x),
                         fma(xf_dn.y, float(p0_1.y), xf_dn.x * float(p0_1.x)))),
                 res1);
    } else {
      const float lsum = (xf_dn.x + xf_dn.y) + (xf_dn.z + xf_dn.w);
      uint u0, u1;
      float sc0, bi0, sc1, bi1;
      if (down_nax_v2) {
        device const uchar *c_tile =
            down_w + (tile_n * GROUPS + ulong(g)) * 1024ul;
        u0 = reinterpret_cast<device const uint *>(
            c_tile + ulong(rn0) * 64ul)[dr_slot];
        u1 = reinterpret_cast<device const uint *>(
            c_tile + ulong(rn0 + 1u) * 64ul)[dr_slot];
        const uint2 sb2 = *reinterpret_cast<device const uint2 *>(
            down_sb_base + ulong(g) * R);
        sc0 = as_type<float>((sb2.x & 0xFFFFu) << 16u);
        bi0 = as_type<float>(sb2.x & 0xFFFF0000u) - 1024.0f * sc0;
        sc1 = as_type<float>((sb2.y & 0xFFFFu) << 16u);
        bi1 = as_type<float>(sb2.y & 0xFFFF0000u) - 1024.0f * sc1;
      } else {
        const ulong s0_idx = ulong(r_base) * GROUPS + ulong(g);
        const ulong s1_idx = s0_idx + GROUPS;
        sc0 = float(down_s[s0_idx]);
        bi0 = float(down_b[s0_idx]) - 1024.0f * sc0;
        sc1 = float(down_s[s1_idx]);
        bi1 = float(down_b[s1_idx]) - 1024.0f * sc1;
        u0 = reinterpret_cast<device const uint *>(
            down_w + ulong(r_base) * K + ulong(g) * GS)[lane16];
        u1 = reinterpret_cast<device const uint *>(
            down_w + ulong(r_base + 1u) * K + ulong(g) * GS)[lane16];
      }
      res0 = fma(sc0, hc_q8_dot4_u8(u0, xf_dn, 0.0f), fma(bi0, lsum, res0));
      res1 = fma(sc1, hc_q8_dot4_u8(u1, xf_dn, 0.0f), fma(bi1, lsum, res1));
    }
  }

  const float r0_sum = simd_sum(res0);
  const float r1_sum = simd_sum(res1);
  if (lane == 0u) {
    part[0][sgi] = r0_sum;
    part[1][sgi] = r1_sum;
  }
  if (do_inj) {
    const float ri_sum = simd_sum(res_inj);
    if (lane == 0u)
      part[2][sgi] = ri_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgi == 0u) {
    auto sum8 = [&](uint slot) -> float {
      const float s0 = part[slot][0] + part[slot][4];
      const float s1 = part[slot][1] + part[slot][5];
      const float s2 = part[slot][2] + part[slot][6];
      const float s3 = part[slot][3] + part[slot][7];
      return (s0 + s1) + (s2 + s3);
    };
    if (lane < 2u) {
      float v = float(bfloat(sum8(lane)));
      v = float(bfloat(v * 0.25f));
      act[ulong(row) * R + r_base + lane] = bfloat(v / (1.0f + metal::exp(-v)));
    } else if (do_inj && lane == 2u) {
      float v = float(bfloat(sum8(2u)));
      v = float(bfloat(v * 0.25f));
      inj_buf[p.inj_out_off + ulong(row) * HC + tg] =
          bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
    }
  }
}

// Spin-free high-occupancy Phase 2 (OMLX_M5_HC_MODE=split_hiocc):
// 320 TGs x 128 threads (4 TGs/core = 16 SGs/core on 80c M5 Ultra, 1,664 B
// SRAM — 3.7x smaller than bt — 0 spin-wait, 1 float acc/lane, 0 B spill).
template <uint R> union HcUpMixT320Smem {
  uint act_sh[R / 2u];
  float mix_sh[4][8];
};

template <uint H, uint R>
inline __attribute__((always_inline)) void qwen4_hc_up_mix_mivfp4_t320_tpl(
    device const bfloat *xn, device const bfloat *act,
    device const uchar *up_w, device const bfloat *up_s,
    device const bfloat *up_b, device bfloat *mixed,
    constant HcProjectionParams &p,
    threadgroup half2 (&lut2)[256],
    threadgroup HcUpMixT320Smem<R> &tg_mem,
    uint3 group,
    uint lane,
    uint sg) {
  constexpr uint K = H * 4u, GS_U = 64u;
  constexpr uint GROUPS_R = R / GS_U;

  const uint row = group.z;
  const uint tg_h = group.y;
  if (row >= p.rows || tg_h >= H / 8u)
    return;

  const uint tid = sg * 32u + lane;
  const bool up_mivfp4 = (p.flags & 16u) != 0u;
  const bool up_fwht = (p.flags & 64u) != 0u;
  const bool up_nax_v2 = (p.flags & 4u) != 0u;

  if (up_mivfp4) {
    hc_mivfp4_init_lut2_gauss(lut2, tid, 128u);
  }

  device const uint *act_row =
      reinterpret_cast<device const uint *>(act + ulong(row) * R);
  for (uint g_st = sg; g_st < GROUPS_R; g_st += 4u) {
    uint pk = act_row[g_st * 32u + lane];
    if (up_fwht) {
      float v0 = as_type<float>((pk & 0xFFFFu) << 16u);
      float v1 = as_type<float>(pk & 0xFFFF0000u);
      omlx_m5_fwht64_sg32(v0, v1, lane);
      pk = uint(as_type<ushort>(bfloat(v0))) |
           (uint(as_type<ushort>(bfloat(v1))) << 16u);
    }
    tg_mem.act_sh[g_st * 32u + lane] = pk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint h_base = tg_h * 8u;
  const uint st = sg;         // 0..3: 1 SG per HC stream
  const uint dh = lane >> 2u; // 0..7: 8 contiguous rows in c_tile
  const uint k_l = lane & 3u; // 0..3: 4 contiguous quartets
  const uint h_col = h_base + dh;
  const uint out_row = st * H + h_col;

  const uint row_bytes = p.up_stride;
  const uint rs_groups = row_bytes / GS_U;
  const ulong tile_n = ulong(st * (H / 16u)) + ulong(tg_h >> 1u);
  const uint rn = ((tg_h & 1u) * 8u) + dh;
  device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);

  float acc = 0.0f;
  if (up_mivfp4) {
#pragma clang loop unroll(full)
    for (uint g = 0u; g < GROUPS_R; ++g) {
      const uint base_u = g * 32u + k_l * 2u;
      const float4 xf0 = hc_unpack_act4(tg_mem.act_sh, base_u + 0u);
      const float4 xf1 = hc_unpack_act4(tg_mem.act_sh, base_u + 8u);
      const float4 xf2 = hc_unpack_act4(tg_mem.act_sh, base_u + 16u);
      const float4 xf3 = hc_unpack_act4(tg_mem.act_sh, base_u + 24u);
      device const uchar *c_tile =
          up_w + (tile_n * GROUPS_R + ulong(g)) * 512ul;
      const uint2 cw = reinterpret_cast<device const uint2 *>(
          c_tile + ulong(rn) * 32ul)[k_l];
      const uint ms = up_sb[ulong(g) * K + out_row];
      const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
      acc = fma(sc,
                hc_mivfp4_dot16_f32_lut_v2(cw, ms, xf0, xf1, xf2, xf3, lut2),
                acc);
    }
  } else {
#pragma clang loop unroll(full)
    for (uint g = 0u; g < GROUPS_R; ++g) {
      const uint base_u = g * 32u + k_l * 2u;
      const float4 xf0 = hc_unpack_act4(tg_mem.act_sh, base_u + 0u);
      const float4 xf1 = hc_unpack_act4(tg_mem.act_sh, base_u + 8u);
      const float4 xf2 = hc_unpack_act4(tg_mem.act_sh, base_u + 16u);
      const float4 xf3 = hc_unpack_act4(tg_mem.act_sh, base_u + 24u);
      const float lsum = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) +
                         ((xf1.x + xf1.y) + (xf1.z + xf1.w)) +
                         ((xf2.x + xf2.y) + (xf2.z + xf2.w)) +
                         ((xf3.x + xf3.y) + (xf3.z + xf3.w));
      if (up_nax_v2) {
        device const uchar *c_tile =
            up_w + (tile_n * GROUPS_R + ulong(g)) * 1024ul;
        const uint sbp = up_sb[ulong(g) * K + out_row];
        const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
        const float bi = as_type<float>(sbp & 0xFFFF0000u) - 1024.0f * sc;
        acc += fma(sc, hc_q8_dot16_u4_v4(c_tile, rn, k_l, xf0, xf1, xf2, xf3),
                   bi * lsum);
      } else {
        const ulong nr = ulong(out_row);
        const float sc = float(up_s[nr * rs_groups + g]);
        const float bi = float(up_b[nr * rs_groups + g]) - 1024.0f * sc;
        device const uchar *wg = up_w + nr * row_bytes + ulong(g) * GS_U;
        acc += fma(sc, hc_q8_dot16_rowsplit_pi64_v4(wg, k_l, xf0, xf1, xf2, xf3),
                   bi * lsum);
      }
    }
  }

  acc += simd_shuffle_xor(acc, 1u);
  acc += simd_shuffle_xor(acc, 2u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_l == 0u) {
    const float u = float(bfloat(acc));
    const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
    tg_mem.mix_sh[st][dh] =
        float(bfloat(float(g_val) * float(xn[ulong(row) * K + out_row])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane < 8u) {
    const float mix_v =
        ((tg_mem.mix_sh[0][lane] + tg_mem.mix_sh[1][lane]) +
         tg_mem.mix_sh[2][lane]) +
        tg_mem.mix_sh[3][lane];
    mixed[ulong(row) * H + h_base + lane] = bfloat(mix_v * 0.25f);
  }
}


// ============================================================================
// Explicit Kernel Entrypoint Instantiations:
//   1. <H = 2560u, R = 320u> -> canonical names (Qwen3.8-Flash-Next)
//   2. <H = 2048u, R = 256u> -> *_h2048_r256 (Qwen4-35B-A3B / Qwen4-35B-A3B-oQ4e-mtp)
// ============================================================================


} // namespace qwen4_hc_h2048

#define INSTANTIATE_QWEN4_HC_PROJECTION_KERNELS(SUFFIX, H_VAL, R_VAL)          \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void qwen4_hc_down_inject_q8##SUFFIX(                                 \
      device const bfloat *xn, device const uchar *down_w,                     \
      device const bfloat *down_s, device const bfloat *down_b,                \
      device const uchar *inject_w, device const bfloat *inject_s,             \
      device const bfloat *inject_b, device bfloat *act, device bfloat *inj,   \
      constant HcProjectionParams &p,                                          \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup float part[8][8];                                              \
    qwen4_hc_h2048::qwen4_hc_down_inject_q8_tpl<H_VAL, R_VAL>(                                 \
        xn, down_w, down_s, down_b, inject_w, inject_s, inject_b, act, inj, p, \
        part, group, simdlane, sgi);                                           \
  }                                                                            \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void qwen4_hc_norm_down_inject_q8_t80##SUFFIX(                        \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device bfloat *hc_normed, device const uchar *down_w,                    \
      device const bfloat *down_s, device const bfloat *down_b,                \
      device const uchar *inject_w, device const bfloat *inject_s,             \
      device const bfloat *inject_b, device bfloat *act,                       \
      device bfloat *inj_buf, constant HcNormDownParams &p,                    \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup float ss_sh[4][2];                                             \
    threadgroup float part[4][5];                                              \
    qwen4_hc_h2048::qwen4_hc_norm_down_inject_q8_t80_tpl<H_VAL, R_VAL>(                        \
        hc_src, delta, nw, hc_dst, hc_normed, down_w, down_s, down_b,          \
        inject_w, inject_s, inject_b, act, inj_buf, p, ss_sh, part, group,     \
        simdlane, sgi);                                                        \
  }                                                                            \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void qwen4_hc_up_mix_q8##SUFFIX(                                      \
      device const bfloat *xn, device const bfloat *act,                       \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device bfloat *mixed,                         \
      constant HcProjectionParams &p,                                          \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    qwen4_hc_h2048::qwen4_hc_up_mix_q8_tpl<H_VAL, R_VAL>(xn, act, up_w, up_s, up_b, mixed, p,  \
                                         group, lane, sg);                     \
  }                                                                            \
  [[max_total_threads_per_threadgroup(32)]]                                    \
  kernel void qwen4_hc_up_mix_q8_t640##SUFFIX(                                 \
      device const bfloat *xn, device const bfloat *act,                       \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device bfloat *mixed,                         \
      constant HcProjectionParams &p,                                          \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]]) {                               \
    qwen4_hc_h2048::qwen4_hc_up_mix_q8_t640_tpl<H_VAL, R_VAL>(xn, act, up_w, up_s, up_b,       \
                                              mixed, p, group, lane);          \
  }                                                                            \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void qwen4_hc_all_q8##SUFFIX(                                         \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, constant HcAllParams &p,                   \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllQ8Smem<R_VAL> smem;                       \
    qwen4_hc_h2048::qwen4_hc_all_q8_tpl<H_VAL, R_VAL>(                         \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf, p,      \
        smem, group, simdlane, sgi);                                           \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void qwen4_hc_up_mix_q8_bt##SUFFIX(                                   \
      device const bfloat *xn, device const bfloat *act,                       \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device bfloat *mixed,                         \
      constant HcProjectionParams &p,                                          \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup qwen4_hc_h2048::HcUpMixBtSmem<R_VAL> tg_mem;                   \
    qwen4_hc_h2048::qwen4_hc_up_mix_q8_bt_tpl<H_VAL, R_VAL>(xn, act, up_w, up_s, up_b, mixed,  \
                                            p, tg_mem, group, lane, sg);       \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_all_q8_t512##SUFFIX(                                    \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, constant HcAllParams &p,                   \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllQ8T512Smem<R_VAL> smem;                   \
    qwen4_hc_h2048::qwen4_hc_all_q8_t512_tpl<H_VAL, R_VAL>(                                    \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf, p,      \
        smem, group, simdlane, sgi);                                           \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_all_mivfp4_t512##SUFFIX(                                \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, constant HcAllParams &p,                   \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllMivfp4Smem<R_VAL> smem;                                   \
    qwen4_hc_h2048::qwen4_hc_all_mivfp4_t512_tpl<H_VAL, R_VAL>(                                \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf, p,      \
        smem, group, simdlane, sgi);                                           \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_all_mivfp4_fwht_t512##SUFFIX(                           \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, constant HcAllParams &p,                   \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllMivfp4Smem<R_VAL> smem;                                   \
    qwen4_hc_h2048::qwen4_hc_all_mivfp4_fwht_t512_tpl<H_VAL, R_VAL>(                           \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf, p,      \
        smem, group, simdlane, sgi);                                           \
  }                                                                            \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void qwen4_hc_norm_down_inject_mivfp4_t80##SUFFIX(                    \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device bfloat *hc_normed, device const uchar *down_w,                    \
      device const bfloat *down_s, device const bfloat *down_b,                \
      device const uchar *inject_w, device const bfloat *inject_s,             \
      device const bfloat *inject_b, device bfloat *act,                       \
      device bfloat *inj_buf, constant HcNormDownParams &p,                    \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup half2 lut2[256];                                               \
    threadgroup float ss_sh[4][2];                                             \
    threadgroup float part[4][5];                                              \
    qwen4_hc_h2048::qwen4_hc_norm_down_inject_mivfp4_t80_tpl<H_VAL, R_VAL>(                    \
        hc_src, delta, nw, hc_dst, hc_normed, down_w, down_s, down_b,          \
        inject_w, inject_s, inject_b, act, inj_buf, p, lut2, ss_sh, part,      \
        group, simdlane, sgi);                                                 \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void qwen4_hc_up_mix_mivfp4_bt##SUFFIX(                               \
      device const bfloat *xn, device const bfloat *act,                       \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device bfloat *mixed,                         \
      constant HcProjectionParams &p,                                          \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup half2 lut2[256];                                               \
    threadgroup qwen4_hc_h2048::HcUpMixBtSmem<R_VAL> tg_mem;                   \
    qwen4_hc_h2048::qwen4_hc_up_mix_mivfp4_bt_tpl<H_VAL, R_VAL>(               \
        xn, act, up_w, up_s, up_b, mixed, p, lut2, tg_mem, group, lane, sg);   \
  }                                                                            \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void qwen4_hc_write_norm_fwht_t##SUFFIX(                              \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device bfloat *hc_normed, device bfloat *hc_normed_fwht,                 \
      device const bfloat *inj_buf, constant HcNormFwhtParams &p,              \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup float ss_sh[8];                                                \
    qwen4_hc_h2048::qwen4_hc_write_norm_fwht_t_tpl<H_VAL, R_VAL>(                              \
        hc_src, delta, nw, hc_dst, hc_normed, hc_normed_fwht, inj_buf, p,      \
        ss_sh, group, lane, sgi);                                              \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_down_inject_mivfp4_bt##SUFFIX(                          \
      device const bfloat *x_down, device const bfloat *x_raw,                 \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device bfloat *act, device bfloat *inj_buf, constant HcDownBtParams &p,  \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup half2 lut2[256];                                               \
    threadgroup float part[8u][4][16];                                         \
    qwen4_hc_h2048::qwen4_hc_down_inject_mivfp4_bt_tpl<H_VAL, R_VAL>(                          \
        x_down, x_raw, down_w, down_s, down_b, inject_w, inject_s, inject_b,   \
        act, inj_buf, p, lut2, part, group, lane, sgi);                        \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void qwen4_hc_inject_prefill_q8##SUFFIX(                              \
      device const bfloat *hc_normed, device const uchar *inject_w,            \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device bfloat *hc_inject, constant HcInjectPrefillParams &p,             \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup float part[4u][4];                                             \
    qwen4_hc_h2048::qwen4_hc_inject_prefill_q8_tpl<H_VAL, R_VAL>(                              \
        hc_normed, inject_w, inject_s, inject_b, hc_inject, p, part, group,    \
        lane, sgi);                                                            \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_all_mivfp4_fwht_bt_t512##SUFFIX(                        \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, device coherent(device) bfloat *hc_normed, \
      device coherent(device) bfloat *hc_fwht, constant HcAllParams &p,        \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllBtSmem<R_VAL> smem;                                       \
    threadgroup half2 lut2[256];                                               \
    qwen4_hc_h2048::qwen4_hc_all_mivfp4_fwht_bt_t512_tpl<H_VAL, R_VAL>(                        \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf,         \
        hc_normed, hc_fwht, p, smem, lut2, group, simdlane, sgi);              \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_all_mivfp4_bt_t512##SUFFIX(                             \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, device coherent(device) bfloat *hc_normed, \
      device coherent(device) bfloat *hc_fwht, constant HcAllParams &p,        \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllBtSmem<R_VAL> smem;                                       \
    threadgroup half2 lut2[256];                                               \
    qwen4_hc_h2048::qwen4_hc_all_mivfp4_bt_t512_tpl<H_VAL, R_VAL>(                             \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf,         \
        hc_normed, hc_fwht, p, smem, lut2, group, simdlane, sgi);              \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_all_q8_bt_t512##SUFFIX(                                 \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, device coherent(device) bfloat *hc_normed, \
      device coherent(device) bfloat *hc_fwht, constant HcAllParams &p,        \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllBtSmem<R_VAL> smem;                                       \
    qwen4_hc_h2048::qwen4_hc_all_q8_bt_t512_tpl<H_VAL, R_VAL>(                                 \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf,         \
        hc_normed, hc_fwht, p, smem, group, simdlane, sgi);                    \
  }                                                                            \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void qwen4_hc_norm_down_inject_mivfp4_t160##SUFFIX(                   \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device bfloat *hc_normed, device const uchar *down_w,                    \
      device const bfloat *down_s, device const bfloat *down_b,                \
      device const uchar *inject_w, device const bfloat *inject_s,             \
      device const bfloat *inject_b, device bfloat *act,                       \
      device bfloat *inj_buf, constant HcNormDownParams &p,                    \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup half2 lut2[256];                                               \
    threadgroup float ss_sh[4][2];                                             \
    threadgroup float part[3][8];                                              \
    qwen4_hc_h2048::qwen4_hc_norm_down_inject_mivfp4_t160_tpl<H_VAL, R_VAL>(                   \
        hc_src, delta, nw, hc_dst, hc_normed, down_w, down_s, down_b,          \
        inject_w, inject_s, inject_b, act, inj_buf, p, lut2, ss_sh, part,      \
        group, simdlane, sgi);                                                 \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void qwen4_hc_up_mix_mivfp4_t320##SUFFIX(                             \
      device const bfloat *xn, device const bfloat *act,                       \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device bfloat *mixed,                         \
      constant HcProjectionParams &p,                                          \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup half2 lut2[256];                                               \
    threadgroup qwen4_hc_h2048::HcUpMixT320Smem<R_VAL> tg_mem;                                 \
    qwen4_hc_h2048::qwen4_hc_up_mix_mivfp4_t320_tpl<H_VAL, R_VAL>(                             \
        xn, act, up_w, up_s, up_b, mixed, p, lut2, tg_mem, group, lane, sg);   \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_group_norm_inject_a8_g64##SUFFIX(                       \
      device const bfloat *x, device bfloat *hc_inject,                        \
      device const bfloat *weight, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device bfloat *y, device char *qa_out, device float *sa_out,             \
      device float *ra_out,                                                    \
      constant qwen4_hc_h2048::HcGroupNormInjectA8Params &p,                   \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcGroupNormInjectA8Smem smem;                  \
    qwen4_hc_h2048::qwen4_hc_group_norm_inject_a8_g64_tpl<H_VAL, false>(       \
        x, nullptr, hc_inject, weight, inject_w, inject_s, inject_b, y,        \
        qa_out, sa_out, ra_out, p, smem, group, lane, sgi);                    \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_write_group_norm_inject_a8_g64##SUFFIX(                 \
      device bfloat *x, device const bfloat *branch, device bfloat *hc_inject, \
      device const bfloat *weight, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device bfloat *y, device char *qa_out, device float *sa_out,             \
      device float *ra_out,                                                    \
      constant qwen4_hc_h2048::HcGroupNormInjectA8Params &p,                   \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcGroupNormInjectA8Smem smem;                  \
    qwen4_hc_h2048::qwen4_hc_group_norm_inject_a8_g64_tpl<H_VAL, true>(        \
        x, branch, hc_inject, weight, inject_w, inject_s, inject_b, y, qa_out, \
        sa_out, ra_out, p, smem, group, lane, sgi);                            \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_all_mivfp4_down_q8_up_t512##SUFFIX(                     \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, constant HcAllParams &p,                   \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllMivfp4Smem<R_VAL> smem;                   \
    qwen4_hc_h2048::qwen4_hc_all_mivfp4_down_q8_up_t512_tpl<H_VAL, R_VAL>(     \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf, p,      \
        smem, group, simdlane, sgi);                                           \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_all_mivfp4_fwht_tap_t512##SUFFIX(                       \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, device bfloat *tap_dst,                    \
      constant HcAllParams &p,                                                 \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllMivfp4Smem<R_VAL> smem;                   \
    qwen4_hc_h2048::qwen4_hc_all_mivfp4_tap_t512_tpl<H_VAL, R_VAL, 1>(         \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf,         \
        tap_dst, p, smem, group, simdlane, sgi);                               \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_all_mivfp4_down_q8_up_tap_t512##SUFFIX(                 \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, device bfloat *tap_dst,                    \
      constant HcAllParams &p,                                                 \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllMivfp4Smem<R_VAL> smem;                   \
    qwen4_hc_h2048::qwen4_hc_all_mivfp4_tap_t512_tpl<H_VAL, R_VAL, 2>(         \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf,         \
        tap_dst, p, smem, group, simdlane, sgi);                               \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_all_mivfp4_down_q8_up_bt_t512##SUFFIX(                  \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, device coherent(device) bfloat *hc_normed, \
      device coherent(device) bfloat *hc_fwht, constant HcAllParams &p,        \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllBtSmem<R_VAL> smem;                       \
    threadgroup half2 lut2[256];                                               \
    qwen4_hc_h2048::qwen4_hc_all_mivfp4_down_q8_up_bt_t512_tpl<H_VAL, R_VAL>(  \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf,         \
        hc_normed, hc_fwht, p, smem, lut2, group, simdlane, sgi);              \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_all_mivfp4_fwht_tap_bt_t512##SUFFIX(                    \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, device coherent(device) bfloat *hc_normed, \
      device coherent(device) bfloat *hc_fwht, device bfloat *tap_dst,         \
      constant HcAllParams &p,                                                 \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllBtSmem<R_VAL> smem;                       \
    threadgroup half2 lut2[256];                                               \
    qwen4_hc_h2048::qwen4_hc_all_mivfp4_tap_bt_t512_tpl<H_VAL, R_VAL, 2>(      \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf,         \
        hc_normed, hc_fwht, tap_dst, p, smem, lut2, group, simdlane, sgi);     \
  }                                                                            \
  [[max_total_threads_per_threadgroup(512)]]                                   \
  kernel void qwen4_hc_all_mivfp4_down_q8_up_tap_bt_t512##SUFFIX(              \
      device const bfloat *hc_src, device const bfloat *delta,                 \
      device const bfloat *nw, device bfloat *hc_dst,                          \
      device const uchar *down_w, device const bfloat *down_s,                 \
      device const bfloat *down_b, device const uchar *inject_w,               \
      device const bfloat *inject_s, device const bfloat *inject_b,            \
      device const uchar *up_w, device const bfloat *up_s,                     \
      device const bfloat *up_b, device atomic_uint *act_u32,                  \
      device bfloat *inj_buf, device bfloat *mixed,                            \
      device atomic_uint *sync_buf, device coherent(device) bfloat *hc_normed, \
      device coherent(device) bfloat *hc_fwht, device bfloat *tap_dst,         \
      constant HcAllParams &p,                                                 \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint simdlane [[thread_index_in_simdgroup]],                             \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    threadgroup qwen4_hc_h2048::HcAllBtSmem<R_VAL> smem;                       \
    threadgroup half2 lut2[256];                                               \
    qwen4_hc_h2048::qwen4_hc_all_mivfp4_tap_bt_t512_tpl<H_VAL, R_VAL, 3>(      \
        hc_src, delta, nw, hc_dst, down_w, down_s, down_b, inject_w, inject_s, \
        inject_b, up_w, up_s, up_b, act_u32, inj_buf, mixed, sync_buf,         \
        hc_normed, hc_fwht, tap_dst, p, smem, lut2, group, simdlane, sgi);     \
  }

// [MODEL:Qwen4-35B-A3B] Dedicated H=2048, R=256 4-stream Hyper-Connection projection instantiations
INSTANTIATE_QWEN4_HC_PROJECTION_KERNELS(_h2048_r256, 2048u, 256u)
#undef INSTANTIATE_QWEN4_HC_PROJECTION_KERNELS
