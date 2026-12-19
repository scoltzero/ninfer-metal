// [MODEL:DeepSeek-V4.1-Flash] Exact 2-pass cyclic tail-biting Viterbi solver
// for MIVT SyAv trellis formats (t2, t2p5, t3). Decodes via the exact zero-LUT
// integer SyAv generator matching packer/m5_artifact.py & miv/src/artifact.cpp.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

constant float kSyAvCentre = 32347.0f / 256.0f;
constant uint kSyAvK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};

constant float kUnitT2 = 0.01878814958035946f;
constant float kUnitT2p5 = 0.020539404824376106f;
constant float kUnitT3 = 0.02089974470436573f;

inline float syav_quad_cost_r1(uint r1, float4 tgt, float4 wcol) {
  const uint d = ((r1 & 0x87878787u) * 0x11u) + r1;
  const float e0 = float(d & 0xFFu) - tgt.x;
  const float e1 = float((d >> 8u) & 0xFFu) - tgt.y;
  const float e2 = float((d >> 16u) & 0xFFu) - tgt.z;
  const float e3 = float(d >> 24u) - tgt.w;
  return fma(wcol.x, e0 * e0,
             fma(wcol.y, e1 * e1, fma(wcol.z, e2 * e2, wcol.w * e3 * e3)));
}

inline float syav_quad_cost(uint state16, uint k_const, float4 tgt, float4 wcol) {
  return syav_quad_cost_r1(state16 * k_const, tgt, wcol);
}

inline void load_tile_context(device const float *tile_targets,
                              device const float *tile_rscales,
                              device const float *col_weights,
                              uint tg_id,
                              uint tid,
                              threadgroup float *tg_target,
                              threadgroup float *tg_rscale,
                              threadgroup float *tg_colw) {
  tg_target[tid] = tile_targets[ulong(tg_id) * 256ul + ulong(tid)];
  if (tid < 16u) {
    tg_rscale[tid] = tile_rscales[ulong(tg_id) * 16ul + ulong(tid)];
    tg_colw[tid] = col_weights[tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void prepare_step_vectors(uint q,
                                 float unit_val,
                                 threadgroup const float *tg_target,
                                 threadgroup const float *tg_rscale,
                                 threadgroup const float *tg_colw,
                                 thread uint &k_const,
                                 thread float4 &tgt,
                                 thread float4 &wcol) {
  const uint rl = q >> 2u;
  const uint ql = q & 3u;
  const uint c0 = ql * 4u;
  const uint base = rl * 16u + c0;
  k_const = kSyAvK[ql];
  const float scale_eff = tg_rscale[rl] * unit_val;
  if (scale_eff <= 0.0f) {
    tgt = float4(kSyAvCentre);
    wcol = float4(0.0f);
    return;
  }
  const float inv_s = 1.0f / scale_eff;
  const float s2 = scale_eff * scale_eff;
  tgt = float4(tg_target[base + 0u] * inv_s + kSyAvCentre,
               tg_target[base + 1u] * inv_s + kSyAvCentre,
               tg_target[base + 2u] * inv_s + kSyAvCentre,
               tg_target[base + 3u] * inv_s + kSyAvCentre);
  wcol = float4(tg_colw[c0 + 0u] * s2, tg_colw[c0 + 1u] * s2,
                tg_colw[c0 + 2u] * s2, tg_colw[c0 + 3u] * s2);
}

inline void finalize_tile_outputs(uint W,
                                  uint KS,
                                  float unit_val,
                                  uint tg_id,
                                  uint tid,
                                  threadgroup const ushort *tg_chunks,
                                  threadgroup const float *tg_target,
                                  threadgroup const float *tg_rscale,
                                  threadgroup uint *tg_words,
                                  threadgroup float *tg_err,
                                  threadgroup float *tg_sig,
                                  device uint *out_words,
                                  device float *out_recon,
                                  device float2 *out_metrics) {
  if (tid < W) {
    tg_words[tid] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    for (uint q = 0u; q < 64u; ++q) {
      const uint sym = uint(tg_chunks[q]);
      const uint bit_pos = q * KS;
      const uint wi = bit_pos >> 5u;
      const uint bo = bit_pos & 31u;
      tg_words[wi] |= (sym << bo);
      if (bo + KS > 32u) {
        tg_words[wi + 1u] |= (sym >> (32u - bo));
      }
    }
    for (uint i = 0u; i < W; ++i) {
      out_words[ulong(tg_id) * ulong(W) + ulong(i)] = tg_words[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_err = 0.0f;
  float local_sig = 0.0f;
  if (tid < 64u) {
    const uint rl = tid >> 2u;
    const uint ql = tid & 3u;
    const uint bit_pos = tid * KS;
    const uint wi = bit_pos >> 5u;
    const uint bo = bit_pos & 31u;
    const uint w0 = tg_words[wi];
    const uint raw_win =
        (bo == 0u) ? w0 : ((w0 >> bo) | (tg_words[(wi + 1u) % W] << (32u - bo)));
    const uint state16 = raw_win & 0xFFFFu;
    const uint r1 = state16 * kSyAvK[ql];
    const uint d = ((r1 & 0x87878787u) * 0x11u) + r1;
    const float sc = tg_rscale[rl] * unit_val;
    const ulong out_base = ulong(tg_id) * 256ul + ulong(rl) * 16ul + ulong(ql) * 4ul;
    const uint tg_base = rl * 16u + ql * 4u;
    for (uint j = 0u; j < 4u; ++j) {
      const float b = float((d >> (j * 8u)) & 0xFFu);
      const float recon = sc * (b - kSyAvCentre);
      const float orig = tg_target[tg_base + j];
      const float diff = recon - orig;
      out_recon[out_base + ulong(j)] = recon;
      local_err += diff * diff;
      local_sig += orig * orig;
    }
  }
  tg_err[tid] = (tid < 64u) ? local_err : 0.0f;
  tg_sig[tid] = (tid < 64u) ? local_sig : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) {
      tg_err[tid] += tg_err[tid + stride];
      tg_sig[tid] += tg_sig[tid + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    out_metrics[tg_id] = float2(tg_err[0], tg_sig[0]);
  }
}

kernel void trellis_search_syav_t2(device const float *tile_targets [[buffer(0)]],
                                   device const float *tile_rscales [[buffer(1)]],
                                   device const float *col_weights [[buffer(2)]],
                                   device uint *out_words [[buffer(3)]],
                                   device float *out_recon [[buffer(4)]],
                                   device float2 *out_metrics [[buffer(5)]],
                                   constant uint &num_tiles [[buffer(6)]],
                                   uint tg_id [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  if (tg_id >= num_tiles) {
    return;
  }
  constexpr uint W = 16u;
  constexpr uint KS = 8u;
  constexpr uint STATES = 256u;

  threadgroup float tg_target[256];
  threadgroup float tg_rscale[16];
  threadgroup float tg_colw[16];
  threadgroup float dp[2][STATES];
  threadgroup uchar backptr[64][STATES];
  threadgroup ushort tg_chunks[64];
  threadgroup uint tg_ctrl[2];
  threadgroup uint tg_words[24];
  threadgroup float tg_red_err[256];
  threadgroup float tg_red_sig[256];

  if (tid < 2u) {
    tg_ctrl[tid] = 0u;
  }
  load_tile_context(tile_targets, tile_rscales, col_weights, tg_id, tid,
                    tg_target, tg_rscale, tg_colw);

  // Pass 1: free tail-biting Viterbi initialization
  dp[0][tid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint cur_buf = 0u;
  for (uint q = 0u; q < 64u; ++q) {
    uint k_const = 0u;
    float4 tgt(0.0f);
    float4 wcol(0.0f);
    prepare_step_vectors(q, kUnitT2, tg_target, tg_rscale, tg_colw, k_const, tgt,
                         wcol);
    const uint v = tid;
    const uint v_shifted = v << KS;
    float best_cost = INFINITY;
    uint best_sym = 0u;
    for (uint u = 0u; u < STATES; ++u) {
      const float c0 = dp[cur_buf][u];
      if (!isfinite(c0)) {
        continue;
      }
      const float cost = c0 + syav_quad_cost(u | v_shifted, k_const, tgt, wcol);
      if (cost < best_cost) {
        best_cost = cost;
        best_sym = u;
      }
    }
    const uint nxt_buf = cur_buf ^ 1u;
    dp[nxt_buf][v] = best_cost;
    backptr[q][v] = uchar(best_sym);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cur_buf = nxt_buf;
  }

  if (tid == 0u) {
    float best_cost = INFINITY;
    uint best_v = 0u;
    for (uint v = 0u; v < STATES; ++v) {
      if (dp[cur_buf][v] < best_cost) {
        best_cost = dp[cur_buf][v];
        best_v = v;
      }
    }
    uint cur_v = best_v;
    for (int q = 63; q >= 0; --q) {
      const uint sym = uint(backptr[q][cur_v]);
      tg_chunks[q] = ushort(sym);
      cur_v = sym;
    }
    tg_ctrl[0] = best_v;
    tg_ctrl[1] = (cur_v != best_v) ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tg_ctrl[1] != 0u) {
    const uint anchor_v = tg_ctrl[0];
    dp[0][tid] = (tid == anchor_v) ? 0.0f : INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    cur_buf = 0u;
    for (uint q = 0u; q < 64u; ++q) {
      uint k_const = 0u;
      float4 tgt(0.0f);
      float4 wcol(0.0f);
      prepare_step_vectors(q, kUnitT2, tg_target, tg_rscale, tg_colw, k_const,
                           tgt, wcol);
      const uint v = tid;
      const uint v_shifted = v << KS;
      float best_cost = INFINITY;
      uint best_sym = 0u;
      for (uint u = 0u; u < STATES; ++u) {
        const float c0 = dp[cur_buf][u];
        if (!isfinite(c0)) {
          continue;
        }
        const float cost =
            c0 + syav_quad_cost(u | v_shifted, k_const, tgt, wcol);
        if (cost < best_cost) {
          best_cost = cost;
          best_sym = u;
        }
      }
      const uint nxt_buf = cur_buf ^ 1u;
      dp[nxt_buf][v] = best_cost;
      backptr[q][v] = uchar(best_sym);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cur_buf = nxt_buf;
    }
    if (tid == 0u) {
      uint cur_v = anchor_v;
      for (int q = 63; q >= 0; --q) {
        const uint sym = uint(backptr[q][cur_v]);
        tg_chunks[q] = ushort(sym);
        cur_v = sym;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  finalize_tile_outputs(W, KS, kUnitT2, tg_id, tid, tg_chunks, tg_target,
                        tg_rscale, tg_words, tg_red_err, tg_red_sig, out_words,
                        out_recon, out_metrics);
}

kernel void trellis_search_syav_t2p5(device const float *tile_targets [[buffer(0)]],
                                     device const float *tile_rscales [[buffer(1)]],
                                     device const float *col_weights [[buffer(2)]],
                                     device uint *out_words [[buffer(3)]],
                                     device float *out_recon [[buffer(4)]],
                                     device float2 *out_metrics [[buffer(5)]],
                                     constant uint &num_tiles [[buffer(6)]],
                                     uint tg_id [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  if (tg_id >= num_tiles) {
    return;
  }
  constexpr uint W = 20u;
  constexpr uint KS = 10u;
  constexpr uint STATES = 64u;
  constexpr uint MID = 16u;

  threadgroup float tg_target[256];
  threadgroup float tg_rscale[16];
  threadgroup float tg_colw[16];
  threadgroup float dp[2][STATES];
  threadgroup ushort backptr[64][STATES];
  threadgroup ushort tg_chunks[64];
  threadgroup uint tg_ctrl[2];
  threadgroup uint tg_words[24];
  threadgroup float tg_red_err[256];
  threadgroup float tg_red_sig[256];

  if (tid < 2u) {
    tg_ctrl[tid] = 0u;
  }
  load_tile_context(tile_targets, tile_rscales, col_weights, tg_id, tid,
                    tg_target, tg_rscale, tg_colw);

  const uint v = tid >> 2u;
  const uint sub = tid & 3u;
  if (sub == 0u) {
    dp[0][v] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint cur_buf = 0u;
  for (uint q = 0u; q < 64u; ++q) {
    uint k_const = 0u;
    float4 tgt(0.0f);
    float4 wcol(0.0f);
    prepare_step_vectors(q, kUnitT2p5, tg_target, tg_rscale, tg_colw, k_const,
                         tgt, wcol);
    const uint v_shifted = v << KS;
    const uint r1_step = 256u * k_const;
    float best_cost = INFINITY;
    uint best_sym = 0u;
    for (uint u = 0u; u < STATES; ++u) {
      const float c0 = dp[cur_buf][u];
      uint r1 = (v_shifted | (sub << 6u) | u) * k_const;
      for (uint m = sub; m < MID; m += 4u) {
        const float cost = c0 + syav_quad_cost_r1(r1, tgt, wcol);
        const uint sym = u | (m << 6u);
        if (cost < best_cost || (cost == best_cost && sym < best_sym)) {
          best_cost = cost;
          best_sym = sym;
        }
        r1 += r1_step;
      }
    }
    for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
      const float oc = simd_shuffle_xor(best_cost, mask);
      const uint os = simd_shuffle_xor(best_sym, mask);
      if (oc < best_cost || (oc == best_cost && os < best_sym)) {
        best_cost = oc;
        best_sym = os;
      }
    }
    const uint nxt_buf = cur_buf ^ 1u;
    if (sub == 0u) {
      dp[nxt_buf][v] = best_cost;
      backptr[q][v] = ushort(best_sym);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cur_buf = nxt_buf;
  }

  if (tid == 0u) {
    float best_cost = INFINITY;
    uint best_v = 0u;
    for (uint vv = 0u; vv < STATES; ++vv) {
      if (dp[cur_buf][vv] < best_cost) {
        best_cost = dp[cur_buf][vv];
        best_v = vv;
      }
    }
    uint cur_v = best_v;
    for (int q = 63; q >= 0; --q) {
      const uint sym = uint(backptr[q][cur_v]);
      tg_chunks[q] = ushort(sym);
      cur_v = sym & (STATES - 1u);
    }
    tg_ctrl[0] = best_v;
    tg_ctrl[1] = (cur_v != best_v) ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tg_ctrl[1] != 0u) {
    const uint anchor_v = tg_ctrl[0];
    if (sub == 0u) {
      dp[0][v] = (v == anchor_v) ? 0.0f : INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    cur_buf = 0u;
    for (uint q = 0u; q < 64u; ++q) {
      uint k_const = 0u;
      float4 tgt(0.0f);
      float4 wcol(0.0f);
      prepare_step_vectors(q, kUnitT2p5, tg_target, tg_rscale, tg_colw, k_const,
                           tgt, wcol);
      const uint v_shifted = v << KS;
      const uint r1_step = 256u * k_const;
      float best_cost = INFINITY;
      uint best_sym = 0u;
      if (q == 0u) {
        uint r1 = (v_shifted | (sub << 6u) | anchor_v) * k_const;
        for (uint m = sub; m < MID; m += 4u) {
          const float cost = syav_quad_cost_r1(r1, tgt, wcol);
          const uint sym = anchor_v | (m << 6u);
          if (cost < best_cost || (cost == best_cost && sym < best_sym)) {
            best_cost = cost;
            best_sym = sym;
          }
          r1 += r1_step;
        }
      } else {
        for (uint u = 0u; u < STATES; ++u) {
          const float c0 = dp[cur_buf][u];
          uint r1 = (v_shifted | (sub << 6u) | u) * k_const;
          for (uint m = sub; m < MID; m += 4u) {
            const float cost = c0 + syav_quad_cost_r1(r1, tgt, wcol);
            const uint sym = u | (m << 6u);
            if (cost < best_cost || (cost == best_cost && sym < best_sym)) {
              best_cost = cost;
              best_sym = sym;
            }
            r1 += r1_step;
          }
        }
      }
      for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
        const float oc = simd_shuffle_xor(best_cost, mask);
        const uint os = simd_shuffle_xor(best_sym, mask);
        if (oc < best_cost || (oc == best_cost && os < best_sym)) {
          best_cost = oc;
          best_sym = os;
        }
      }
      const uint nxt_buf = cur_buf ^ 1u;
      if (sub == 0u) {
        dp[nxt_buf][v] = best_cost;
        backptr[q][v] = ushort(best_sym);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cur_buf = nxt_buf;
    }
    if (tid == 0u) {
      uint cur_v = anchor_v;
      for (int q = 63; q >= 0; --q) {
        const uint sym = uint(backptr[q][cur_v]);
        tg_chunks[q] = ushort(sym);
        cur_v = sym & (STATES - 1u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  finalize_tile_outputs(W, KS, kUnitT2p5, tg_id, tid, tg_chunks, tg_target,
                        tg_rscale, tg_words, tg_red_err, tg_red_sig, out_words,
                        out_recon, out_metrics);
}

kernel void trellis_search_syav_t3(device const float *tile_targets [[buffer(0)]],
                                   device const float *tile_rscales [[buffer(1)]],
                                   device const float *col_weights [[buffer(2)]],
                                   device uint *out_words [[buffer(3)]],
                                   device float *out_recon [[buffer(4)]],
                                   device float2 *out_metrics [[buffer(5)]],
                                   constant uint &num_tiles [[buffer(6)]],
                                   uint tg_id [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  if (tg_id >= num_tiles) {
    return;
  }
  constexpr uint W = 24u;
  constexpr uint KS = 12u;
  constexpr uint STATES = 16u;
  constexpr uint MID = 256u;

  threadgroup float tg_target[256];
  threadgroup float tg_rscale[16];
  threadgroup float tg_colw[16];
  threadgroup float dp_free[2][STATES];
  threadgroup float dp_anc[2][STATES][STATES];
  threadgroup uchar bp_free[64][STATES];
  threadgroup uchar bp_anc_packed[64][STATES][8];
  threadgroup uchar tg_path_u[64];
  threadgroup uchar tg_path_v[64];
  threadgroup ushort tg_chunks[64];
  threadgroup uint tg_words[24];
  threadgroup float tg_red_err[256];
  threadgroup float tg_red_sig[256];

  load_tile_context(tile_targets, tile_rscales, col_weights, tg_id, tid,
                    tg_target, tg_rscale, tg_colw);

  const uint v = tid >> 4u;
  const uint u = tid & 15u;
  const uint sg = tid >> 5u;
  const uint lane32 = tid & 31u;

  if (u == 0u) {
    dp_free[0][v] = 0.0f;
  }
  // Every thread tid = (a << 4) | v initializes one anchor slot cleanly (a=v -> 0.0f).
  dp_anc[0][v][u] = (v == u) ? 0.0f : INFINITY;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint cur_buf = 0u;
  for (uint q = 0u; q < 64u; ++q) {
    uint k_const = 0u;
    float4 tgt(0.0f);
    float4 wcol(0.0f);
    prepare_step_vectors(q, kUnitT3, tg_target, tg_rscale, tg_colw, k_const, tgt,
                         wcol);
    // Pure register edge-cost scan over m=0..255 for fixed (v, u)
    uint r1 = ((v << 12u) | u) * k_const;
    const uint r1_step = 16u * k_const;
    float best_ec = INFINITY;
    uint best_m = 0u;
    for (uint m = 0u; m < MID; ++m) {
      const float c = syav_quad_cost_r1(r1, tgt, wcol);
      if (c < best_ec) {
        best_ec = c;
        best_m = m;
      }
      r1 += r1_step;
    }
    const uint my_sym = (best_m << 4u) | u;
    const uint nxt_buf = cur_buf ^ 1u;

    // 1. Free Pass 1 DP transition across u=0..15
    {
      float bc = dp_free[cur_buf][u] + best_ec;
      uint bs = my_sym;
      for (uint mask = 1u; mask <= 8u; mask <<= 1u) {
        const float oc = simd_shuffle_xor(bc, mask);
        const uint os = simd_shuffle_xor(bs, mask);
        if (oc < bc || (oc == bc && os < bs)) {
          bc = oc;
          bs = os;
        }
      }
      if (u == 0u) {
        dp_free[nxt_buf][v] = bc;
        bp_free[q][v] = uchar(bs & 15u);
      }
    }

    // 2. Simultaneous all-16-anchor DP transitions (zero Pass 2 search needed!)
    if (q == 0u) {
      const uint lane_odd = (v & 1u) << 4u;
      for (uint a = 0u; a < STATES; ++a) {
        const float ac = simd_shuffle(best_ec, lane_odd | a);
        if (u == 0u) {
          dp_anc[nxt_buf][a][v] = ac;
        }
        if (lane32 == 0u) {
          bp_anc_packed[0][a][sg] = uchar(a | (a << 4u));
        }
      }
    } else {
      for (uint a = 0u; a < STATES; ++a) {
        float bc = dp_anc[cur_buf][a][u] + best_ec;
        uint bs = my_sym;
        for (uint mask = 1u; mask <= 8u; mask <<= 1u) {
          const float oc = simd_shuffle_xor(bc, mask);
          const uint os = simd_shuffle_xor(bs, mask);
          if (oc < bc || (oc == bc && os < bs)) {
            bc = oc;
            bs = os;
          }
        }
        const uint bu = bs & 15u;
        const uint bu_odd = simd_shuffle(bu, 16u);
        if (u == 0u) {
          dp_anc[nxt_buf][a][v] = bc;
        }
        if (lane32 == 0u) {
          bp_anc_packed[q][a][sg] = uchar(bu | (bu_odd << 4u));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cur_buf = nxt_buf;
  }

  if (tid == 0u) {
    float best_cost = INFINITY;
    uint best_v = 0u;
    for (uint vv = 0u; vv < STATES; ++vv) {
      if (dp_free[cur_buf][vv] < best_cost) {
        best_cost = dp_free[cur_buf][vv];
        best_v = vv;
      }
    }
    uint cur_v = best_v;
    for (int q = 63; q >= 0; --q) {
      const uint prev_u = uint(bp_free[q][cur_v]);
      tg_path_u[q] = uchar(prev_u);
      tg_path_v[q] = uchar(cur_v);
      cur_v = prev_u;
    }
    if (cur_v != best_v) {
      cur_v = best_v;
      for (int q = 63; q >= 0; --q) {
        const uint byte_v = uint(bp_anc_packed[q][best_v][cur_v >> 1u]);
        const uint prev_u = (cur_v & 1u) ? (byte_v >> 4u) : (byte_v & 15u);
        tg_path_u[q] = uchar(prev_u);
        tg_path_v[q] = uchar(cur_v);
        cur_v = prev_u;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel m-recovery across all 64 steps (4 lanes per step rq)
  {
    const uint rq = tid >> 2u;
    const uint rlane = tid & 3u;
    uint k_const = 0u;
    float4 tgt(0.0f);
    float4 wcol(0.0f);
    prepare_step_vectors(rq, kUnitT3, tg_target, tg_rscale, tg_colw, k_const,
                         tgt, wcol);
    const uint pu = uint(tg_path_u[rq]);
    const uint pv = uint(tg_path_v[rq]);
    uint r1 = ((pv << 12u) | (rlane << 4u) | pu) * k_const;
    const uint r1_step = 64u * k_const;
    float best_ec = INFINITY;
    uint best_m = 0u;
    for (uint m = rlane; m < MID; m += 4u) {
      const float c = syav_quad_cost_r1(r1, tgt, wcol);
      if (c < best_ec || (c == best_ec && m < best_m)) {
        best_ec = c;
        best_m = m;
      }
      r1 += r1_step;
    }
    for (uint mask = 1u; mask <= 2u; mask <<= 1u) {
      const float oc = simd_shuffle_xor(best_ec, mask);
      const uint om = simd_shuffle_xor(best_m, mask);
      if (oc < best_ec || (oc == best_ec && om < best_m)) {
        best_ec = oc;
        best_m = om;
      }
    }
    if (rlane == 0u) {
      tg_chunks[rq] = ushort((best_m << 4u) | pu);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  finalize_tile_outputs(W, KS, kUnitT3, tg_id, tid, tg_chunks, tg_target,
                        tg_rscale, tg_words, tg_red_err, tg_red_sig, out_words,
                        out_recon, out_metrics);
}
