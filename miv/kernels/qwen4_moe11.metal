// Multi-core vectorized decode/verify MoE for Qwen4 oQ checkpoints:
//   - <Width=2560, F=640, TopK=10> (Qwen3.8-Flash-Next 512E top10+1)
//   - <Width=2048, F=512, TopK=8>  (Qwen4-35B-A3B 256E top8+1)
// Supports T=1..24 via grid.z=rows and both oq_rowsplit_k128_v1 and
// oq_nax_lane_g64_v2 / oq_nax_lane_g128_v2 on shared MLP with 0-ULP parity.

struct Qwen4MoeOqBtParams {
  uint rows;
  uint flags;
  uint pad0;
  uint pad1;
};

template <uint Bits, uint Group>
inline float qwen4_affine_dot(device const bfloat *x, device const uchar *codes,
                              device const bfloat *scales,
                              device const bfloat *biases, ulong row,
                              uint width, uint lane) {
  const uint groups = width / Group;
  device const uchar *w = codes + row * (width * Bits / 8);
  float acc = 0;
  for (uint g = 0; g < groups; ++g) {
    float xs = 0, dot = 0;
    for (uint d = lane; d < Group; d += 32) {
      uint col = g * Group + d;
      uint c = Bits == 8 ? w[col] : (uint(w[col / 2]) >> ((col & 1) * 4)) & 15;
      float v = float(x[col]);
      xs += v;
      dot = fma(v, float(c), dot);
    }
    acc += dot * float(scales[row * groups + g]) +
           xs * float(biases[row * groups + g]);
  }
  return simd_sum(acc);
}

inline float qwen4_q4g64_dot8(device const uchar *codes,
                              device const bfloat *scales,
                              device const bfloat *biases, ulong row,
                              uint groups, uint cur_g, uint q2, float4 x0,
                              float4 x1, float lsum8, float acc) {
  const uint pk = reinterpret_cast<device const uint *>(
      codes + row * (ulong(groups) * 32ul) + cur_g * 32ul)[q2];
  float d = 0.0f;
  d = fma(x0.x, float((pk >> 0u) & 15u), d);
  d = fma(x0.y, float((pk >> 4u) & 15u), d);
  d = fma(x0.z, float((pk >> 8u) & 15u), d);
  d = fma(x0.w, float((pk >> 12u) & 15u), d);
  d = fma(x1.x, float((pk >> 16u) & 15u), d);
  d = fma(x1.y, float((pk >> 20u) & 15u), d);
  d = fma(x1.z, float((pk >> 24u) & 15u), d);
  d = fma(x1.w, float((pk >> 28u) & 15u), d);
  const ulong sb_idx = row * ulong(groups) + cur_g;
  return acc + d * float(scales[sb_idx]) + lsum8 * float(biases[sb_idx]);
}

inline float qwen4_q8_dot8(device const uchar *codes,
                           device const bfloat *scales,
                           device const bfloat *biases, ulong row,
                           uint groups64, uint g64_mode, uint cur_g, uint q2,
                           float4 x0, float4 x1, float lsum8, float acc) {
  device const uchar4 *c4 = reinterpret_cast<device const uchar4 *>(
      codes + row * (ulong(groups64) * 64ul) + cur_g * 64ul);
  const uchar4 b0 = c4[q2 * 2u + 0u];
  const uchar4 b1 = c4[q2 * 2u + 1u];
  float d = 0.0f;
  d = fma(x0.x, float(b0.x), d);
  d = fma(x0.y, float(b0.y), d);
  d = fma(x0.z, float(b0.z), d);
  d = fma(x0.w, float(b0.w), d);
  d = fma(x1.x, float(b1.x), d);
  d = fma(x1.y, float(b1.y), d);
  d = fma(x1.z, float(b1.z), d);
  d = fma(x1.w, float(b1.w), d);
  const uint sb_groups = g64_mode ? groups64 : (groups64 >> 1u);
  const uint sb_g = g64_mode ? cur_g : (cur_g >> 1u);
  const ulong sb_idx = row * ulong(sb_groups) + sb_g;
  return acc + d * float(scales[sb_idx]) + lsum8 * float(biases[sb_idx]);
}

inline float qwen4_q8_dot8_ext(device const uchar *codes,
                               device const bfloat *scales,
                               device const bfloat *biases, ulong row,
                               uint padded_n, uint groups64, uint g64_mode,
                               bool nax_v2, uint cur_g, uint q2, float4 x0,
                               float4 x1, float lsum8, float acc) {
  if (!nax_v2) {
    return qwen4_q8_dot8(codes, scales, biases, row, groups64, g64_mode, cur_g,
                         q2, x0, x1, lsum8, acc);
  }
  const uint i0 = ((q2 & 1u) << 3u) | (q2 >> 1u);
  device const uchar4 *c4 = reinterpret_cast<device const uchar4 *>(
      codes + ((ulong(row >> 4u) * groups64 + cur_g) * 1024ul) +
      ulong(row & 15u) * 64ul);
  const uchar4 b0 = c4[i0];
  const uchar4 b1 = c4[i0 + 4u];
  float d = 0.0f;
  d = fma(x0.x, float(b0.x), d);
  d = fma(x0.y, float(b0.y), d);
  d = fma(x0.z, float(b0.z), d);
  d = fma(x0.w, float(b0.w), d);
  d = fma(x1.x, float(b1.x), d);
  d = fma(x1.y, float(b1.y), d);
  d = fma(x1.z, float(b1.z), d);
  d = fma(x1.w, float(b1.w), d);
  const uint sbp = reinterpret_cast<device const uint *>(
      scales)[ulong(cur_g) * padded_n + row];
  const float sc = as_type<float>((sbp & 0xFFFFu) << 16u);
  const float bi = as_type<float>(sbp & 0xFFFF0000u);
  return acc + d * sc + lsum8 * bi;
}

kernel void qwen4_moe11_router(
    device const bfloat *x, device const bfloat *router_logits,
    device const uchar *gc, device const bfloat *gs, device const bfloat *gb,
    device uint *ids, device bfloat *scores, device bfloat *shared_gate,
    constant ForwardRouterParams &p, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint width = 2560;
  if (sg == 0) {
    qwen4_route_row(router_logits, ids, scores, p, lane, 0);
  } else if (sg == 1) {
    float val = qwen4_affine_dot<8, 64>(x, gc, gs, gb, 0, width, lane);
    if (!lane)
      shared_gate[0] = bfloat(val);
  }
}

template <uint Width, uint F, uint TopK>
inline __attribute__((always_inline)) void qwen4_moe_oq_swiglu_bt_impl(
    device const bfloat *x, device const uint *ids, device const uchar *gc,
    device const bfloat *gs, device const bfloat *gb, device const uchar *uc,
    device const bfloat *us, device const bfloat *ub, device const uchar *sgc,
    device const bfloat *sgs, device const bfloat *sgb, device const uchar *suc,
    device const bfloat *sus, device const bfloat *sub, device bfloat *mid,
    device bfloat *shared_mid, uint rows, uint flags, uint tid, uint lane,
    uint sg, uint3 g, threadgroup bfloat4 *x4_sh) {
  constexpr uint f_tiles = F / 4u, groups = Width / 64u;
  constexpr uint padded_shared_n = (F + 15u) & ~15u;
  const uint row_idx = g.z;
  const uint slot = g.y / f_tiles;
  const uint row_sg = (g.y - slot * f_tiles) * 4u + sg * 2u;
  if (row_idx >= rows || slot > TopK || row_sg >= F)
    return;

  device const bfloat4 *x4 =
      reinterpret_cast<device const bfloat4 *>(x + ulong(row_idx) * Width);
  for (uint i = tid; i < Width / 4u; i += 64u)
    x4_sh[i] = x4[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint g_sub = lane >> 3u;
  const uint q2 = lane & 7u;
  const uint shared_g64 = flags & 1u;
  const bool shared_nax_v2 = (flags & 4u) != 0u;
  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

  if (slot < TopK) {
    const uint exp_id = ids[ulong(row_idx) * TopK + slot];
    const ulong r0 = ulong(exp_id) * F + row_sg;
    const ulong r1 = r0 + 1ul;
    for (uint g0 = 0u; g0 < groups; g0 += 4u) {
      const uint cur_g = g0 + g_sub;
      const uint xi = cur_g * 16u + q2 * 2u;
      const float4 x0 = float4(x4_sh[xi + 0u]);
      const float4 x1 = float4(x4_sh[xi + 1u]);
      const float lsum8 =
          (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
      ag0 = qwen4_q4g64_dot8(gc, gs, gb, r0, groups, cur_g, q2, x0, x1, lsum8,
                             ag0);
      au0 = qwen4_q4g64_dot8(uc, us, ub, r0, groups, cur_g, q2, x0, x1, lsum8,
                             au0);
      ag1 = qwen4_q4g64_dot8(gc, gs, gb, r1, groups, cur_g, q2, x0, x1, lsum8,
                             ag1);
      au1 = qwen4_q4g64_dot8(uc, us, ub, r1, groups, cur_g, q2, x0, x1, lsum8,
                             au1);
    }
  } else {
    const ulong r0 = row_sg;
    const ulong r1 = row_sg + 1u;
    for (uint g0 = 0u; g0 < groups; g0 += 4u) {
      const uint cur_g = g0 + g_sub;
      const uint xi = cur_g * 16u + q2 * 2u;
      const float4 x0 = float4(x4_sh[xi + 0u]);
      const float4 x1 = float4(x4_sh[xi + 1u]);
      const float lsum8 =
          (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
      ag0 = qwen4_q8_dot8_ext(sgc, sgs, sgb, r0, padded_shared_n, groups,
                              shared_g64, shared_nax_v2, cur_g, q2, x0, x1,
                              lsum8, ag0);
      au0 = qwen4_q8_dot8_ext(suc, sus, sub, r0, padded_shared_n, groups,
                              shared_g64, shared_nax_v2, cur_g, q2, x0, x1,
                              lsum8, au0);
      ag1 = qwen4_q8_dot8_ext(sgc, sgs, sgb, r1, padded_shared_n, groups,
                              shared_g64, shared_nax_v2, cur_g, q2, x0, x1,
                              lsum8, ag1);
      au1 = qwen4_q8_dot8_ext(suc, sus, sub, r1, padded_shared_n, groups,
                              shared_g64, shared_nax_v2, cur_g, q2, x0, x1,
                              lsum8, au1);
    }
  }

  const float gsum0 = simd_sum(ag0), usum0 = simd_sum(au0);
  const float gsum1 = simd_sum(ag1), usum1 = simd_sum(au1);
  if (!lane) {
    const float v0 = float(bfloat(gsum0));
    const float v1 = float(bfloat(gsum1));
    const bfloat p0 =
        bfloat(float(bfloat(v0 / (1.f + exp(-v0)))) * float(bfloat(usum0)));
    const bfloat p1 =
        bfloat(float(bfloat(v1 / (1.f + exp(-v1)))) * float(bfloat(usum1)));
    device bfloat *dst =
        (slot < TopK) ? (mid + (ulong(row_idx) * TopK + slot) * F)
                      : (shared_mid + ulong(row_idx) * F);
    dst[row_sg + 0u] = p0;
    dst[row_sg + 1u] = p1;
  }
}

template <uint Width, uint F, uint TopK>
inline __attribute__((always_inline)) void qwen4_moe_oq_down_bt_impl(
    device const bfloat *mid, device const bfloat *shared_mid,
    device const uint *ids, device const bfloat *scores,
    device const bfloat *shared_gate, device const uchar *dc,
    device const bfloat *ds, device const bfloat *db, device const uchar *sc,
    device const bfloat *ss, device const bfloat *sb, device bfloat *out,
    uint rows, uint flags, uint lane, uint sg, uint3 g,
    threadgroup float (&tg_red)[3][8], threadgroup float (&tg_shared)[8]) {
  constexpr uint groups = F / 64u;
  constexpr uint padded_shared_n = (Width + 15u) & ~15u;
  constexpr uint slots_per_sg = (TopK + 3u) / 3u;
  const uint row_idx = g.z;
  const uint row_base = g.y * 8u;
  if (row_idx >= rows || row_base >= Width || sg >= 3u)
    return;

  if (sg == 2u && lane < 8u)
    tg_shared[lane] = 0.0f;

  const uint g_sub = lane >> 3u;
  const uint q2 = lane & 7u;
  const uint shared_g64 = (flags >> 1u) & 1u;
  const bool shared_nax_v2 = (flags & 8u) != 0u;
  float pr[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  device const bfloat *mid_row = mid + ulong(row_idx) * TopK * F;
  device const bfloat *sh_mid_row = shared_mid + ulong(row_idx) * F;
  device const uint *ids_row = ids + ulong(row_idx) * TopK;
  device const bfloat *scores_row = scores + ulong(row_idx) * TopK;

  const uint s0 = sg * slots_per_sg;
  for (uint slot = s0; slot < s0 + slots_per_sg; ++slot) {
    if (slot > TopK)
      continue;
    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    device const bfloat *xm =
        (slot == TopK) ? sh_mid_row : (mid_row + ulong(slot) * F);
    const ulong base_r = (slot < TopK)
                             ? (ulong(ids_row[slot]) * Width + row_base)
                             : ulong(row_base);

    for (uint g0 = 0u; g0 < groups; g0 += 4u) {
      const uint cur_g = g0 + g_sub;
      if (cur_g < groups) {
        device const bfloat4 *xb =
            reinterpret_cast<device const bfloat4 *>(xm + cur_g * 64u + q2 * 8u);
        const float4 x0 = float4(xb[0]);
        const float4 x1 = float4(xb[1]);
        const float lsum8 =
            (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
        if (slot < TopK) {
#pragma clang loop unroll(full)
          for (uint r = 0u; r < 8u; ++r) {
            a[r] = qwen4_q4g64_dot8(dc, ds, db, base_r + r, groups, cur_g, q2,
                                    x0, x1, lsum8, a[r]);
          }
        } else {
#pragma clang loop unroll(full)
          for (uint r = 0u; r < 8u; ++r) {
            a[r] = qwen4_q8_dot8_ext(sc, ss, sb, base_r + r, padded_shared_n,
                                     groups, shared_g64, shared_nax_v2, cur_g,
                                     q2, x0, x1, lsum8, a[r]);
          }
        }
      }
    }

    const float w_score = (slot < TopK) ? float(scores_row[slot]) : 1.0f;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
      const float vr = simd_sum(a[r]);
      if (!lane) {
        if (slot < TopK)
          pr[r] += float(bfloat(float(bfloat(vr)) * w_score));
        else
          tg_shared[r] = float(bfloat(vr));
      }
    }
  }

  if (!lane) {
#pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r)
      tg_red[sg][r] = pr[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!sg && lane < 8u) {
    const float routed_sum = tg_red[0][lane] + tg_red[1][lane] + tg_red[2][lane];
    const float g_sig =
        float(bfloat(1.f / (1.f + exp(-float(shared_gate[row_idx])))));
    out[ulong(row_idx) * Width + row_base + lane] = bfloat(
        float(bfloat(routed_sum)) + float(bfloat(g_sig * tg_shared[lane])));
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void qwen4_moe11_swiglu(
    device const bfloat *x, device const uint *ids, device const uchar *gc,
    device const bfloat *gs, device const bfloat *gb, device const uchar *uc,
    device const bfloat *us, device const bfloat *ub, device const uchar *sgc,
    device const bfloat *sgs, device const bfloat *sgb, device const uchar *suc,
    device const bfloat *sus, device const bfloat *sub, device bfloat *mid,
    device bfloat *shared_mid, constant uint &flags,
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup bfloat4 x4_sh[2560u / 4u];
  qwen4_moe_oq_swiglu_bt_impl<2560u, 640u, 10u>(
      x, ids, gc, gs, gb, uc, us, ub, sgc, sgs, sgb, suc, sus, sub, mid,
      shared_mid, 1u, flags, tid, lane, sg, g, x4_sh);
}

[[max_total_threads_per_threadgroup(96)]]
kernel void
qwen4_moe11_down(device const bfloat *mid, device const bfloat *shared_mid,
                 device const uint *ids, device const bfloat *scores,
                 device const bfloat *shared_gate, device const uchar *dc,
                 device const bfloat *ds, device const bfloat *db,
                 device const uchar *sc, device const bfloat *ss,
                 device const bfloat *sb, device bfloat *out,
                 constant uint &flags,
                 uint lane [[thread_index_in_simdgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint3 g [[threadgroup_position_in_grid]]) {
  threadgroup float tg_red[3][8];
  threadgroup float tg_shared[8];
  qwen4_moe_oq_down_bt_impl<2560u, 640u, 10u>(
      mid, shared_mid, ids, scores, shared_gate, dc, ds, db, sc, ss, sb, out,
      1u, flags, lane, sg, g, tg_red, tg_shared);
}

#define INSTANTIATE_QWEN4_MOE_OQ_BT(SUFFIX, W_VAL, F_VAL, TOPK_VAL)            \
  [[max_total_threads_per_threadgroup(64)]]                                    \
  kernel void qwen4_moe_oq_swiglu_bt##SUFFIX(                                  \
      device const bfloat *x, device const uint *ids, device const uchar *gc,  \
      device const bfloat *gs, device const bfloat *gb,                        \
      device const uchar *uc, device const bfloat *us,                         \
      device const bfloat *ub, device const uchar *sgc,                        \
      device const bfloat *sgs, device const bfloat *sgb,                      \
      device const uchar *suc, device const bfloat *sus,                       \
      device const bfloat *sub, device bfloat *mid, device bfloat *shared_mid, \
      constant Qwen4MoeOqBtParams &p,                                          \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 g [[threadgroup_position_in_grid]]) {                              \
    threadgroup bfloat4 x4_sh[(W_VAL) / 4u];                                   \
    qwen4_moe_oq_swiglu_bt_impl<W_VAL, F_VAL, TOPK_VAL>(                       \
        x, ids, gc, gs, gb, uc, us, ub, sgc, sgs, sgb, suc, sus, sub, mid,     \
        shared_mid, p.rows, p.flags, tid, lane, sg, g, x4_sh);                 \
  }                                                                            \
  [[max_total_threads_per_threadgroup(96)]]                                    \
  kernel void qwen4_moe_oq_down_bt##SUFFIX(                                    \
      device const bfloat *mid, device const bfloat *shared_mid,               \
      device const uint *ids, device const bfloat *scores,                     \
      device const bfloat *shared_gate, device const uchar *dc,                \
      device const bfloat *ds, device const bfloat *db,                        \
      device const uchar *sc, device const bfloat *ss,                         \
      device const bfloat *sb, device bfloat *out,                             \
      constant Qwen4MoeOqBtParams &p,                                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 g [[threadgroup_position_in_grid]]) {                              \
    threadgroup float tg_red[3][8];                                            \
    threadgroup float tg_shared[8];                                            \
    qwen4_moe_oq_down_bt_impl<W_VAL, F_VAL, TOPK_VAL>(                         \
        mid, shared_mid, ids, scores, shared_gate, dc, ds, db, sc, ss, sb,     \
        out, p.rows, p.flags, lane, sg, g, tg_red, tg_shared);                 \
  }

INSTANTIATE_QWEN4_MOE_OQ_BT(_h2560_f640_k10, 2560u, 640u, 10u)
INSTANTIATE_QWEN4_MOE_OQ_BT(_h2048_f512_k8, 2048u, 512u, 8u)
#undef INSTANTIATE_QWEN4_MOE_OQ_BT
