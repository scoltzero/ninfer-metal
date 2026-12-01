// Multi-core vectorized T=1 decode MoE for Qwen4 oQ checkpoints (512 experts,
// top-10 routed + 1 gated shared expert).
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
  constexpr uint width = 2560u, f = 640u, f_tiles = f / 4u, groups = width / 64u;
  const uint slot = g.y / f_tiles;
  const uint row_sg = (g.y - slot * f_tiles) * 4u + sg * 2u;
  if (slot > 10u || row_sg >= f)
    return;

  threadgroup bfloat4 x4_sh[width / 4u];
  device const bfloat4 *x4 = reinterpret_cast<device const bfloat4 *>(x);
  for (uint i = tid; i < width / 4u; i += 64u)
    x4_sh[i] = x4[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint g_sub = lane >> 3u;
  const uint q2 = lane & 7u;
  const uint shared_g64 = flags & 1u;
  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

  if (slot < 10u) {
    const ulong r0 = ulong(ids[slot]) * f + row_sg;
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
      ag0 = qwen4_q8_dot8(sgc, sgs, sgb, r0, groups, shared_g64, cur_g, q2, x0,
                          x1, lsum8, ag0);
      au0 = qwen4_q8_dot8(suc, sus, sub, r0, groups, shared_g64, cur_g, q2, x0,
                          x1, lsum8, au0);
      ag1 = qwen4_q8_dot8(sgc, sgs, sgb, r1, groups, shared_g64, cur_g, q2, x0,
                          x1, lsum8, ag1);
      au1 = qwen4_q8_dot8(suc, sus, sub, r1, groups, shared_g64, cur_g, q2, x0,
                          x1, lsum8, au1);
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
    device bfloat *dst = (slot < 10u) ? (mid + slot * f) : shared_mid;
    dst[row_sg + 0u] = p0;
    dst[row_sg + 1u] = p1;
  }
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
  constexpr uint h = 2560u, f = 640u, groups = f / 64u;
  const uint row_base = g.y * 8u;
  if (row_base >= h || sg >= 3u)
    return;

  threadgroup float tg_red[3][8];
  threadgroup float tg_shared[8];
  if (sg == 2u && lane < 8u)
    tg_shared[lane] = 0.0f;

  const uint g_sub = lane >> 3u;
  const uint q2 = lane & 7u;
  const uint shared_g64 = (flags >> 1u) & 1u;
  float pr[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  const uint s0 = sg * 4u;
  for (uint slot = s0; slot < s0 + 4u; ++slot) {
    if (slot > 10u)
      continue;
    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    device const bfloat *xm = (slot == 10u) ? shared_mid : (mid + slot * f);
    const ulong base_r =
        (slot < 10u) ? (ulong(ids[slot]) * h + row_base) : ulong(row_base);

    for (uint g0 = 0u; g0 < groups; g0 += 4u) {
      const uint cur_g = g0 + g_sub;
      if (cur_g < groups) {
        device const bfloat4 *xb =
            reinterpret_cast<device const bfloat4 *>(xm + cur_g * 64u + q2 * 8u);
        const float4 x0 = float4(xb[0]);
        const float4 x1 = float4(xb[1]);
        const float lsum8 =
            (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
        if (slot < 10u) {
#pragma clang loop unroll(full)
          for (uint r = 0u; r < 8u; ++r) {
            a[r] = qwen4_q4g64_dot8(dc, ds, db, base_r + r, groups, cur_g, q2,
                                    x0, x1, lsum8, a[r]);
          }
        } else {
#pragma clang loop unroll(full)
          for (uint r = 0u; r < 8u; ++r) {
            a[r] = qwen4_q8_dot8(sc, ss, sb, base_r + r, groups, shared_g64,
                                 cur_g, q2, x0, x1, lsum8, a[r]);
          }
        }
      }
    }

    const float w_score = (slot < 10u) ? float(scores[slot]) : 1.0f;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
      const float vr = simd_sum(a[r]);
      if (!lane) {
        if (slot < 10u)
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
        float(bfloat(1.f / (1.f + exp(-float(*shared_gate)))));
    out[row_base + lane] = bfloat(
        float(bfloat(routed_sum)) + float(bfloat(g_sig * tg_shared[lane])));
  }
}
