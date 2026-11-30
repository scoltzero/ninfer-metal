// Q8/G64 decode specialization of the shipped Qwen4 reference hc_fused down/up
// projections. Weight rows use MIV physical strides; both projections retain
// independent affine planes.
template <int N>
inline float hc_load8(device const bfloat *x, thread float *values) {
  float sum = 0;
  for (int i = 0; i < N; ++i) {
    values[i] = float(x[i]);
    sum += values[i];
  }
  return sum;
}
template <int N>
inline float hc_dot8(device const uchar *w, thread const float *values,
                     float scale, float bias, float sum) {
  float acc = 0;
  for (int i = 0; i < N; ++i)
    acc += values[i] * w[i];
  return scale * acc + sum * bias;
}
struct HcProjectionParams {
  uint rows, inject, up_stride;
};
kernel void qwen4_hc_down_inject_q8(
    device const bfloat *xn, device const uchar *down_w,
    device const bfloat *down_s, device const bfloat *down_b,
    device const uchar *inject_w, device const bfloat *inject_s,
    device const bfloat *inject_b, device bfloat *act, device bfloat *inj,
    constant HcProjectionParams &p,
    uint3 group [[threadgroup_position_in_grid]],
    uint simdlane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  using T = bfloat;
  constexpr int K = 10240, R = 320, HC = 4, GS_D = 64, GS_I = 64;

  const uint tg = group.y;
  const uint row = group.z;
  if (row >= p.rows)
    return;
  const uint sg = sgi;
  const uint lane = simdlane;
  constexpr int KS = 4;
  constexpr int SLICE = K / KS;
  constexpr int GROUPS = K / GS_D;
  threadgroup float part[KS][8];
  const device T *x = xn + (size_t)row * K;
  const int rg = int(sg & 1);
  const int ks = int(sg >> 1);
  if (tg < R / 8) {
    constexpr int PF = 4;
    constexpr int BP = 4;
    constexpr int ROW_BYTES = K * BP / PF;
    constexpr int PPT = 2;
    constexpr int VPT = PF * PPT;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS_D / VPT;
    const int out_row = int(tg) * 8 + rg * 4;
    const device uchar *wp = (const device uchar *)down_w +
                             out_row * ROW_BYTES + ks * (SLICE * BP / PF) +
                             int(lane) * PPT * BP;
    const device T *sp = down_s + out_row * GROUPS + ks * (SLICE / GS_D) +
                         int(lane) / SCALE_STEP;
    const device T *bp = down_b + out_row * GROUPS + ks * (SLICE / GS_D) +
                         int(lane) / SCALE_STEP;
    const device T *xp = x + ks * SLICE + int(lane) * VPT;
    float result[4] = {0.0f};
    float xv[VPT];
    constexpr int TAIL = SLICE % BLOCK;
    for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
      float sum = hc_load8<VPT>(xp, xv);
      for (int r = 0; r < 4; ++r) {
        result[r] += hc_dot8<VPT>(wp + r * ROW_BYTES, xv, float(sp[r * GROUPS]),
                                  float(bp[r * GROUPS]), sum);
      }
      wp += BLOCK * BP / PF;
      sp += BLOCK / GS_D;
      bp += BLOCK / GS_D;
      xp += BLOCK;
    }
    // Load only lanes inside the tail; all lanes must join simd_sum.
    if (TAIL > 0 && int(lane) * VPT < TAIL) {
      float sum = hc_load8<VPT>(xp, xv);
      for (int r = 0; r < 4; ++r) {
        result[r] += hc_dot8<VPT>(wp + r * ROW_BYTES, xv, float(sp[r * GROUPS]),
                                  float(bp[r * GROUPS]), sum);
      }
    }
    for (int r = 0; r < 4; ++r) {
      float v = simd_sum(result[r]);
      if (lane == 0)
        part[ks][rg * 4 + r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2 && lane < 4) {
      const int r = int(lane);
      float v = part[0][sg * 4 + r] + part[1][sg * 4 + r] +
                part[2][sg * 4 + r] + part[3][sg * 4 + r];
      v = v / float(HC);
      act[(size_t)row * R + int(tg) * 8 + int(sg) * 4 + r] =
          T(v / (1.0f + metal::exp(-v)));
    }
    return;
  }
  if (p.inject == 0)
    return;
  if (rg == 0) {
    constexpr int PF = 4;
    constexpr int BP = 4;
    constexpr int ROW_BYTES = K * BP / PF;
    constexpr int PPT = 1;
    constexpr int VPT = PF;
    constexpr int BLOCK = VPT * 32;
    constexpr int GROUPS_I = K / GS_I;
    constexpr int SCALE_STEP = GS_I / VPT;
    const device uchar *wp = (const device uchar *)inject_w +
                             ks * (SLICE * BP / PF) + int(lane) * BP;
    const device T *sp =
        inject_s + ks * (SLICE / GS_I) + int(lane) / SCALE_STEP;
    const device T *bp =
        inject_b + ks * (SLICE / GS_I) + int(lane) / SCALE_STEP;
    const device T *xp = x + ks * SLICE + int(lane) * VPT;
    float result[HC] = {0.0f};
    float xv[VPT];
    constexpr int TAIL = SLICE % BLOCK;
    for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
      float sum = hc_load8<VPT>(xp, xv);
      for (int r = 0; r < HC; ++r) {
        result[r] +=
            hc_dot8<VPT>(wp + r * ROW_BYTES, xv, float(sp[r * GROUPS_I]),
                         float(bp[r * GROUPS_I]), sum);
      }
      wp += BLOCK * BP / PF;
      sp += BLOCK / GS_I;
      bp += BLOCK / GS_I;
      xp += BLOCK;
    }
    if (TAIL > 0 && int(lane) * VPT < TAIL) {
      float sum = hc_load8<VPT>(xp, xv);
      for (int r = 0; r < HC; ++r) {
        result[r] +=
            hc_dot8<VPT>(wp + r * ROW_BYTES, xv, float(sp[r * GROUPS_I]),
                         float(bp[r * GROUPS_I]), sum);
      }
    }
    for (int r = 0; r < HC; ++r) {
      float v = simd_sum(result[r]);
      if (lane == 0)
        part[ks][r] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {

    if (sg == 0 && lane < HC) {
      const int r = int(lane);
      float v = part[0][r] + part[1][r] + part[2][r] + part[3][r];
      v = v / float(HC);
      inj[(size_t)row * HC + r] = T(2.0f / (1.0f + metal::exp(-v)));
    }
  }
}
kernel void qwen4_hc_up_mix_q8(device const bfloat *xn,
                               device const bfloat *act,
                               device const uchar *up_w,
                               device const bfloat *up_s,
                               device const bfloat *up_b, device bfloat *mixed,
                               constant HcProjectionParams &p,
                               uint3 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  using T = bfloat;
  constexpr int R = 320, HC = 4, H = 2560, K = 10240, GS_U = 64;

  if (group.z >= p.rows)
    return;
  const uint g = group.y;
  const uint t = tid;
  const int h = int(g) * 64 + int(t >> 2);
  const int s = int(t & 3);
  const int n = s * H + h;
  constexpr int PF = 4;
  constexpr int BP = 4;
  const uint ROW_BYTES = p.up_stride;
  constexpr int GROUPS_R = R / GS_U;
  constexpr int CH = 2 * PF;
  constexpr int CPG = GS_U / CH;
  const device uchar *w = (const device uchar *)up_w + (size_t)n * ROW_BYTES;
  const device T *sp = up_s + (size_t)n * (p.up_stride / GS_U);
  const device T *bp = up_b + (size_t)n * (p.up_stride / GS_U);
  float xv[CH];
  const int r = group.z;
  const device T *a = act + (size_t)r * R;
  float acc = 0.0f;
  for (int gq = 0; gq < GROUPS_R; ++gq) {
    const float sc = float(sp[gq]);
    const float bi = float(bp[gq]);
    for (int c = 0; c < CPG; ++c) {
      const int e = gq * GS_U + c * CH;
      float sum = hc_load8<CH>(a + e, xv);
      acc += hc_dot8<CH>(w + e * BP / PF, xv, sc, bi, sum);
    }
  }
  float gate = 1.0f / (1.0f + metal::exp(-acc));
  float v = gate * float(xn[(size_t)r * K + n]);
  v += simd_shuffle_down(v, 1);
  v += simd_shuffle_down(v, 2);
  if (s == 0)
    mixed[(size_t)r * H + h] = T(v / float(HC));
}
