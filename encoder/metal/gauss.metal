// Weight-only Gaussian MIVFP4 fitting. Keep reductions and strict comparisons
// in the same order as quantize_mivfp4_f32 in packer/m5_artifact.py.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
constant float mag_table[8] = {0.f, 1.f, 3.f, 5.f, 7.f, 10.f, 13.f, 18.f};

inline float snap(float v) {
  uint bits = as_type<uint>(v);
  return as_type<float>((bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U);
}
inline uchar mag_idx(float x) {
  return uchar((x > 0.5f) + (x > 2.f) + (x > 4.f) + (x > 6.f) + (x > 8.5f) +
               (x > 11.5f) + (x > 15.5f));
}
// Each set of eight SIMD lanes owns one 16-value sub-group. NumPy reduces
// 16 adjacent floats via eight partial sums and a three-level pairwise tree.
inline float sum8(float x) {
  x += simd_shuffle_xor(x, 1);
  x += simd_shuffle_xor(x, 2);
  return x + simd_shuffle_xor(x, 4);
}
inline float sum64(float2 x, uint lane) {
  uint j = lane & 7;
  float z = simd_shuffle(x[0], j);
  z += simd_shuffle(x[1], j);
  z += simd_shuffle(x[0], j + 8);
  z += simd_shuffle(x[1], j + 8);
  z += simd_shuffle(x[0], j + 16);
  z += simd_shuffle(x[1], j + 16);
  z += simd_shuffle(x[0], j + 24);
  z += simd_shuffle(x[1], j + 24);
  return sum8(z);
}
struct Subfit {
  uint u;
  uchar2 m;
  float err;
};
inline Subfit fit(float2 a, float submax, float sg) {
  float invmax = sg > 0.f ? 1.f / (sg * 18.f) : 0.f;
  uint center = uint(clamp(rint(submax * invmax), 1.f, 7.f));
  Subfit best = {0, uchar2(0), sum8(a.x * a.x + a.y * a.y)};
  for (int delta = -3; delta <= 2; ++delta) {
    uint uc = uint(clamp(int(center) + delta, 1, 7));
    float eff = sg * float(uc);
    float inv = eff > 0.f ? 1.f / eff : 0.f;
    uchar2 m = uchar2(mag_idx(a.x * inv), mag_idx(a.y * inv));
    float2 r = float2(mag_table[m.x], mag_table[m.y]) * eff - a;
    float err = sum8(r.x * r.x + r.y * r.y);
    if (err < best.err) {
      best.u = uc;
      best.m = m;
      best.err = err;
    }
  }
  return best;
}
inline float total_error(float err) {
  float r = simd_shuffle(err, 0);
  r += simd_shuffle(err, 8);
  r += simd_shuffle(err, 16);
  r += simd_shuffle(err, 24);
  return r;
}

inline float2 quant_gauss_core(device const float *input,
                               device uchar *codes,
                               device uint *scales,
                               uint g,
                               uint lane) {
  uint i = (lane / 8) * 16 + (lane & 7);
  ulong base = ulong(g) * 64;
  const float2 w = float2(input[base + i], input[base + i + 8]);
  const float2 a = abs(w);
  float submax = max(a.x, a.y);
  submax = max(submax, simd_shuffle_xor(submax, 1));
  submax = max(submax, simd_shuffle_xor(submax, 2));
  submax = max(submax, simd_shuffle_xor(submax, 4));
  float amax = simd_max(submax);
  float besterr = INFINITY, bestsg = 0;
  Subfit best = {0, uchar2(0), 0.f};
  for (uint k = 0; k < 3; ++k) {
    float alpha = k == 0 ? 1.f : k == 1 ? .90f : .80f;
    float s = snap((amax * alpha) * (1.f / 126.f));
    Subfit cand = fit(a, submax, s);
    float e = total_error(cand.err);
    if (e < besterr) {
      besterr = e;
      bestsg = s;
      best = cand;
    }
  }
  Subfit cur = best;
  float sg = bestsg;
  for (uint iter = 0; iter < 2; ++iter) {
    float2 prod = float2(mag_table[cur.m.x], mag_table[cur.m.y]) * float(cur.u);
    // Signed weights and fitted levels have the same sign.
    float num = sum64(prod * a, lane), den = sum64(prod * prod, lane);
    float s = snap(max(den > 1.e-20f ? num / den : sg, 0.f));
    cur = fit(a, submax, s);
    float e = total_error(cur.err);
    if (e < besterr) {
      besterr = e;
      bestsg = s;
      best = cur;
    }
    sg = s;
  }
  uchar c0 = best.m.x, c1 = best.m.y;
  codes[base + i] = c0 == 0 ? 0u : uchar(c0 | ((w.x < 0.f) ? 8u : 0u));
  codes[base + i + 8] = c1 == 0 ? 0u : uchar(c1 | ((w.y < 0.f) ? 8u : 0u));
  uint ms = (as_type<uint>(bestsg) >> 16) | (simd_shuffle(best.u, 0) << 16) |
            (simd_shuffle(best.u, 8) << 20) | (simd_shuffle(best.u, 16) << 24) |
            (simd_shuffle(best.u, 24) << 28);
  if (lane == 0)
    scales[g] = ms;
  float g_err = total_error(best.err);
  float g_sig = total_error(sum8(a.x * a.x + a.y * a.y));
  return float2(g_err, g_sig);
}

kernel void quant_gauss(device const float *input [[buffer(0)]],
                        device uchar *codes [[buffer(1)]],
                        device uint *scales [[buffer(2)]],
                        constant uint &groups [[buffer(3)]],
                        uint gid [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  uint g = gid / 32;
  if (g >= groups)
    return;
  (void)quant_gauss_core(input, codes, scales, g, lane);
}

kernel void quant_gauss_metrics(device const float *input [[buffer(0)]],
                                device uchar *codes [[buffer(1)]],
                                device uint *scales [[buffer(2)]],
                                constant uint &groups [[buffer(3)]],
                                device float2 *group_metrics [[buffer(4)]],
                                uint gid [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
  uint g = gid / 32;
  if (g >= groups)
    return;
  float2 m = quant_gauss_core(input, codes, scales, g, lane);
  if (lane == 0)
    group_metrics[g] = m;
}
