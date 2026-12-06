// One compiled arithmetic body at every row count. Reuse the existing T1
// scalar/group-ordered implementation; M controls addressing and bounds only.
// No row-count-dependent reduction, split-K, or activation quantization.
// Multi-row tiling (BM=8) reuses weight/scale/bias loads across up to 8 active
// input rows and folds up to 8 32-lane pairwise SIMD reductions simultaneously
// while preserving 100% bit-for-bit identical per-lane FMA and simd_sum order.
#include "qmv_t1.metal"
#include "fp4_codec.h"
#include "fwht64.h"
#include <metal_atomic>

constexpr constant uint kRowExactTileM = 8;

inline float simd_reduce1(float v) {
  v += simd_shuffle_xor(v, 1u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 16u);
  return v;
}

inline float simd_reduce2_at_lane(float q0, float q1, uint lane) {
  const float p0 = q0 + simd_shuffle_xor(q0, 1u);
  const float p1 = q1 + simd_shuffle_xor(q1, 1u);
  float v = ((lane & 1u) != 0u) ? p1 : p0;
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 16u);
  return v;
}

inline float simd_reduce4_at_lane(float q0, float q1, float q2, float q3,
                                  uint lane) {
  const float p0 = q0 + simd_shuffle_xor(q0, 1u);
  const float p1 = q1 + simd_shuffle_xor(q1, 1u);
  float ab = ((lane & 1u) != 0u) ? p1 : p0;
  ab += simd_shuffle_xor(ab, 2u);

  const float p2 = q2 + simd_shuffle_xor(q2, 1u);
  const float p3 = q3 + simd_shuffle_xor(q3, 1u);
  float cd = ((lane & 1u) != 0u) ? p3 : p2;
  cd += simd_shuffle_xor(cd, 2u);

  float v = ((lane & 2u) != 0u) ? cd : ab;
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 16u);
  return v;
}

inline float simd_reduce8_at_lane(float q0, float q1, float q2, float q3,
                                  float q4, float q5, float q6, float q7,
                                  uint lane) {
  const float p0 = q0 + simd_shuffle_xor(q0, 1u);
  const float p1 = q1 + simd_shuffle_xor(q1, 1u);
  float ab = ((lane & 1u) != 0u) ? p1 : p0;
  ab += simd_shuffle_xor(ab, 2u);

  const float p2 = q2 + simd_shuffle_xor(q2, 1u);
  const float p3 = q3 + simd_shuffle_xor(q3, 1u);
  float cd = ((lane & 1u) != 0u) ? p3 : p2;
  cd += simd_shuffle_xor(cd, 2u);

  float abcd = ((lane & 2u) != 0u) ? cd : ab;
  abcd += simd_shuffle_xor(abcd, 4u);

  const float p4 = q4 + simd_shuffle_xor(q4, 1u);
  const float p5 = q5 + simd_shuffle_xor(q5, 1u);
  float ef = ((lane & 1u) != 0u) ? p5 : p4;
  ef += simd_shuffle_xor(ef, 2u);

  const float p6 = q6 + simd_shuffle_xor(q6, 1u);
  const float p7 = q7 + simd_shuffle_xor(q7, 1u);
  float gh = ((lane & 1u) != 0u) ? p7 : p6;
  gh += simd_shuffle_xor(gh, 2u);

  float efgh = ((lane & 2u) != 0u) ? gh : ef;
  efgh += simd_shuffle_xor(efgh, 4u);

  float v = ((lane & 4u) != 0u) ? efgh : abcd;
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 16u);
  return v;
}

template <uint GS>
inline void exact_group_sum(device const bfloat *x, device float *s,
                            constant QmvT1Params &p, uint lane, uint index) {
  const uint groups = p.input_features / GS;
  const uint token = index / groups;
  if (token >= p.reserved) return;
  activation_group_sum_t1<GS>(x + ulong(token) * p.input_features,
                              s + ulong(token) * groups, lane, index % groups);
}

#define EXACT_SUM(gs)                                                         \
kernel void omlx_m5_row_exact_group_sum_g##gs(                                \
    device const bfloat *x [[buffer(0)]], device float *s [[buffer(1)]],      \
    constant QmvT1Params &p [[buffer(2)]],                                    \
    uint lane [[thread_index_in_simdgroup]],                                  \
    uint3 tg [[threadgroup_position_in_grid]]) {                              \
  exact_group_sum<gs>(x, s, p, lane, tg.x);                                   \
}
EXACT_SUM(64)
EXACT_SUM(128)

template <uint Bits, uint GroupSize, uint MaxM>
inline void exact_affine_multirow(
    device const bfloat *input, device const uchar *base_codes,
    device const uchar *high_codes, device const bfloat *scales,
    device const bfloat *biases, device const float *group_sums,
    device bfloat *output, constant QmvT1Params &params, uint lane,
    uint simdgroup, uint tg_x, uint row_base, uint active_rows) {
  constexpr uint simdgroups_per_threadgroup = 4;
  const uint out_row = tg_x * simdgroups_per_threadgroup + simdgroup;
  if (out_row >= params.output_features) {
    return;
  }
  const ulong base_row_bytes = Bits == 8 ? params.padded_input_features
                                         : params.padded_input_features / 2;
  const ulong high_row_bytes =
      Bits == 5 ? params.padded_input_features / 8
                : (Bits == 6 ? params.padded_input_features / 4 : 0);
  const ulong groups_per_row = params.padded_input_features / GroupSize;
  device const uchar *base = base_codes + ulong(out_row) * base_row_bytes;
  device const uchar *high = high_codes + ulong(out_row) * high_row_bytes;
  device const bfloat *row_scales = scales + ulong(out_row) * groups_per_row;
  device const bfloat *row_biases = biases + ulong(out_row) * groups_per_row;
  const uint logical_groups = params.input_features / GroupSize;

  device const bfloat *in_base = input + ulong(row_base) * params.input_features;
  const uint in_stride = params.input_features;
  device const float *lane_sums =
      lane < active_rows
          ? (group_sums + ulong(row_base + lane) * logical_groups)
          : nullptr;

  float dot[MaxM];
#pragma clang loop unroll(full)
  for (uint m = 0; m < MaxM; ++m) {
    dot[m] = 0.0f;
  }
  float bias_acc = 0.0f;

  for (uint group = 0; group < logical_groups; ++group) {
    const uint begin = group * GroupSize;
    const float s = float(row_scales[group]);
    if constexpr (GroupSize == 64) {
      float w0, w1;
      if constexpr (Bits == 8) {
        const uchar2 b =
            reinterpret_cast<device const uchar2 *>(base + ulong(group) * 64u)[lane];
        w0 = s * float(b.x);
        w1 = s * float(b.y);
      } else {
        const uint b = uint(base[ulong(group) * 32u + lane]);
        uint q0 = b & 0x0fu;
        uint q1 = b >> 4u;
        if constexpr (Bits == 5) {
          const uint h = uint(high[ulong(group) * 8u + (lane >> 2u)]) >>
                         ((lane & 3u) * 2u);
          q0 |= (h & 1u) << 4u;
          q1 |= ((h >> 1u) & 1u) << 4u;
        } else if constexpr (Bits == 6) {
          const uint h = uint(high[ulong(group) * 16u + (lane >> 1u)]) >>
                         ((lane & 1u) * 4u);
          q0 |= (h & 3u) << 4u;
          q1 |= ((h >> 2u) & 3u) << 4u;
        }
        w0 = s * float(q0);
        w1 = s * float(q1);
      }
      const uint col_base = begin + lane * 2u;
      if (active_rows == MaxM) {
#pragma clang loop unroll(full)
        for (uint m = 0; m < MaxM; ++m) {
          const bfloat2 xv = reinterpret_cast<device const bfloat2 *>(
              in_base + ulong(m) * in_stride + col_base)[0];
          dot[m] = fma(float(xv.x), w0, dot[m]);
          dot[m] = fma(float(xv.y), w1, dot[m]);
        }
      } else {
#pragma clang loop unroll(full)
        for (uint m = 0; m < MaxM; ++m) {
          const uint rm = m < active_rows ? m : 0u;
          const bfloat2 xv = reinterpret_cast<device const bfloat2 *>(
              in_base + ulong(rm) * in_stride + col_base)[0];
          dot[m] = fma(float(xv.x), w0, dot[m]);
          dot[m] = fma(float(xv.y), w1, dot[m]);
        }
      }
    } else {
      float w0, w1, w2, w3;
      if constexpr (Bits == 8) {
        const uchar4 b =
            reinterpret_cast<device const uchar4 *>(base + ulong(group) * 128u)[lane];
        w0 = s * float(b.x);
        w1 = s * float(b.y);
        w2 = s * float(b.z);
        w3 = s * float(b.w);
      } else {
        const uint b = uint(
            reinterpret_cast<device const ushort *>(base + ulong(group) * 64u)[lane]);
        uint q0 = b & 0x0fu;
        uint q1 = (b >> 4u) & 0x0fu;
        uint q2 = (b >> 8u) & 0x0fu;
        uint q3 = (b >> 12u) & 0x0fu;
        if constexpr (Bits == 5) {
          const uint h = uint(high[ulong(group) * 16u + (lane >> 1u)]) >>
                         ((lane & 1u) * 4u);
          q0 |= (h & 1u) << 4u;
          q1 |= ((h >> 1u) & 1u) << 4u;
          q2 |= ((h >> 2u) & 1u) << 4u;
          q3 |= ((h >> 3u) & 1u) << 4u;
        } else if constexpr (Bits == 6) {
          const uint h = uint(high[ulong(group) * 32u + lane]);
          q0 |= (h & 3u) << 4u;
          q1 |= ((h >> 2u) & 3u) << 4u;
          q2 |= ((h >> 4u) & 3u) << 4u;
          q3 |= ((h >> 6u) & 3u) << 4u;
        }
        w0 = s * float(q0);
        w1 = s * float(q1);
        w2 = s * float(q2);
        w3 = s * float(q3);
      }
      const uint col_base = begin + lane * 4u;
      if (active_rows == MaxM) {
#pragma clang loop unroll(full)
        for (uint m = 0; m < MaxM; ++m) {
          const bfloat4 xv = reinterpret_cast<device const bfloat4 *>(
              in_base + ulong(m) * in_stride + col_base)[0];
          dot[m] = fma(float(xv.x), w0, dot[m]);
          dot[m] = fma(float(xv.y), w1, dot[m]);
          dot[m] = fma(float(xv.z), w2, dot[m]);
          dot[m] = fma(float(xv.w), w3, dot[m]);
        }
      } else {
#pragma clang loop unroll(full)
        for (uint m = 0; m < MaxM; ++m) {
          const uint rm = m < active_rows ? m : 0u;
          const bfloat4 xv = reinterpret_cast<device const bfloat4 *>(
              in_base + ulong(rm) * in_stride + col_base)[0];
          dot[m] = fma(float(xv.x), w0, dot[m]);
          dot[m] = fma(float(xv.y), w1, dot[m]);
          dot[m] = fma(float(xv.z), w2, dot[m]);
          dot[m] = fma(float(xv.w), w3, dot[m]);
        }
      }
    }
    if (lane < active_rows) {
      const float b = float(row_biases[group]);
      bias_acc = fma(b, lane_sums[group], bias_acc);
    }
  }

  float reduced = 0.0f;
  if constexpr (MaxM == 1) {
    reduced = simd_reduce1(dot[0]);
  } else if constexpr (MaxM == 2) {
    reduced = simd_reduce2_at_lane(dot[0], dot[1], lane);
  } else if constexpr (MaxM == 4) {
    reduced = simd_reduce4_at_lane(dot[0], dot[1], dot[2], dot[3], lane);
  } else {
    reduced = simd_reduce8_at_lane(dot[0], dot[1], dot[2], dot[3],
                                   dot[4], dot[5], dot[6], dot[7], lane);
  }

  if (lane < active_rows) {
    output[ulong(row_base + lane) * params.output_features + out_row] =
        bfloat(reduced + bias_acc);
  }
}

template <uint Bits, uint GroupSize>
inline void dispatch_exact_affine(
    device const bfloat *x, device const uchar *base, device const uchar *high,
    device const bfloat *scale, device const bfloat *bias,
    device const float *sums, device bfloat *y, constant QmvT1Params &p,
    uint lane, uint sg, uint3 tg) {
  if ((tg.y % kRowExactTileM) != 0 || tg.y >= p.reserved) {
    return;
  }
  const uint row_base = tg.y;
  const uint active_rows = min(kRowExactTileM, p.reserved - row_base);
  if (active_rows == 1) {
    exact_affine_multirow<Bits, GroupSize, 1>(x, base, high, scale, bias, sums,
                                              y, p, lane, sg, tg.x, row_base,
                                              1u);
  } else if (active_rows <= 2) {
    exact_affine_multirow<Bits, GroupSize, 2>(x, base, high, scale, bias, sums,
                                              y, p, lane, sg, tg.x, row_base,
                                              active_rows);
  } else if (active_rows <= 4) {
    exact_affine_multirow<Bits, GroupSize, 4>(x, base, high, scale, bias, sums,
                                              y, p, lane, sg, tg.x, row_base,
                                              active_rows);
  } else {
    exact_affine_multirow<Bits, GroupSize, 8>(x, base, high, scale, bias, sums,
                                              y, p, lane, sg, tg.x, row_base,
                                              active_rows);
  }
}

#define EXACT_AFFINE(bits, gs)                                                 \
kernel void omlx_m5_row_exact_q##bits##_g##gs(                                 \
    device const bfloat *x [[buffer(0)]],                                      \
    device const uchar *base [[buffer(1)]],                                    \
    device const uchar *high [[buffer(2)]],                                    \
    device const bfloat *scale [[buffer(3)]],                                  \
    device const bfloat *bias [[buffer(4)]],                                   \
    device const float *sums [[buffer(5)]],                                    \
    device bfloat *y [[buffer(6)]], constant QmvT1Params &p [[buffer(7)]],     \
    uint lane [[thread_index_in_simdgroup]],                                   \
    uint sg [[simdgroup_index_in_threadgroup]],                                \
    uint3 tg [[threadgroup_position_in_grid]]) {                               \
  dispatch_exact_affine<bits, gs>(x, base, high, scale, bias, sums, y, p,      \
                                  lane, sg, tg);                               \
}
EXACT_AFFINE(4, 64)
EXACT_AFFINE(4, 128)
EXACT_AFFINE(5, 64)
EXACT_AFFINE(5, 128)
EXACT_AFFINE(6, 64)
EXACT_AFFINE(6, 128)
EXACT_AFFINE(8, 64)
EXACT_AFFINE(8, 128)

template <uint MaxM>
inline void exact_mxfp4_multirow(device const bfloat *input,
                                 device const uchar *codes,
                                 device const uchar *scales,
                                 device bfloat *output,
                                 constant QmvT1Params &params, uint lane,
                                 uint simdgroup, uint tg_x, uint row_base,
                                 uint active_rows) {
  constexpr uint simdgroups_per_threadgroup = 4;
  constexpr uint group_size = 32;
  const uint out_row = tg_x * simdgroups_per_threadgroup + simdgroup;
  if (out_row >= params.output_features) {
    return;
  }
  const ulong code_row_bytes = params.padded_input_features / 2;
  const ulong groups_per_row = params.padded_input_features / group_size;
  device const uchar *row_codes = codes + ulong(out_row) * code_row_bytes;
  device const uchar *row_scales = scales + ulong(out_row) * groups_per_row;
  const uint logical_groups = params.input_features / group_size;

  device const bfloat *in_base = input + ulong(row_base) * params.input_features;
  const uint in_stride = params.input_features;

  float acc[MaxM];
#pragma clang loop unroll(full)
  for (uint m = 0; m < MaxM; ++m) {
    acc[m] = 0.0f;
  }

  const uint sg_off = lane >> 2u;
  const uint sl = lane & 3u;
  const uint col_lane_off = sg_off * 32u + sl * 8u;
  uint group = 0;
  for (; group + 7u < logical_groups; group += 8u) {
    const uint packed32 =
        reinterpret_cast<device const uint *>(row_codes + group * 16u)[lane];
    const float s = decode_e8m0(row_scales[group + sg_off]);
    const float w0 = decode_e2m1(packed32 & 0x0fu) * s;
    const float w1 = decode_e2m1((packed32 >> 4u) & 0x0fu) * s;
    const float w2 = decode_e2m1((packed32 >> 8u) & 0x0fu) * s;
    const float w3 = decode_e2m1((packed32 >> 12u) & 0x0fu) * s;
    const float w4 = decode_e2m1((packed32 >> 16u) & 0x0fu) * s;
    const float w5 = decode_e2m1((packed32 >> 20u) & 0x0fu) * s;
    const float w6 = decode_e2m1((packed32 >> 24u) & 0x0fu) * s;
    const float w7 = decode_e2m1((packed32 >> 28u) & 0x0fu) * s;
    const uint col_base = group * group_size + col_lane_off;
    if (active_rows == MaxM) {
#pragma clang loop unroll(full)
      for (uint m = 0; m < MaxM; ++m) {
        device const bfloat4 *xv = reinterpret_cast<device const bfloat4 *>(
            in_base + ulong(m) * in_stride + col_base);
        const bfloat4 a0 = xv[0];
        const bfloat4 a1 = xv[1];
        acc[m] = fma(float(a0.x), w0, acc[m]);
        acc[m] = fma(float(a0.y), w1, acc[m]);
        acc[m] = fma(float(a0.z), w2, acc[m]);
        acc[m] = fma(float(a0.w), w3, acc[m]);
        acc[m] = fma(float(a1.x), w4, acc[m]);
        acc[m] = fma(float(a1.y), w5, acc[m]);
        acc[m] = fma(float(a1.z), w6, acc[m]);
        acc[m] = fma(float(a1.w), w7, acc[m]);
      }
    } else {
#pragma clang loop unroll(full)
      for (uint m = 0; m < MaxM; ++m) {
        const uint rm = m < active_rows ? m : 0u;
        device const bfloat4 *xv = reinterpret_cast<device const bfloat4 *>(
            in_base + ulong(rm) * in_stride + col_base);
        const bfloat4 a0 = xv[0];
        const bfloat4 a1 = xv[1];
        acc[m] = fma(float(a0.x), w0, acc[m]);
        acc[m] = fma(float(a0.y), w1, acc[m]);
        acc[m] = fma(float(a0.z), w2, acc[m]);
        acc[m] = fma(float(a0.w), w3, acc[m]);
        acc[m] = fma(float(a1.x), w4, acc[m]);
        acc[m] = fma(float(a1.y), w5, acc[m]);
        acc[m] = fma(float(a1.z), w6, acc[m]);
        acc[m] = fma(float(a1.w), w7, acc[m]);
      }
    }
  }
  const uint shift = (lane & 1u) * 4u;
  const uint byte_in_group = lane >> 1u;
  for (; group < logical_groups; ++group) {
    const uint column = group * group_size + lane;
    const uchar packed = row_codes[group * 16u + byte_in_group];
    const uint code = (uint(packed) >> shift) & 0x0fu;
    const float w_val = decode_e2m1(code) * decode_e8m0(row_scales[group]);
    if (active_rows == MaxM) {
#pragma clang loop unroll(full)
      for (uint m = 0; m < MaxM; ++m) {
        acc[m] = fma(float(in_base[ulong(m) * in_stride + column]), w_val,
                     acc[m]);
      }
    } else {
#pragma clang loop unroll(full)
      for (uint m = 0; m < MaxM; ++m) {
        const uint rm = m < active_rows ? m : 0u;
        acc[m] = fma(float(in_base[ulong(rm) * in_stride + column]), w_val,
                     acc[m]);
      }
    }
  }

  float reduced = 0.0f;
  if constexpr (MaxM == 1) {
    reduced = simd_reduce1(acc[0]);
  } else if constexpr (MaxM == 2) {
    reduced = simd_reduce2_at_lane(acc[0], acc[1], lane);
  } else if constexpr (MaxM == 4) {
    reduced = simd_reduce4_at_lane(acc[0], acc[1], acc[2], acc[3], lane);
  } else {
    reduced = simd_reduce8_at_lane(acc[0], acc[1], acc[2], acc[3],
                                   acc[4], acc[5], acc[6], acc[7], lane);
  }

  if (lane < active_rows) {
    output[ulong(row_base + lane) * params.output_features + out_row] =
        bfloat(reduced);
  }
}

template <uint Codebook, uint MaxM>
inline void exact_mivfp4_multirow(
    device const bfloat *input,
    device const uchar *codes,
    device const uint *ms,
    device bfloat *output,
    constant QmvT1Params &params,
    uint lane,
    uint simdgroup,
    uint tg_x,
    uint row_base,
    uint active_rows) {
  constexpr uint simdgroups_per_threadgroup = 4u;
  const uint out_row = tg_x * simdgroups_per_threadgroup + simdgroup;
  if (out_row >= params.output_features) {
    return;
  }
  const uint in_stride = params.input_features;
  const uint row_groups = params.padded_input_features / 64u;
  device const uchar *row_codes =
      codes + ulong(out_row) * ulong(params.padded_input_features >> 1u);
  device const uint *row_ms = ms + ulong(out_row) * ulong(row_groups);
  device const bfloat *in_base = input + ulong(row_base) * in_stride;

  float acc[MaxM];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < MaxM; ++m) {
    acc[m] = 0.0f;
  }

  const uint s_lane = lane >> 3u;
  for (uint g = 0u; g < row_groups; ++g) {
    const uint col0 = g * 64u + lane * 2u;
    const uint col1 = col0 + 1u;
    const uchar pk = row_codes[g * 32u + lane];
    const uint ms_u = row_ms[g];
    const float sc = omlx_m5_mivfp4_super_scale_f32(ms_u);
    const int8_t u_s = omlx_m5_mivfp4_sub_scale_i8(ms_u, s_lane);
    const float w0 = omlx_m5_mivfp4_dequant_f32<Codebook>(uint(pk), sc, u_s);
    const float w1 = omlx_m5_mivfp4_dequant_f32<Codebook>(uint(pk) >> 4u, sc, u_s);
#pragma clang loop unroll(full)
    for (uint m = 0u; m < MaxM; ++m) {
      const uint rm = (m < active_rows) ? m : 0u;
      const float x0 = (col0 < in_stride) ? float(in_base[ulong(rm) * in_stride + col0]) : 0.0f;
      const float x1 = (col1 < in_stride) ? float(in_base[ulong(rm) * in_stride + col1]) : 0.0f;
      acc[m] = fma(x0, w0, acc[m]);
      acc[m] = fma(x1, w1, acc[m]);
    }
  }

  float reduced = 0.0f;
  if constexpr (MaxM == 1u) {
    reduced = simd_reduce1(acc[0]);
  } else if constexpr (MaxM == 2u) {
    reduced = simd_reduce2_at_lane(acc[0], acc[1], lane);
  } else if constexpr (MaxM == 4u) {
    reduced = simd_reduce4_at_lane(acc[0], acc[1], acc[2], acc[3], lane);
  } else {
    reduced = simd_reduce8_at_lane(acc[0], acc[1], acc[2], acc[3],
                                   acc[4], acc[5], acc[6], acc[7], lane);
  }

  if (lane < active_rows) {
    output[ulong(row_base + lane) * params.output_features + out_row] =
        bfloat(reduced);
  }
}

#define OMLX_M5_DEF_ROW_EXACT_MIVFP4(NAME, CB)                                 \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uint *ms [[buffer(2)]],                                     \
      device bfloat *y [[buffer(3)]],                                          \
      constant QmvT1Params &p [[buffer(4)]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    if ((tg.y % kRowExactTileM) != 0u || tg.y >= p.reserved) {                 \
      return;                                                                  \
    }                                                                          \
    const uint row_base = tg.y;                                                \
    const uint active_rows = min(kRowExactTileM, p.reserved - row_base);       \
    if (active_rows == 1u) {                                                   \
      exact_mivfp4_multirow<CB, 1u>(x, codes, ms, y, p, lane, sg, tg.x, row_base, 1u); \
    } else if (active_rows <= 2u) {                                            \
      exact_mivfp4_multirow<CB, 2u>(x, codes, ms, y, p, lane, sg, tg.x, row_base, active_rows); \
    } else if (active_rows <= 4u) {                                            \
      exact_mivfp4_multirow<CB, 4u>(x, codes, ms, y, p, lane, sg, tg.x, row_base, active_rows); \
    } else {                                                                   \
      exact_mivfp4_multirow<CB, 8u>(x, codes, ms, y, p, lane, sg, tg.x, row_base, active_rows); \
    }                                                                          \
  }

OMLX_M5_DEF_ROW_EXACT_MIVFP4(omlx_m5_row_exact_mivfp4_e2m1, 0u)
OMLX_M5_DEF_ROW_EXACT_MIVFP4(omlx_m5_row_exact_mivfp4_gauss, 1u)

kernel void omlx_m5_row_exact_mxfp4(
    device const bfloat *x [[buffer(0)]],
    device const uchar *code [[buffer(1)]],
    device const uchar *scale [[buffer(2)]], device bfloat *y [[buffer(3)]],
    constant QmvT1Params &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if ((tg.y % kRowExactTileM) != 0 || tg.y >= p.reserved) {
    return;
  }
  const uint row_base = tg.y;
  const uint active_rows = min(kRowExactTileM, p.reserved - row_base);
  if (active_rows == 1) {
    exact_mxfp4_multirow<1>(x, code, scale, y, p, lane, sg, tg.x, row_base, 1u);
  } else if (active_rows <= 2) {
    exact_mxfp4_multirow<2>(x, code, scale, y, p, lane, sg, tg.x, row_base,
                            active_rows);
  } else if (active_rows <= 4) {
    exact_mxfp4_multirow<4>(x, code, scale, y, p, lane, sg, tg.x, row_base,
                            active_rows);
  } else {
    exact_mxfp4_multirow<8>(x, code, scale, y, p, lane, sg, tg.x, row_base,
                            active_rows);
  }
}

template <uint MaxM>
inline void exact_bf16_multirow(device const bfloat *input,
                                device const bfloat *weights,
                                device bfloat *output,
                                constant QmvT1Params &params, uint lane,
                                uint simdgroup, uint tg_x, uint row_base,
                                uint active_rows) {
  constexpr uint simdgroups_per_threadgroup = 4;
  const uint out_row = tg_x * simdgroups_per_threadgroup + simdgroup;
  if (out_row >= params.output_features) {
    return;
  }
  const ulong weight_stride = ulong(
      params.padded_input_features ? params.padded_input_features
                                   : params.input_features);
  device const bfloat *weight = weights + ulong(out_row) * weight_stride;

  device const bfloat *in_base = input + ulong(row_base) * params.input_features;
  const uint in_stride = params.input_features;
  float result[MaxM];
#pragma clang loop unroll(full)
  for (uint m = 0; m < MaxM; ++m) {
    result[m] = 0.0f;
  }

  uint col = 0;
  if ((params.input_features & 127u) == 0u && (weight_stride & 3ul) == 0ul) {
    for (; col < params.input_features; col += 128u) {
      const uint c = col + lane * 4u;
      const bfloat4 wv =
          reinterpret_cast<device const bfloat4 *>(weight + c)[0];
      const float w0 = float(wv.x), w1 = float(wv.y), w2 = float(wv.z),
                  w3 = float(wv.w);
      if (active_rows == MaxM) {
#pragma clang loop unroll(full)
        for (uint m = 0; m < MaxM; ++m) {
          const bfloat4 xv = reinterpret_cast<device const bfloat4 *>(
              in_base + ulong(m) * in_stride + c)[0];
          result[m] = fma(float(xv.x), w0, result[m]);
          result[m] = fma(float(xv.y), w1, result[m]);
          result[m] = fma(float(xv.z), w2, result[m]);
          result[m] = fma(float(xv.w), w3, result[m]);
        }
      } else {
#pragma clang loop unroll(full)
        for (uint m = 0; m < MaxM; ++m) {
          const uint rm = m < active_rows ? m : 0u;
          const bfloat4 xv = reinterpret_cast<device const bfloat4 *>(
              in_base + ulong(rm) * in_stride + c)[0];
          result[m] = fma(float(xv.x), w0, result[m]);
          result[m] = fma(float(xv.y), w1, result[m]);
          result[m] = fma(float(xv.z), w2, result[m]);
          result[m] = fma(float(xv.w), w3, result[m]);
        }
      }
    }
  } else {
    for (uint column = lane; column < params.input_features; column += 32) {
      const float w_val = float(weight[column]);
#pragma clang loop unroll(full)
      for (uint m = 0; m < MaxM; ++m) {
        const uint rm = m < active_rows ? m : 0u;
        result[m] =
            fma(float(in_base[ulong(rm) * in_stride + column]), w_val, result[m]);
      }
    }
  }

  float reduced = 0.0f;
  if constexpr (MaxM == 1) {
    reduced = simd_reduce1(result[0]);
  } else if constexpr (MaxM == 2) {
    reduced = simd_reduce2_at_lane(result[0], result[1], lane);
  } else if constexpr (MaxM == 4) {
    reduced =
        simd_reduce4_at_lane(result[0], result[1], result[2], result[3], lane);
  } else {
    reduced = simd_reduce8_at_lane(result[0], result[1], result[2], result[3],
                                   result[4], result[5], result[6], result[7],
                                   lane);
  }
  if (lane < active_rows) {
    output[ulong(row_base + lane) * params.output_features + out_row] =
        bfloat(reduced);
  }
}

kernel void omlx_m5_row_exact_bf16(
    device const bfloat *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],
    device bfloat *y [[buffer(2)]], constant QmvT1Params &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if ((tg.y % kRowExactTileM) != 0 || tg.y >= p.reserved) {
    return;
  }
  const uint row_base = tg.y;
  const uint active_rows = min(kRowExactTileM, p.reserved - row_base);
  if (active_rows == 1) {
    exact_bf16_multirow<1>(x, w, y, p, lane, sg, tg.x, row_base, 1u);
  } else if (active_rows <= 2) {
    exact_bf16_multirow<2>(x, w, y, p, lane, sg, tg.x, row_base, active_rows);
  } else if (active_rows <= 4) {
    exact_bf16_multirow<4>(x, w, y, p, lane, sg, tg.x, row_base, active_rows);
  } else {
    exact_bf16_multirow<8>(x, w, y, p, lane, sg, tg.x, row_base, active_rows);
  }
}

// ============================================================================
// NInfer-style fused row-exact gate + up + SwiGLU (linear_swiglu):
// Computes gate_proj(x) and up_proj(x) in a single pass sharing activation
// loads, applies exact BF16-rounded SiLU(gate) * up, and writes product
// directly. Eliminates 128 dispatches + barriers and all gate/up global I/O on
// 64-layer models while staying 100% bit-exact across M=1..128.
// ============================================================================
constexpr constant uint kSwigluTileM = 4;

template <uint MaxM>
inline void exact_mxfp4_swiglu_multirow(
    device const bfloat *input, device const uchar *g_codes,
    device const uchar *g_scales, device const uchar *u_codes,
    device const uchar *u_scales, device bfloat *output,
    constant QmvT1Params &params, uint lane, uint simdgroup, uint tg_x,
    uint row_base, uint active_rows) {
  constexpr uint simdgroups_per_threadgroup = 4;
  constexpr uint group_size = 32;
  const uint out_row = tg_x * simdgroups_per_threadgroup + simdgroup;
  if (out_row >= params.output_features) {
    return;
  }
  const ulong code_row_bytes = params.padded_input_features / 2;
  const ulong groups_per_row = params.padded_input_features / group_size;
  device const uchar *gr_codes = g_codes + ulong(out_row) * code_row_bytes;
  device const uchar *gr_scales = g_scales + ulong(out_row) * groups_per_row;
  device const uchar *ur_codes = u_codes + ulong(out_row) * code_row_bytes;
  device const uchar *ur_scales = u_scales + ulong(out_row) * groups_per_row;
  const uint logical_groups = params.input_features / group_size;

  device const bfloat *in_base = input + ulong(row_base) * params.input_features;
  const uint in_stride = params.input_features;

  float acc_g[MaxM];
  float acc_u[MaxM];
#pragma clang loop unroll(full)
  for (uint m = 0; m < MaxM; ++m) {
    acc_g[m] = 0.0f;
    acc_u[m] = 0.0f;
  }

  const uint sg_off = lane >> 2u;
  const uint sl = lane & 3u;
  const uint col_lane_off = sg_off * 32u + sl * 8u;
  uint group = 0;
  for (; group + 7u < logical_groups; group += 8u) {
    const uint pg =
        reinterpret_cast<device const uint *>(gr_codes + group * 16u)[lane];
    const float sg_s = decode_e8m0(gr_scales[group + sg_off]);
    const float gw0 = decode_e2m1(pg & 0x0fu) * sg_s;
    const float gw1 = decode_e2m1((pg >> 4u) & 0x0fu) * sg_s;
    const float gw2 = decode_e2m1((pg >> 8u) & 0x0fu) * sg_s;
    const float gw3 = decode_e2m1((pg >> 12u) & 0x0fu) * sg_s;
    const float gw4 = decode_e2m1((pg >> 16u) & 0x0fu) * sg_s;
    const float gw5 = decode_e2m1((pg >> 20u) & 0x0fu) * sg_s;
    const float gw6 = decode_e2m1((pg >> 24u) & 0x0fu) * sg_s;
    const float gw7 = decode_e2m1((pg >> 28u) & 0x0fu) * sg_s;

    const uint pu =
        reinterpret_cast<device const uint *>(ur_codes + group * 16u)[lane];
    const float su_s = decode_e8m0(ur_scales[group + sg_off]);
    const float uw0 = decode_e2m1(pu & 0x0fu) * su_s;
    const float uw1 = decode_e2m1((pu >> 4u) & 0x0fu) * su_s;
    const float uw2 = decode_e2m1((pu >> 8u) & 0x0fu) * su_s;
    const float uw3 = decode_e2m1((pu >> 12u) & 0x0fu) * su_s;
    const float uw4 = decode_e2m1((pu >> 16u) & 0x0fu) * su_s;
    const float uw5 = decode_e2m1((pu >> 20u) & 0x0fu) * su_s;
    const float uw6 = decode_e2m1((pu >> 24u) & 0x0fu) * su_s;
    const float uw7 = decode_e2m1((pu >> 28u) & 0x0fu) * su_s;

    const uint col_base = group * group_size + col_lane_off;
    if (active_rows == MaxM) {
#pragma clang loop unroll(full)
      for (uint m = 0; m < MaxM; ++m) {
        device const bfloat4 *xv = reinterpret_cast<device const bfloat4 *>(
            in_base + ulong(m) * in_stride + col_base);
        const float4 a0 = float4(xv[0]);
        const float4 a1 = float4(xv[1]);
        acc_g[m] = fma(a0.x, gw0, acc_g[m]);
        acc_g[m] = fma(a0.y, gw1, acc_g[m]);
        acc_g[m] = fma(a0.z, gw2, acc_g[m]);
        acc_g[m] = fma(a0.w, gw3, acc_g[m]);
        acc_g[m] = fma(a1.x, gw4, acc_g[m]);
        acc_g[m] = fma(a1.y, gw5, acc_g[m]);
        acc_g[m] = fma(a1.z, gw6, acc_g[m]);
        acc_g[m] = fma(a1.w, gw7, acc_g[m]);
        acc_u[m] = fma(a0.x, uw0, acc_u[m]);
        acc_u[m] = fma(a0.y, uw1, acc_u[m]);
        acc_u[m] = fma(a0.z, uw2, acc_u[m]);
        acc_u[m] = fma(a0.w, uw3, acc_u[m]);
        acc_u[m] = fma(a1.x, uw4, acc_u[m]);
        acc_u[m] = fma(a1.y, uw5, acc_u[m]);
        acc_u[m] = fma(a1.z, uw6, acc_u[m]);
        acc_u[m] = fma(a1.w, uw7, acc_u[m]);
      }
    } else {
#pragma clang loop unroll(full)
      for (uint m = 0; m < MaxM; ++m) {
        const uint rm = m < active_rows ? m : 0u;
        device const bfloat4 *xv = reinterpret_cast<device const bfloat4 *>(
            in_base + ulong(rm) * in_stride + col_base);
        const float4 a0 = float4(xv[0]);
        const float4 a1 = float4(xv[1]);
        acc_g[m] = fma(a0.x, gw0, acc_g[m]);
        acc_g[m] = fma(a0.y, gw1, acc_g[m]);
        acc_g[m] = fma(a0.z, gw2, acc_g[m]);
        acc_g[m] = fma(a0.w, gw3, acc_g[m]);
        acc_g[m] = fma(a1.x, gw4, acc_g[m]);
        acc_g[m] = fma(a1.y, gw5, acc_g[m]);
        acc_g[m] = fma(a1.z, gw6, acc_g[m]);
        acc_g[m] = fma(a1.w, gw7, acc_g[m]);
        acc_u[m] = fma(a0.x, uw0, acc_u[m]);
        acc_u[m] = fma(a0.y, uw1, acc_u[m]);
        acc_u[m] = fma(a0.z, uw2, acc_u[m]);
        acc_u[m] = fma(a0.w, uw3, acc_u[m]);
        acc_u[m] = fma(a1.x, uw4, acc_u[m]);
        acc_u[m] = fma(a1.y, uw5, acc_u[m]);
        acc_u[m] = fma(a1.z, uw6, acc_u[m]);
        acc_u[m] = fma(a1.w, uw7, acc_u[m]);
      }
    }
  }
  const uint shift = (lane & 1u) * 4u;
  const uint byte_in_group = lane >> 1u;
  for (; group < logical_groups; ++group) {
    const uint column = group * group_size + lane;
    const uint bg = group * 16u + byte_in_group;
    const float gw = decode_e2m1((uint(gr_codes[bg]) >> shift) & 0x0fu) *
                     decode_e8m0(gr_scales[group]);
    const float uw = decode_e2m1((uint(ur_codes[bg]) >> shift) & 0x0fu) *
                     decode_e8m0(ur_scales[group]);
#pragma clang loop unroll(full)
    for (uint m = 0; m < MaxM; ++m) {
      const uint rm = m < active_rows ? m : 0u;
      const float xval = float(in_base[ulong(rm) * in_stride + column]);
      acc_g[m] = fma(xval, gw, acc_g[m]);
      acc_u[m] = fma(xval, uw, acc_u[m]);
    }
  }

  float rg = 0.0f, ru = 0.0f;
  if constexpr (MaxM == 1) {
    rg = simd_reduce1(acc_g[0]);
    ru = simd_reduce1(acc_u[0]);
  } else if constexpr (MaxM == 2) {
    rg = simd_reduce2_at_lane(acc_g[0], acc_g[1], lane);
    ru = simd_reduce2_at_lane(acc_u[0], acc_u[1], lane);
  } else {
    rg = simd_reduce4_at_lane(acc_g[0], acc_g[1], acc_g[2], acc_g[3], lane);
    ru = simd_reduce4_at_lane(acc_u[0], acc_u[1], acc_u[2], acc_u[3], lane);
  }

  if (lane < active_rows) {
    const float gv = float(bfloat(rg));
    const float uv = float(bfloat(ru));
    output[ulong(row_base + lane) * params.output_features + out_row] =
        bfloat((gv / (1.0f + exp(-gv))) * uv);
  }
}

template <uint Codebook, uint MaxM>
inline void exact_mivfp4_swiglu_multirow(
    device const bfloat *input,
    device const uchar *g_codes,
    device const uint *g_ms,
    device const uchar *u_codes,
    device const uint *u_ms,
    device bfloat *output,
    constant QmvT1Params &params,
    uint lane,
    uint simdgroup,
    uint tg_x,
    uint row_base,
    uint active_rows) {
  constexpr uint simdgroups_per_threadgroup = 4u;
  const uint out_row = tg_x * simdgroups_per_threadgroup + simdgroup;
  if (out_row >= params.output_features) {
    return;
  }
  const uint in_stride = params.input_features;
  const uint row_groups = params.padded_input_features / 64u;
  device const uchar *gr_codes =
      g_codes + ulong(out_row) * ulong(params.padded_input_features >> 1u);
  device const uint *gr_ms = g_ms + ulong(out_row) * ulong(row_groups);
  device const uchar *ur_codes =
      u_codes + ulong(out_row) * ulong(params.padded_input_features >> 1u);
  device const uint *ur_ms = u_ms + ulong(out_row) * ulong(row_groups);
  device const bfloat *in_base = input + ulong(row_base) * in_stride;

  float acc_g[MaxM];
  float acc_u[MaxM];
#pragma clang loop unroll(full)
  for (uint m = 0u; m < MaxM; ++m) {
    acc_g[m] = 0.0f;
    acc_u[m] = 0.0f;
  }

  const uint s_lane = lane >> 3u;
  for (uint g = 0u; g < row_groups; ++g) {
    const uint col0 = g * 64u + lane * 2u;
    const uint col1 = col0 + 1u;
    const uchar gpk = gr_codes[g * 32u + lane];
    const uchar upk = ur_codes[g * 32u + lane];
    const uint gms_u = gr_ms[g];
    const uint ums_u = ur_ms[g];
    const float gsc = omlx_m5_mivfp4_super_scale_f32(gms_u);
    const float usc = omlx_m5_mivfp4_super_scale_f32(ums_u);
    const int8_t gu_s = omlx_m5_mivfp4_sub_scale_i8(gms_u, s_lane);
    const int8_t uu_s = omlx_m5_mivfp4_sub_scale_i8(ums_u, s_lane);
    const float gw0 = omlx_m5_mivfp4_dequant_f32<Codebook>(uint(gpk), gsc, gu_s);
    const float gw1 = omlx_m5_mivfp4_dequant_f32<Codebook>(uint(gpk) >> 4u, gsc, gu_s);
    const float uw0 = omlx_m5_mivfp4_dequant_f32<Codebook>(uint(upk), usc, uu_s);
    const float uw1 = omlx_m5_mivfp4_dequant_f32<Codebook>(uint(upk) >> 4u, usc, uu_s);
#pragma clang loop unroll(full)
    for (uint m = 0u; m < MaxM; ++m) {
      const uint rm = (m < active_rows) ? m : 0u;
      const float x0 = (col0 < in_stride) ? float(in_base[ulong(rm) * in_stride + col0]) : 0.0f;
      const float x1 = (col1 < in_stride) ? float(in_base[ulong(rm) * in_stride + col1]) : 0.0f;
      acc_g[m] = fma(x0, gw0, acc_g[m]);
      acc_g[m] = fma(x1, gw1, acc_g[m]);
      acc_u[m] = fma(x0, uw0, acc_u[m]);
      acc_u[m] = fma(x1, uw1, acc_u[m]);
    }
  }

  float rg = 0.0f, ru = 0.0f;
  if constexpr (MaxM == 1u) {
    rg = simd_reduce1(acc_g[0]);
    ru = simd_reduce1(acc_u[0]);
  } else if constexpr (MaxM == 2u) {
    rg = simd_reduce2_at_lane(acc_g[0], acc_g[1], lane);
    ru = simd_reduce2_at_lane(acc_u[0], acc_u[1], lane);
  } else {
    rg = simd_reduce4_at_lane(acc_g[0], acc_g[1], acc_g[2], acc_g[3], lane);
    ru = simd_reduce4_at_lane(acc_u[0], acc_u[1], acc_u[2], acc_u[3], lane);
  }

  if (lane < active_rows) {
    const float gv = float(bfloat(rg));
    const float uv = float(bfloat(ru));
    output[ulong(row_base + lane) * params.output_features + out_row] =
        bfloat((gv / (1.0f + exp(-gv))) * uv);
  }
}

#define OMLX_M5_DEF_ROW_EXACT_MIVFP4_SWIGLU(NAME, CB)                          \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uint *g_ms [[buffer(2)]],                                   \
      device const uchar *u_codes [[buffer(3)]],                               \
      device const uint *u_ms [[buffer(4)]],                                   \
      device bfloat *y [[buffer(5)]],                                          \
      constant QmvT1Params &p [[buffer(6)]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    if ((tg.y % kSwigluTileM) != 0u || tg.y >= p.reserved) {                   \
      return;                                                                  \
    }                                                                          \
    const uint row_base = tg.y;                                                \
    const uint active_rows = min(kSwigluTileM, p.reserved - row_base);         \
    if (active_rows == 1u) {                                                   \
      exact_mivfp4_swiglu_multirow<CB, 1u>(x, g_codes, g_ms, u_codes, u_ms, y, p, lane, sg, tg.x, row_base, 1u); \
    } else if (active_rows <= 2u) {                                            \
      exact_mivfp4_swiglu_multirow<CB, 2u>(x, g_codes, g_ms, u_codes, u_ms, y, p, lane, sg, tg.x, row_base, active_rows); \
    } else {                                                                   \
      exact_mivfp4_swiglu_multirow<CB, 4u>(x, g_codes, g_ms, u_codes, u_ms, y, p, lane, sg, tg.x, row_base, active_rows); \
    }                                                                          \
  }

OMLX_M5_DEF_ROW_EXACT_MIVFP4_SWIGLU(omlx_m5_row_exact_mivfp4_e2m1_swiglu, 0u)
OMLX_M5_DEF_ROW_EXACT_MIVFP4_SWIGLU(omlx_m5_row_exact_mivfp4_gauss_swiglu, 1u)

kernel void omlx_m5_row_exact_mxfp4_swiglu(
    device const bfloat *x [[buffer(0)]],
    device const uchar *g_code [[buffer(1)]],
    device const uchar *g_scale [[buffer(2)]],
    device const uchar *u_code [[buffer(3)]],
    device const uchar *u_scale [[buffer(4)]],
    device bfloat *y [[buffer(5)]],
    constant QmvT1Params &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if ((tg.y % kSwigluTileM) != 0 || tg.y >= p.reserved) {
    return;
  }
  const uint row_base = tg.y;
  const uint active_rows = min(kSwigluTileM, p.reserved - row_base);
  if (active_rows == 1) {
    exact_mxfp4_swiglu_multirow<1>(x, g_code, g_scale, u_code, u_scale, y, p,
                                   lane, sg, tg.x, row_base, 1u);
  } else if (active_rows <= 2) {
    exact_mxfp4_swiglu_multirow<2>(x, g_code, g_scale, u_code, u_scale, y, p,
                                   lane, sg, tg.x, row_base, active_rows);
  } else {
    exact_mxfp4_swiglu_multirow<4>(x, g_code, g_scale, u_code, u_scale, y, p,
                                   lane, sg, tg.x, row_base, active_rows);
  }
}

template <uint Bits, uint GroupSize, uint MaxM>
inline void exact_affine_swiglu_multirow(
    device const bfloat *input, device const uchar *g_base,
    device const uchar *g_high, device const bfloat *g_scales,
    device const bfloat *g_biases, device const uchar *u_base,
    device const uchar *u_high, device const bfloat *u_scales,
    device const bfloat *u_biases, device const float *group_sums,
    device bfloat *output, constant QmvT1Params &params, uint lane,
    uint simdgroup, uint tg_x, uint row_base, uint active_rows) {
  constexpr uint simdgroups_per_threadgroup = 4;
  const uint out_row = tg_x * simdgroups_per_threadgroup + simdgroup;
  if (out_row >= params.output_features) {
    return;
  }
  const ulong base_row_bytes = Bits == 8 ? params.padded_input_features
                                         : params.padded_input_features / 2;
  const ulong high_row_bytes =
      Bits == 5 ? params.padded_input_features / 8
                : (Bits == 6 ? params.padded_input_features / 4 : 0);
  const ulong groups_per_row = params.padded_input_features / GroupSize;
  device const uchar *gb = g_base + ulong(out_row) * base_row_bytes;
  device const uchar *gh = g_high + ulong(out_row) * high_row_bytes;
  device const bfloat *gs = g_scales + ulong(out_row) * groups_per_row;
  device const bfloat *gbi = g_biases + ulong(out_row) * groups_per_row;
  device const uchar *ub = u_base + ulong(out_row) * base_row_bytes;
  device const uchar *uh = u_high + ulong(out_row) * high_row_bytes;
  device const bfloat *us = u_scales + ulong(out_row) * groups_per_row;
  device const bfloat *ubi = u_biases + ulong(out_row) * groups_per_row;
  const uint logical_groups = params.input_features / GroupSize;

  device const bfloat *in_base = input + ulong(row_base) * params.input_features;
  const uint in_stride = params.input_features;
  device const float *lane_sums =
      lane < active_rows
          ? (group_sums + ulong(row_base + lane) * logical_groups)
          : nullptr;

  float dot_g[MaxM];
  float dot_u[MaxM];
#pragma clang loop unroll(full)
  for (uint m = 0; m < MaxM; ++m) {
    dot_g[m] = 0.0f;
    dot_u[m] = 0.0f;
  }
  float bias_g = 0.0f, bias_u = 0.0f;

  for (uint group = 0; group < logical_groups; ++group) {
    const uint begin = group * GroupSize;
    const float sg_v = float(gs[group]);
    const float su_v = float(us[group]);
    if constexpr (GroupSize == 64) {
      float gw0, gw1, uw0, uw1;
      if constexpr (Bits == 8) {
        const uchar2 b0 = reinterpret_cast<device const uchar2 *>(gb + ulong(group) * 64u)[lane];
        const uchar2 b1 = reinterpret_cast<device const uchar2 *>(ub + ulong(group) * 64u)[lane];
        gw0 = sg_v * float(b0.x); gw1 = sg_v * float(b0.y);
        uw0 = su_v * float(b1.x); uw1 = su_v * float(b1.y);
      } else {
        const uint b0 = uint(gb[ulong(group) * 32u + lane]);
        const uint b1 = uint(ub[ulong(group) * 32u + lane]);
        uint gq0 = b0 & 0x0fu, gq1 = b0 >> 4u;
        uint uq0 = b1 & 0x0fu, uq1 = b1 >> 4u;
        if constexpr (Bits == 5) {
          const uint h0 = uint(gh[ulong(group) * 8u + (lane >> 2u)]) >> ((lane & 3u) * 2u);
          const uint h1 = uint(uh[ulong(group) * 8u + (lane >> 2u)]) >> ((lane & 3u) * 2u);
          gq0 |= (h0 & 1u) << 4u; gq1 |= ((h0 >> 1u) & 1u) << 4u;
          uq0 |= (h1 & 1u) << 4u; uq1 |= ((h1 >> 1u) & 1u) << 4u;
        } else if constexpr (Bits == 6) {
          const uint h0 = uint(gh[ulong(group) * 16u + (lane >> 1u)]) >> ((lane & 1u) * 4u);
          const uint h1 = uint(uh[ulong(group) * 16u + (lane >> 1u)]) >> ((lane & 1u) * 4u);
          gq0 |= (h0 & 3u) << 4u; gq1 |= ((h0 >> 2u) & 3u) << 4u;
          uq0 |= (h1 & 3u) << 4u; uq1 |= ((h1 >> 2u) & 3u) << 4u;
        }
        gw0 = sg_v * float(gq0); gw1 = sg_v * float(gq1);
        uw0 = su_v * float(uq0); uw1 = su_v * float(uq1);
      }
      const uint col_base = begin + lane * 2u;
#pragma clang loop unroll(full)
      for (uint m = 0; m < MaxM; ++m) {
        const uint rm = (active_rows == MaxM || m < active_rows) ? m : 0u;
        const bfloat2 xv = reinterpret_cast<device const bfloat2 *>(
            in_base + ulong(rm) * in_stride + col_base)[0];
        const float x0 = float(xv.x), x1 = float(xv.y);
        dot_g[m] = fma(x0, gw0, dot_g[m]);
        dot_g[m] = fma(x1, gw1, dot_g[m]);
        dot_u[m] = fma(x0, uw0, dot_u[m]);
        dot_u[m] = fma(x1, uw1, dot_u[m]);
      }
    } else {
      float gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
      if constexpr (Bits == 8) {
        const uchar4 b0 = reinterpret_cast<device const uchar4 *>(gb + ulong(group) * 128u)[lane];
        const uchar4 b1 = reinterpret_cast<device const uchar4 *>(ub + ulong(group) * 128u)[lane];
        gw0 = sg_v * float(b0.x); gw1 = sg_v * float(b0.y); gw2 = sg_v * float(b0.z); gw3 = sg_v * float(b0.w);
        uw0 = su_v * float(b1.x); uw1 = su_v * float(b1.y); uw2 = su_v * float(b1.z); uw3 = su_v * float(b1.w);
      } else {
        const uint b0 = uint(reinterpret_cast<device const ushort *>(gb + ulong(group) * 64u)[lane]);
        const uint b1 = uint(reinterpret_cast<device const ushort *>(ub + ulong(group) * 64u)[lane]);
        uint gq0 = b0 & 15u, gq1 = (b0 >> 4u) & 15u, gq2 = (b0 >> 8u) & 15u, gq3 = (b0 >> 12u) & 15u;
        uint uq0 = b1 & 15u, uq1 = (b1 >> 4u) & 15u, uq2 = (b1 >> 8u) & 15u, uq3 = (b1 >> 12u) & 15u;
        if constexpr (Bits == 5) {
          const uint h0 = uint(gh[ulong(group) * 16u + (lane >> 1u)]) >> ((lane & 1u) * 4u);
          const uint h1 = uint(uh[ulong(group) * 16u + (lane >> 1u)]) >> ((lane & 1u) * 4u);
          gq0 |= (h0 & 1u) << 4u; gq1 |= ((h0 >> 1u) & 1u) << 4u; gq2 |= ((h0 >> 2u) & 1u) << 4u; gq3 |= ((h0 >> 3u) & 1u) << 4u;
          uq0 |= (h1 & 1u) << 4u; uq1 |= ((h1 >> 1u) & 1u) << 4u; uq2 |= ((h1 >> 2u) & 1u) << 4u; uq3 |= ((h1 >> 3u) & 1u) << 4u;
        } else if constexpr (Bits == 6) {
          const uint h0 = uint(gh[ulong(group) * 32u + lane]);
          const uint h1 = uint(uh[ulong(group) * 32u + lane]);
          gq0 |= (h0 & 3u) << 4u; gq1 |= ((h0 >> 2u) & 3u) << 4u; gq2 |= ((h0 >> 4u) & 3u) << 4u; gq3 |= ((h0 >> 6u) & 3u) << 4u;
          uq0 |= (h1 & 3u) << 4u; uq1 |= ((h1 >> 2u) & 3u) << 4u; uq2 |= ((h1 >> 4u) & 3u) << 4u; uq3 |= ((h1 >> 6u) & 3u) << 4u;
        }
        gw0 = sg_v * float(gq0); gw1 = sg_v * float(gq1); gw2 = sg_v * float(gq2); gw3 = sg_v * float(gq3);
        uw0 = su_v * float(uq0); uw1 = su_v * float(uq1); uw2 = su_v * float(uq2); uw3 = su_v * float(uq3);
      }
      const uint col_base = begin + lane * 4u;
#pragma clang loop unroll(full)
      for (uint m = 0; m < MaxM; ++m) {
        const uint rm = (active_rows == MaxM || m < active_rows) ? m : 0u;
        const float4 xv = float4(reinterpret_cast<device const bfloat4 *>(
            in_base + ulong(rm) * in_stride + col_base)[0]);
        dot_g[m] = fma(xv.x, gw0, dot_g[m]); dot_g[m] = fma(xv.y, gw1, dot_g[m]);
        dot_g[m] = fma(xv.z, gw2, dot_g[m]); dot_g[m] = fma(xv.w, gw3, dot_g[m]);
        dot_u[m] = fma(xv.x, uw0, dot_u[m]); dot_u[m] = fma(xv.y, uw1, dot_u[m]);
        dot_u[m] = fma(xv.z, uw2, dot_u[m]); dot_u[m] = fma(xv.w, uw3, dot_u[m]);
      }
    }
    if (lane < active_rows) {
      const float ls = lane_sums[group];
      bias_g = fma(float(gbi[group]), ls, bias_g);
      bias_u = fma(float(ubi[group]), ls, bias_u);
    }
  }

  float rg = 0.0f, ru = 0.0f;
  if constexpr (MaxM == 1) {
    rg = simd_reduce1(dot_g[0]);
    ru = simd_reduce1(dot_u[0]);
  } else if constexpr (MaxM == 2) {
    rg = simd_reduce2_at_lane(dot_g[0], dot_g[1], lane);
    ru = simd_reduce2_at_lane(dot_u[0], dot_u[1], lane);
  } else {
    rg = simd_reduce4_at_lane(dot_g[0], dot_g[1], dot_g[2], dot_g[3], lane);
    ru = simd_reduce4_at_lane(dot_u[0], dot_u[1], dot_u[2], dot_u[3], lane);
  }
  if (lane < active_rows) {
    const float gv = float(bfloat(rg + bias_g));
    const float uv = float(bfloat(ru + bias_u));
    output[ulong(row_base + lane) * params.output_features + out_row] =
        bfloat((gv / (1.0f + exp(-gv))) * uv);
  }
}

#define EXACT_AFFINE_SWIGLU(bits, gs)                                          \
kernel void omlx_m5_row_exact_q##bits##_g##gs##_swiglu(                        \
    device const bfloat *x [[buffer(0)]],                                      \
    device const uchar *g_base [[buffer(1)]],                                  \
    device const uchar *g_high [[buffer(2)]],                                  \
    device const bfloat *g_scale [[buffer(3)]],                                \
    device const bfloat *g_bias [[buffer(4)]],                                 \
    device const uchar *u_base [[buffer(5)]],                                  \
    device const uchar *u_high [[buffer(6)]],                                  \
    device const bfloat *u_scale [[buffer(7)]],                                \
    device const bfloat *u_bias [[buffer(8)]],                                 \
    device const float *sums [[buffer(9)]],                                    \
    device bfloat *y [[buffer(10)]], constant QmvT1Params &p [[buffer(11)]],   \
    uint lane [[thread_index_in_simdgroup]],                                   \
    uint sg [[simdgroup_index_in_threadgroup]],                                \
    uint3 tg [[threadgroup_position_in_grid]]) {                               \
  if ((tg.y % kSwigluTileM) != 0 || tg.y >= p.reserved) {                      \
    return;                                                                    \
  }                                                                            \
  const uint row_base = tg.y;                                                  \
  const uint active_rows = min(kSwigluTileM, p.reserved - row_base);           \
  if (active_rows == 1) {                                                      \
    exact_affine_swiglu_multirow<bits, gs, 1>(                                 \
        x, g_base, g_high, g_scale, g_bias, u_base, u_high, u_scale, u_bias,   \
        sums, y, p, lane, sg, tg.x, row_base, 1u);                             \
  } else if (active_rows <= 2) {                                               \
    exact_affine_swiglu_multirow<bits, gs, 2>(                                 \
        x, g_base, g_high, g_scale, g_bias, u_base, u_high, u_scale, u_bias,   \
        sums, y, p, lane, sg, tg.x, row_base, active_rows);                    \
  } else {                                                                     \
    exact_affine_swiglu_multirow<bits, gs, 4>(                                 \
        x, g_base, g_high, g_scale, g_bias, u_base, u_high, u_scale, u_bias,   \
        sums, y, p, lane, sg, tg.x, row_base, active_rows);                    \
  }                                                                            \
}
EXACT_AFFINE_SWIGLU(4, 64)
EXACT_AFFINE_SWIGLU(4, 128)
EXACT_AFFINE_SWIGLU(5, 64)
EXACT_AFFINE_SWIGLU(5, 128)
EXACT_AFFINE_SWIGLU(6, 64)
EXACT_AFFINE_SWIGLU(6, 128)
EXACT_AFFINE_SWIGLU(8, 64)
EXACT_AFFINE_SWIGLU(8, 128)

// ============================================================================
// Step 4 (M4b): Direct T=1 Coalesced SIMD32 QMV over Pre-Tiled NAX Layouts
// (`mx_nax_tiled_bk128_v1` and `oq_nax_tiled_g64_v1`)
// Active ONLY under OMLX_M5_T_DOMAIN_DISPATCH=1 when speculative is off:
// - 4 simdgroups x 4 rows/SG = 16 output rows/TG (= 1 full BN=16 NAX tile)
// - 64B/32B contiguous warp weight reads, BF16 `x` reused 4x-12x in registers
// - Zero `bf16_to_f16_rowscale` or `group_sum` launch overhead, zero dual RAM!
// ============================================================================

struct PretiledQmvMxfp4Params {
  uint n0;
  uint n1;
  uint n2;
  uint k;
};

struct PretiledQmvConcat4Mxfp4Params {
  uint n0;
  uint n1;
  uint n2;
  uint n3;
  uint k;
};

struct PretiledQmvAffineParams {
  uint n0;
  uint n1;
  uint n2;
  uint k;
  uint bits;
};

struct PretiledQmvConcat4AffineParams {
  uint n0;
  uint n1;
  uint n2;
  uint n3;
  uint k;
  uint bits;
};

// Zero-uitofp IEEE-754 bit-cast FP4 E2M1 -> FP16 decoder (compiled under Metal 27.0).
inline half pretiled_fp4_to_h16(uint nib) {
  const float f = float(as_type<half>(ushort((nib & 7u) << 9u))) * 16384.0f;
  return half((nib & 8u) != 0u ? -f : f);
}

template <uint ROWS_SG, uint BN>
__attribute__((always_inline)) inline void pretiled_mxfp4_t1_tile_fma(
    device const uchar *nax_data,
    device const uchar *nax_scale,
    ulong idx,
    uint rn0,
    uint k_l,
    uint sub32,
    half4 h0,
    half4 h1,
    thread float (&acc)[ROWS_SG]) {
  constexpr ulong tile_code_bytes = ulong(BN) * 64ul;
  constexpr ulong tile_scale_bytes = ulong(BN) * 4ul;
  device const uchar *d_tile = nax_data + idx * tile_code_bytes;
  device const uchar *s_tile = nax_scale + idx * tile_scale_bytes;
#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    const uint rn = rn0 + r;
    const uint w = reinterpret_cast<device const uint *>(
        d_tile + ulong(rn) * 64ul)[k_l];
    const float sc = decode_e8m0(s_tile[ulong(rn) * 4ul + sub32]);
    const half d0 =
        h0.x * pretiled_fp4_to_h16(w) +
        h0.y * pretiled_fp4_to_h16(w >> 4u) +
        h0.z * pretiled_fp4_to_h16(w >> 8u) +
        h0.w * pretiled_fp4_to_h16(w >> 12u);
    const half d1 =
        h1.x * pretiled_fp4_to_h16(w >> 16u) +
        h1.y * pretiled_fp4_to_h16(w >> 20u) +
        h1.z * pretiled_fp4_to_h16(w >> 24u) +
        h1.w * pretiled_fp4_to_h16(w >> 28u);
    acc[r] = fma(float(d0) + float(d1), sc, acc[r]);
  }
}

// Exact lock-free 64-bit fixed-point atomic sum for rms_sq_buf (scale = 2^24 = 16777216.0f):
// Bitwise associative & 100% deterministic across arbitrary GPU TG scheduling order.
__attribute__((always_inline)) inline void omlx_m5_rms_sq_atomic_add(
    device atomic_uint *rms_sq_buf, uint slot, float sq) {
  const float clamped = min(max(sq, 0.0f), 1.0e11f);
  const ulong q = static_cast<ulong>(clamped * 16777216.0f + 0.5f);
  const uint lo = uint(q & 0xFFFFFFFFul);
  const uint hi = uint(q >> 32u);
  const uint prev = atomic_fetch_add_explicit(
      &rms_sq_buf[slot * 2u], lo, memory_order_relaxed);
  const uint carry = (prev > (0xFFFFFFFFu - lo)) ? 1u : 0u;
  if ((hi + carry) != 0u) {
    atomic_fetch_add_explicit(
        &rms_sq_buf[slot * 2u + 1u], hi + carry, memory_order_relaxed);
  }
}

__attribute__((always_inline)) inline float omlx_m5_rms_sq_load(
    device const uint *rms_sq_buf, uint slot) {
  const uint lo = rms_sq_buf[slot * 2u];
  const uint hi = rms_sq_buf[slot * 2u + 1u];
  return fma(float(hi), 256.0f, float(lo) * 5.9604644775390625e-8f);
}

template <uint ROWS_SG, uint BN, bool PROLOGUE_NORM = false, bool EPILOGUE_ADD_SQ = false, bool ALLOW_FWHT = false>
inline void pretiled_qmv_mxfp4_kl32_impl(
    device const bfloat *x,
    device const uchar *nax_data,
    device const uchar *nax_scale,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane,
    device const bfloat *rms_w = nullptr,
    float inv_rms = 1.0f,
    float w_off = 0.0f,
    device atomic_uint *rms_sq_buf = nullptr,
    uint sq_slot = 0u) {
  static_assert(BN == 16u || BN == 32u, "BN must be 16 or 32");
  const uint row_sg = (tg_local * 2u + sg) * ROWS_SG;
  if (row_sg >= n) {
    return;
  }
  const uint k_eff = k & 0x1FFFFFFFu;
  const uint k_blocks = k_eff / 128u;
  const uint tile_n = row_sg / BN;
  const uint rn0 = row_sg % BN;

  const uint b_sub = lane >> 4u; // 0..1 (2 blocks of 128 = 256 K-elems/iter)
  const uint k_l = lane & 15u;   // 0..15 (8 nibbles = 1 uint per lane)
  const uint sub32 = k_l >> 2u;  // 0..3

  float acc[ROWS_SG];
#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    acc[r] = 0.0f;
  }

  const float4 off4 = float4(w_off);
  const ulong tile_base = ulong(tile_n) * k_blocks;
  if constexpr (ALLOW_FWHT) {
    const bool do_fwht = (k & 0x80000000u) != 0u;
    for (uint blk = 0u; blk < k_blocks; blk += 2u) {
      const uint cur_blk = blk + b_sub;
      float4 f0 = float4(0.0f);
      float4 f1 = float4(0.0f);
      if (cur_blk < k_blocks) {
        const ulong x_off = ulong(cur_blk) * 128ul + ulong(k_l) * 8ul;
        device const bfloat4 *xb = reinterpret_cast<device const bfloat4 *>(x + x_off);
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb = reinterpret_cast<device const bfloat4 *>(rms_w + x_off);
          f0 = float4(bfloat4(float4(xb[0]) * inv_rms * (float4(wb[0]) + off4)));
          f1 = float4(bfloat4(float4(xb[1]) * inv_rms * (float4(wb[1]) + off4)));
        } else {
          (void)rms_w; (void)inv_rms; (void)off4;
          f0 = float4(xb[0]);
          f1 = float4(xb[1]);
        }
      }
      if (do_fwht) {
        omlx_m5_fwht64_sub8(f0, f1, lane);
      }
      if (cur_blk < k_blocks) {
        pretiled_mxfp4_t1_tile_fma<ROWS_SG, BN>(
            nax_data, nax_scale, tile_base + cur_blk, rn0, k_l, sub32,
            half4(f0), half4(f1), acc);
      }
    }
  } else {
    for (uint blk = 0u; blk < k_blocks; blk += 2u) {
      const uint cur_blk = blk + b_sub;
      if (cur_blk < k_blocks) {
        const ulong x_off = ulong(cur_blk) * 128ul + ulong(k_l) * 8ul;
        device const bfloat4 *xb = reinterpret_cast<device const bfloat4 *>(x + x_off);
        half4 h0, h1;
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb = reinterpret_cast<device const bfloat4 *>(rms_w + x_off);
          h0 = half4(float4(bfloat4(float4(xb[0]) * inv_rms * (float4(wb[0]) + off4))));
          h1 = half4(float4(bfloat4(float4(xb[1]) * inv_rms * (float4(wb[1]) + off4))));
        } else {
          (void)rms_w; (void)inv_rms; (void)off4;
          h0 = half4(float4(xb[0]));
          h1 = half4(float4(xb[1]));
        }
        pretiled_mxfp4_t1_tile_fma<ROWS_SG, BN>(
            nax_data, nax_scale, tile_base + cur_blk, rn0, k_l, sub32,
            h0, h1, acc);
      }
    }
  }

  if constexpr (EPILOGUE_ADD_SQ) {
    float sg_sq = 0.0f;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < ROWS_SG; ++r) {
      const float v = simd_sum(acc[r]);
      if (lane == 0u && (row_sg + r) < n) {
        const bfloat h_new = bfloat(float(y[row_sg + r]) + float(bfloat(v)));
        y[row_sg + r] = h_new;
        const float hf = float(h_new);
        sg_sq = fma(hf, hf, sg_sq);
      }
    }
    if (lane == 0u) {
      omlx_m5_rms_sq_atomic_add(rms_sq_buf, sq_slot, sg_sq);
    }
  } else {
    (void)rms_sq_buf; (void)sq_slot;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < ROWS_SG; ++r) {
      const float v = simd_sum(acc[r]);
      if (lane == 0u && (row_sg + r) < n) {
        y[row_sg + r] = bfloat(v);
      }
    }
  }
}

template <uint ROWS_SG>
inline void pretiled_qmv_mxfp4_kl32_dispatch(
    device const bfloat *x,
    device const uchar *nax_data,
    device const uchar *nax_scale,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane) {
  if (n >= 65536u) {
    pretiled_qmv_mxfp4_kl32_impl<ROWS_SG, 32u>(
        x, nax_data, nax_scale, y, n, k, tg_local, sg, lane);
  } else {
    pretiled_qmv_mxfp4_kl32_impl<ROWS_SG, 16u>(
        x, nax_data, nax_scale, y, n, k, tg_local, sg, lane);
  }
}

template <uint ROWS_SG, uint BN>
__attribute__((always_inline)) inline void pretiled_mxfp4_swiglu_t1_tile_fma(
    device const uchar *g_data,
    device const uchar *g_scale,
    device const uchar *u_data,
    device const uchar *u_scale,
    ulong idx,
    uint rn0,
    uint k_l,
    uint sub32,
    half4 h0,
    half4 h1,
    thread float (&acc_g)[ROWS_SG],
    thread float (&acc_u)[ROWS_SG]) {
  constexpr ulong tile_code_bytes = ulong(BN) * 64ul;
  constexpr ulong tile_scale_bytes = ulong(BN) * 4ul;
  device const uchar *gd_tile = g_data + idx * tile_code_bytes;
  device const uchar *gs_tile = g_scale + idx * tile_scale_bytes;
  device const uchar *ud_tile = u_data + idx * tile_code_bytes;
  device const uchar *us_tile = u_scale + idx * tile_scale_bytes;
#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    const uint rn = rn0 + r;
    const uint gw = reinterpret_cast<device const uint *>(
        gd_tile + ulong(rn) * 64ul)[k_l];
    const uint uw = reinterpret_cast<device const uint *>(
        ud_tile + ulong(rn) * 64ul)[k_l];
    const float gsc = decode_e8m0(gs_tile[ulong(rn) * 4ul + sub32]);
    const float usc = decode_e8m0(us_tile[ulong(rn) * 4ul + sub32]);
    const half dg0 =
        h0.x * pretiled_fp4_to_h16(gw) +
        h0.y * pretiled_fp4_to_h16(gw >> 4u) +
        h0.z * pretiled_fp4_to_h16(gw >> 8u) +
        h0.w * pretiled_fp4_to_h16(gw >> 12u);
    const half dg1 =
        h1.x * pretiled_fp4_to_h16(gw >> 16u) +
        h1.y * pretiled_fp4_to_h16(gw >> 20u) +
        h1.z * pretiled_fp4_to_h16(gw >> 24u) +
        h1.w * pretiled_fp4_to_h16(gw >> 28u);
    const half du0 =
        h0.x * pretiled_fp4_to_h16(uw) +
        h0.y * pretiled_fp4_to_h16(uw >> 4u) +
        h0.z * pretiled_fp4_to_h16(uw >> 8u) +
        h0.w * pretiled_fp4_to_h16(uw >> 12u);
    const half du1 =
        h1.x * pretiled_fp4_to_h16(uw >> 16u) +
        h1.y * pretiled_fp4_to_h16(uw >> 20u) +
        h1.z * pretiled_fp4_to_h16(uw >> 24u) +
        h1.w * pretiled_fp4_to_h16(uw >> 28u);

    acc_g[r] = fma(float(dg0) + float(dg1), gsc, acc_g[r]);
    acc_u[r] = fma(float(du0) + float(du1), usc, acc_u[r]);
  }
}

template <uint ROWS_SG, uint BN, bool PROLOGUE_NORM = false, bool ALLOW_FWHT = false>
inline void pretiled_qmv_mxfp4_swiglu_kl32_impl(
    device const bfloat *x,
    device const uchar *g_data,
    device const uchar *g_scale,
    device const uchar *u_data,
    device const uchar *u_scale,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane,
    device const bfloat *rms_w = nullptr,
    float inv_rms = 1.0f,
    float w_off = 0.0f) {
  static_assert(BN == 16u || BN == 32u, "BN must be 16 or 32");
  const uint row_sg = (tg_local * 2u + sg) * ROWS_SG;
  if (row_sg >= n) {
    return;
  }
  const uint k_eff = k & 0x1FFFFFFFu;
  const uint k_blocks = k_eff / 128u;
  const uint tile_n = row_sg / BN;
  const uint rn0 = row_sg % BN;

  const uint b_sub = lane >> 4u;
  const uint k_l = lane & 15u;
  const uint sub32 = k_l >> 2u;

  float acc_g[ROWS_SG];
  float acc_u[ROWS_SG];
#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    acc_g[r] = 0.0f;
    acc_u[r] = 0.0f;
  }

  const float4 off4 = float4(w_off);
  const ulong tile_base = ulong(tile_n) * k_blocks;
  if constexpr (ALLOW_FWHT) {
    const bool do_fwht = (k & 0x80000000u) != 0u;
    for (uint blk = 0u; blk < k_blocks; blk += 2u) {
      const uint cur_blk = blk + b_sub;
      float4 f0 = float4(0.0f);
      float4 f1 = float4(0.0f);
      if (cur_blk < k_blocks) {
        const ulong x_off = ulong(cur_blk) * 128ul + ulong(k_l) * 8ul;
        device const bfloat4 *xb = reinterpret_cast<device const bfloat4 *>(x + x_off);
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb = reinterpret_cast<device const bfloat4 *>(rms_w + x_off);
          f0 = float4(bfloat4(float4(xb[0]) * inv_rms * (float4(wb[0]) + off4)));
          f1 = float4(bfloat4(float4(xb[1]) * inv_rms * (float4(wb[1]) + off4)));
        } else {
          (void)rms_w; (void)inv_rms; (void)off4;
          f0 = float4(xb[0]);
          f1 = float4(xb[1]);
        }
      }
      if (do_fwht) {
        omlx_m5_fwht64_sub8(f0, f1, lane);
      }
      if (cur_blk < k_blocks) {
        pretiled_mxfp4_swiglu_t1_tile_fma<ROWS_SG, BN>(
            g_data, g_scale, u_data, u_scale, tile_base + cur_blk, rn0, k_l,
            sub32, half4(f0), half4(f1), acc_g, acc_u);
      }
    }
  } else {
    for (uint blk = 0u; blk < k_blocks; blk += 2u) {
      const uint cur_blk = blk + b_sub;
      if (cur_blk < k_blocks) {
        const ulong x_off = ulong(cur_blk) * 128ul + ulong(k_l) * 8ul;
        device const bfloat4 *xb = reinterpret_cast<device const bfloat4 *>(x + x_off);
        half4 h0, h1;
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb = reinterpret_cast<device const bfloat4 *>(rms_w + x_off);
          h0 = half4(float4(bfloat4(float4(xb[0]) * inv_rms * (float4(wb[0]) + off4))));
          h1 = half4(float4(bfloat4(float4(xb[1]) * inv_rms * (float4(wb[1]) + off4))));
        } else {
          (void)rms_w; (void)inv_rms; (void)off4;
          h0 = half4(float4(xb[0]));
          h1 = half4(float4(xb[1]));
        }
        pretiled_mxfp4_swiglu_t1_tile_fma<ROWS_SG, BN>(
            g_data, g_scale, u_data, u_scale, tile_base + cur_blk, rn0, k_l,
            sub32, h0, h1, acc_g, acc_u);
      }
    }
  }

#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    const float gsum = simd_sum(acc_g[r]);
    const float usum = simd_sum(acc_u[r]);
    if (lane == 0u && (row_sg + r) < n) {
      const float gv = float(bfloat(gsum));
      const float uv = float(bfloat(usum));
      y[row_sg + r] = bfloat((gv / (1.0f + exp(-gv))) * uv);
    }
  }
}

template <uint ROWS_SG>
inline void pretiled_qmv_mxfp4_swiglu_kl32_dispatch(
    device const bfloat *x,
    device const uchar *g_data,
    device const uchar *g_scale,
    device const uchar *u_data,
    device const uchar *u_scale,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane) {
  if (n >= 65536u) {
    pretiled_qmv_mxfp4_swiglu_kl32_impl<ROWS_SG, 32u>(
        x, g_data, g_scale, u_data, u_scale, y, n, k, tg_local, sg, lane);
  } else {
    pretiled_qmv_mxfp4_swiglu_kl32_impl<ROWS_SG, 16u>(
        x, g_data, g_scale, u_data, u_scale, y, n, k, tg_local, sg, lane);
  }
}

#define OMLX_M5_DEF_MXFP4_T1_SPEC(NAME, ROWS_SG, BN, ALLOW_FWHT)                \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *nax_data [[buffer(1)]],                               \
      device const uchar *nax_scale [[buffer(2)]],                              \
      device bfloat *y [[buffer(3)]],                                           \
      constant QmvT1Params &p [[buffer(4)]],                                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    if (p.reserved == 0u) return;                                               \
    pretiled_qmv_mxfp4_kl32_impl<ROWS_SG, BN, false, false, ALLOW_FWHT>(        \
        x, nax_data, nax_scale, y, p.output_features, p.input_features, tg.x,   \
        sg, lane);                                                              \
  }

OMLX_M5_DEF_MXFP4_T1_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r4_t1, 4u, 16u, false)
OMLX_M5_DEF_MXFP4_T1_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r2_t1, 2u, 16u, false)
OMLX_M5_DEF_MXFP4_T1_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn32_r4_t1, 4u, 32u, false)
OMLX_M5_DEF_MXFP4_T1_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r4_fwht_t1, 4u, 16u, true)
OMLX_M5_DEF_MXFP4_T1_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r2_fwht_t1, 2u, 16u, true)

#define OMLX_M5_DEF_MXFP4_SWIGLU_T1_SPEC(NAME, ROWS_SG, BN)                     \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *g_data [[buffer(1)]],                                 \
      device const uchar *g_scale [[buffer(2)]],                                \
      device const uchar *u_data [[buffer(3)]],                                 \
      device const uchar *u_scale [[buffer(4)]],                                \
      device bfloat *y [[buffer(5)]],                                           \
      constant QmvT1Params &p [[buffer(6)]],                                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    if (p.reserved == 0u) return;                                               \
    pretiled_qmv_mxfp4_swiglu_kl32_impl<ROWS_SG, BN>(                           \
        x, g_data, g_scale, u_data, u_scale, y, p.output_features,              \
        p.input_features, tg.x, sg, lane);                                      \
  }

OMLX_M5_DEF_MXFP4_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_mxfp4_swiglu_bn16_r4_t1, 4u, 16u)
OMLX_M5_DEF_MXFP4_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_mxfp4_swiglu_bn16_r2_t1, 2u, 16u)

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_mxfp4_t1(
    device const bfloat *x [[buffer(0)]],
    device const uchar *nax_data [[buffer(1)]],
    device const uchar *nax_scale [[buffer(2)]],
    device bfloat *y [[buffer(3)]],
    constant QmvT1Params &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.reserved == 0u) {
    return;
  }
  if (p.output_features >= 2048u) {
    pretiled_qmv_mxfp4_kl32_dispatch<4u>(
        x, nax_data, nax_scale, y, p.output_features, p.input_features, tg.x, sg, lane);
  } else {
    pretiled_qmv_mxfp4_kl32_dispatch<2u>(
        x, nax_data, nax_scale, y, p.output_features, p.input_features, tg.x, sg, lane);
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_mxfp4_swiglu_t1(
    device const bfloat *x [[buffer(0)]],
    device const uchar *g_data [[buffer(1)]],
    device const uchar *g_scale [[buffer(2)]],
    device const uchar *u_data [[buffer(3)]],
    device const uchar *u_scale [[buffer(4)]],
    device bfloat *y [[buffer(5)]],
    constant QmvT1Params &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.reserved == 0u) {
    return;
  }
  if (p.output_features >= 2048u) {
    pretiled_qmv_mxfp4_swiglu_kl32_dispatch<4u>(
        x, g_data, g_scale, u_data, u_scale, y, p.output_features, p.input_features, tg.x, sg, lane);
  } else {
    pretiled_qmv_mxfp4_swiglu_kl32_dispatch<2u>(
        x, g_data, g_scale, u_data, u_scale, y, p.output_features, p.input_features, tg.x, sg, lane);
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_mxfp4_concat2_t1(
    device const bfloat *x [[buffer(0)]],
    device const uchar *d0 [[buffer(1)]],
    device const uchar *s0 [[buffer(2)]],
    device const uchar *d1 [[buffer(3)]],
    device const uchar *s1 [[buffer(4)]],
    device bfloat *y0 [[buffer(5)]],
    device bfloat *y1 [[buffer(6)]],
    constant PretiledQmvMxfp4Params &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if ((p.n0 + p.n1) >= 2048u) {
    const uint tgs0 = (p.n0 + 7u) / 8u;
    const bool s0_sel = (tg.x < tgs0);
    pretiled_qmv_mxfp4_kl32_impl<4u, 16u>(
        x, s0_sel ? d0 : d1, s0_sel ? s0 : s1, s0_sel ? y0 : y1,
        s0_sel ? p.n0 : p.n1, p.k, s0_sel ? tg.x : (tg.x - tgs0), sg, lane);
  } else {
    const uint tgs0 = (p.n0 + 3u) / 4u;
    const bool s0_sel = (tg.x < tgs0);
    pretiled_qmv_mxfp4_kl32_impl<2u, 16u>(
        x, s0_sel ? d0 : d1, s0_sel ? s0 : s1, s0_sel ? y0 : y1,
        s0_sel ? p.n0 : p.n1, p.k, s0_sel ? tg.x : (tg.x - tgs0), sg, lane);
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_mxfp4_concat3_t1(
    device const bfloat *x [[buffer(0)]],
    device const uchar *d0 [[buffer(1)]],
    device const uchar *s0 [[buffer(2)]],
    device const uchar *d1 [[buffer(3)]],
    device const uchar *s1 [[buffer(4)]],
    device const uchar *d2 [[buffer(5)]],
    device const uchar *s2 [[buffer(6)]],
    device bfloat *y0 [[buffer(7)]],
    device bfloat *y1 [[buffer(8)]],
    device bfloat *y2 [[buffer(9)]],
    constant PretiledQmvMxfp4Params &p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if ((p.n0 + p.n1 + p.n2) >= 2048u) {
    const uint tgs0 = (p.n0 + 7u) / 8u;
    const uint tgs1 = (p.n1 + 7u) / 8u;
    device const uchar *ds = (tg.x < tgs0) ? d0 : ((tg.x < tgs0 + tgs1) ? d1 : d2);
    device const uchar *ss = (tg.x < tgs0) ? s0 : ((tg.x < tgs0 + tgs1) ? s1 : s2);
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2);
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2);
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1));
    pretiled_qmv_mxfp4_kl32_impl<4u, 16u>(x, ds, ss, ys, ns, p.k, tgl, sg, lane);
  } else {
    const uint tgs0 = (p.n0 + 3u) / 4u;
    const uint tgs1 = (p.n1 + 3u) / 4u;
    device const uchar *ds = (tg.x < tgs0) ? d0 : ((tg.x < tgs0 + tgs1) ? d1 : d2);
    device const uchar *ss = (tg.x < tgs0) ? s0 : ((tg.x < tgs0 + tgs1) ? s1 : s2);
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2);
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2);
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1));
    pretiled_qmv_mxfp4_kl32_impl<2u, 16u>(x, ds, ss, ys, ns, p.k, tgl, sg, lane);
  }
}

#define OMLX_M5_DEF_MXFP4_CONCAT3_SPEC(NAME, ROWS_SG)                           \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *d0 [[buffer(1)]],                                     \
      device const uchar *s0 [[buffer(2)]],                                     \
      device const uchar *d1 [[buffer(3)]],                                     \
      device const uchar *s1 [[buffer(4)]],                                     \
      device const uchar *d2 [[buffer(5)]],                                     \
      device const uchar *s2 [[buffer(6)]],                                     \
      device bfloat *y0 [[buffer(7)]],                                          \
      device bfloat *y1 [[buffer(8)]],                                          \
      device bfloat *y2 [[buffer(9)]],                                          \
      constant PretiledQmvMxfp4Params &p [[buffer(10)]],                        \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    device const uchar *ds = (tg.x < tgs0) ? d0 : ((tg.x < tgs0 + tgs1) ? d1 : d2); \
    device const uchar *ss = (tg.x < tgs0) ? s0 : ((tg.x < tgs0 + tgs1) ? s1 : s2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2); \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    pretiled_qmv_mxfp4_kl32_impl<ROWS_SG, 16u>(x, ds, ss, ys, ns, p.k, tgl, sg, lane); \
  }

OMLX_M5_DEF_MXFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat3_bn16_r4_t1, 4u)
OMLX_M5_DEF_MXFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat3_bn16_r2_t1, 2u)

#define OMLX_M5_DEF_MXFP4_CONCAT4_SPEC(NAME, ROWS_SG)                           \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *d0 [[buffer(1)]],                                     \
      device const uchar *s0 [[buffer(2)]],                                     \
      device const uchar *d1 [[buffer(3)]],                                     \
      device const uchar *s1 [[buffer(4)]],                                     \
      device const uchar *d2 [[buffer(5)]],                                     \
      device const uchar *s2 [[buffer(6)]],                                     \
      device const uchar *d3 [[buffer(7)]],                                     \
      device const uchar *s3 [[buffer(8)]],                                     \
      device bfloat *y0 [[buffer(9)]],                                          \
      device bfloat *y1 [[buffer(10)]],                                         \
      device bfloat *y2 [[buffer(11)]],                                         \
      device bfloat *y3 [[buffer(12)]],                                         \
      constant PretiledQmvConcat4Mxfp4Params &p [[buffer(13)]],                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    const uint tgs2 = (p.n2 + RPTG - 1u) / RPTG;                                \
    device const uchar *ds = d3;                                                \
    device const uchar *ss = s3;                                                \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) {                                                          \
      ds = d0; ss = s0; ys = y0; ns = p.n0; tgl = tg.x;                         \
    } else if (tg.x < tgs0 + tgs1) {                                            \
      ds = d1; ss = s1; ys = y1; ns = p.n1; tgl = tg.x - tgs0;                  \
    } else if (tg.x < tgs0 + tgs1 + tgs2) {                                     \
      ds = d2; ss = s2; ys = y2; ns = p.n2; tgl = tg.x - tgs0 - tgs1;           \
    }                                                                           \
    pretiled_qmv_mxfp4_kl32_impl<ROWS_SG, 16u>(x, ds, ss, ys, ns, p.k, tgl, sg, lane); \
  }

OMLX_M5_DEF_MXFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat4_r4_t1, 4u)
OMLX_M5_DEF_MXFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat4_r2_t1, 2u)

// Zero-uitofp IEEE-754 0x6400 bitcast FP32 8-groups/iter (512 K-elems/step, 4 lanes/group,
// uint2 8B / uint4 16B coalesced loads, ZERO simd_shuffle_xor, ZERO overflow!).
template <uint Codebook>
__attribute__((always_inline)) inline float pretiled_mivfp4_dot16_f32(
    device const uchar *c_tile,
    uint rn,
    uint k_l,
    uint ms_u,
    bool is_lane_v2,
    thread const float (&xf)[16]) {
  const uint2 cw =
      reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
  if (is_lane_v2) {
    const float u0 = float((ms_u >> 16u) & 0xFu);
    const float u1 = float((ms_u >> 20u) & 0xFu);
    const float u2 = float((ms_u >> 24u) & 0xFu);
    const float u3 = float((ms_u >> 28u) & 0xFu);
    float d0 = xf[0u] * omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x);
    d0 = fma(xf[1u], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >>  4u), d0);
    d0 = fma(xf[2u], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >>  8u), d0);
    d0 = fma(xf[3u], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >> 12u), d0);
    float d1 = xf[4u] * omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >> 16u);
    d1 = fma(xf[5u], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >> 20u), d1);
    d1 = fma(xf[6u], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >> 24u), d1);
    d1 = fma(xf[7u], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >> 28u), d1);
    float d2 = xf[8u] * omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y);
    d2 = fma(xf[9u],  omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >>  4u), d2);
    d2 = fma(xf[10u], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >>  8u), d2);
    d2 = fma(xf[11u], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >> 12u), d2);
    float d3 = xf[12u] * omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >> 16u);
    d3 = fma(xf[13u], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >> 20u), d3);
    d3 = fma(xf[14u], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >> 24u), d3);
    d3 = fma(xf[15u], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >> 28u), d3);
    return fma(u0, d0, fma(u1, d1, fma(u2, d2, u3 * d3)));
  } else {
    const float us = float((ms_u >> (16u + (k_l & 3u) * 4u)) & 0xFu);
    float d = 0.0f;
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      d = fma(xf[j], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >> (j * 4u)), d);
    }
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      d = fma(xf[8u + j], omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >> (j * 4u)), d);
    }
    return us * d;
  }
}

#define OMLX_M5_INIT_MIV_LUT2(BITS, SG, LANE)                                   \
  threadgroup half2 miv_lut_buf[(BITS == 40u || BITS == 41u) ? 256u : 1u];      \
  if constexpr (BITS == 40u || BITS == 41u) {                                   \
    const uint tid64 = (SG) * 32u + (LANE);                                     \
    for (uint idx = tid64; idx < 256u; idx += 64u) {                            \
      miv_lut_buf[idx] = half2(                                                 \
          half(omlx_m5_mivfp4_decode_unit_f32<(BITS == 41u) ? 1u : 0u>(idx & 0xFu)), \
          half(omlx_m5_mivfp4_decode_unit_f32<(BITS == 41u) ? 1u : 0u>(idx >> 4u))); \
    }                                                                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
  }

__attribute__((always_inline)) inline void omlx_m5_fwht64_sub8_v2_noscale(
    thread float4 &x0, thread float4 &x1, uint lane) {
  // Stage 0 (stride 1) & Stage 1 (stride 2) within float4
  x0 = float4(x0.x + x0.y, x0.x - x0.y, x0.z + x0.w, x0.z - x0.w);
  x1 = float4(x1.x + x1.y, x1.x - x1.y, x1.z + x1.w, x1.z - x1.w);
  x0 = float4(x0.x + x0.z, x0.y + x0.w, x0.x - x0.z, x0.y - x0.w);
  x1 = float4(x1.x + x1.z, x1.y + x1.w, x1.x - x1.z, x1.y - x1.w);
  // Stage 2 (stride 4, bit = (lane >> 1) & 1)
  {
    const float4 p0 = simd_shuffle_xor(x0, 2u);
    const float4 p1 = simd_shuffle_xor(x1, 2u);
    const bool h = (lane & 2u) != 0u;
    x0 = h ? (p0 - x0) : (x0 + p0);
    x1 = h ? (p1 - x1) : (x1 + p1);
  }
  // Stage 3 (stride 8, bit = (lane >> 2) & 1)
  {
    const float4 p0 = simd_shuffle_xor(x0, 4u);
    const float4 p1 = simd_shuffle_xor(x1, 4u);
    const bool h = (lane & 4u) != 0u;
    x0 = h ? (p0 - x0) : (x0 + p0);
    x1 = h ? (p1 - x1) : (x1 + p1);
  }
  // Stage 4 (stride 16, local x0 vs x1)
  {
    const float4 s = x0 + x1;
    const float4 d = x0 - x1;
    x0 = s;
    x1 = d;
  }
  // Stage 5 (stride 32, bit = lane & 1)
  {
    const float4 p0 = simd_shuffle_xor(x0, 1u);
    const float4 p1 = simd_shuffle_xor(x1, 1u);
    const bool h = (lane & 1u) != 0u;
    x0 = h ? (p0 - x0) : (x0 + p0);
    x1 = h ? (p1 - x1) : (x1 + p1);
  }
}

__attribute__((always_inline)) inline float pretiled_mivfp4_dot8_h4_f32_lut_v2(
    device const uchar *c_tile,
    uint rn,
    uint k_l,
    uint ms_u,
    uint u_sh,
    half4 h0,
    half4 h1,
    threadgroup const half2 *lut2) {
  const uint cw =
      reinterpret_cast<device const uint *>(c_tile + ulong(rn) * 32ul)[k_l];
  const half2 uh = as_type<half2>(ushort2(
      0x6400u | ((ms_u >> u_sh) & 0xFu),
      0x6400u | ((ms_u >> (u_sh + 4u)) & 0xFu))) - half2(1024.0h);
  const half2 p0 = lut2[cw & 0xFFu];
  const half2 p1 = lut2[(cw >> 8u) & 0xFFu];
  const float d0 = fma(float(h0.w), float(p1.y),
                   fma(float(h0.z), float(p1.x),
                   fma(float(h0.y), float(p0.y),
                       float(h0.x) * float(p0.x))));
  const half2 p2 = lut2[(cw >> 16u) & 0xFFu];
  const half2 p3 = lut2[cw >> 24u];
  const float d1 = fma(float(h1.w), float(p3.y),
                   fma(float(h1.z), float(p3.x),
                   fma(float(h1.y), float(p2.y),
                       float(h1.x) * float(p2.x))));
  return fma(float(uh.y), d1, float(uh.x) * d0);
}

__attribute__((always_inline)) inline float pretiled_mivfp4_dot8_bf4_f32_lut_v2(
    device const uchar *c_tile,
    uint rn,
    uint k_l,
    uint ms_u,
    uint u_sh,
    bfloat4 b0,
    bfloat4 b1,
    threadgroup const half2 *lut2) {
  const uint cw =
      reinterpret_cast<device const uint *>(c_tile + ulong(rn) * 32ul)[k_l];
  const half2 uh = as_type<half2>(ushort2(
      0x6400u | ((ms_u >> u_sh) & 0xFu),
      0x6400u | ((ms_u >> (u_sh + 4u)) & 0xFu))) - half2(1024.0h);
  const half2 p0 = lut2[cw & 0xFFu];
  const half2 p1 = lut2[(cw >> 8u) & 0xFFu];
  const float d0 = fma(float(b0.w), float(p1.y),
                   fma(float(b0.z), float(p1.x),
                   fma(float(b0.y), float(p0.y),
                       float(b0.x) * float(p0.x))));
  const half2 p2 = lut2[(cw >> 16u) & 0xFFu];
  const half2 p3 = lut2[cw >> 24u];
  const float d1 = fma(float(b1.w), float(p3.y),
                   fma(float(b1.z), float(p3.x),
                   fma(float(b1.y), float(p2.y),
                       float(b1.x) * float(p2.x))));
  return fma(float(uh.y), d1, float(uh.x) * d0);
}

__attribute__((always_inline)) inline half4 pretiled_mivfp4_decode_u4_h4(uint ms_u) {
  return as_type<half4>(ushort4(
      0x6400u | ((ms_u >> 16u) & 0xFu),
      0x6400u | ((ms_u >> 20u) & 0xFu),
      0x6400u | ((ms_u >> 24u) & 0xFu),
      0x6400u | ((ms_u >> 28u) & 0xFu))) - half4(1024.0h);
}

__attribute__((always_inline)) inline float pretiled_mivfp4_dot16_bf4_f32_lut_v2_cw(
    uint2 cw,
    uint ms_u,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    threadgroup const half2 *lut2) {
  const half4 uh = pretiled_mivfp4_decode_u4_h4(ms_u);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = float(uh.x) * fma(float(b0.w), float(p1.y), fma(float(b0.z), float(p1.x), fma(float(b0.y), float(p0.y), float(b0.x) * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(float(uh.y), fma(float(b1.w), float(p1.y), fma(float(b1.z), float(p1.x), fma(float(b1.y), float(p0.y), float(b1.x) * float(p0.x)))), d);
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(float(uh.z), fma(float(b2.w), float(p1.y), fma(float(b2.z), float(p1.x), fma(float(b2.y), float(p0.y), float(b2.x) * float(p0.x)))), d);
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  return fma(float(uh.w), fma(float(b3.w), float(p1.y), fma(float(b3.z), float(p1.x), fma(float(b3.y), float(p0.y), float(b3.x) * float(p0.x)))), d);
}

__attribute__((always_inline)) inline float pretiled_mivfp4_dot16_bf4_f32_lut_v2(
    device const uchar *c_tile,
    uint rn,
    uint k_l,
    uint ms_u,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    threadgroup const half2 *lut2) {
  const uint2 cw =
      reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
  return pretiled_mivfp4_dot16_bf4_f32_lut_v2_cw(cw, ms_u, b0, b1, b2, b3, lut2);
}

__attribute__((always_inline)) inline float pretiled_mivfp4_dot16_h4_lut_v2(
    device const uchar *c_tile,
    uint rn,
    uint k_l,
    uint ms_u,
    half4 h0, half4 h1, half4 h2, half4 h3,
    threadgroup const half2 *lut2) {
  const uint2 cw =
      reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
  const half4 uh = pretiled_mivfp4_decode_u4_h4(ms_u);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  const half2 s0 = fma(h0.xy, p0, h0.zw * p1);
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  const half2 s1 = fma(h1.xy, p0, h1.zw * p1);
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  const half2 s2 = fma(h2.xy, p0, h2.zw * p1);
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  const half2 s3 = fma(h3.xy, p0, h3.zw * p1);
  float d = float(uh.x) * float(s0.x + s0.y);
  d = fma(float(uh.y), float(s1.x + s1.y), d);
  d = fma(float(uh.z), float(s2.x + s2.y), d);
  return fma(float(uh.w), float(s3.x + s3.y), d);
}

__attribute__((always_inline)) inline float pretiled_mivfp4_dot16_f32_lut_v2(
    device const uchar *c_tile,
    uint rn,
    uint k_l,
    uint ms_u,
    float4 x0, float4 x1, float4 x2, float4 x3,
    threadgroup const half2 *lut2) {
  const uint2 cw =
      reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
  const half4 uh = pretiled_mivfp4_decode_u4_h4(ms_u);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d = float(uh.x) * fma(x0.w, float(p1.y), fma(x0.z, float(p1.x), fma(x0.y, float(p0.y), x0.x * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d = fma(float(uh.y), fma(x1.w, float(p1.y), fma(x1.z, float(p1.x), fma(x1.y, float(p0.y), x1.x * float(p0.x)))), d);
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d = fma(float(uh.z), fma(x2.w, float(p1.y), fma(x2.z, float(p1.x), fma(x2.y, float(p0.y), x2.x * float(p0.x)))), d);
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  return fma(float(uh.w), fma(x3.w, float(p1.y), fma(x3.z, float(p1.x), fma(x3.y, float(p0.y), x3.x * float(p0.x)))), d);
}

__attribute__((always_inline)) inline float pretiled_mivfp4_dot16_f32_lut(
    device const uchar *c_tile,
    uint rn,
    uint k_l,
    uint ms_u,
    bool is_lane_v2,
    thread const float (&xf)[16],
    threadgroup const half2 *lut2) {
  if (is_lane_v2) {
    return pretiled_mivfp4_dot16_f32_lut_v2(
        c_tile, rn, k_l, ms_u,
        float4(xf[0u], xf[1u], xf[2u], xf[3u]),
        float4(xf[4u], xf[5u], xf[6u], xf[7u]),
        float4(xf[8u], xf[9u], xf[10u], xf[11u]),
        float4(xf[12u], xf[13u], xf[14u], xf[15u]),
        lut2);
  } else {
    const uint2 cw =
        reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
    const float us = float(as_type<half>(ushort(0x6400u | ((ms_u >> (16u + (k_l & 3u) * 4u)) & 0xFu))) - 1024.0h);
    float d = 0.0f;
#pragma clang loop unroll(full)
    for (uint b = 0u; b < 4u; ++b) {
      const half2 p = lut2[(cw.x >> (b * 8u)) & 0xFFu];
      d = fma(xf[b * 2u + 1u], float(p.y), fma(xf[b * 2u + 0u], float(p.x), d));
    }
#pragma clang loop unroll(full)
    for (uint b = 0u; b < 4u; ++b) {
      const half2 p = lut2[(cw.y >> (b * 8u)) & 0xFFu];
      d = fma(xf[8u + b * 2u + 1u], float(p.y), fma(xf[8u + b * 2u + 0u], float(p.x), d));
    }
    return us * d;
  }
}

// Dedicated 1,030-1,060 GB/s MIVFP4 T=1 SIMD QMV (nax_lane_g64_v2, 8 lanes/group,
// 256-entry half2 LUT + exact FP32 FMA accumulation, 45-GPR fused FWHT-64).
// FWHT_MODE: 0 = compile-time OFF, 1 = compile-time ON, 2 = runtime (k & 0x80000000u).
template <uint ROWS_SG, uint BN, uint FWHT_MODE, bool PROLOGUE_NORM = false, bool EPILOGUE_ADD_SQ = false>
inline void pretiled_qmv_mivfp4_kl32_impl(
    device const bfloat *x,
    device const uchar *nax_codes,
    device const uint *nax_sb,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane,
    threadgroup const half2 *lut2,
    device const bfloat *rms_w = nullptr,
    float inv_rms = 1.0f,
    float w_off = 0.0f,
    device atomic_uint *rms_sq_buf = nullptr,
    uint sq_slot = 0u) {
  static_assert(BN == 16u || BN == 32u, "BN must be 16 or 32");
  static_assert(ROWS_SG == 1u || ROWS_SG == 2u || ROWS_SG == 4u,
                "ROWS_SG must be 1, 2, or 4");
  const uint row_sg = (tg_local * 2u + sg) * ROWS_SG;
  if (row_sg >= n) {
    return;
  }
  const bool do_fwht = (FWHT_MODE == 1u) || (FWHT_MODE == 2u && ((k & 0x80000000u) != 0u));
  const bool direct_ms = (k & 0x20000000u) != 0u;
  const uint k_eff = k & 0x1FFFFFFFu;
  const uint groups = k_eff / 64u;
  const uint tile_n = row_sg / BN;
  const uint rn0 = row_sg % BN;
  constexpr ulong code_tile_bytes = ulong(BN) * 32ul;
  const ulong sb_stride = direct_ms ? ulong(((n + BN - 1u) / BN) * BN) : ulong(BN);
  const ulong sb_base = direct_ms ? ulong(row_sg) : (ulong(tile_n) * groups * ulong(BN) + ulong(rn0));

  float acc[ROWS_SG];
#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    acc[r] = 0.0f;
  }

  const float4 off4 = float4(w_off);
  const ulong tile_base = ulong(tile_n) * groups;

  if constexpr (FWHT_MODE == 0u || !EPILOGUE_ADD_SQ) {
    // 4 lanes/group (8 groups = 512 K-elems/iter): 1,038 GB/s non-FWHT and >980 GB/s wide FWHT!
    const uint g_sub = lane >> 2u;
    const uint k_l = lane & 3u;
    const uint g_full = groups & ~7u;
    for (uint g = 0u; g < g_full; g += 8u) {
      const uint cur_g = g + g_sub;
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x + ulong(cur_g) * 64ul);
      bfloat4 b0, b1, b2, b3;
      if constexpr (FWHT_MODE == 0u) {
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + ulong(cur_g) * 64ul);
          b0 = bfloat4(float4(xb4[0u + k_l]) * inv_rms * (float4(wb4[0u + k_l]) + off4));
          b1 = bfloat4(float4(xb4[4u + k_l]) * inv_rms * (float4(wb4[4u + k_l]) + off4));
          b2 = bfloat4(float4(xb4[8u + k_l]) * inv_rms * (float4(wb4[8u + k_l]) + off4));
          b3 = bfloat4(float4(xb4[12u + k_l]) * inv_rms * (float4(wb4[12u + k_l]) + off4));
        } else {
          (void)rms_w; (void)inv_rms; (void)off4;
          b0 = xb4[0u + k_l];
          b1 = xb4[4u + k_l];
          b2 = xb4[8u + k_l];
          b3 = xb4[12u + k_l];
        }
      } else {
        float4 x0, x1, x2, x3;
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + ulong(cur_g) * 64ul);
          x0 = float4(bfloat4(float4(xb4[0u + k_l]) * inv_rms * (float4(wb4[0u + k_l]) + off4)));
          x1 = float4(bfloat4(float4(xb4[4u + k_l]) * inv_rms * (float4(wb4[4u + k_l]) + off4)));
          x2 = float4(bfloat4(float4(xb4[8u + k_l]) * inv_rms * (float4(wb4[8u + k_l]) + off4)));
          x3 = float4(bfloat4(float4(xb4[12u + k_l]) * inv_rms * (float4(wb4[12u + k_l]) + off4)));
        } else {
          (void)rms_w; (void)inv_rms; (void)off4;
          x0 = float4(xb4[0u + k_l]);
          x1 = float4(xb4[4u + k_l]);
          x2 = float4(xb4[8u + k_l]);
          x3 = float4(xb4[12u + k_l]);
        }
        if constexpr (FWHT_MODE == 1u) {
          omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
          b0 = bfloat4(x0 * 0.125f); b1 = bfloat4(x1 * 0.125f);
          b2 = bfloat4(x2 * 0.125f); b3 = bfloat4(x3 * 0.125f);
        } else {
          if (do_fwht) {
            omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
            b0 = bfloat4(x0 * 0.125f); b1 = bfloat4(x1 * 0.125f);
            b2 = bfloat4(x2 * 0.125f); b3 = bfloat4(x3 * 0.125f);
          } else {
            b0 = bfloat4(x0); b1 = bfloat4(x1); b2 = bfloat4(x2); b3 = bfloat4(x3);
          }
        }
      }
      const ulong idx = tile_base + cur_g;
      device const uchar *c_tile = nax_codes + idx * code_tile_bytes;
      device const uint *sb_row = nax_sb + sb_base + ulong(cur_g) * sb_stride;
      if constexpr (ROWS_SG == 4u) {
        const uint4 sb4 = *reinterpret_cast<device const uint4 *>(sb_row);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
          const uint ms = sb4[r];
          const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
          const float d = pretiled_mivfp4_dot16_bf4_f32_lut_v2(c_tile, rn0 + r, k_l, ms, b0, b1, b2, b3, lut2);
          acc[r] = fma(sc, d, acc[r]);
        }
      } else if constexpr (ROWS_SG == 2u) {
        const uint2 sb2 = *reinterpret_cast<device const uint2 *>(sb_row);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const uint ms = sb2[r];
          const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
          const float d = pretiled_mivfp4_dot16_bf4_f32_lut_v2(c_tile, rn0 + r, k_l, ms, b0, b1, b2, b3, lut2);
          acc[r] = fma(sc, d, acc[r]);
        }
      } else {
        const uint ms = *sb_row;
        const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
        const float d = pretiled_mivfp4_dot16_bf4_f32_lut_v2(c_tile, rn0, k_l, ms, b0, b1, b2, b3, lut2);
        acc[0] = fma(sc, d, acc[0]);
      }
    }
    if (g_full < groups) {
      const uint cur_g = g_full + g_sub;
      bfloat4 b0 = bfloat4(0.0bf), b1 = bfloat4(0.0bf), b2 = bfloat4(0.0bf), b3 = bfloat4(0.0bf);
      if constexpr (FWHT_MODE == 0u) {
        if (cur_g < groups) {
          device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x + ulong(cur_g) * 64ul);
          if constexpr (PROLOGUE_NORM) {
            device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + ulong(cur_g) * 64ul);
            b0 = bfloat4(float4(xb4[0u + k_l]) * inv_rms * (float4(wb4[0u + k_l]) + off4));
            b1 = bfloat4(float4(xb4[4u + k_l]) * inv_rms * (float4(wb4[4u + k_l]) + off4));
            b2 = bfloat4(float4(xb4[8u + k_l]) * inv_rms * (float4(wb4[8u + k_l]) + off4));
            b3 = bfloat4(float4(xb4[12u + k_l]) * inv_rms * (float4(wb4[12u + k_l]) + off4));
          } else {
            b0 = xb4[0u + k_l]; b1 = xb4[4u + k_l]; b2 = xb4[8u + k_l]; b3 = xb4[12u + k_l];
          }
        }
      } else {
        float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
        if (cur_g < groups) {
          device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x + ulong(cur_g) * 64ul);
          if constexpr (PROLOGUE_NORM) {
            device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + ulong(cur_g) * 64ul);
            x0 = float4(bfloat4(float4(xb4[0u + k_l]) * inv_rms * (float4(wb4[0u + k_l]) + off4)));
            x1 = float4(bfloat4(float4(xb4[4u + k_l]) * inv_rms * (float4(wb4[4u + k_l]) + off4)));
            x2 = float4(bfloat4(float4(xb4[8u + k_l]) * inv_rms * (float4(wb4[8u + k_l]) + off4)));
            x3 = float4(bfloat4(float4(xb4[12u + k_l]) * inv_rms * (float4(wb4[12u + k_l]) + off4)));
          } else {
            x0 = float4(xb4[0u + k_l]); x1 = float4(xb4[4u + k_l]); x2 = float4(xb4[8u + k_l]); x3 = float4(xb4[12u + k_l]);
          }
        }
        if constexpr (FWHT_MODE == 1u) {
          omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
          b0 = bfloat4(x0 * 0.125f); b1 = bfloat4(x1 * 0.125f);
          b2 = bfloat4(x2 * 0.125f); b3 = bfloat4(x3 * 0.125f);
        } else if (do_fwht) {
          omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
          b0 = bfloat4(x0 * 0.125f); b1 = bfloat4(x1 * 0.125f);
          b2 = bfloat4(x2 * 0.125f); b3 = bfloat4(x3 * 0.125f);
        } else {
          b0 = bfloat4(x0); b1 = bfloat4(x1); b2 = bfloat4(x2); b3 = bfloat4(x3);
        }
      }
      if (cur_g < groups) {
        const ulong idx = tile_base + cur_g;
        device const uchar *c_tile = nax_codes + idx * code_tile_bytes;
        device const uint *sb_row = nax_sb + sb_base + ulong(cur_g) * sb_stride;
#pragma clang loop unroll(disable)
        for (uint r = 0u; r < ROWS_SG; ++r) {
          const uint ms = sb_row[r];
          const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
          const float d = pretiled_mivfp4_dot16_bf4_f32_lut_v2(c_tile, rn0 + r, k_l, ms, b0, b1, b2, b3, lut2);
          acc[r] = fma(sc, d, acc[r]);
        }
      }
    }
  } else {
    // FWHT fast path: 8 lanes/group (4 groups = 256 K-elems/iter), unbranched g_full loop + low-GPR tail!
    const uint g_sub = lane >> 3u;
    const uint k_l = lane & 7u;
    const uint q = k_l >> 1u;
    const uint hi = k_l & 1u;
    const uint x_idx = hi * 8u + q;
    const uint u_sh = 16u + hi * 8u;
    const uint g_full = groups & ~3u;
    for (uint g = 0u; g < g_full; g += 4u) {
      const uint cur_g = g + g_sub;
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x + ulong(cur_g) * 64ul);
      float4 x0, x1;
      if constexpr (PROLOGUE_NORM) {
        device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + ulong(cur_g) * 64ul);
        x0 = float4(bfloat4(float4(xb4[x_idx]) * inv_rms * (float4(wb4[x_idx]) + off4)));
        x1 = float4(bfloat4(float4(xb4[x_idx + 4u]) * inv_rms * (float4(wb4[x_idx + 4u]) + off4)));
      } else {
        (void)rms_w; (void)inv_rms; (void)off4;
        x0 = float4(xb4[x_idx]);
        x1 = float4(xb4[x_idx + 4u]);
      }
      half4 h0, h1;
      if constexpr (FWHT_MODE == 1u) {
        omlx_m5_fwht64_sub8_v2_noscale(x0, x1, lane);
        h0 = half4(float4(bfloat4(x0 * 0.125f)));
        h1 = half4(float4(bfloat4(x1 * 0.125f)));
      } else {
        if (do_fwht) {
          omlx_m5_fwht64_sub8_v2_noscale(x0, x1, lane);
          h0 = half4(float4(bfloat4(x0 * 0.125f)));
          h1 = half4(float4(bfloat4(x1 * 0.125f)));
        } else {
          h0 = half4(x0); h1 = half4(x1);
        }
      }
      const ulong idx = tile_base + cur_g;
      device const uchar *c_tile = nax_codes + idx * code_tile_bytes;
      device const uint *sb_row = nax_sb + sb_base + ulong(cur_g) * sb_stride;
      if constexpr (ROWS_SG == 4u) {
        const uint4 sb4 = *reinterpret_cast<device const uint4 *>(sb_row);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
          const uint ms = sb4[r];
          const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
          const float d = pretiled_mivfp4_dot8_h4_f32_lut_v2(c_tile, rn0 + r, k_l, ms, u_sh, h0, h1, lut2);
          acc[r] = fma(sc, d, acc[r]);
        }
      } else if constexpr (ROWS_SG == 2u) {
        const uint2 sb2 = *reinterpret_cast<device const uint2 *>(sb_row);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const uint ms = sb2[r];
          const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
          const float d = pretiled_mivfp4_dot8_h4_f32_lut_v2(c_tile, rn0 + r, k_l, ms, u_sh, h0, h1, lut2);
          acc[r] = fma(sc, d, acc[r]);
        }
      } else {
        const uint ms = *sb_row;
        const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
        const float d = pretiled_mivfp4_dot8_h4_f32_lut_v2(c_tile, rn0, k_l, ms, u_sh, h0, h1, lut2);
        acc[0] = fma(sc, d, acc[0]);
      }
    }
    if (g_full < groups) {
      const uint cur_g = g_full + g_sub;
      float4 x0 = float4(0.0f), x1 = float4(0.0f);
      if (cur_g < groups) {
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x + ulong(cur_g) * 64ul);
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + ulong(cur_g) * 64ul);
          x0 = float4(bfloat4(float4(xb4[x_idx]) * inv_rms * (float4(wb4[x_idx]) + off4)));
          x1 = float4(bfloat4(float4(xb4[x_idx + 4u]) * inv_rms * (float4(wb4[x_idx + 4u]) + off4)));
        } else {
          x0 = float4(xb4[x_idx]);
          x1 = float4(xb4[x_idx + 4u]);
        }
      }
      half4 h0, h1;
      if constexpr (FWHT_MODE == 1u) {
        omlx_m5_fwht64_sub8_v2_noscale(x0, x1, lane);
        h0 = half4(float4(bfloat4(x0 * 0.125f)));
        h1 = half4(float4(bfloat4(x1 * 0.125f)));
      } else {
        if (do_fwht) {
          omlx_m5_fwht64_sub8_v2_noscale(x0, x1, lane);
          h0 = half4(float4(bfloat4(x0 * 0.125f)));
          h1 = half4(float4(bfloat4(x1 * 0.125f)));
        } else {
          h0 = half4(x0); h1 = half4(x1);
        }
      }
      if (cur_g < groups) {
        const ulong idx = tile_base + cur_g;
        device const uchar *c_tile = nax_codes + idx * code_tile_bytes;
        device const uint *sb_row = nax_sb + sb_base + ulong(cur_g) * sb_stride;
#pragma clang loop unroll(disable)
        for (uint r = 0u; r < ROWS_SG; ++r) {
          const uint ms = sb_row[r];
          const float sc = as_type<float>((ms & 0xFFFFu) << 16u);
          const float d = pretiled_mivfp4_dot8_h4_f32_lut_v2(c_tile, rn0 + r, k_l, ms, u_sh, h0, h1, lut2);
          acc[r] = fma(sc, d, acc[r]);
        }
      }
    }
  }

  if constexpr (EPILOGUE_ADD_SQ) {
    float sg_sq = 0.0f;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < ROWS_SG; ++r) {
      const float v = simd_sum(acc[r]);
      if (lane == 0u && (row_sg + r) < n) {
        const bfloat h_new = bfloat(float(y[row_sg + r]) + float(bfloat(v)));
        y[row_sg + r] = h_new;
        const float hf = float(h_new);
        sg_sq = fma(hf, hf, sg_sq);
      }
    }
    if (lane == 0u) {
      omlx_m5_rms_sq_atomic_add(rms_sq_buf, sq_slot, sg_sq);
    }
  } else {
    (void)rms_sq_buf; (void)sq_slot;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < ROWS_SG; ++r) {
      const float v = simd_sum(acc[r]);
      if (lane == 0u && (row_sg + r) < n) {
        y[row_sg + r] = bfloat(v);
      }
    }
  }
}

template <uint ROWS_SG, uint FWHT_MODE, bool PROLOGUE_NORM = false>
inline void pretiled_qmv_mivfp4_swiglu_kl32_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uint *u_sb,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane,
    threadgroup const half2 *lut2,
    device const bfloat *rms_w = nullptr,
    float inv_rms = 1.0f,
    float w_off = 0.0f) {
  constexpr uint BN = 16u;
  static_assert(ROWS_SG == 2u || ROWS_SG == 4u, "ROWS_SG must be 2 or 4");
  const uint row_sg = (tg_local * 2u + sg) * ROWS_SG;
  if (row_sg >= n) {
    return;
  }
  const bool do_fwht = (FWHT_MODE == 1u) || (FWHT_MODE == 2u && ((k & 0x80000000u) != 0u));
  const bool direct_ms = (k & 0x20000000u) != 0u;
  const uint k_eff = k & 0x1FFFFFFFu;
  const uint groups = k_eff / 64u;
  const uint tile_n = row_sg / BN;
  const uint rn0 = row_sg % BN;
  constexpr ulong c_tile_bytes = ulong(BN) * 32ul;
  const ulong sb_stride = direct_ms ? ulong(((n + BN - 1u) / BN) * BN) : ulong(BN);
  const ulong sb_base = direct_ms ? ulong(row_sg) : (ulong(tile_n) * groups * ulong(BN) + ulong(rn0));

  float acc_g[ROWS_SG], acc_u[ROWS_SG];
#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    acc_g[r] = 0.0f;
    acc_u[r] = 0.0f;
  }

  const float4 off4 = float4(w_off);
  const ulong tile_base = ulong(tile_n) * groups;

  if constexpr (FWHT_MODE == 0u) {
    // Non-FWHT fast path: 4 lanes/group (8 groups = 512 K-elems/iter) with native bfloat4 regs + FP32 FMA!
    const uint g_sub = lane >> 2u;
    const uint k_l = lane & 3u;
    const uint g_full = groups & ~7u;
    for (uint g = 0u; g < g_full; g += 8u) {
      const uint cur_g = g + g_sub;
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x + ulong(cur_g) * 64ul);
      bfloat4 b0, b1, b2, b3;
      if constexpr (PROLOGUE_NORM) {
        device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + ulong(cur_g) * 64ul);
        b0 = bfloat4(float4(xb4[0u + k_l]) * inv_rms * (float4(wb4[0u + k_l]) + off4));
        b1 = bfloat4(float4(xb4[4u + k_l]) * inv_rms * (float4(wb4[4u + k_l]) + off4));
        b2 = bfloat4(float4(xb4[8u + k_l]) * inv_rms * (float4(wb4[8u + k_l]) + off4));
        b3 = bfloat4(float4(xb4[12u + k_l]) * inv_rms * (float4(wb4[12u + k_l]) + off4));
      } else {
        (void)rms_w; (void)inv_rms; (void)off4;
        b0 = xb4[0u + k_l];
        b1 = xb4[4u + k_l];
        b2 = xb4[8u + k_l];
        b3 = xb4[12u + k_l];
      }
      const ulong idx = tile_base + cur_g;
      device const uchar *gc_t = g_codes + idx * c_tile_bytes;
      device const uchar *uc_t = u_codes + idx * c_tile_bytes;
      if constexpr (ROWS_SG == 4u) {
        const uint4 gp4 = *reinterpret_cast<device const uint4 *>(g_sb + sb_base + ulong(cur_g) * sb_stride);
        const uint4 up4 = *reinterpret_cast<device const uint4 *>(u_sb + sb_base + ulong(cur_g) * sb_stride);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
          const uint gp = gp4[r];
          const uint up = up4[r];
          acc_g[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                         pretiled_mivfp4_dot16_bf4_f32_lut_v2(gc_t, rn0 + r, k_l, gp, b0, b1, b2, b3, lut2), acc_g[r]);
          acc_u[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                         pretiled_mivfp4_dot16_bf4_f32_lut_v2(uc_t, rn0 + r, k_l, up, b0, b1, b2, b3, lut2), acc_u[r]);
        }
      } else {
        const uint2 gp2 = *reinterpret_cast<device const uint2 *>(g_sb + sb_base + ulong(cur_g) * sb_stride);
        const uint2 up2 = *reinterpret_cast<device const uint2 *>(u_sb + sb_base + ulong(cur_g) * sb_stride);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const uint gp = gp2[r];
          const uint up = up2[r];
          acc_g[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                         pretiled_mivfp4_dot16_bf4_f32_lut_v2(gc_t, rn0 + r, k_l, gp, b0, b1, b2, b3, lut2), acc_g[r]);
          acc_u[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                         pretiled_mivfp4_dot16_bf4_f32_lut_v2(uc_t, rn0 + r, k_l, up, b0, b1, b2, b3, lut2), acc_u[r]);
        }
      }
    }
    if (g_full < groups) {
      const uint cur_g = g_full + g_sub;
      if (cur_g < groups) {
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x + ulong(cur_g) * 64ul);
        bfloat4 b0, b1, b2, b3;
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + ulong(cur_g) * 64ul);
          b0 = bfloat4(float4(xb4[0u + k_l]) * inv_rms * (float4(wb4[0u + k_l]) + off4));
          b1 = bfloat4(float4(xb4[4u + k_l]) * inv_rms * (float4(wb4[4u + k_l]) + off4));
          b2 = bfloat4(float4(xb4[8u + k_l]) * inv_rms * (float4(wb4[8u + k_l]) + off4));
          b3 = bfloat4(float4(xb4[12u + k_l]) * inv_rms * (float4(wb4[12u + k_l]) + off4));
        } else {
          b0 = xb4[0u + k_l];
          b1 = xb4[4u + k_l];
          b2 = xb4[8u + k_l];
          b3 = xb4[12u + k_l];
        }
        const ulong idx = tile_base + cur_g;
        device const uchar *gc_t = g_codes + idx * c_tile_bytes;
        device const uchar *uc_t = u_codes + idx * c_tile_bytes;
        device const uint *gsb = g_sb + sb_base + ulong(cur_g) * sb_stride;
        device const uint *usb = u_sb + sb_base + ulong(cur_g) * sb_stride;
#pragma clang loop unroll(disable)
        for (uint r = 0u; r < ROWS_SG; ++r) {
          const uint gp = gsb[r];
          const uint up = usb[r];
          acc_g[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                         pretiled_mivfp4_dot16_bf4_f32_lut_v2(gc_t, rn0 + r, k_l, gp, b0, b1, b2, b3, lut2), acc_g[r]);
          acc_u[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                         pretiled_mivfp4_dot16_bf4_f32_lut_v2(uc_t, rn0 + r, k_l, up, b0, b1, b2, b3, lut2), acc_u[r]);
        }
      }
    }
  } else {
    // FWHT path: 8 lanes/group (4 groups = 256 K-elems/iter), unbranched g_full + low-GPR tail
    const uint g_sub = lane >> 3u;
    const uint k_l = lane & 7u;
    const uint q = k_l >> 1u;
    const uint hi = k_l & 1u;
    const uint x_idx = hi * 8u + q;
    const uint u_sh = 16u + hi * 8u;
    const uint g_full = groups & ~3u;
    for (uint g = 0u; g < g_full; g += 4u) {
      const uint cur_g = g + g_sub;
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x + ulong(cur_g) * 64ul);
      float4 x0, x1;
      if constexpr (PROLOGUE_NORM) {
        device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + ulong(cur_g) * 64ul);
        x0 = float4(bfloat4(float4(xb4[x_idx]) * inv_rms * (float4(wb4[x_idx]) + off4)));
        x1 = float4(bfloat4(float4(xb4[x_idx + 4u]) * inv_rms * (float4(wb4[x_idx + 4u]) + off4)));
      } else {
        (void)rms_w; (void)inv_rms; (void)off4;
        x0 = float4(xb4[x_idx]);
        x1 = float4(xb4[x_idx + 4u]);
      }
      half4 h0, h1;
      if constexpr (FWHT_MODE == 1u) {
        omlx_m5_fwht64_sub8_v2_noscale(x0, x1, lane);
        h0 = half4(float4(bfloat4(x0 * 0.125f)));
        h1 = half4(float4(bfloat4(x1 * 0.125f)));
      } else {
        if (do_fwht) {
          omlx_m5_fwht64_sub8_v2_noscale(x0, x1, lane);
          h0 = half4(float4(bfloat4(x0 * 0.125f)));
          h1 = half4(float4(bfloat4(x1 * 0.125f)));
        } else {
          h0 = half4(x0); h1 = half4(x1);
        }
      }
      const ulong idx = tile_base + cur_g;
      device const uchar *gc_t = g_codes + idx * c_tile_bytes;
      device const uchar *uc_t = u_codes + idx * c_tile_bytes;
      if constexpr (ROWS_SG == 4u) {
        const uint4 gp4 = *reinterpret_cast<device const uint4 *>(g_sb + sb_base + ulong(cur_g) * sb_stride);
        const uint4 up4 = *reinterpret_cast<device const uint4 *>(u_sb + sb_base + ulong(cur_g) * sb_stride);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
          const uint gp = gp4[r];
          const uint up = up4[r];
          acc_g[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                         pretiled_mivfp4_dot8_h4_f32_lut_v2(gc_t, rn0 + r, k_l, gp, u_sh, h0, h1, lut2), acc_g[r]);
          acc_u[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                         pretiled_mivfp4_dot8_h4_f32_lut_v2(uc_t, rn0 + r, k_l, up, u_sh, h0, h1, lut2), acc_u[r]);
        }
      } else {
        const uint2 gp2 = *reinterpret_cast<device const uint2 *>(g_sb + sb_base + ulong(cur_g) * sb_stride);
        const uint2 up2 = *reinterpret_cast<device const uint2 *>(u_sb + sb_base + ulong(cur_g) * sb_stride);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const uint gp = gp2[r];
          const uint up = up2[r];
          acc_g[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                         pretiled_mivfp4_dot8_h4_f32_lut_v2(gc_t, rn0 + r, k_l, gp, u_sh, h0, h1, lut2), acc_g[r]);
          acc_u[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                         pretiled_mivfp4_dot8_h4_f32_lut_v2(uc_t, rn0 + r, k_l, up, u_sh, h0, h1, lut2), acc_u[r]);
        }
      }
    }
    if (g_full < groups) {
      const uint cur_g = g_full + g_sub;
      float4 x0 = float4(0.0f), x1 = float4(0.0f);
      if (cur_g < groups) {
        device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x + ulong(cur_g) * 64ul);
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + ulong(cur_g) * 64ul);
          x0 = float4(bfloat4(float4(xb4[x_idx]) * inv_rms * (float4(wb4[x_idx]) + off4)));
          x1 = float4(bfloat4(float4(xb4[x_idx + 4u]) * inv_rms * (float4(wb4[x_idx + 4u]) + off4)));
        } else {
          x0 = float4(xb4[x_idx]);
          x1 = float4(xb4[x_idx + 4u]);
        }
      }
      half4 h0, h1;
      if constexpr (FWHT_MODE == 1u) {
        omlx_m5_fwht64_sub8_v2_noscale(x0, x1, lane);
        h0 = half4(float4(bfloat4(x0 * 0.125f)));
        h1 = half4(float4(bfloat4(x1 * 0.125f)));
      } else {
        if (do_fwht) {
          omlx_m5_fwht64_sub8_v2_noscale(x0, x1, lane);
          h0 = half4(float4(bfloat4(x0 * 0.125f)));
          h1 = half4(float4(bfloat4(x1 * 0.125f)));
        } else {
          h0 = half4(x0); h1 = half4(x1);
        }
      }
      if (cur_g < groups) {
        const ulong idx = tile_base + cur_g;
        device const uchar *gc_t = g_codes + idx * c_tile_bytes;
        device const uchar *uc_t = u_codes + idx * c_tile_bytes;
        device const uint *gsb = g_sb + sb_base + ulong(cur_g) * sb_stride;
        device const uint *usb = u_sb + sb_base + ulong(cur_g) * sb_stride;
#pragma clang loop unroll(disable)
        for (uint r = 0u; r < ROWS_SG; ++r) {
          const uint gp = gsb[r];
          const uint up = usb[r];
          acc_g[r] = fma(as_type<float>((gp & 0xFFFFu) << 16u),
                         pretiled_mivfp4_dot8_h4_f32_lut_v2(gc_t, rn0 + r, k_l, gp, u_sh, h0, h1, lut2), acc_g[r]);
          acc_u[r] = fma(as_type<float>((up & 0xFFFFu) << 16u),
                         pretiled_mivfp4_dot8_h4_f32_lut_v2(uc_t, rn0 + r, k_l, up, u_sh, h0, h1, lut2), acc_u[r]);
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    const float gs = simd_sum(acc_g[r]);
    const float us = simd_sum(acc_u[r]);
    if (lane == 0u && (row_sg + r) < n) {
      const float gv = float(bfloat(gs));
      const float uv = float(bfloat(us));
      y[row_sg + r] = bfloat((gv / (1.0f + exp(-gv))) * uv);
    }
  }
}

template <uint BITS>
inline float pretiled_affine_dot16_f32(
    device const uchar *c_tile,
    device const uchar *h_tile,
    uint rn,
    uint k_l,
    thread const float (&xf)[16],
    uint sb_p = 0u,
    bool is_lane_v2 = true) {
  if constexpr (BITS == 40u || BITS == 41u) {
    (void)h_tile;
    return pretiled_mivfp4_dot16_f32<(BITS == 41u) ? 1u : 0u>(
        c_tile, rn, k_l, sb_p, is_lane_v2, xf);
  } else if constexpr (BITS == 4u) {
    (void)sb_p; (void)is_lane_v2;
    (void)h_tile;
    const uint2 cw =
        reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
    float d = 0.0f;
#pragma clang loop unroll(full)
    for (uint w = 0u; w < 2u; ++w) {
      const uint v = (w == 0u) ? cw.x : cw.y;
#pragma clang loop unroll(full)
      for (uint b = 0u; b < 4u; ++b) {
        const uint byte_v = (v >> (b * 8u)) & 0xFFu;
        d = fma(xf[w * 8u + b * 2u + 0u],
                float(as_type<half>(ushort(0x6400u | (byte_v & 0x0Fu)))), d);
        d = fma(xf[w * 8u + b * 2u + 1u],
                float(as_type<half>(ushort(0x6400u | (byte_v >> 4u)))), d);
      }
    }
    return d;
  } else if constexpr (BITS == 6u) {
    const uint2 cw =
        reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
    const uint hw =
        reinterpret_cast<device const uint *>(h_tile + ulong(rn) * 16ul)[k_l];
    float d = 0.0f;
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      const uint lo0 = (cw.x >> (j * 4u)) & 0xFu;
      const uint hi0 = (hw >> (j * 2u)) & 3u;
      d = fma(xf[j], float(as_type<half>(ushort(0x6400u | lo0 | (hi0 << 4u)))), d);
    }
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      const uint lo1 = (cw.y >> (j * 4u)) & 0xFu;
      const uint hi1 = (hw >> (16u + j * 2u)) & 3u;
      d = fma(xf[8u + j],
              float(as_type<half>(ushort(0x6400u | lo1 | (hi1 << 4u)))), d);
    }
    return d;
  } else if constexpr (BITS == 5u) {
    const uint2 cw =
        reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
    const uint hw = uint(
        reinterpret_cast<device const ushort *>(h_tile + ulong(rn) * 8ul)[k_l]);
    float d = 0.0f;
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      const uint lo0 = (cw.x >> (j * 4u)) & 0xFu;
      const uint hi0 = (hw >> j) & 1u;
      d = fma(xf[j], float(as_type<half>(ushort(0x6400u | lo0 | (hi0 << 4u)))), d);
    }
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      const uint lo1 = (cw.y >> (j * 4u)) & 0xFu;
      const uint hi1 = (hw >> (8u + j)) & 1u;
      d = fma(xf[8u + j],
              float(as_type<half>(ushort(0x6400u | lo1 | (hi1 << 4u)))), d);
    }
    return d;
  } else if constexpr (BITS == 8u) {
    (void)h_tile;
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
  } else {
    const uint lw =
        reinterpret_cast<device const uint *>(c_tile + ulong(rn) * 16ul)[k_l];
    const ushort hw =
        reinterpret_cast<device const ushort *>(h_tile + ulong(rn) * 8ul)[k_l];
    float d = 0.0f;
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) {
      const uint lo2 = (lw >> (j * 2u)) & 3u;
      const uint hi1 = (uint(hw) >> j) & 1u;
      d = fma(xf[j], float(as_type<half>(ushort(0x6400u | lo2 | (hi1 << 2u)))), d);
    }
    return d;
  }
}

inline float pretiled_affine_dot16_f32_dyn(
    device const uchar *c_tile,
    device const uchar *h_tile,
    uint rn,
    uint bits,
    uint k_l,
    thread const float (&xf)[16],
    uint sb_p = 0u,
    bool is_lane_v2 = true) {
  if (bits == 40u) return pretiled_mivfp4_dot16_f32<0u>(c_tile, rn, k_l, sb_p, is_lane_v2, xf);
  if (bits == 41u) return pretiled_mivfp4_dot16_f32<1u>(c_tile, rn, k_l, sb_p, is_lane_v2, xf);
  if (bits == 4u) return pretiled_affine_dot16_f32<4u>(c_tile, h_tile, rn, k_l, xf);
  if (bits == 6u) return pretiled_affine_dot16_f32<6u>(c_tile, h_tile, rn, k_l, xf);
  if (bits == 8u) return pretiled_affine_dot16_f32<8u>(c_tile, h_tile, rn, k_l, xf);
  if (bits == 5u) return pretiled_affine_dot16_f32<5u>(c_tile, h_tile, rn, k_l, xf);
  return pretiled_affine_dot16_f32<3u>(c_tile, h_tile, rn, k_l, xf);
}

template <bool PROLOGUE_NORM, bool ALLOW_FWHT = false>
__attribute__((always_inline)) inline void pretiled_affine_load16_t1(
    device const bfloat *x,
    device const bfloat *rms_w,
    ulong group_base,
    uint k_l,
    uint lane,
    bool valid_g,
    bool is_lane_v2,
    bool do_fwht,
    float inv_rms,
    float4 off4,
    thread float (&xf)[16],
    thread float &local_sum) {
  float4 v[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  if (valid_g) {
    if (is_lane_v2) {
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x + group_base);
      if constexpr (PROLOGUE_NORM) {
        device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + group_base);
#pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
          const uint idx4 = s * 4u + k_l;
          v[s] = float4(bfloat4(float4(xb4[idx4]) * inv_rms * (float4(wb4[idx4]) + off4)));
        }
      } else {
        (void)rms_w; (void)inv_rms; (void)off4;
#pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
          v[s] = float4(xb4[s * 4u + k_l]);
        }
      }
    } else {
      const ulong x_off = group_base + ulong(k_l) * 16ul;
      device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x + x_off);
      if constexpr (PROLOGUE_NORM) {
        device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + x_off);
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          v[i] = float4(bfloat4(float4(xb4[i]) * inv_rms * (float4(wb4[i]) + off4)));
        }
      } else {
        (void)rms_w; (void)inv_rms; (void)off4;
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          v[i] = float4(xb4[i]);
        }
      }
    }
  }
  if constexpr (ALLOW_FWHT) {
    if (do_fwht) {
      if (is_lane_v2) {
        omlx_m5_fwht64_sub4_pi64(v, lane);
      } else {
        omlx_m5_fwht64_sub4_linear(v, lane);
      }
#pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        v[i] = float4(bfloat4(v[i]));
      }
    }
  } else {
    (void)do_fwht; (void)lane;
  }
  local_sum = 0.0f;
#pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    xf[4u * i + 0u] = v[i].x;
    xf[4u * i + 1u] = v[i].y;
    xf[4u * i + 2u] = v[i].z;
    xf[4u * i + 3u] = v[i].w;
    local_sum += (v[i].x + v[i].y) + (v[i].z + v[i].w);
  }
}

template <uint ROWS_SG, uint BITS, uint BN, bool PROLOGUE_NORM = false, bool EPILOGUE_ADD_SQ = false, bool ALLOW_FWHT = false, bool FORCE_LANE_V2 = false, bool FORCE_FWHT = false>
inline void pretiled_qmv_affine_kl32_impl(
    device const bfloat *x,
    device const uchar *nax_codes,
    device const uchar *nax_high,
    device const uint *nax_sb,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane,
    device const bfloat *rms_w = nullptr,
    float inv_rms = 1.0f,
    float w_off = 0.0f,
    device atomic_uint *rms_sq_buf = nullptr,
    uint sq_slot = 0u,
    threadgroup const half2 *miv_lut = nullptr) {
  static_assert(BN == 16u || BN == 32u, "BN must be 16 or 32");
  static_assert(ROWS_SG == 1u || ROWS_SG == 2u || ROWS_SG == 4u,
                "ROWS_SG must be 1, 2, or 4");
  const uint row_sg = (tg_local * 2u + sg) * ROWS_SG;
  if (row_sg >= n) {
    return;
  }
  const bool is_lane_v2 = FORCE_LANE_V2 ? true : ((k & 0x40000000u) != 0u);
  const bool do_fwht = ALLOW_FWHT && (FORCE_FWHT ? true : ((k & 0x80000000u) != 0u));
  const bool direct_ms = ((BITS == 40u || BITS == 41u) && ((k & 0x20000000u) != 0u));
  const uint k_eff = k & 0x1FFFFFFFu;
  const uint groups = k_eff / 64u;
  const uint tile_n = row_sg / BN;
  const uint rn0 = row_sg % BN;
  const ulong sb_stride = direct_ms ? ulong(((n + BN - 1u) / BN) * BN) : ulong(BN);
  const ulong sb_base = direct_ms ? ulong(row_sg) : (ulong(tile_n) * groups * ulong(BN) + ulong(rn0));
  constexpr ulong code_tile_bytes =
      ulong(BN) * ((BITS == 3u) ? 16ul : ((BITS == 8u) ? 64ul : 32ul));
  constexpr ulong high_tile_bytes =
      ulong(BN) * ((BITS == 3u || BITS == 5u) ? 8ul : ((BITS == 6u) ? 16ul : 0ul));

  const uint g_sub = lane >> 2u; // 0..7 (8 groups of 64 = 512 K-elems/iter!)
  const uint k_l = lane & 3u;    // 0..3 (16 elems = 8B uint2 per lane!)
  float acc[ROWS_SG];
#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    acc[r] = 0.0f;
  }

  const float4 off4 = float4(w_off);
  const ulong tile_base = ulong(tile_n) * groups;
  for (uint g = 0u; g < groups; g += 8u) {
    const uint cur_g = g + g_sub;
    float xf[16];
    float local_sum = 0.0f;
    if constexpr (ALLOW_FWHT) {
      pretiled_affine_load16_t1<PROLOGUE_NORM, true>(
          x, rms_w, ulong(cur_g) * 64ul, k_l, lane, cur_g < groups,
          is_lane_v2, do_fwht, inv_rms, off4, xf, local_sum);
    }
    if (cur_g < groups) {
      if constexpr (!ALLOW_FWHT) {
        pretiled_affine_load16_t1<PROLOGUE_NORM, false>(
            x, rms_w, ulong(cur_g) * 64ul, k_l, lane, true,
            is_lane_v2, false, inv_rms, off4, xf, local_sum);
      }
      const ulong idx = tile_base + cur_g;
      device const uchar *c_tile = nax_codes + idx * code_tile_bytes;
      device const uchar *h_tile = nax_high + idx * high_tile_bytes;
      device const uint *sb_row = nax_sb + sb_base + ulong(cur_g) * sb_stride;
      if constexpr (ROWS_SG == 4u) {
        const uint4 sb4 = *reinterpret_cast<device const uint4 *>(sb_row);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
          const uint sb_p = sb4[r];
          const float sc = as_type<float>((sb_p & 0xFFFFu) << 16u);
          const float d = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
              ? pretiled_mivfp4_dot16_f32_lut(c_tile, rn0 + r, k_l, sb_p, is_lane_v2, xf, miv_lut)
              : pretiled_affine_dot16_f32<BITS>(c_tile, h_tile, rn0 + r, k_l, xf, sb_p, is_lane_v2);
          if constexpr (BITS == 40u || BITS == 41u) {
            acc[r] = fma(sc, d, acc[r]);
          } else {
            const float bi = as_type<float>(sb_p & 0xFFFF0000u) - 1024.0f * sc;
            acc[r] = fma(sc, d, fma(bi, local_sum, acc[r]));
          }
        }
      } else if constexpr (ROWS_SG == 2u) {
        const uint2 sb2 = *reinterpret_cast<device const uint2 *>(sb_row);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const uint sb_p = sb2[r];
          const float sc = as_type<float>((sb_p & 0xFFFFu) << 16u);
          const float d = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
              ? pretiled_mivfp4_dot16_f32_lut(c_tile, rn0 + r, k_l, sb_p, is_lane_v2, xf, miv_lut)
              : pretiled_affine_dot16_f32<BITS>(c_tile, h_tile, rn0 + r, k_l, xf, sb_p, is_lane_v2);
          if constexpr (BITS == 40u || BITS == 41u) {
            acc[r] = fma(sc, d, acc[r]);
          } else {
            const float bi = as_type<float>(sb_p & 0xFFFF0000u) - 1024.0f * sc;
            acc[r] = fma(sc, d, fma(bi, local_sum, acc[r]));
          }
        }
      } else {
        const uint sb_p = *sb_row;
        const float sc = as_type<float>((sb_p & 0xFFFFu) << 16u);
        const float d = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
            ? pretiled_mivfp4_dot16_f32_lut(c_tile, rn0, k_l, sb_p, is_lane_v2, xf, miv_lut)
            : pretiled_affine_dot16_f32<BITS>(c_tile, h_tile, rn0, k_l, xf, sb_p, is_lane_v2);
        if constexpr (BITS == 40u || BITS == 41u) {
          acc[0] = fma(sc, d, acc[0]);
        } else {
          const float bi = as_type<float>(sb_p & 0xFFFF0000u) - 1024.0f * sc;
          acc[0] = fma(sc, d, fma(bi, local_sum, acc[0]));
        }
      }
    }
  }
  if constexpr (EPILOGUE_ADD_SQ) {
    float sg_sq = 0.0f;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < ROWS_SG; ++r) {
      const float v = simd_sum(acc[r]);
      if (lane == 0u && (row_sg + r) < n) {
        const bfloat h_new = bfloat(float(y[row_sg + r]) + float(bfloat(v)));
        y[row_sg + r] = h_new;
        const float hf = float(h_new);
        sg_sq = fma(hf, hf, sg_sq);
      }
    }
    if (lane == 0u) {
      omlx_m5_rms_sq_atomic_add(rms_sq_buf, sq_slot, sg_sq);
    }
  } else {
    (void)rms_sq_buf; (void)sq_slot;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < ROWS_SG; ++r) {
      const float v = simd_sum(acc[r]);
      if (lane == 0u && (row_sg + r) < n) {
        y[row_sg + r] = bfloat(v);
      }
    }
  }
}

template <uint ROWS_SG, uint BITS, bool PROLOGUE_NORM = false, bool ALLOW_FWHT = false>
inline void pretiled_qmv_affine_swiglu_kl32_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const uint *u_sb,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane,
    device const bfloat *rms_w = nullptr,
    float inv_rms = 1.0f,
    float w_off = 0.0f,
    threadgroup const half2 *miv_lut = nullptr) {
  constexpr uint BN = 16u;
  static_assert(ROWS_SG == 2u || ROWS_SG == 4u, "ROWS_SG must be 2 or 4");
  const uint row_sg = (tg_local * 2u + sg) * ROWS_SG;
  if (row_sg >= n) {
    return;
  }
  const bool is_lane_v2 = (k & 0x40000000u) != 0u;
  const bool do_fwht = ALLOW_FWHT && ((k & 0x80000000u) != 0u);
  const bool direct_ms = ((BITS == 40u || BITS == 41u) && ((k & 0x20000000u) != 0u));
  const uint k_eff = k & 0x1FFFFFFFu;
  const uint groups = k_eff / 64u;
  const uint tile_n = row_sg / BN;
  const uint rn0 = row_sg % BN;
  const ulong sb_stride = direct_ms ? ulong(((n + BN - 1u) / BN) * BN) : ulong(BN);
  const ulong sb_base = direct_ms ? ulong(row_sg) : (ulong(tile_n) * groups * ulong(BN) + ulong(rn0));
  constexpr ulong c_tile_bytes =
      ulong(BN) * ((BITS == 3u) ? 16ul : ((BITS == 8u) ? 64ul : 32ul));
  constexpr ulong h_tile_bytes =
      ulong(BN) * ((BITS == 3u || BITS == 5u) ? 8ul : ((BITS == 6u) ? 16ul : 0ul));

  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  float acc_g[ROWS_SG], acc_u[ROWS_SG];
#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    acc_g[r] = 0.0f;
    acc_u[r] = 0.0f;
  }

  const float4 off4 = float4(w_off);
  const ulong tile_base = ulong(tile_n) * groups;
  for (uint g = 0u; g < groups; g += 8u) {
    const uint cur_g = g + g_sub;
    float xf[16];
    float local_sum = 0.0f;
    if constexpr (ALLOW_FWHT) {
      pretiled_affine_load16_t1<PROLOGUE_NORM, true>(
          x, rms_w, ulong(cur_g) * 64ul, k_l, lane, cur_g < groups,
          is_lane_v2, do_fwht, inv_rms, off4, xf, local_sum);
    }
    if (cur_g < groups) {
      if constexpr (!ALLOW_FWHT) {
        pretiled_affine_load16_t1<PROLOGUE_NORM, false>(
            x, rms_w, ulong(cur_g) * 64ul, k_l, lane, true,
            is_lane_v2, false, inv_rms, off4, xf, local_sum);
      }
      const ulong idx = tile_base + cur_g;
      device const uchar *gc_t = g_codes + idx * c_tile_bytes;
      device const uchar *gh_t = g_high + idx * h_tile_bytes;
      device const uchar *uc_t = u_codes + idx * c_tile_bytes;
      device const uchar *uh_t = u_high + idx * h_tile_bytes;
      if constexpr (ROWS_SG == 4u) {
        const uint4 gp4 = *reinterpret_cast<device const uint4 *>(g_sb + sb_base + ulong(cur_g) * sb_stride);
        const uint4 up4 = *reinterpret_cast<device const uint4 *>(u_sb + sb_base + ulong(cur_g) * sb_stride);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
          const uint gp = gp4[r];
          const uint up = up4[r];
          const float gsc = as_type<float>((gp & 0xFFFFu) << 16u);
          const float usc = as_type<float>((up & 0xFFFFu) << 16u);
          const float gd = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
              ? pretiled_mivfp4_dot16_f32_lut(gc_t, rn0 + r, k_l, gp, is_lane_v2, xf, miv_lut)
              : pretiled_affine_dot16_f32<BITS>(gc_t, gh_t, rn0 + r, k_l, xf, gp, is_lane_v2);
          const float ud = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
              ? pretiled_mivfp4_dot16_f32_lut(uc_t, rn0 + r, k_l, up, is_lane_v2, xf, miv_lut)
              : pretiled_affine_dot16_f32<BITS>(uc_t, uh_t, rn0 + r, k_l, xf, up, is_lane_v2);
          if constexpr (BITS == 40u || BITS == 41u) {
            acc_g[r] = fma(gsc, gd, acc_g[r]);
            acc_u[r] = fma(usc, ud, acc_u[r]);
          } else {
            const float gbi = as_type<float>(gp & 0xFFFF0000u) - 1024.0f * gsc;
            const float ubi = as_type<float>(up & 0xFFFF0000u) - 1024.0f * usc;
            acc_g[r] = fma(gsc, gd, fma(gbi, local_sum, acc_g[r]));
            acc_u[r] = fma(usc, ud, fma(ubi, local_sum, acc_u[r]));
          }
        }
      } else {
        const uint2 gp2 = *reinterpret_cast<device const uint2 *>(g_sb + sb_base + ulong(cur_g) * sb_stride);
        const uint2 up2 = *reinterpret_cast<device const uint2 *>(u_sb + sb_base + ulong(cur_g) * sb_stride);
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const uint gp = gp2[r];
          const uint up = up2[r];
          const float gsc = as_type<float>((gp & 0xFFFFu) << 16u);
          const float usc = as_type<float>((up & 0xFFFFu) << 16u);
          const float gd = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
              ? pretiled_mivfp4_dot16_f32_lut(gc_t, rn0 + r, k_l, gp, is_lane_v2, xf, miv_lut)
              : pretiled_affine_dot16_f32<BITS>(gc_t, gh_t, rn0 + r, k_l, xf, gp, is_lane_v2);
          const float ud = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
              ? pretiled_mivfp4_dot16_f32_lut(uc_t, rn0 + r, k_l, up, is_lane_v2, xf, miv_lut)
              : pretiled_affine_dot16_f32<BITS>(uc_t, uh_t, rn0 + r, k_l, xf, up, is_lane_v2);
          if constexpr (BITS == 40u || BITS == 41u) {
            acc_g[r] = fma(gsc, gd, acc_g[r]);
            acc_u[r] = fma(usc, ud, acc_u[r]);
          } else {
            const float gbi = as_type<float>(gp & 0xFFFF0000u) - 1024.0f * gsc;
            const float ubi = as_type<float>(up & 0xFFFF0000u) - 1024.0f * usc;
            acc_g[r] = fma(gsc, gd, fma(gbi, local_sum, acc_g[r]));
            acc_u[r] = fma(usc, ud, fma(ubi, local_sum, acc_u[r]));
          }
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    const float gs = simd_sum(acc_g[r]);
    const float us = simd_sum(acc_u[r]);
    if (lane == 0u && (row_sg + r) < n) {
      const float gv = float(bfloat(gs));
      const float uv = float(bfloat(us));
      y[row_sg + r] = bfloat((gv / (1.0f + exp(-gv))) * uv);
    }
  }
}

template <uint ROWS_SG, bool PROLOGUE_NORM = false>
inline void pretiled_qmv_affine_swiglu_kl32_mixed_fallback(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const uint *u_sb,
    device bfloat *y,
    uint n,
    uint k,
    uint g_bits,
    uint u_bits,
    uint tg_local,
    uint sg,
    uint lane,
    device const bfloat *rms_w = nullptr,
    float inv_rms = 1.0f,
    float w_off = 0.0f) {
  const uint bn = (n >= 65536u) ? 32u : 16u;
  const uint row_sg = (tg_local * 2u + sg) * ROWS_SG;
  if (row_sg >= n) {
    return;
  }
  const bool is_lane_v2 = (k & 0x40000000u) != 0u;
  const bool do_fwht = (k & 0x80000000u) != 0u;
  const bool direct_ms_flag = (k & 0x20000000u) != 0u;
  const bool g_direct = direct_ms_flag && (g_bits == 40u || g_bits == 41u);
  const bool u_direct = direct_ms_flag && (u_bits == 40u || u_bits == 41u);
  const uint k_eff = k & 0x1FFFFFFFu;
  const uint groups = k_eff / 64u;
  const uint tile_n = row_sg / bn;
  const uint rn0 = row_sg % bn;
  const ulong padded_n = ulong(((n + bn - 1u) / bn) * bn);
  const ulong g_sb_stride = g_direct ? padded_n : ulong(bn);
  const ulong g_sb_base = g_direct ? ulong(row_sg) : (ulong(tile_n) * groups * ulong(bn) + ulong(rn0));
  const ulong u_sb_stride = u_direct ? padded_n : ulong(bn);
  const ulong u_sb_base = u_direct ? ulong(row_sg) : (ulong(tile_n) * groups * ulong(bn) + ulong(rn0));
  const ulong gc_tile_bytes =
      ulong(bn) * ((g_bits == 3u) ? 16ul : ((g_bits == 8u) ? 64ul : 32ul));
  const ulong gh_tile_bytes =
      ulong(bn) * ((g_bits == 3u || g_bits == 5u) ? 8ul : ((g_bits == 6u) ? 16ul : 0ul));
  const ulong uc_tile_bytes =
      ulong(bn) * ((u_bits == 3u) ? 16ul : ((u_bits == 8u) ? 64ul : 32ul));
  const ulong uh_tile_bytes =
      ulong(bn) * ((u_bits == 3u || u_bits == 5u) ? 8ul : ((u_bits == 6u) ? 16ul : 0ul));

  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  float acc_g[ROWS_SG], acc_u[ROWS_SG];
#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    acc_g[r] = 0.0f;
    acc_u[r] = 0.0f;
  }

  const float4 off4 = float4(w_off);
  const ulong tile_base = ulong(tile_n) * groups;
  for (uint g = 0u; g < groups; g += 8u) {
    const uint cur_g = g + g_sub;
    float xf[16];
    float local_sum = 0.0f;
    pretiled_affine_load16_t1<PROLOGUE_NORM, true>(
        x, rms_w, ulong(cur_g) * 64ul, k_l, lane, cur_g < groups,
        is_lane_v2, do_fwht, inv_rms, off4, xf, local_sum);
    if (cur_g < groups) {
      const ulong idx = tile_base + cur_g;
      device const uchar *gc_t = g_codes + idx * gc_tile_bytes;
      device const uchar *gh_t = g_high + idx * gh_tile_bytes;
      device const uchar *uc_t = u_codes + idx * uc_tile_bytes;
      device const uchar *uh_t = u_high + idx * uh_tile_bytes;
      device const uint *gsb_r = g_sb + g_sb_base + ulong(cur_g) * g_sb_stride;
      device const uint *usb_r = u_sb + u_sb_base + ulong(cur_g) * u_sb_stride;
#pragma clang loop unroll(full)
      for (uint r = 0u; r < ROWS_SG; ++r) {
        const uint gp = gsb_r[r];
        const uint up = usb_r[r];
        const float gsc = as_type<float>((gp & 0xFFFFu) << 16u);
        const float usc = as_type<float>((up & 0xFFFFu) << 16u);
        const float gd = pretiled_affine_dot16_f32_dyn(gc_t, gh_t, rn0 + r, g_bits, k_l, xf, gp, is_lane_v2);
        const float ud = pretiled_affine_dot16_f32_dyn(uc_t, uh_t, rn0 + r, u_bits, k_l, xf, up, is_lane_v2);
        if (g_bits == 40u || g_bits == 41u) {
          acc_g[r] = fma(gsc, gd, acc_g[r]);
        } else {
          const float gbi = as_type<float>(gp & 0xFFFF0000u) - 1024.0f * gsc;
          acc_g[r] = fma(gsc, gd, fma(gbi, local_sum, acc_g[r]));
        }
        if (u_bits == 40u || u_bits == 41u) {
          acc_u[r] = fma(usc, ud, acc_u[r]);
        } else {
          const float ubi = as_type<float>(up & 0xFFFF0000u) - 1024.0f * usc;
          acc_u[r] = fma(usc, ud, fma(ubi, local_sum, acc_u[r]));
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0u; r < ROWS_SG; ++r) {
    const float gs = simd_sum(acc_g[r]);
    const float us = simd_sum(acc_u[r]);
    if (lane == 0u && (row_sg + r) < n) {
      const float gv = float(bfloat(gs));
      const float uv = float(bfloat(us));
      y[row_sg + r] = bfloat((gv / (1.0f + exp(-gv))) * uv);
    }
  }
}

template <uint ROWS_SG>
inline void pretiled_qmv_affine_kl32_bn16_dispatch(
    device const bfloat *x,
    device const uchar *c,
    device const uchar *h,
    device const uint *sb,
    device bfloat *y,
    uint n,
    uint k,
    uint bits,
    uint tg_l,
    uint sg,
    uint lane) {
  if (bits == 40u) {
    pretiled_qmv_affine_kl32_impl<ROWS_SG, 40u, 16u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
  } else if (bits == 41u) {
    pretiled_qmv_affine_kl32_impl<ROWS_SG, 41u, 16u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
  } else if (bits == 4u) {
    pretiled_qmv_affine_kl32_impl<ROWS_SG, 4u, 16u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
  } else if (bits == 6u) {
    pretiled_qmv_affine_kl32_impl<ROWS_SG, 6u, 16u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
  } else if (bits == 8u) {
    pretiled_qmv_affine_kl32_impl<ROWS_SG, 8u, 16u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
  } else if (bits == 5u) {
    pretiled_qmv_affine_kl32_impl<ROWS_SG, 5u, 16u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
  } else {
    pretiled_qmv_affine_kl32_impl<ROWS_SG, 3u, 16u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
  }
}

template <uint ROWS_SG>
inline void pretiled_qmv_affine_kl32_dispatch(
    device const bfloat *x,
    device const uchar *c,
    device const uchar *h,
    device const uint *sb,
    device bfloat *y,
    uint n,
    uint k,
    uint bits,
    uint tg_l,
    uint sg,
    uint lane) {
  if (n >= 65536u) {
    if (bits == 40u) {
      pretiled_qmv_affine_kl32_impl<ROWS_SG, 40u, 32u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
    } else if (bits == 41u) {
      pretiled_qmv_affine_kl32_impl<ROWS_SG, 41u, 32u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
    } else if (bits == 6u) {
      pretiled_qmv_affine_kl32_impl<ROWS_SG, 6u, 32u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
    } else if (bits == 4u) {
      pretiled_qmv_affine_kl32_impl<ROWS_SG, 4u, 32u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
    } else if (bits == 8u) {
      pretiled_qmv_affine_kl32_impl<ROWS_SG, 8u, 32u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
    } else if (bits == 5u) {
      pretiled_qmv_affine_kl32_impl<ROWS_SG, 5u, 32u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
    } else {
      pretiled_qmv_affine_kl32_impl<ROWS_SG, 3u, 32u, false, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane);
    }
  } else {
    pretiled_qmv_affine_kl32_bn16_dispatch<ROWS_SG>(x, c, h, sb, y, n, k, bits, tg_l, sg, lane);
  }
}

#define OMLX_M5_DEF_AFFINE_T1_SPEC(NAME, ROWS_SG, BITS, BN)                      \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c [[buffer(1)]],                                      \
      device const uchar *h [[buffer(2)]],                                      \
      device const uint *sb [[buffer(3)]],                                      \
      device bfloat *y [[buffer(4)]],                                           \
      constant PretiledQmvAffineParams &p [[buffer(5)]],                        \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    if (p.n1 == 0u) return;                                                     \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    pretiled_qmv_affine_kl32_impl<ROWS_SG, BITS, BN>(                           \
        x, c, h, sb, y, p.n0, p.k, tg.x, sg, lane,                              \
        nullptr, 1.0f, 0.0f, nullptr, 0u,                                       \
        (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr);                  \
  }

OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q4_bn16_r4_t1, 4u, 4u, 16u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q4_bn16_r2_t1, 2u, 4u, 16u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q4_bn16_r1_t1, 1u, 4u, 16u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q4_bn32_r4_t1, 4u, 4u, 32u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q5_bn16_r4_t1, 4u, 5u, 16u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q5_bn16_r2_t1, 2u, 5u, 16u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q5_bn16_r1_t1, 1u, 5u, 16u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q5_bn32_r4_t1, 4u, 5u, 32u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q6_bn16_r4_t1, 4u, 6u, 16u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q6_bn16_r2_t1, 2u, 6u, 16u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q6_bn16_r1_t1, 1u, 6u, 16u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q6_bn32_r4_t1, 4u, 6u, 32u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn16_r4_t1, 4u, 8u, 16u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn16_r2_t1, 2u, 8u, 16u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn16_r1_t1, 1u, 8u, 16u)
OMLX_M5_DEF_AFFINE_T1_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn32_r4_t1, 4u, 8u, 32u)

#define OMLX_M5_DEF_AFFINE_FWHT_T1_SPEC(NAME, ROWS_SG, BITS, BN)                \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c [[buffer(1)]],                                      \
      device const uchar *h [[buffer(2)]],                                      \
      device const uint *sb [[buffer(3)]],                                      \
      device bfloat *y [[buffer(4)]],                                           \
      constant PretiledQmvAffineParams &p [[buffer(5)]],                        \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    if (p.n1 == 0u) return;                                                     \
    pretiled_qmv_affine_kl32_impl<ROWS_SG, BITS, BN, false, false, true, true, true>( \
        x, c, h, sb, y, p.n0, p.k, tg.x, sg, lane);                             \
  }

OMLX_M5_DEF_AFFINE_FWHT_T1_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn16_r4_fwht_t1, 4u, 8u, 16u)
OMLX_M5_DEF_AFFINE_FWHT_T1_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn16_r2_fwht_t1, 2u, 8u, 16u)
OMLX_M5_DEF_AFFINE_FWHT_T1_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn16_r1_fwht_t1, 1u, 8u, 16u)

#define OMLX_M5_DEF_MIVFP4_T1_SPEC(NAME, ROWS_SG, BITS, BN, FWHT_MODE)          \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c [[buffer(1)]],                                      \
      device const uchar *h [[buffer(2)]],                                      \
      device const uint *sb [[buffer(3)]],                                      \
      device bfloat *y [[buffer(4)]],                                           \
      constant PretiledQmvAffineParams &p [[buffer(5)]],                        \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    (void)h;                                                                    \
    if (p.n1 == 0u) return;                                                     \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    pretiled_qmv_mivfp4_kl32_impl<ROWS_SG, BN, FWHT_MODE>(                      \
        x, c, sb, y, p.n0, p.k, tg.x, sg, lane, miv_lut_buf);                   \
  }

OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r4_t1, 4u, 40u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r2_t1, 2u, 40u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r1_t1, 1u, 40u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r4_fwht_t1, 4u, 40u, 16u, 1u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r2_fwht_t1, 2u, 40u, 16u, 1u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r1_fwht_t1, 1u, 40u, 16u, 1u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn32_r4_t1, 4u, 40u, 32u, 0u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn32_r2_t1, 2u, 40u, 32u, 0u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn32_r4_fwht_t1, 4u, 40u, 32u, 1u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_t1, 4u, 41u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_t1, 2u, 41u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r1_t1, 1u, 41u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_fwht_t1, 4u, 41u, 16u, 1u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_fwht_t1, 2u, 41u, 16u, 1u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r1_fwht_t1, 1u, 41u, 16u, 1u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn32_r4_t1, 4u, 41u, 32u, 0u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn32_r2_t1, 2u, 41u, 32u, 0u)
OMLX_M5_DEF_MIVFP4_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn32_r4_fwht_t1, 4u, 41u, 32u, 1u)

#define OMLX_M5_DEF_AFFINE_SWIGLU_T1_SPEC(NAME, ROWS_SG, BITS)                   \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *gc [[buffer(1)]],                                     \
      device const uchar *gh [[buffer(2)]],                                     \
      device const uint *gsb [[buffer(3)]],                                     \
      device const uchar *uc [[buffer(4)]],                                     \
      device const uchar *uh [[buffer(5)]],                                     \
      device const uint *usb [[buffer(6)]],                                     \
      device bfloat *y [[buffer(7)]],                                           \
      constant PretiledQmvAffineParams &p [[buffer(8)]],                        \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    if (p.n1 == 0u) return;                                                     \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    pretiled_qmv_affine_swiglu_kl32_impl<ROWS_SG, BITS>(                        \
        x, gc, gh, gsb, uc, uh, usb, y, p.n0, p.k, tg.x, sg, lane,              \
        nullptr, 1.0f, 0.0f,                                                    \
        (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr);                  \
  }

OMLX_M5_DEF_AFFINE_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q4_r4_t1, 4u, 4u)
OMLX_M5_DEF_AFFINE_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q4_r2_t1, 2u, 4u)
OMLX_M5_DEF_AFFINE_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q5_r4_t1, 4u, 5u)
OMLX_M5_DEF_AFFINE_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q5_r2_t1, 2u, 5u)
OMLX_M5_DEF_AFFINE_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q6_r4_t1, 4u, 6u)
OMLX_M5_DEF_AFFINE_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q6_r2_t1, 2u, 6u)
OMLX_M5_DEF_AFFINE_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q8_r4_t1, 4u, 8u)
OMLX_M5_DEF_AFFINE_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q8_r2_t1, 2u, 8u)

#define OMLX_M5_DEF_MIVFP4_SWIGLU_T1_SPEC(NAME, ROWS_SG, BITS, FWHT_MODE)       \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *gc [[buffer(1)]],                                     \
      device const uchar *gh [[buffer(2)]],                                     \
      device const uint *gsb [[buffer(3)]],                                     \
      device const uchar *uc [[buffer(4)]],                                     \
      device const uchar *uh [[buffer(5)]],                                     \
      device const uint *usb [[buffer(6)]],                                     \
      device bfloat *y [[buffer(7)]],                                           \
      constant PretiledQmvAffineParams &p [[buffer(8)]],                        \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    (void)gh; (void)uh;                                                         \
    if (p.n1 == 0u) return;                                                     \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    pretiled_qmv_mivfp4_swiglu_kl32_impl<ROWS_SG, FWHT_MODE>(                   \
        x, gc, gsb, uc, usb, y, p.n0, p.k, tg.x, sg, lane, miv_lut_buf);        \
  }

OMLX_M5_DEF_MIVFP4_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_swiglu_r4_t1, 4u, 40u, 0u)
OMLX_M5_DEF_MIVFP4_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_swiglu_r2_t1, 2u, 40u, 0u)
OMLX_M5_DEF_MIVFP4_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_swiglu_r2_fwht_t1, 2u, 40u, 1u)
OMLX_M5_DEF_MIVFP4_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_swiglu_r4_t1, 4u, 41u, 0u)
OMLX_M5_DEF_MIVFP4_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_swiglu_r2_t1, 2u, 41u, 0u)
OMLX_M5_DEF_MIVFP4_SWIGLU_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_swiglu_r2_fwht_t1, 2u, 41u, 1u)

template <uint ROWS_SG>
inline void pretiled_qmv_affine_kl32_bn16_q456_dispatch(
    device const bfloat *x,
    device const uchar *c,
    device const uchar *h,
    device const uint *sb,
    device bfloat *y,
    uint n,
    uint k,
    uint bits,
    uint tg_l,
    uint sg,
    uint lane) {
  if (bits == 5u) {
    pretiled_qmv_affine_kl32_impl<ROWS_SG, 5u, 16u>(x, c, h, sb, y, n, k, tg_l, sg, lane);
  } else if (bits == 4u) {
    pretiled_qmv_affine_kl32_impl<ROWS_SG, 4u, 16u>(x, c, h, sb, y, n, k, tg_l, sg, lane);
  } else {
    pretiled_qmv_affine_kl32_impl<ROWS_SG, 6u, 16u>(x, c, h, sb, y, n, k, tg_l, sg, lane);
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_t1(
    device const bfloat *x [[buffer(0)]],
    device const uchar *nax_codes [[buffer(1)]],
    device const uchar *nax_high [[buffer(2)]],
    device const uint *nax_sb [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant PretiledQmvAffineParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.n1 == 0u) {
    return;
  }
  const uint bits = p.bits & 0xFFu;
  if (p.n0 >= 2048u) {
    pretiled_qmv_affine_kl32_dispatch<4u>(
        x, nax_codes, nax_high, nax_sb, y, p.n0, p.k, bits, tg.x, sg, lane);
  } else {
    pretiled_qmv_affine_kl32_dispatch<2u>(
        x, nax_codes, nax_high, nax_sb, y, p.n0, p.k, bits, tg.x, sg, lane);
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_swiglu_t1(
    device const bfloat *x [[buffer(0)]],
    device const uchar *g_codes [[buffer(1)]],
    device const uchar *g_high [[buffer(2)]],
    device const uint *g_sb [[buffer(3)]],
    device const uchar *u_codes [[buffer(4)]],
    device const uchar *u_high [[buffer(5)]],
    device const uint *u_sb [[buffer(6)]],
    device bfloat *y [[buffer(7)]],
    constant PretiledQmvAffineParams &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.n1 == 0u) {
    return;
  }
  const uint g_bits = p.bits & 0xFFu;
  const uint u_hi = (p.bits >> 8u) & 0xFFu;
  const uint u_bits = (u_hi != 0u) ? u_hi : g_bits;
  if (p.n0 >= 2048u) {
    if (g_bits == u_bits && p.n0 < 65536u) {
      if (g_bits == 40u) { pretiled_qmv_affine_swiglu_kl32_impl<4u, 40u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
      if (g_bits == 41u) { pretiled_qmv_affine_swiglu_kl32_impl<4u, 41u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
      if (g_bits == 4u) { pretiled_qmv_affine_swiglu_kl32_impl<4u, 4u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
      if (g_bits == 6u) { pretiled_qmv_affine_swiglu_kl32_impl<4u, 6u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
      if (g_bits == 8u) { pretiled_qmv_affine_swiglu_kl32_impl<4u, 8u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
      if (g_bits == 5u) { pretiled_qmv_affine_swiglu_kl32_impl<4u, 5u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
      if (g_bits == 3u) { pretiled_qmv_affine_swiglu_kl32_impl<4u, 3u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
    }
    pretiled_qmv_affine_swiglu_kl32_mixed_fallback<4u>(
        x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, g_bits, u_bits, tg.x, sg, lane);
  } else {
    if (g_bits == u_bits && p.n0 < 65536u) {
      if (g_bits == 40u) { pretiled_qmv_affine_swiglu_kl32_impl<2u, 40u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
      if (g_bits == 41u) { pretiled_qmv_affine_swiglu_kl32_impl<2u, 41u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
      if (g_bits == 4u) { pretiled_qmv_affine_swiglu_kl32_impl<2u, 4u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
      if (g_bits == 6u) { pretiled_qmv_affine_swiglu_kl32_impl<2u, 6u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
      if (g_bits == 8u) { pretiled_qmv_affine_swiglu_kl32_impl<2u, 8u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
      if (g_bits == 5u) { pretiled_qmv_affine_swiglu_kl32_impl<2u, 5u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
      if (g_bits == 3u) { pretiled_qmv_affine_swiglu_kl32_impl<2u, 3u>(x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, tg.x, sg, lane); return; }
    }
    pretiled_qmv_affine_swiglu_kl32_mixed_fallback<2u>(
        x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p.n0, p.k, g_bits, u_bits, tg.x, sg, lane);
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_concat2_t1(
    device const bfloat *x [[buffer(0)]],
    device const uchar *c0 [[buffer(1)]],
    device const uchar *h0 [[buffer(2)]],
    device const uint *sb0 [[buffer(3)]],
    device const uchar *c1 [[buffer(4)]],
    device const uchar *h1 [[buffer(5)]],
    device const uint *sb1 [[buffer(6)]],
    device bfloat *y0 [[buffer(7)]],
    device bfloat *y1 [[buffer(8)]],
    constant PretiledQmvAffineParams &p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b0 = p.bits & 0xFFu;
  const uint b1_raw = (p.bits >> 8u) & 0xFFu;
  const uint b1 = (b1_raw != 0u) ? b1_raw : b0;
  if ((p.n0 + p.n1) >= 2048u) {
    const uint tgs0 = (p.n0 + 7u) / 8u;
    const bool s0_sel = (tg.x < tgs0);
    pretiled_qmv_affine_kl32_bn16_dispatch<4u>(
        x, s0_sel ? c0 : c1, s0_sel ? h0 : h1, s0_sel ? sb0 : sb1,
        s0_sel ? y0 : y1, s0_sel ? p.n0 : p.n1, p.k, s0_sel ? b0 : b1,
        s0_sel ? tg.x : (tg.x - tgs0), sg, lane);
  } else {
    const uint tgs0 = (p.n0 + 3u) / 4u;
    const bool s0_sel = (tg.x < tgs0);
    pretiled_qmv_affine_kl32_bn16_dispatch<2u>(
        x, s0_sel ? c0 : c1, s0_sel ? h0 : h1, s0_sel ? sb0 : sb1,
        s0_sel ? y0 : y1, s0_sel ? p.n0 : p.n1, p.k, s0_sel ? b0 : b1,
        s0_sel ? tg.x : (tg.x - tgs0), sg, lane);
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_concat2_q8_r4_t1(
    device const bfloat *x [[buffer(0)]],
    device const uchar *c0 [[buffer(1)]],
    device const uchar *h0 [[buffer(2)]],
    device const uint *sb0 [[buffer(3)]],
    device const uchar *c1 [[buffer(4)]],
    device const uchar *h1 [[buffer(5)]],
    device const uint *sb1 [[buffer(6)]],
    device bfloat *y0 [[buffer(7)]],
    device bfloat *y1 [[buffer(8)]],
    constant PretiledQmvAffineParams &p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint tgs0 = (p.n0 + 7u) / 8u;
  const bool s0_sel = (tg.x < tgs0);
  pretiled_qmv_affine_kl32_impl<4u, 8u, 16u>(
      x, s0_sel ? c0 : c1, s0_sel ? h0 : h1, s0_sel ? sb0 : sb1,
      s0_sel ? y0 : y1, s0_sel ? p.n0 : p.n1, p.k,
      s0_sel ? tg.x : (tg.x - tgs0), sg, lane);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_concat3_t1(
    device const bfloat *x [[buffer(0)]],
    device const uchar *c0 [[buffer(1)]],
    device const uchar *h0 [[buffer(2)]],
    device const uint *sb0 [[buffer(3)]],
    device const uchar *c1 [[buffer(4)]],
    device const uchar *h1 [[buffer(5)]],
    device const uint *sb1 [[buffer(6)]],
    device const uchar *c2 [[buffer(7)]],
    device const uchar *h2 [[buffer(8)]],
    device const uint *sb2 [[buffer(9)]],
    device bfloat *y0 [[buffer(10)]],
    device bfloat *y1 [[buffer(11)]],
    device bfloat *y2 [[buffer(12)]],
    constant PretiledQmvAffineParams &p [[buffer(13)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint b0 = p.bits & 0xFFu;
  const uint b1_raw = (p.bits >> 8u) & 0xFFu;
  const uint b2_raw = (p.bits >> 16u) & 0xFFu;
  const uint b1 = (b1_raw != 0u) ? b1_raw : b0;
  const uint b2 = (b2_raw != 0u) ? b2_raw : b0;
  if ((p.n0 + p.n1 + p.n2) >= 2048u) {
    const uint tgs0 = (p.n0 + 7u) / 8u;
    const uint tgs1 = (p.n1 + 7u) / 8u;
    device const uchar *cs = (tg.x < tgs0) ? c0 : ((tg.x < tgs0 + tgs1) ? c1 : c2);
    device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : h2);
    device const uint *sbs = (tg.x < tgs0) ? sb0 : ((tg.x < tgs0 + tgs1) ? sb1 : sb2);
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2);
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2);
    const uint bs = (tg.x < tgs0) ? b0 : ((tg.x < tgs0 + tgs1) ? b1 : b2);
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1));
    pretiled_qmv_affine_kl32_bn16_dispatch<4u>(x, cs, hs, sbs, ys, ns, p.k, bs, tgl, sg, lane);
  } else {
    const uint tgs0 = (p.n0 + 3u) / 4u;
    const uint tgs1 = (p.n1 + 3u) / 4u;
    device const uchar *cs = (tg.x < tgs0) ? c0 : ((tg.x < tgs0 + tgs1) ? c1 : c2);
    device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : h2);
    device const uint *sbs = (tg.x < tgs0) ? sb0 : ((tg.x < tgs0 + tgs1) ? sb1 : sb2);
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2);
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2);
    const uint bs = (tg.x < tgs0) ? b0 : ((tg.x < tgs0 + tgs1) ? b1 : b2);
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1));
    pretiled_qmv_affine_kl32_bn16_dispatch<2u>(x, cs, hs, sbs, ys, ns, p.k, bs, tgl, sg, lane);
  }
}

#define OMLX_M5_DEF_AFFINE_CONCAT3_Q456_SPEC(NAME, ROWS_SG)                      \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c0 [[buffer(1)]],                                     \
      device const uchar *h0 [[buffer(2)]],                                     \
      device const uint *sb0 [[buffer(3)]],                                     \
      device const uchar *c1 [[buffer(4)]],                                     \
      device const uchar *h1 [[buffer(5)]],                                     \
      device const uint *sb1 [[buffer(6)]],                                     \
      device const uchar *c2 [[buffer(7)]],                                     \
      device const uchar *h2 [[buffer(8)]],                                     \
      device const uint *sb2 [[buffer(9)]],                                     \
      device bfloat *y0 [[buffer(10)]],                                         \
      device bfloat *y1 [[buffer(11)]],                                         \
      device bfloat *y2 [[buffer(12)]],                                         \
      constant PretiledQmvAffineParams &p [[buffer(13)]],                       \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint b0 = p.bits & 0xFFu;                                             \
    const uint b1_r = (p.bits >> 8u) & 0xFFu;                                   \
    const uint b2_r = (p.bits >> 16u) & 0xFFu;                                  \
    const uint b1 = (b1_r != 0u) ? b1_r : b0;                                   \
    const uint b2 = (b2_r != 0u) ? b2_r : b0;                                   \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    device const uchar *cs = (tg.x < tgs0) ? c0 : ((tg.x < tgs0 + tgs1) ? c1 : c2); \
    device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : h2); \
    device const uint *sbs = (tg.x < tgs0) ? sb0 : ((tg.x < tgs0 + tgs1) ? sb1 : sb2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2); \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint bs = (tg.x < tgs0) ? b0 : ((tg.x < tgs0 + tgs1) ? b1 : b2);     \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    pretiled_qmv_affine_kl32_bn16_q456_dispatch<ROWS_SG>(x, cs, hs, sbs, ys, ns, p.k, bs, tgl, sg, lane); \
  }

OMLX_M5_DEF_AFFINE_CONCAT3_Q456_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q456_r4_t1, 4u)
OMLX_M5_DEF_AFFINE_CONCAT3_Q456_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q456_r2_t1, 2u)

#define OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_SPEC(NAME, ROWS_SG, BITS)                \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c0 [[buffer(1)]],                                     \
      device const uchar *h0 [[buffer(2)]],                                     \
      device const uint *sb0 [[buffer(3)]],                                     \
      device const uchar *c1 [[buffer(4)]],                                     \
      device const uchar *h1 [[buffer(5)]],                                     \
      device const uint *sb1 [[buffer(6)]],                                     \
      device const uchar *c2 [[buffer(7)]],                                     \
      device const uchar *h2 [[buffer(8)]],                                     \
      device const uint *sb2 [[buffer(9)]],                                     \
      device bfloat *y0 [[buffer(10)]],                                         \
      device bfloat *y1 [[buffer(11)]],                                         \
      device bfloat *y2 [[buffer(12)]],                                         \
      constant PretiledQmvAffineParams &p [[buffer(13)]],                       \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    device const uchar *cs = (tg.x < tgs0) ? c0 : ((tg.x < tgs0 + tgs1) ? c1 : c2); \
    device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : h2); \
    device const uint *sbs = (tg.x < tgs0) ? sb0 : ((tg.x < tgs0 + tgs1) ? sb1 : sb2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2); \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    pretiled_qmv_affine_kl32_impl<ROWS_SG, BITS, 16u>(x, cs, hs, sbs, ys, ns, p.k, tgl, sg, lane, \
        nullptr, 1.0f, 0.0f, nullptr, 0u, (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr); \
  }

OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q4_r4_t1, 4u, 4u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q5_r4_t1, 4u, 5u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q6_r4_t1, 4u, 6u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q8_r4_t1, 4u, 8u)

#define OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(NAME, ROWS_SG, BITS, FWHT_MODE, HYBRID_Q8) \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c0 [[buffer(1)]],                                     \
      device const uchar *h0 [[buffer(2)]],                                     \
      device const uint *sb0 [[buffer(3)]],                                     \
      device const uchar *c1 [[buffer(4)]],                                     \
      device const uchar *h1 [[buffer(5)]],                                     \
      device const uint *sb1 [[buffer(6)]],                                     \
      device const uchar *c2 [[buffer(7)]],                                     \
      device const uchar *h2 [[buffer(8)]],                                     \
      device const uint *sb2 [[buffer(9)]],                                     \
      device bfloat *y0 [[buffer(10)]],                                         \
      device bfloat *y1 [[buffer(11)]],                                         \
      device bfloat *y2 [[buffer(12)]],                                         \
      constant PretiledQmvAffineParams &p [[buffer(13)]],                       \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    device const uchar *cs = (tg.x < tgs0) ? c0 : ((tg.x < tgs0 + tgs1) ? c1 : c2); \
    device const uint *sbs = (tg.x < tgs0) ? sb0 : ((tg.x < tgs0 + tgs1) ? sb1 : sb2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2);  \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    if constexpr (HYBRID_Q8) {                                                  \
      const uint b0 = p.bits & 0xFFu;                                           \
      const uint b1_r = (p.bits >> 8u) & 0xFFu;                                 \
      const uint b2_r = (p.bits >> 16u) & 0xFFu;                                \
      const uint b1 = (b1_r != 0u) ? b1_r : b0;                                 \
      const uint b2 = (b2_r != 0u) ? b2_r : b0;                                 \
      device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : h2); \
      const uint bs = (tg.x < tgs0) ? b0 : ((tg.x < tgs0 + tgs1) ? b1 : b2);    \
      if (bs == 8u) {                                                           \
        pretiled_qmv_affine_kl32_impl<ROWS_SG, 8u, 16u, false, false, (FWHT_MODE != 0u)>(x, cs, hs, sbs, ys, ns, p.k, tgl, sg, lane); \
        return;                                                                 \
      }                                                                         \
    } else {                                                                    \
      (void)h0; (void)h1; (void)h2;                                             \
    }                                                                           \
    pretiled_qmv_mivfp4_kl32_impl<ROWS_SG, 16u, FWHT_MODE>(x, cs, sbs, ys, ns, p.k, tgl, sg, lane, miv_lut_buf); \
  }

OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_r4_t1, 4u, 40u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_r2_t1, 2u, 40u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_r4_fwht_t1, 4u, 40u, 1u, false)
OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_r4_t1, 4u, 41u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_r2_t1, 2u, 41u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_r4_fwht_t1, 4u, 41u, 1u, false)
OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_hybrid_r4_t1, 4u, 40u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_hybrid_r2_t1, 2u, 40u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_hybrid_r4_fwht_t1, 4u, 40u, 1u, true)
OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_hybrid_r4_t1, 4u, 41u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_hybrid_r2_t1, 2u, 41u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT3_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_hybrid_r4_fwht_t1, 4u, 41u, 1u, true)

#define OMLX_M5_DEF_AFFINE_CONCAT4_SPEC(NAME, ROWS_SG, DISPATCH_FN)              \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c0 [[buffer(1)]],                                     \
      device const uchar *h0 [[buffer(2)]],                                     \
      device const uint *sb0 [[buffer(3)]],                                     \
      device const uchar *c1 [[buffer(4)]],                                     \
      device const uchar *h1 [[buffer(5)]],                                     \
      device const uint *sb1 [[buffer(6)]],                                     \
      device const uchar *c2 [[buffer(7)]],                                     \
      device const uchar *h2 [[buffer(8)]],                                     \
      device const uint *sb2 [[buffer(9)]],                                     \
      device const uchar *c3 [[buffer(10)]],                                    \
      device const uchar *h3 [[buffer(11)]],                                    \
      device const uint *sb3 [[buffer(12)]],                                    \
      device bfloat *y0 [[buffer(13)]],                                         \
      device bfloat *y1 [[buffer(14)]],                                         \
      device bfloat *y2 [[buffer(15)]],                                         \
      device bfloat *y3 [[buffer(16)]],                                         \
      constant PretiledQmvConcat4AffineParams &p [[buffer(17)]],                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint b0 = p.bits & 0xFFu;                                             \
    const uint b1_r = (p.bits >> 8u) & 0xFFu;                                   \
    const uint b2_r = (p.bits >> 16u) & 0xFFu;                                  \
    const uint b3_r = (p.bits >> 24u) & 0xFFu;                                  \
    const uint b1 = (b1_r != 0u) ? b1_r : b0;                                   \
    const uint b2 = (b2_r != 0u) ? b2_r : b0;                                   \
    const uint b3 = (b3_r != 0u) ? b3_r : b0;                                   \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    const uint tgs2 = (p.n2 + RPTG - 1u) / RPTG;                                \
    device const uchar *cs = c3;                                                \
    device const uchar *hs = h3;                                                \
    device const uint *sbs = sb3;                                               \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint bs = b3;                                                               \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) {                                                          \
      cs = c0; hs = h0; sbs = sb0; ys = y0; ns = p.n0; bs = b0; tgl = tg.x;     \
    } else if (tg.x < tgs0 + tgs1) {                                            \
      cs = c1; hs = h1; sbs = sb1; ys = y1; ns = p.n1; bs = b1; tgl = tg.x - tgs0; \
    } else if (tg.x < tgs0 + tgs1 + tgs2) {                                     \
      cs = c2; hs = h2; sbs = sb2; ys = y2; ns = p.n2; bs = b2; tgl = tg.x - tgs0 - tgs1; \
    }                                                                           \
    DISPATCH_FN<ROWS_SG>(x, cs, hs, sbs, ys, ns, p.k, bs, tgl, sg, lane);       \
  }

template <uint ROWS_SG>
inline void pretiled_qmv_affine_kl32_bn16_q8_dispatch(
    device const bfloat *x,
    device const uchar *c,
    device const uchar *h,
    device const uint *sb,
    device bfloat *y,
    uint n,
    uint k,
    uint bits,
    uint tg_l,
    uint sg,
    uint lane) {
  (void)bits;
  pretiled_qmv_affine_kl32_impl<ROWS_SG, 8u, 16u, false, false, false>(
      x, c, h, sb, y, n, k, tg_l, sg, lane);
}

OMLX_M5_DEF_AFFINE_CONCAT4_SPEC(omlx_m5_pretiled_qmv_affine_concat4_r4_t1, 4u, pretiled_qmv_affine_kl32_bn16_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT4_SPEC(omlx_m5_pretiled_qmv_affine_concat4_r2_t1, 2u, pretiled_qmv_affine_kl32_bn16_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT4_SPEC(omlx_m5_pretiled_qmv_affine_concat4_q456_r4_t1, 4u, pretiled_qmv_affine_kl32_bn16_q456_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT4_SPEC(omlx_m5_pretiled_qmv_affine_concat4_q456_r2_t1, 2u, pretiled_qmv_affine_kl32_bn16_q456_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT4_SPEC(omlx_m5_pretiled_qmv_affine_concat4_q8_r4_t1, 4u, pretiled_qmv_affine_kl32_bn16_q8_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT4_SPEC(omlx_m5_pretiled_qmv_affine_concat4_q8_r2_t1, 2u, pretiled_qmv_affine_kl32_bn16_q8_dispatch)

#define OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(NAME, ROWS_SG, BITS, FWHT_MODE, HYBRID_Q8) \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c0 [[buffer(1)]],                                     \
      device const uchar *h0 [[buffer(2)]],                                     \
      device const uint *sb0 [[buffer(3)]],                                     \
      device const uchar *c1 [[buffer(4)]],                                     \
      device const uchar *h1 [[buffer(5)]],                                     \
      device const uint *sb1 [[buffer(6)]],                                     \
      device const uchar *c2 [[buffer(7)]],                                     \
      device const uchar *h2 [[buffer(8)]],                                     \
      device const uint *sb2 [[buffer(9)]],                                     \
      device const uchar *c3 [[buffer(10)]],                                    \
      device const uchar *h3 [[buffer(11)]],                                    \
      device const uint *sb3 [[buffer(12)]],                                    \
      device bfloat *y0 [[buffer(13)]],                                         \
      device bfloat *y1 [[buffer(14)]],                                         \
      device bfloat *y2 [[buffer(15)]],                                         \
      device bfloat *y3 [[buffer(16)]],                                         \
      constant PretiledQmvConcat4AffineParams &p [[buffer(17)]],                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    const uint tgs2 = (p.n2 + RPTG - 1u) / RPTG;                                \
    device const uchar *cs = c3;                                                \
    device const uint *sbs = sb3;                                               \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) { cs = c0; sbs = sb0; ys = y0; ns = p.n0; tgl = tg.x; }    \
    else if (tg.x < tgs0 + tgs1) { cs = c1; sbs = sb1; ys = y1; ns = p.n1; tgl = tg.x - tgs0; } \
    else if (tg.x < tgs0 + tgs1 + tgs2) { cs = c2; sbs = sb2; ys = y2; ns = p.n2; tgl = tg.x - tgs0 - tgs1; } \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    if constexpr (HYBRID_Q8) {                                                  \
      const uint b0 = p.bits & 0xFFu;                                           \
      const uint b1_r = (p.bits >> 8u) & 0xFFu;                                 \
      const uint b2_r = (p.bits >> 16u) & 0xFFu;                                \
      const uint b3_r = (p.bits >> 24u) & 0xFFu;                                \
      const uint b1 = (b1_r != 0u) ? b1_r : b0;                                 \
      const uint b2 = (b2_r != 0u) ? b2_r : b0;                                 \
      const uint b3 = (b3_r != 0u) ? b3_r : b0;                                 \
      device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : ((tg.x < tgs0 + tgs1 + tgs2) ? h2 : h3)); \
      const uint bs = (tg.x < tgs0) ? b0 : ((tg.x < tgs0 + tgs1) ? b1 : ((tg.x < tgs0 + tgs1 + tgs2) ? b2 : b3)); \
      if (bs == 8u) {                                                           \
        pretiled_qmv_affine_kl32_impl<ROWS_SG, 8u, 16u, false, false, (FWHT_MODE != 0u)>(x, cs, hs, sbs, ys, ns, p.k, tgl, sg, lane); \
        return;                                                                 \
      }                                                                         \
    } else {                                                                    \
      (void)h0; (void)h1; (void)h2; (void)h3;                                   \
    }                                                                           \
    pretiled_qmv_mivfp4_kl32_impl<ROWS_SG, 16u, FWHT_MODE>(x, cs, sbs, ys, ns, p.k, tgl, sg, lane, miv_lut_buf); \
  }

OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_r4_t1, 4u, 40u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_r2_t1, 2u, 40u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_r4_fwht_t1, 4u, 40u, 1u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_r4_t1, 4u, 41u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_r2_t1, 2u, 41u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_r4_fwht_t1, 4u, 41u, 1u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_hybrid_r4_t1, 4u, 40u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_hybrid_r2_t1, 2u, 40u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_hybrid_r4_fwht_t1, 4u, 40u, 1u, true)
OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_hybrid_r4_t1, 4u, 41u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_hybrid_r2_t1, 2u, 41u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT4_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_hybrid_r4_fwht_t1, 4u, 41u, 1u, true)

// ============================================================================
// Stage 3 P4c: Full-Tile BN=16, 128-Thread (4 SGs x 4 rows = 16 rows/TG)
// MIVFP4 + Hybrid Q8 Concat4 T=1 QMV (0 AIR allocas, 0 dynamic shuffles,
// 0-ULP bit-exact vs concat4[_hybrid]_r4_t1).
// ============================================================================

__attribute__((always_inline)) inline float pretiled_bf4_sum16(
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3) {
  float s = 0.0f;
  { const float4 v = float4(b0); s += (v.x + v.y) + (v.z + v.w); }
  { const float4 v = float4(b1); s += (v.x + v.y) + (v.z + v.w); }
  { const float4 v = float4(b2); s += (v.x + v.y) + (v.z + v.w); }
  { const float4 v = float4(b3); s += (v.x + v.y) + (v.z + v.w); }
  return s;
}

__attribute__((always_inline)) inline float pretiled_affine_q8_dot16_bf4(
    uint4 cb, bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3) {
  float d = 0.0f;
  {
    const float4 x0 = float4(b0);
    d = fma(x0.x, float(as_type<half>(ushort(0x6400u | (cb.x & 0xFFu)))), d);
    d = fma(x0.y, float(as_type<half>(ushort(0x6400u | ((cb.x >> 8u) & 0xFFu)))), d);
    d = fma(x0.z, float(as_type<half>(ushort(0x6400u | ((cb.x >> 16u) & 0xFFu)))), d);
    d = fma(x0.w, float(as_type<half>(ushort(0x6400u | (cb.x >> 24u)))), d);
  }
  {
    const float4 x1 = float4(b1);
    d = fma(x1.x, float(as_type<half>(ushort(0x6400u | (cb.y & 0xFFu)))), d);
    d = fma(x1.y, float(as_type<half>(ushort(0x6400u | ((cb.y >> 8u) & 0xFFu)))), d);
    d = fma(x1.z, float(as_type<half>(ushort(0x6400u | ((cb.y >> 16u) & 0xFFu)))), d);
    d = fma(x1.w, float(as_type<half>(ushort(0x6400u | (cb.y >> 24u)))), d);
  }
  {
    const float4 x2 = float4(b2);
    d = fma(x2.x, float(as_type<half>(ushort(0x6400u | (cb.z & 0xFFu)))), d);
    d = fma(x2.y, float(as_type<half>(ushort(0x6400u | ((cb.z >> 8u) & 0xFFu)))), d);
    d = fma(x2.z, float(as_type<half>(ushort(0x6400u | ((cb.z >> 16u) & 0xFFu)))), d);
    d = fma(x2.w, float(as_type<half>(ushort(0x6400u | (cb.z >> 24u)))), d);
  }
  {
    const float4 x3 = float4(b3);
    d = fma(x3.x, float(as_type<half>(ushort(0x6400u | (cb.w & 0xFFu)))), d);
    d = fma(x3.y, float(as_type<half>(ushort(0x6400u | ((cb.w >> 8u) & 0xFFu)))), d);
    d = fma(x3.z, float(as_type<half>(ushort(0x6400u | ((cb.w >> 16u) & 0xFFu)))), d);
    d = fma(x3.w, float(as_type<half>(ushort(0x6400u | (cb.w >> 24u)))), d);
  }
  return d;
}

__attribute__((always_inline)) inline void pretiled_mivfp4_bn16_step4(
    device const uchar *c_row0,
    device const uint *sb_row,
    uint k_l,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    threadgroup const half2 *lut2,
    thread float &a0, thread float &a1, thread float &a2, thread float &a3) {
  const uint4 sb4 = *reinterpret_cast<device const uint4 *>(sb_row);
  const uint2 cw0 = reinterpret_cast<device const uint2 *>(c_row0 + 0ul)[k_l];
  const uint2 cw1 = reinterpret_cast<device const uint2 *>(c_row0 + 32ul)[k_l];
  const uint2 cw2 = reinterpret_cast<device const uint2 *>(c_row0 + 64ul)[k_l];
  const uint2 cw3 = reinterpret_cast<device const uint2 *>(c_row0 + 96ul)[k_l];
  a0 = fma(as_type<float>((sb4.x & 0xFFFFu) << 16u), pretiled_mivfp4_dot16_bf4_f32_lut_v2_cw(cw0, sb4.x, b0, b1, b2, b3, lut2), a0);
  a1 = fma(as_type<float>((sb4.y & 0xFFFFu) << 16u), pretiled_mivfp4_dot16_bf4_f32_lut_v2_cw(cw1, sb4.y, b0, b1, b2, b3, lut2), a1);
  a2 = fma(as_type<float>((sb4.z & 0xFFFFu) << 16u), pretiled_mivfp4_dot16_bf4_f32_lut_v2_cw(cw2, sb4.z, b0, b1, b2, b3, lut2), a2);
  a3 = fma(as_type<float>((sb4.w & 0xFFFFu) << 16u), pretiled_mivfp4_dot16_bf4_f32_lut_v2_cw(cw3, sb4.w, b0, b1, b2, b3, lut2), a3);
}

__attribute__((always_inline)) inline void pretiled_q8_bn16_step4(
    device const uchar *c_row0,
    device const uint *sb_row,
    uint k_l,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    thread float &a0, thread float &a1, thread float &a2, thread float &a3) {
  const float local_sum = pretiled_bf4_sum16(b0, b1, b2, b3);
  {
    const uint sp = sb_row[0u];
    const uint4 cb = reinterpret_cast<device const uint4 *>(c_row0 + 0ul)[k_l];
    const float sc = as_type<float>((sp & 0xFFFFu) << 16u);
    const float bi = as_type<float>(sp & 0xFFFF0000u) - 1024.0f * sc;
    a0 = fma(sc, pretiled_affine_q8_dot16_bf4(cb, b0, b1, b2, b3), fma(bi, local_sum, a0));
  }
  {
    const uint sp = sb_row[1u];
    const uint4 cb = reinterpret_cast<device const uint4 *>(c_row0 + 64ul)[k_l];
    const float sc = as_type<float>((sp & 0xFFFFu) << 16u);
    const float bi = as_type<float>(sp & 0xFFFF0000u) - 1024.0f * sc;
    a1 = fma(sc, pretiled_affine_q8_dot16_bf4(cb, b0, b1, b2, b3), fma(bi, local_sum, a1));
  }
  {
    const uint sp = sb_row[2u];
    const uint4 cb = reinterpret_cast<device const uint4 *>(c_row0 + 128ul)[k_l];
    const float sc = as_type<float>((sp & 0xFFFFu) << 16u);
    const float bi = as_type<float>(sp & 0xFFFF0000u) - 1024.0f * sc;
    a2 = fma(sc, pretiled_affine_q8_dot16_bf4(cb, b0, b1, b2, b3), fma(bi, local_sum, a2));
  }
  {
    const uint sp = sb_row[3u];
    const uint4 cb = reinterpret_cast<device const uint4 *>(c_row0 + 192ul)[k_l];
    const float sc = as_type<float>((sp & 0xFFFFu) << 16u);
    const float bi = as_type<float>(sp & 0xFFFF0000u) - 1024.0f * sc;
    a3 = fma(sc, pretiled_affine_q8_dot16_bf4(cb, b0, b1, b2, b3), fma(bi, local_sum, a3));
  }
}

// Full-tile BN=16, 128-thread (4 SGs x 4 rows = 16 rows/TG) MIVFP4 QMV:
// - 2,048 B static TG SRAM: 1,024 B lut2[256] + 1,024 B cooperative tg_x[128]
// - 0-bank-conflict XOR-swizzled tg_x staging (4x fewer x loads across 4 SGs)
// - Hoisted 4-row cw0..cw3 burst loads (full 512 B BN=16 NAX tile per TG)
// - 0 AIR allocas, 0 B spill, 0 dynamic shuffles, 0-ULP bit-exact vs r4_t1
__attribute__((always_inline)) inline void pretiled_qmv_mivfp4_bn16_t128_impl(
    device const bfloat *x,
    device const uchar *nax_codes,
    device const uint *nax_sb,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane,
    threadgroup const half2 *lut2,
    threadgroup bfloat4 *tg_x) {
  const uint row_tg = tg_local * 16u;
  if (row_tg >= n) {
    return;
  }
  const uint rn0 = sg * 4u;
  const uint row_sg = row_tg + rn0;
  const bool direct_ms = (k & 0x20000000u) != 0u;
  const uint groups = (k & 0x1FFFFFFFu) >> 6u;
  const uint sb_stride = direct_ms ? ((n + 15u) & ~15u) : 16u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  device const uchar *c_cur =
      nax_codes + (ulong(tg_local) * ulong(groups) + ulong(g_sub)) * 512ul + ulong(rn0) * 32ul;
  device const uint *sb_cur =
      nax_sb + (direct_ms ? ulong(row_sg) : (ulong(tg_local) * ulong(groups) * 16ul + ulong(rn0)))
      + ulong(g_sub) * ulong(sb_stride);
  const uint sb_step8 = sb_stride * 8u;
  const uint tid = sg * 32u + lane;
  const uint s_src = (tid >> 2u) & 3u;
  const uint wr_idx = (s_src << 5u) | (((tid >> 4u) ^ s_src) << 2u) | (tid & 3u);
  device const bfloat4 *x_cur = reinterpret_cast<device const bfloat4 *>(x) + tid;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  const uint g_full = groups & ~7u;
  for (uint g = 0u; g < g_full; g += 8u) {
    if (g > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tg_x[wr_idx] = *x_cur;
    x_cur += 128u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_sg < n) {
      const bfloat4 b0 = tg_x[lane];
      const bfloat4 b1 = tg_x[32u + (lane ^ 4u)];
      const bfloat4 b2 = tg_x[64u + (lane ^ 8u)];
      const bfloat4 b3 = tg_x[96u + (lane ^ 12u)];
      pretiled_mivfp4_bn16_step4(c_cur, sb_cur, k_l, b0, b1, b2, b3, lut2, a0, a1, a2, a3);
      c_cur += 4096ul;
      sb_cur += sb_step8;
    }
  }
  if (g_full < groups) {
    if (g_full > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < (groups - g_full) * 16u) {
      tg_x[wr_idx] = *x_cur;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_sg < n && (g_full + g_sub) < groups) {
      const bfloat4 b0 = tg_x[lane];
      const bfloat4 b1 = tg_x[32u + (lane ^ 4u)];
      const bfloat4 b2 = tg_x[64u + (lane ^ 8u)];
      const bfloat4 b3 = tg_x[96u + (lane ^ 12u)];
      pretiled_mivfp4_bn16_step4(c_cur, sb_cur, k_l, b0, b1, b2, b3, lut2, a0, a1, a2, a3);
    }
  }

  if (row_sg >= n) {
    return;
  }
  const float v0 = simd_sum(a0);
  const float v1 = simd_sum(a1);
  const float v2 = simd_sum(a2);
  const float v3 = simd_sum(a3);
  if (lane == 0u) {
    if (row_sg + 0u < n) y[row_sg + 0u] = bfloat(v0);
    if (row_sg + 1u < n) y[row_sg + 1u] = bfloat(v1);
    if (row_sg + 2u < n) y[row_sg + 2u] = bfloat(v2);
    if (row_sg + 3u < n) y[row_sg + 3u] = bfloat(v3);
  }
}

// Lean low-GPR Q8 BN=16 128-thread path (0 allocas, 0 dynamic shuffles,
// keeps hybrid PSO at 59 GPRs / 0 B spill).
__attribute__((always_inline)) inline void pretiled_qmv_affine_q8_bn16_t128_impl(
    device const bfloat *x,
    device const uchar *nax_codes,
    device const uint *nax_sb,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane) {
  const uint rn0 = sg * 4u;
  const uint row_sg = tg_local * 16u + rn0;
  if (row_sg >= n) {
    return;
  }
  const bool is_lane_v2 = (k & 0x40000000u) != 0u;
  const uint groups = (k & 0x1FFFFFFFu) >> 6u;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  device const uchar *c_cur =
      nax_codes + (ulong(tg_local) * ulong(groups) + ulong(g_sub)) * 1024ul + ulong(rn0) * 64ul;
  device const uint *sb_cur =
      nax_sb + (ulong(tg_local) * ulong(groups) + ulong(g_sub)) * 16ul + ulong(rn0);
  device const bfloat4 *xb_cur =
      reinterpret_cast<device const bfloat4 *>(x) + ulong(g_sub) * 16ul;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint g = 0u; g < groups; g += 8u) {
    if ((g + g_sub) < groups) {
      const bfloat4 b0 = is_lane_v2 ? xb_cur[0u + k_l] : xb_cur[k_l * 4u + 0u];
      const bfloat4 b1 = is_lane_v2 ? xb_cur[4u + k_l] : xb_cur[k_l * 4u + 1u];
      const bfloat4 b2 = is_lane_v2 ? xb_cur[8u + k_l] : xb_cur[k_l * 4u + 2u];
      const bfloat4 b3 = is_lane_v2 ? xb_cur[12u + k_l] : xb_cur[k_l * 4u + 3u];
      pretiled_q8_bn16_step4(c_cur, sb_cur, k_l, b0, b1, b2, b3, a0, a1, a2, a3);
      xb_cur += 128u;
      c_cur += 8192ul;
      sb_cur += 128u;
    }
  }
  const float v0 = simd_sum(a0);
  const float v1 = simd_sum(a1);
  const float v2 = simd_sum(a2);
  const float v3 = simd_sum(a3);
  if (lane == 0u) {
    if (row_sg + 0u < n) y[row_sg + 0u] = bfloat(v0);
    if (row_sg + 1u < n) y[row_sg + 1u] = bfloat(v1);
    if (row_sg + 2u < n) y[row_sg + 2u] = bfloat(v2);
    if (row_sg + 3u < n) y[row_sg + 3u] = bfloat(v3);
  }
}

#define OMLX_M5_DEF_MIVFP4_CONCAT4_BN16_T128_SPEC(NAME, BITS, HYBRID_Q8)        \
  [[max_total_threads_per_threadgroup(128)]]                                    \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c0 [[buffer(1)]],                                     \
      device const uchar *h0 [[buffer(2)]],                                     \
      device const uint *sb0 [[buffer(3)]],                                     \
      device const uchar *c1 [[buffer(4)]],                                     \
      device const uchar *h1 [[buffer(5)]],                                     \
      device const uint *sb1 [[buffer(6)]],                                     \
      device const uchar *c2 [[buffer(7)]],                                     \
      device const uchar *h2 [[buffer(8)]],                                     \
      device const uint *sb2 [[buffer(9)]],                                     \
      device const uchar *c3 [[buffer(10)]],                                    \
      device const uchar *h3 [[buffer(11)]],                                    \
      device const uint *sb3 [[buffer(12)]],                                    \
      device bfloat *y0 [[buffer(13)]],                                         \
      device bfloat *y1 [[buffer(14)]],                                         \
      device bfloat *y2 [[buffer(15)]],                                         \
      device bfloat *y3 [[buffer(16)]],                                         \
      constant PretiledQmvConcat4AffineParams &p [[buffer(17)]],                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    (void)h0; (void)h1; (void)h2; (void)h3;                                     \
    constexpr uint RPTG = 16u;                                                  \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    const uint tgs2 = (p.n2 + RPTG - 1u) / RPTG;                                \
    device const uchar *cs = c3;                                                \
    device const uint *sbs = sb3;                                               \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) { cs = c0; sbs = sb0; ys = y0; ns = p.n0; tgl = tg.x; }    \
    else if (tg.x < tgs0 + tgs1) { cs = c1; sbs = sb1; ys = y1; ns = p.n1; tgl = tg.x - tgs0; } \
    else if (tg.x < tgs0 + tgs1 + tgs2) { cs = c2; sbs = sb2; ys = y2; ns = p.n2; tgl = tg.x - tgs0 - tgs1; } \
    threadgroup half2 miv_lut_buf[256u];                                        \
    threadgroup bfloat4 tg_x[128u];                                             \
    if constexpr (HYBRID_Q8) {                                                  \
      const uint b0 = p.bits & 0xFFu;                                           \
      const uint b1_r = (p.bits >> 8u) & 0xFFu;                                 \
      const uint b2_r = (p.bits >> 16u) & 0xFFu;                                \
      const uint b3_r = (p.bits >> 24u) & 0xFFu;                                \
      const uint b1 = (b1_r != 0u) ? b1_r : b0;                                 \
      const uint b2 = (b2_r != 0u) ? b2_r : b0;                                 \
      const uint b3 = (b3_r != 0u) ? b3_r : b0;                                 \
      const uint bs = (tg.x < tgs0) ? b0 : ((tg.x < tgs0 + tgs1) ? b1 : ((tg.x < tgs0 + tgs1 + tgs2) ? b2 : b3)); \
      if (bs == 8u) {                                                           \
        pretiled_qmv_affine_q8_bn16_t128_impl(                                  \
            x, cs, sbs, ys, ns, p.k, tgl, sg, lane);                            \
        return;                                                                 \
      }                                                                         \
    }                                                                           \
    const uint tid = sg * 32u + lane;                                           \
    miv_lut_buf[tid] = half2(                                                   \
        half(omlx_m5_mivfp4_decode_unit_f32<((BITS) == 41u) ? 1u : 0u>(tid & 0xFu)), \
        half(omlx_m5_mivfp4_decode_unit_f32<((BITS) == 41u) ? 1u : 0u>(tid >> 4u))); \
    const uint tid2 = tid + 128u;                                               \
    miv_lut_buf[tid2] = half2(                                                  \
        half(omlx_m5_mivfp4_decode_unit_f32<((BITS) == 41u) ? 1u : 0u>(tid2 & 0xFu)), \
        half(omlx_m5_mivfp4_decode_unit_f32<((BITS) == 41u) ? 1u : 0u>(tid2 >> 4u))); \
    pretiled_qmv_mivfp4_bn16_t128_impl(                                         \
        x, cs, sbs, ys, ns, p.k, tgl, sg, lane, miv_lut_buf, tg_x);             \
  }

OMLX_M5_DEF_MIVFP4_CONCAT4_BN16_T128_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_hybrid_bn16_t128_t1, 41u, true)
OMLX_M5_DEF_MIVFP4_CONCAT4_BN16_T128_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_bn16_t128_t1, 41u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_BN16_T128_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_hybrid_bn16_t128_t1, 40u, true)
OMLX_M5_DEF_MIVFP4_CONCAT4_BN16_T128_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_bn16_t128_t1, 40u, false)

// One-time load-time GPU compaction of Q5 2-bit nax_high2 (16 B/row/tile) -> 1-bit q5_high1 (8 B/row/tile),
// cutting Q5 high-plane DRAM reads in half (-873 MB/tok on Qwen3.8-27B-oQ4e!) at T=1.
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_compact_q5_high2_to_high1(
    device const uint2 *src_high2 [[buffer(0)]],
    device uint *dst_high1 [[buffer(1)]],
    constant uint &num_u32_out [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= num_u32_out) {
    return;
  }
  const uint2 s = src_high2[tid];
  uint x0 = s.x & 0x55555555u;
  x0 = (x0 | (x0 >> 1u)) & 0x33333333u;
  x0 = (x0 | (x0 >> 2u)) & 0x0F0F0F0Fu;
  x0 = (x0 | (x0 >> 4u)) & 0x00FF00FFu;
  const uint lo16 = (x0 | (x0 >> 8u)) & 0xFFFFu;

  uint x1 = s.y & 0x55555555u;
  x1 = (x1 | (x1 >> 1u)) & 0x33333333u;
  x1 = (x1 | (x1 >> 2u)) & 0x0F0F0F0Fu;
  x1 = (x1 | (x1 >> 4u)) & 0x00FF00FFu;
  const uint hi16 = (x1 | (x1 >> 8u)) & 0xFFFFu;

  dst_high1[tid] = lo16 | (hi16 << 16u);
}

struct TransposeAffineSbParams {
  uint groups;
  uint padded_n;
  uint bn;
  uint reserved;
};

// One-time load-time transpose of nax_sb [groups, padded_n] -> sb_tiled [tile_n, groups, bn]
// (64 B / 128 B contiguous per tile), eliminating 68 KB - 970 KB scattered TLB/cache thrashing!
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_transpose_affine_sb_to_tiled(
    device const uint *src_sb [[buffer(0)]],
    device uint *dst_sb_tiled [[buffer(1)]],
    constant TransposeAffineSbParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint row = gid.x;
  const uint g = gid.y;
  if (row >= p.padded_n || g >= p.groups) {
    return;
  }
  const uint tile_n = row / p.bn;
  const uint rn = row % p.bn;
  dst_sb_tiled[(ulong(tile_n) * p.groups + g) * p.bn + rn] =
      src_sb[ulong(g) * p.padded_n + row];
}

// ============================================================================
// v0.8.0-m5rt.11 Bespoke Zero-Dispatch RMSNorm / Add-RMSNorm Epilogue & Prologue Kernels
// Eliminates all 128 (27B) / 80 (35B) standalone add_rmsnorm dispatches + full-chip barriers!
// ============================================================================

struct PretiledQmvFusedNormParams {
  uint n0;
  uint n1;
  uint n2;
  uint n3;
  uint k;
  uint bits;
  uint sq_slot;
  float inv_k;
  float eps;
  float w_off;
};

// --- MXFP4 Producers (Epilogue: hidden[row] += y[row], atomic_fetch_add(&rms_sq_buf[sq_slot], sq)) ---
#define OMLX_M5_DEF_MXFP4_ADD_SQ_SPEC(NAME, ROWS_SG, BN, ALLOW_FWHT)            \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *nax_data [[buffer(1)]],                               \
      device const uchar *nax_scale [[buffer(2)]],                              \
      device bfloat *hidden_inout [[buffer(3)]],                                \
      device atomic_uint *rms_sq_buf [[buffer(4)]],                            \
      constant PretiledQmvFusedNormParams &p [[buffer(5)]],                     \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    pretiled_qmv_mxfp4_kl32_impl<ROWS_SG, BN, false, true, ALLOW_FWHT>(         \
        x, nax_data, nax_scale, hidden_inout, p.n0, p.k, tg.x, sg, lane,        \
        nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);                            \
  }

OMLX_M5_DEF_MXFP4_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r4_add_sq_t1, 4u, 16u, false)
OMLX_M5_DEF_MXFP4_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r2_add_sq_t1, 2u, 16u, false)
OMLX_M5_DEF_MXFP4_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r4_fwht_add_sq_t1, 4u, 16u, true)
OMLX_M5_DEF_MXFP4_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r2_fwht_add_sq_t1, 2u, 16u, true)

// --- Affine Producers (Epilogue: hidden[row] += y[row], atomic_fetch_add(&rms_sq_buf[sq_slot], sq)) ---
#define OMLX_M5_DEF_AFFINE_ADD_SQ_SPEC(NAME, ROWS_SG, BITS, BN, ALLOW_FWHT)     \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c [[buffer(1)]],                                      \
      device const uchar *h [[buffer(2)]],                                      \
      device const uint *sb [[buffer(3)]],                                      \
      device bfloat *hidden_inout [[buffer(4)]],                                \
      device atomic_uint *rms_sq_buf [[buffer(5)]],                            \
      constant PretiledQmvFusedNormParams &p [[buffer(6)]],                     \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    pretiled_qmv_affine_kl32_impl<ROWS_SG, BITS, BN, false, true, ALLOW_FWHT>(  \
        x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane,                   \
        nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot,                             \
        (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr);                  \
  }

OMLX_M5_DEF_AFFINE_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_affine_q4_bn16_r4_add_sq_t1, 4u, 4u, 16u, false)
OMLX_M5_DEF_AFFINE_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_affine_q5_bn16_r4_add_sq_t1, 4u, 5u, 16u, false)
OMLX_M5_DEF_AFFINE_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_affine_q6_bn16_r4_add_sq_t1, 4u, 6u, 16u, false)
OMLX_M5_DEF_AFFINE_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn16_r4_add_sq_t1, 4u, 8u, 16u, false)
OMLX_M5_DEF_AFFINE_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn16_r4_fwht_add_sq_t1, 4u, 8u, 16u, true)

#define OMLX_M5_DEF_MIVFP4_ADD_SQ_SPEC(NAME, ROWS_SG, BITS, BN, FWHT_MODE)      \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c [[buffer(1)]],                                      \
      device const uchar *h [[buffer(2)]],                                      \
      device const uint *sb [[buffer(3)]],                                      \
      device bfloat *hidden_inout [[buffer(4)]],                                \
      device atomic_uint *rms_sq_buf [[buffer(5)]],                            \
      constant PretiledQmvFusedNormParams &p [[buffer(6)]],                     \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    (void)h;                                                                    \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    pretiled_qmv_mivfp4_kl32_impl<ROWS_SG, BN, FWHT_MODE, false, true>(         \
        x, c, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, miv_lut_buf,         \
        nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);                            \
  }

OMLX_M5_DEF_MIVFP4_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r4_add_sq_t1, 4u, 40u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r2_add_sq_t1, 2u, 40u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r4_fwht_add_sq_t1, 4u, 40u, 16u, 1u)
OMLX_M5_DEF_MIVFP4_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_add_sq_t1, 4u, 41u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_add_sq_t1, 2u, 41u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_ADD_SQ_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_fwht_add_sq_t1, 4u, 41u, 16u, 1u)

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_add_sq_t1(
    device const bfloat *x [[buffer(0)]],
    device const uchar *c [[buffer(1)]],
    device const uchar *h [[buffer(2)]],
    device const uint *sb [[buffer(3)]],
    device bfloat *hidden_inout [[buffer(4)]],
    device atomic_uint *rms_sq_buf [[buffer(5)]],
    constant PretiledQmvFusedNormParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint bits = p.bits & 0xFFu;
  if (p.n0 >= 2048u) {
    if (bits == 40u) pretiled_qmv_affine_kl32_impl<4u, 40u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
    else if (bits == 41u) pretiled_qmv_affine_kl32_impl<4u, 41u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
    else if (bits == 4u) pretiled_qmv_affine_kl32_impl<4u, 4u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
    else if (bits == 5u) pretiled_qmv_affine_kl32_impl<4u, 5u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
    else if (bits == 6u) pretiled_qmv_affine_kl32_impl<4u, 6u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
    else if (bits == 8u) pretiled_qmv_affine_kl32_impl<4u, 8u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
    else pretiled_qmv_affine_kl32_impl<4u, 3u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
  } else {
    if (bits == 40u) pretiled_qmv_affine_kl32_impl<2u, 40u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
    else if (bits == 41u) pretiled_qmv_affine_kl32_impl<2u, 41u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
    else if (bits == 4u) pretiled_qmv_affine_kl32_impl<2u, 4u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
    else if (bits == 5u) pretiled_qmv_affine_kl32_impl<2u, 5u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
    else if (bits == 6u) pretiled_qmv_affine_kl32_impl<2u, 6u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
    else if (bits == 8u) pretiled_qmv_affine_kl32_impl<2u, 8u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
    else pretiled_qmv_affine_kl32_impl<2u, 3u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
  }
}

// --- MXFP4 Consumers (Prologue: x_norm = hidden * rsqrt(rms_sq_buf[sq_slot] * inv_k + eps) * (rms_w + w_off)) ---
#define OMLX_M5_DEF_MXFP4_NORM_T1_SPEC(NAME, ROWS_SG, BN)                       \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *nax_data [[buffer(3)]],                               \
      device const uchar *nax_scale [[buffer(4)]],                              \
      device bfloat *y [[buffer(5)]],                                           \
      constant PretiledQmvFusedNormParams &p [[buffer(6)]],                     \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    pretiled_qmv_mxfp4_kl32_impl<ROWS_SG, BN, true, false>(                     \
        hidden, nax_data, nax_scale, y, p.n0, p.k, tg.x, sg, lane,              \
        rms_w, inv, p.w_off);                                                   \
  }

OMLX_M5_DEF_MXFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn32_r4_norm_t1, 4u, 32u)
OMLX_M5_DEF_MXFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r4_norm_t1, 4u, 16u)
OMLX_M5_DEF_MXFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r2_norm_t1, 2u, 16u)

#define OMLX_M5_DEF_MXFP4_SWIGLU_NORM_T1_SPEC(NAME, ROWS_SG, BN)                \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *gd [[buffer(3)]],                                     \
      device const uchar *gs [[buffer(4)]],                                     \
      device const uchar *ud [[buffer(5)]],                                     \
      device const uchar *us [[buffer(6)]],                                     \
      device bfloat *y [[buffer(7)]],                                           \
      constant PretiledQmvFusedNormParams &p [[buffer(8)]],                     \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    pretiled_qmv_mxfp4_swiglu_kl32_impl<ROWS_SG, BN, true>(                     \
        hidden, gd, gs, ud, us, y, p.n0, p.k, tg.x, sg, lane,                   \
        rms_w, inv, p.w_off);                                                   \
  }

OMLX_M5_DEF_MXFP4_SWIGLU_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mxfp4_swiglu_bn16_r4_norm_t1, 4u, 16u)
OMLX_M5_DEF_MXFP4_SWIGLU_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mxfp4_swiglu_bn16_r2_norm_t1, 2u, 16u)

#define OMLX_M5_DEF_MXFP4_CONCAT3_NORM_SPEC(NAME, ROWS_SG)                      \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *d0 [[buffer(3)]],                                     \
      device const uchar *s0 [[buffer(4)]],                                     \
      device const uchar *d1 [[buffer(5)]],                                     \
      device const uchar *s1 [[buffer(6)]],                                     \
      device const uchar *d2 [[buffer(7)]],                                     \
      device const uchar *s2 [[buffer(8)]],                                     \
      device bfloat *y0 [[buffer(9)]],                                          \
      device bfloat *y1 [[buffer(10)]],                                         \
      device bfloat *y2 [[buffer(11)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(12)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    device const uchar *ds = (tg.x < tgs0) ? d0 : ((tg.x < tgs0 + tgs1) ? d1 : d2); \
    device const uchar *ss = (tg.x < tgs0) ? s0 : ((tg.x < tgs0 + tgs1) ? s1 : s2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2); \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    pretiled_qmv_mxfp4_kl32_impl<ROWS_SG, 16u, true, false>(                    \
        hidden, ds, ss, ys, ns, p.k, tgl, sg, lane, rms_w, inv, p.w_off);       \
  }

OMLX_M5_DEF_MXFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat3_bn16_r4_norm_t1, 4u)
OMLX_M5_DEF_MXFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat3_bn16_r2_norm_t1, 2u)

#define OMLX_M5_DEF_MXFP4_CONCAT4_NORM_SPEC(NAME, ROWS_SG)                      \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *d0 [[buffer(3)]],                                     \
      device const uchar *s0 [[buffer(4)]],                                     \
      device const uchar *d1 [[buffer(5)]],                                     \
      device const uchar *s1 [[buffer(6)]],                                     \
      device const uchar *d2 [[buffer(7)]],                                     \
      device const uchar *s2 [[buffer(8)]],                                     \
      device const uchar *d3 [[buffer(9)]],                                     \
      device const uchar *s3 [[buffer(10)]],                                    \
      device bfloat *y0 [[buffer(11)]],                                         \
      device bfloat *y1 [[buffer(12)]],                                         \
      device bfloat *y2 [[buffer(13)]],                                         \
      device bfloat *y3 [[buffer(14)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(15)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    const uint tgs2 = (p.n2 + RPTG - 1u) / RPTG;                                \
    device const uchar *ds = d3;                                                \
    device const uchar *ss = s3;                                                \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) { ds = d0; ss = s0; ys = y0; ns = p.n0; tgl = tg.x; }      \
    else if (tg.x < tgs0 + tgs1) { ds = d1; ss = s1; ys = y1; ns = p.n1; tgl = tg.x - tgs0; } \
    else if (tg.x < tgs0 + tgs1 + tgs2) { ds = d2; ss = s2; ys = y2; ns = p.n2; tgl = tg.x - tgs0 - tgs1; } \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    pretiled_qmv_mxfp4_kl32_impl<ROWS_SG, 16u, true, false>(                    \
        hidden, ds, ss, ys, ns, p.k, tgl, sg, lane, rms_w, inv, p.w_off);       \
  }

OMLX_M5_DEF_MXFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat4_r4_norm_t1, 4u)
OMLX_M5_DEF_MXFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat4_r2_norm_t1, 2u)

// --- Affine Consumers (Prologue: x_norm = hidden * rsqrt(rms_sq_buf[sq_slot] * inv_k + eps) * (rms_w + w_off)) ---
template <uint ROWS_SG>
inline void pretiled_qmv_affine_kl32_bn16_norm_dispatch(
    device const bfloat *x, device const uchar *c, device const uchar *h,
    device const uint *sb, device bfloat *y, uint n, uint k, uint bits,
    uint tg_l, uint sg, uint lane, device const bfloat *rms_w, float inv, float w_off) {
  if (bits == 40u) pretiled_qmv_affine_kl32_impl<ROWS_SG, 40u, 16u, true, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv, w_off);
  else if (bits == 41u) pretiled_qmv_affine_kl32_impl<ROWS_SG, 41u, 16u, true, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv, w_off);
  else if (bits == 4u) pretiled_qmv_affine_kl32_impl<ROWS_SG, 4u, 16u, true, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv, w_off);
  else if (bits == 5u) pretiled_qmv_affine_kl32_impl<ROWS_SG, 5u, 16u, true, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv, w_off);
  else if (bits == 6u) pretiled_qmv_affine_kl32_impl<ROWS_SG, 6u, 16u, true, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv, w_off);
  else if (bits == 8u) pretiled_qmv_affine_kl32_impl<ROWS_SG, 8u, 16u, true, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv, w_off);
  else pretiled_qmv_affine_kl32_impl<ROWS_SG, 3u, 16u, true, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv, w_off);
}

template <uint ROWS_SG>
inline void pretiled_qmv_affine_kl32_bn16_q456_norm_dispatch(
    device const bfloat *x, device const uchar *c, device const uchar *h,
    device const uint *sb, device bfloat *y, uint n, uint k, uint bits,
    uint tg_l, uint sg, uint lane, device const bfloat *rms_w, float inv, float w_off) {
  if (bits == 5u) pretiled_qmv_affine_kl32_impl<ROWS_SG, 5u, 16u, true, false>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv, w_off);
  else if (bits == 4u) pretiled_qmv_affine_kl32_impl<ROWS_SG, 4u, 16u, true, false>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv, w_off);
  else pretiled_qmv_affine_kl32_impl<ROWS_SG, 6u, 16u, true, false>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv, w_off);
}

#define OMLX_M5_DEF_AFFINE_NORM_T1_SPEC(NAME, ROWS_SG, BITS, BN)                \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *c [[buffer(3)]],                                      \
      device const uchar *h [[buffer(4)]],                                      \
      device const uint *sb [[buffer(5)]],                                      \
      device bfloat *y [[buffer(6)]],                                           \
      constant PretiledQmvFusedNormParams &p [[buffer(7)]],                     \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    pretiled_qmv_affine_kl32_impl<ROWS_SG, BITS, BN, true, false>(              \
        hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv, p.w_off,    \
        nullptr, 0u, (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr);     \
  }

OMLX_M5_DEF_AFFINE_NORM_T1_SPEC(omlx_m5_pretiled_qmv_affine_q4_bn32_r4_norm_t1, 4u, 4u, 32u)
OMLX_M5_DEF_AFFINE_NORM_T1_SPEC(omlx_m5_pretiled_qmv_affine_q5_bn32_r4_norm_t1, 4u, 5u, 32u)
OMLX_M5_DEF_AFFINE_NORM_T1_SPEC(omlx_m5_pretiled_qmv_affine_q6_bn32_r4_norm_t1, 4u, 6u, 32u)
OMLX_M5_DEF_AFFINE_NORM_T1_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn32_r4_norm_t1, 4u, 8u, 32u)
OMLX_M5_DEF_AFFINE_NORM_T1_SPEC(omlx_m5_pretiled_qmv_affine_q4_bn16_r4_norm_t1, 4u, 4u, 16u)
OMLX_M5_DEF_AFFINE_NORM_T1_SPEC(omlx_m5_pretiled_qmv_affine_q5_bn16_r4_norm_t1, 4u, 5u, 16u)
OMLX_M5_DEF_AFFINE_NORM_T1_SPEC(omlx_m5_pretiled_qmv_affine_q6_bn16_r4_norm_t1, 4u, 6u, 16u)
OMLX_M5_DEF_AFFINE_NORM_T1_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn16_r4_norm_t1, 4u, 8u, 16u)

#define OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(NAME, ROWS_SG, BITS, BN, FWHT_MODE)     \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *c [[buffer(3)]],                                      \
      device const uchar *h [[buffer(4)]],                                      \
      device const uint *sb [[buffer(5)]],                                      \
      device bfloat *y [[buffer(6)]],                                           \
      constant PretiledQmvFusedNormParams &p [[buffer(7)]],                     \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    (void)h;                                                                    \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    pretiled_qmv_mivfp4_kl32_impl<ROWS_SG, BN, FWHT_MODE, true, false>(         \
        hidden, c, sb, y, p.n0, p.k, tg.x, sg, lane, miv_lut_buf,               \
        rms_w, inv, p.w_off);                                                   \
  }

OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn32_r4_norm_t1, 4u, 40u, 32u, 0u)
OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn32_r2_norm_t1, 2u, 40u, 32u, 0u)
OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn32_r4_fwht_norm_t1, 4u, 40u, 32u, 1u)
OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn32_r4_norm_t1, 4u, 41u, 32u, 0u)
OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn32_r2_norm_t1, 2u, 41u, 32u, 0u)
OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn32_r4_fwht_norm_t1, 4u, 41u, 32u, 1u)
OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r4_norm_t1, 4u, 40u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r2_norm_t1, 2u, 40u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r4_fwht_norm_t1, 4u, 40u, 16u, 1u)
OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_norm_t1, 4u, 41u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_norm_t1, 2u, 41u, 16u, 0u)
OMLX_M5_DEF_MIVFP4_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_fwht_norm_t1, 4u, 41u, 16u, 1u)

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_norm_t1(
    device const bfloat *hidden [[buffer(0)]],
    device const bfloat *rms_w [[buffer(1)]],
    device const uint *rms_sq_buf [[buffer(2)]],
    device const uchar *c [[buffer(3)]],
    device const uchar *h [[buffer(4)]],
    device const uint *sb [[buffer(5)]],
    device bfloat *y [[buffer(6)]],
    constant PretiledQmvFusedNormParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint bits = p.bits & 0xFFu;
  const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);
  if (p.n0 >= 65536u) {
    if (bits == 40u) pretiled_qmv_affine_kl32_impl<4u, 40u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv, p.w_off);
    else if (bits == 41u) pretiled_qmv_affine_kl32_impl<4u, 41u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv, p.w_off);
    else if (bits == 6u) pretiled_qmv_affine_kl32_impl<4u, 6u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv, p.w_off);
    else if (bits == 4u) pretiled_qmv_affine_kl32_impl<4u, 4u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv, p.w_off);
    else if (bits == 5u) pretiled_qmv_affine_kl32_impl<4u, 5u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv, p.w_off);
    else if (bits == 8u) pretiled_qmv_affine_kl32_impl<4u, 8u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv, p.w_off);
    else pretiled_qmv_affine_kl32_impl<4u, 3u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv, p.w_off);
  } else if (p.n0 >= 2048u) {
    pretiled_qmv_affine_kl32_bn16_norm_dispatch<4u>(hidden, c, h, sb, y, p.n0, p.k, bits, tg.x, sg, lane, rms_w, inv, p.w_off);
  } else {
    pretiled_qmv_affine_kl32_bn16_norm_dispatch<2u>(hidden, c, h, sb, y, p.n0, p.k, bits, tg.x, sg, lane, rms_w, inv, p.w_off);
  }
}

#define OMLX_M5_DEF_AFFINE_SWIGLU_NORM_T1_SPEC(NAME, ROWS_SG, BITS)             \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *gc [[buffer(3)]],                                     \
      device const uchar *gh [[buffer(4)]],                                     \
      device const uint *gsb [[buffer(5)]],                                     \
      device const uchar *uc [[buffer(6)]],                                     \
      device const uchar *uh [[buffer(7)]],                                     \
      device const uint *usb [[buffer(8)]],                                     \
      device bfloat *y [[buffer(9)]],                                           \
      constant PretiledQmvFusedNormParams &p [[buffer(10)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    pretiled_qmv_affine_swiglu_kl32_impl<ROWS_SG, BITS, true>(                  \
        hidden, gc, gh, gsb, uc, uh, usb, y, p.n0, p.k, tg.x, sg, lane,         \
        rms_w, inv, p.w_off,                                                    \
        (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr);                  \
  }

OMLX_M5_DEF_AFFINE_SWIGLU_NORM_T1_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q4_r4_norm_t1, 4u, 4u)
OMLX_M5_DEF_AFFINE_SWIGLU_NORM_T1_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q5_r4_norm_t1, 4u, 5u)
OMLX_M5_DEF_AFFINE_SWIGLU_NORM_T1_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q6_r4_norm_t1, 4u, 6u)
OMLX_M5_DEF_AFFINE_SWIGLU_NORM_T1_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q8_r4_norm_t1, 4u, 8u)

#define OMLX_M5_DEF_MIVFP4_SWIGLU_NORM_T1_SPEC(NAME, ROWS_SG, BITS, FWHT_MODE)  \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *gc [[buffer(3)]],                                     \
      device const uchar *gh [[buffer(4)]],                                     \
      device const uint *gsb [[buffer(5)]],                                     \
      device const uchar *uc [[buffer(6)]],                                     \
      device const uchar *uh [[buffer(7)]],                                     \
      device const uint *usb [[buffer(8)]],                                     \
      device bfloat *y [[buffer(9)]],                                           \
      constant PretiledQmvFusedNormParams &p [[buffer(10)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    (void)gh; (void)uh;                                                         \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    pretiled_qmv_mivfp4_swiglu_kl32_impl<ROWS_SG, FWHT_MODE, true>(             \
        hidden, gc, gsb, uc, usb, y, p.n0, p.k, tg.x, sg, lane, miv_lut_buf,    \
        rms_w, inv, p.w_off);                                                   \
  }

OMLX_M5_DEF_MIVFP4_SWIGLU_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_swiglu_r4_norm_t1, 4u, 40u, 0u)
OMLX_M5_DEF_MIVFP4_SWIGLU_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_swiglu_r2_norm_t1, 2u, 40u, 0u)
OMLX_M5_DEF_MIVFP4_SWIGLU_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_swiglu_r2_fwht_norm_t1, 2u, 40u, 1u)
OMLX_M5_DEF_MIVFP4_SWIGLU_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_swiglu_r4_norm_t1, 4u, 41u, 0u)
OMLX_M5_DEF_MIVFP4_SWIGLU_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_swiglu_r2_norm_t1, 2u, 41u, 0u)
OMLX_M5_DEF_MIVFP4_SWIGLU_NORM_T1_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_swiglu_r2_fwht_norm_t1, 2u, 41u, 1u)

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_swiglu_norm_t1(
    device const bfloat *hidden [[buffer(0)]],
    device const bfloat *rms_w [[buffer(1)]],
    device const uint *rms_sq_buf [[buffer(2)]],
    device const uchar *gc [[buffer(3)]],
    device const uchar *gh [[buffer(4)]],
    device const uint *gsb [[buffer(5)]],
    device const uchar *uc [[buffer(6)]],
    device const uchar *uh [[buffer(7)]],
    device const uint *usb [[buffer(8)]],
    device bfloat *y [[buffer(9)]],
    constant PretiledQmvFusedNormParams &p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint g_bits = p.bits & 0xFFu;
  const uint u_hi = (p.bits >> 8u) & 0xFFu;
  const uint u_bits = (u_hi != 0u) ? u_hi : g_bits;
  const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);
  if (p.n0 >= 2048u) {
    pretiled_qmv_affine_swiglu_kl32_mixed_fallback<4u, true>(
        hidden, gc, gh, gsb, uc, uh, usb, y, p.n0, p.k, g_bits, u_bits, tg.x, sg, lane, rms_w, inv, p.w_off);
  } else {
    pretiled_qmv_affine_swiglu_kl32_mixed_fallback<2u, true>(
        hidden, gc, gh, gsb, uc, uh, usb, y, p.n0, p.k, g_bits, u_bits, tg.x, sg, lane, rms_w, inv, p.w_off);
  }
}

#define OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_NORM_SPEC(NAME, ROWS_SG, BITS)          \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *c0 [[buffer(3)]],                                     \
      device const uchar *h0 [[buffer(4)]],                                     \
      device const uint *sb0 [[buffer(5)]],                                     \
      device const uchar *c1 [[buffer(6)]],                                     \
      device const uchar *h1 [[buffer(7)]],                                     \
      device const uint *sb1 [[buffer(8)]],                                     \
      device const uchar *c2 [[buffer(9)]],                                     \
      device const uchar *h2 [[buffer(10)]],                                    \
      device const uint *sb2 [[buffer(11)]],                                    \
      device bfloat *y0 [[buffer(12)]],                                         \
      device bfloat *y1 [[buffer(13)]],                                         \
      device bfloat *y2 [[buffer(14)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(15)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    device const uchar *cs = (tg.x < tgs0) ? c0 : ((tg.x < tgs0 + tgs1) ? c1 : c2); \
    device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : h2); \
    device const uint *sbs = (tg.x < tgs0) ? sb0 : ((tg.x < tgs0 + tgs1) ? sb1 : sb2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2); \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    pretiled_qmv_affine_kl32_impl<ROWS_SG, BITS, 16u, true, false>(             \
        hidden, cs, hs, sbs, ys, ns, p.k, tgl, sg, lane, rms_w, inv, p.w_off,   \
        nullptr, 0u, (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr);     \
  }

OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_NORM_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q4_r4_norm_t1, 4u, 4u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_NORM_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q5_r4_norm_t1, 4u, 5u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_NORM_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q6_r4_norm_t1, 4u, 6u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_NORM_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q8_r4_norm_t1, 4u, 8u)

#define OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(NAME, ROWS_SG, BITS, FWHT_MODE, HYBRID_Q8) \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *c0 [[buffer(3)]],                                     \
      device const uchar *h0 [[buffer(4)]],                                     \
      device const uint *sb0 [[buffer(5)]],                                     \
      device const uchar *c1 [[buffer(6)]],                                     \
      device const uchar *h1 [[buffer(7)]],                                     \
      device const uint *sb1 [[buffer(8)]],                                     \
      device const uchar *c2 [[buffer(9)]],                                     \
      device const uchar *h2 [[buffer(10)]],                                    \
      device const uint *sb2 [[buffer(11)]],                                    \
      device bfloat *y0 [[buffer(12)]],                                         \
      device bfloat *y1 [[buffer(13)]],                                         \
      device bfloat *y2 [[buffer(14)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(15)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    device const uchar *cs = (tg.x < tgs0) ? c0 : ((tg.x < tgs0 + tgs1) ? c1 : c2); \
    device const uint *sbs = (tg.x < tgs0) ? sb0 : ((tg.x < tgs0 + tgs1) ? sb1 : sb2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2);  \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    if constexpr (HYBRID_Q8) {                                                  \
      const uint b0 = p.bits & 0xFFu;                                           \
      const uint b1_r = (p.bits >> 8u) & 0xFFu;                                 \
      const uint b2_r = (p.bits >> 16u) & 0xFFu;                                \
      const uint b1 = (b1_r != 0u) ? b1_r : b0;                                 \
      const uint b2 = (b2_r != 0u) ? b2_r : b0;                                 \
      device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : h2); \
      const uint bs = (tg.x < tgs0) ? b0 : ((tg.x < tgs0 + tgs1) ? b1 : b2);    \
      if (bs == 8u) {                                                           \
        pretiled_qmv_affine_kl32_impl<ROWS_SG, 8u, 16u, true, false, (FWHT_MODE != 0u)>( \
            hidden, cs, hs, sbs, ys, ns, p.k, tgl, sg, lane, rms_w, inv, p.w_off); \
        return;                                                                 \
      }                                                                         \
    } else {                                                                    \
      (void)h0; (void)h1; (void)h2;                                             \
    }                                                                           \
    pretiled_qmv_mivfp4_kl32_impl<ROWS_SG, 16u, FWHT_MODE, true, false>(        \
        hidden, cs, sbs, ys, ns, p.k, tgl, sg, lane, miv_lut_buf, rms_w, inv, p.w_off); \
  }

OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_r4_norm_t1, 4u, 40u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_r2_norm_t1, 2u, 40u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_r4_fwht_norm_t1, 4u, 40u, 1u, false)
OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_r4_norm_t1, 4u, 41u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_r2_norm_t1, 2u, 41u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_r4_fwht_norm_t1, 4u, 41u, 1u, false)
OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_hybrid_r4_norm_t1, 4u, 40u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_hybrid_r2_norm_t1, 2u, 40u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_hybrid_r4_fwht_norm_t1, 4u, 40u, 1u, true)
OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_hybrid_r4_norm_t1, 4u, 41u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_hybrid_r2_norm_t1, 2u, 41u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_hybrid_r4_fwht_norm_t1, 4u, 41u, 1u, true)

#define OMLX_M5_DEF_AFFINE_CONCAT3_NORM_SPEC(NAME, ROWS_SG, DISPATCH_FN)        \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *c0 [[buffer(3)]],                                     \
      device const uchar *h0 [[buffer(4)]],                                     \
      device const uint *sb0 [[buffer(5)]],                                     \
      device const uchar *c1 [[buffer(6)]],                                     \
      device const uchar *h1 [[buffer(7)]],                                     \
      device const uint *sb1 [[buffer(8)]],                                     \
      device const uchar *c2 [[buffer(9)]],                                     \
      device const uchar *h2 [[buffer(10)]],                                    \
      device const uint *sb2 [[buffer(11)]],                                    \
      device bfloat *y0 [[buffer(12)]],                                         \
      device bfloat *y1 [[buffer(13)]],                                         \
      device bfloat *y2 [[buffer(14)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(15)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint b0 = p.bits & 0xFFu;                                             \
    const uint b1_r = (p.bits >> 8u) & 0xFFu;                                   \
    const uint b2_r = (p.bits >> 16u) & 0xFFu;                                  \
    const uint b1 = (b1_r != 0u) ? b1_r : b0;                                   \
    const uint b2 = (b2_r != 0u) ? b2_r : b0;                                   \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    device const uchar *cs = (tg.x < tgs0) ? c0 : ((tg.x < tgs0 + tgs1) ? c1 : c2); \
    device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : h2); \
    device const uint *sbs = (tg.x < tgs0) ? sb0 : ((tg.x < tgs0 + tgs1) ? sb1 : sb2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2); \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint bs = (tg.x < tgs0) ? b0 : ((tg.x < tgs0 + tgs1) ? b1 : b2);     \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    DISPATCH_FN<ROWS_SG>(hidden, cs, hs, sbs, ys, ns, p.k, bs, tgl, sg, lane, rms_w, inv, p.w_off); \
  }

OMLX_M5_DEF_AFFINE_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q456_r4_norm_t1, 4u, pretiled_qmv_affine_kl32_bn16_q456_norm_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q456_r2_norm_t1, 2u, pretiled_qmv_affine_kl32_bn16_q456_norm_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_affine_concat3_r4_norm_t1, 4u, pretiled_qmv_affine_kl32_bn16_norm_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT3_NORM_SPEC(omlx_m5_pretiled_qmv_affine_concat3_r2_norm_t1, 2u, pretiled_qmv_affine_kl32_bn16_norm_dispatch)

#define OMLX_M5_DEF_AFFINE_CONCAT4_NORM_SPEC(NAME, ROWS_SG, DISPATCH_FN)        \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *c0 [[buffer(3)]],                                     \
      device const uchar *h0 [[buffer(4)]],                                     \
      device const uint *sb0 [[buffer(5)]],                                     \
      device const uchar *c1 [[buffer(6)]],                                     \
      device const uchar *h1 [[buffer(7)]],                                     \
      device const uint *sb1 [[buffer(8)]],                                     \
      device const uchar *c2 [[buffer(9)]],                                     \
      device const uchar *h2 [[buffer(10)]],                                    \
      device const uint *sb2 [[buffer(11)]],                                    \
      device const uchar *c3 [[buffer(12)]],                                    \
      device const uchar *h3 [[buffer(13)]],                                    \
      device const uint *sb3 [[buffer(14)]],                                    \
      device bfloat *y0 [[buffer(15)]],                                         \
      device bfloat *y1 [[buffer(16)]],                                         \
      device bfloat *y2 [[buffer(17)]],                                         \
      device bfloat *y3 [[buffer(18)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(19)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint b0 = p.bits & 0xFFu;                                             \
    const uint b1_r = (p.bits >> 8u) & 0xFFu;                                   \
    const uint b2_r = (p.bits >> 16u) & 0xFFu;                                  \
    const uint b3_r = (p.bits >> 24u) & 0xFFu;                                  \
    const uint b1 = (b1_r != 0u) ? b1_r : b0;                                   \
    const uint b2 = (b2_r != 0u) ? b2_r : b0;                                   \
    const uint b3 = (b3_r != 0u) ? b3_r : b0;                                   \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    const uint tgs2 = (p.n2 + RPTG - 1u) / RPTG;                                \
    device const uchar *cs = c3;                                                \
    device const uchar *hs = h3;                                                \
    device const uint *sbs = sb3;                                               \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint bs = b3;                                                               \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) { cs = c0; hs = h0; sbs = sb0; ys = y0; ns = p.n0; bs = b0; tgl = tg.x; } \
    else if (tg.x < tgs0 + tgs1) { cs = c1; hs = h1; sbs = sb1; ys = y1; ns = p.n1; bs = b1; tgl = tg.x - tgs0; } \
    else if (tg.x < tgs0 + tgs1 + tgs2) { cs = c2; hs = h2; sbs = sb2; ys = y2; ns = p.n2; bs = b2; tgl = tg.x - tgs0 - tgs1; } \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    DISPATCH_FN<ROWS_SG>(hidden, cs, hs, sbs, ys, ns, p.k, bs, tgl, sg, lane, rms_w, inv, p.w_off); \
  }

OMLX_M5_DEF_AFFINE_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_affine_concat4_r4_norm_t1, 4u, pretiled_qmv_affine_kl32_bn16_norm_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_affine_concat4_r2_norm_t1, 2u, pretiled_qmv_affine_kl32_bn16_norm_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_affine_concat4_q456_r4_norm_t1, 4u, pretiled_qmv_affine_kl32_bn16_q456_norm_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_affine_concat4_q456_r2_norm_t1, 2u, pretiled_qmv_affine_kl32_bn16_q456_norm_dispatch)

#define OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(NAME, ROWS_SG, BITS, FWHT_MODE, HYBRID_Q8) \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *c0 [[buffer(3)]],                                     \
      device const uchar *h0 [[buffer(4)]],                                     \
      device const uint *sb0 [[buffer(5)]],                                     \
      device const uchar *c1 [[buffer(6)]],                                     \
      device const uchar *h1 [[buffer(7)]],                                     \
      device const uint *sb1 [[buffer(8)]],                                     \
      device const uchar *c2 [[buffer(9)]],                                     \
      device const uchar *h2 [[buffer(10)]],                                    \
      device const uint *sb2 [[buffer(11)]],                                    \
      device const uchar *c3 [[buffer(12)]],                                    \
      device const uchar *h3 [[buffer(13)]],                                    \
      device const uint *sb3 [[buffer(14)]],                                    \
      device bfloat *y0 [[buffer(15)]],                                         \
      device bfloat *y1 [[buffer(16)]],                                         \
      device bfloat *y2 [[buffer(17)]],                                         \
      device bfloat *y3 [[buffer(18)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(19)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    const uint tgs2 = (p.n2 + RPTG - 1u) / RPTG;                                \
    device const uchar *cs = c3;                                                \
    device const uint *sbs = sb3;                                               \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) { cs = c0; sbs = sb0; ys = y0; ns = p.n0; tgl = tg.x; }    \
    else if (tg.x < tgs0 + tgs1) { cs = c1; sbs = sb1; ys = y1; ns = p.n1; tgl = tg.x - tgs0; } \
    else if (tg.x < tgs0 + tgs1 + tgs2) { cs = c2; sbs = sb2; ys = y2; ns = p.n2; tgl = tg.x - tgs0 - tgs1; } \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    const float inv = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot) * p.inv_k + p.eps);           \
    if constexpr (HYBRID_Q8) {                                                  \
      const uint b0 = p.bits & 0xFFu;                                           \
      const uint b1_r = (p.bits >> 8u) & 0xFFu;                                 \
      const uint b2_r = (p.bits >> 16u) & 0xFFu;                                \
      const uint b3_r = (p.bits >> 24u) & 0xFFu;                                \
      const uint b1 = (b1_r != 0u) ? b1_r : b0;                                 \
      const uint b2 = (b2_r != 0u) ? b2_r : b0;                                 \
      const uint b3 = (b3_r != 0u) ? b3_r : b0;                                 \
      device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : ((tg.x < tgs0 + tgs1 + tgs2) ? h2 : h3)); \
      const uint bs = (tg.x < tgs0) ? b0 : ((tg.x < tgs0 + tgs1) ? b1 : ((tg.x < tgs0 + tgs1 + tgs2) ? b2 : b3)); \
      if (bs == 8u) {                                                           \
        pretiled_qmv_affine_kl32_impl<ROWS_SG, 8u, 16u, true, false, (FWHT_MODE != 0u)>( \
            hidden, cs, hs, sbs, ys, ns, p.k, tgl, sg, lane, rms_w, inv, p.w_off); \
        return;                                                                 \
      }                                                                         \
    } else {                                                                    \
      (void)h0; (void)h1; (void)h2; (void)h3;                                   \
    }                                                                           \
    pretiled_qmv_mivfp4_kl32_impl<ROWS_SG, 16u, FWHT_MODE, true, false>(        \
        hidden, cs, sbs, ys, ns, p.k, tgl, sg, lane, miv_lut_buf, rms_w, inv, p.w_off); \
  }

OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_r4_norm_t1, 4u, 40u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_r2_norm_t1, 2u, 40u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_r4_fwht_norm_t1, 4u, 40u, 1u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_r4_norm_t1, 4u, 41u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_r2_norm_t1, 2u, 41u, 0u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_r4_fwht_norm_t1, 4u, 41u, 1u, false)
OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_hybrid_r4_norm_t1, 4u, 40u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_hybrid_r2_norm_t1, 2u, 40u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_hybrid_r4_fwht_norm_t1, 4u, 40u, 1u, true)
OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_hybrid_r4_norm_t1, 4u, 41u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_hybrid_r2_norm_t1, 2u, 41u, 0u, true)
OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_hybrid_r4_fwht_norm_t1, 4u, 41u, 1u, true)

// ============================================================================
// v0.8.0-m5rt.14 M=2 ONLY Scalar KL32-BM2 (TDom=1 Batched B=2 Pure AR!)
// Proven on M5 Ultra cold-DRAM micro-probe (#198):
//   - MXFP4 r4: 863.7 GB/s (98.2% DRAM peak, 1.47x vs BM=8 SK=8 NAX!)
//   - Affine Q4/Q5/Q6/Q8 r2 + Q5High1Cache + sb_tiled: 772.3 GB/s (~1.25x!)
// Strictly M=2 ONLY (zero M=3/4/8 bloat; M=4 scalar lost on silicon!).
// ============================================================================

struct RmsNormInitZeroM2Params {
  uint input_features;
  uint num_sq_words;
  float epsilon;
  float weight_offset;
  uint num_moe_words;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_rmsnorm_init_zero_m2(
    device const bfloat *input [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device bfloat *output_a16 [[buffer(2)]],
    device uint *rms_sq_buf [[buffer(3)]],
    device uint *moe_tg_done_buf [[buffer(4)]],
    constant RmsNormInitZeroM2Params &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  if (row == 0u) {
    for (uint i = tid; i < p.num_sq_words; i += 128u) {
      rms_sq_buf[i * 2u] = 0u;
      rms_sq_buf[i * 2u + 1u] = 0u;
    }
    for (uint i = tid; i < p.num_moe_words; i += 128u) {
      moe_tg_done_buf[i] = 0u;
    }
  }
  if (row >= 2u) return;
  const ulong row_base = ulong(row) * p.input_features;
  device const bfloat *in_row = input + row_base;
  device bfloat *out_row = output_a16 + row_base;

  float sq = 0.0f;
  if ((p.input_features & 3u) == 0u) {
    device const bfloat4 *iv = reinterpret_cast<device const bfloat4 *>(in_row);
    const uint vecs = p.input_features >> 2u;
    for (uint v = tid; v < vecs; v += 128u) {
      const float4 fv = float4(iv[v]);
      sq = fma(fv.x, fv.x, sq);
      sq = fma(fv.y, fv.y, sq);
      sq = fma(fv.z, fv.z, sq);
      sq = fma(fv.w, fv.w, sq);
    }
  } else {
    for (uint c = tid; c < p.input_features; c += 128u) {
      const float fv = float(in_row[c]);
      sq = fma(fv, fv, sq);
    }
  }
  sq = simd_sum(sq);
  threadgroup float sm[4];
  if (lane == 0u) sm[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = ((sm[0] + sm[1]) + sm[2]) + sm[3];
  const float inv = rsqrt(total / float(p.input_features) + p.epsilon);
  if ((p.input_features & 3u) == 0u) {
    device const bfloat4 *iv = reinterpret_cast<device const bfloat4 *>(in_row);
    device const bfloat4 *wv = reinterpret_cast<device const bfloat4 *>(weight);
    device bfloat4 *ov = reinterpret_cast<device bfloat4 *>(out_row);
    const float4 off4 = float4(p.weight_offset);
    const uint vecs = p.input_features >> 2u;
    for (uint v = tid; v < vecs; v += 128u) {
      ov[v] = bfloat4(float4(iv[v]) * inv * (float4(wv[v]) + off4));
    }
  } else {
    for (uint c = tid; c < p.input_features; c += 128u) {
      out_row[c] = bfloat(float(in_row[c]) * inv * (float(weight[c]) + p.weight_offset));
    }
  }
}

inline void pretiled_mxfp4_m2_row_fma(
    device const uchar *d_tile,
    device const uchar *s_tile,
    uint rn,
    uint k_l,
    uint sub32,
    half4 h0_0,
    half4 h0_1,
    half4 h1_0,
    half4 h1_1,
    thread float &acc0,
    thread float &acc1) {
  const uint w = reinterpret_cast<device const uint *>(
      d_tile + ulong(rn) * 64ul)[k_l];
  const float sc = decode_e8m0(s_tile[ulong(rn) * 4ul + sub32]);
  const half4 wlo(
      pretiled_fp4_to_h16(w),
      pretiled_fp4_to_h16(w >> 4u),
      pretiled_fp4_to_h16(w >> 8u),
      pretiled_fp4_to_h16(w >> 12u));
  const half4 whi(
      pretiled_fp4_to_h16(w >> 16u),
      pretiled_fp4_to_h16(w >> 20u),
      pretiled_fp4_to_h16(w >> 24u),
      pretiled_fp4_to_h16(w >> 28u));
  const half d0_0 = h0_0.x * wlo.x + h0_0.y * wlo.y + h0_0.z * wlo.z + h0_0.w * wlo.w;
  const half d0_1 = h0_1.x * whi.x + h0_1.y * whi.y + h0_1.z * whi.z + h0_1.w * whi.w;
  const half d1_0 = h1_0.x * wlo.x + h1_0.y * wlo.y + h1_0.z * wlo.z + h1_0.w * wlo.w;
  const half d1_1 = h1_1.x * whi.x + h1_1.y * whi.y + h1_1.z * whi.z + h1_1.w * whi.w;
  acc0 = fma(float(d0_0) + float(d0_1), sc, acc0);
  acc1 = fma(float(d1_0) + float(d1_1), sc, acc1);
}

inline void pretiled_m2_epilogue_row(
    float a0,
    float a1,
    device bfloat *y,
    uint row_idx,
    uint n,
    uint lane) {
  const float v0 = simd_sum(a0);
  const float v1 = simd_sum(a1);
  if (lane == 0u && row_idx < n) {
    y[ulong(row_idx)] = bfloat(v0);
    y[ulong(n) + ulong(row_idx)] = bfloat(v1);
  }
}

inline void pretiled_m2_epilogue_add_sq_row(
    float a0,
    float a1,
    device bfloat *y,
    uint row_idx,
    uint n,
    uint lane,
    thread float &sg_sq0,
    thread float &sg_sq1) {
  const float v0 = simd_sum(a0);
  const float v1 = simd_sum(a1);
  if (lane == 0u && row_idx < n) {
    const ulong c0 = ulong(row_idx);
    const ulong c1 = ulong(n) + c0;
    const bfloat hn0 = bfloat(float(y[c0]) + float(bfloat(v0)));
    const bfloat hn1 = bfloat(float(y[c1]) + float(bfloat(v1)));
    y[c0] = hn0;
    y[c1] = hn1;
    const float hf0 = float(hn0);
    const float hf1 = float(hn1);
    sg_sq0 = fma(hf0, hf0, sg_sq0);
    sg_sq1 = fma(hf1, hf1, sg_sq1);
  }
}

inline void pretiled_m2_epilogue_swiglu_row(
    float g0_acc,
    float u0_acc,
    float g1_acc,
    float u1_acc,
    device bfloat *y,
    uint row_idx,
    uint n,
    uint lane) {
  const float g0 = simd_sum(g0_acc);
  const float u0 = simd_sum(u0_acc);
  const float g1 = simd_sum(g1_acc);
  const float u1 = simd_sum(u1_acc);
  if (lane == 0u && row_idx < n) {
    const float gv0 = float(bfloat(g0));
    const float uv0 = float(bfloat(u0));
    const float gv1 = float(bfloat(g1));
    const float uv1 = float(bfloat(u1));
    y[ulong(row_idx)] = bfloat((gv0 / (1.0f + exp(-gv0))) * uv0);
    y[ulong(n) + ulong(row_idx)] = bfloat((gv1 / (1.0f + exp(-gv1))) * uv1);
  }
}

template <uint ROWS_SG, uint BN, bool PROLOGUE_NORM = false, bool EPILOGUE_ADD_SQ = false, bool ALLOW_FWHT = false>
inline void pretiled_qmv_mxfp4_kl32_m2_impl(
    device const bfloat *x,
    device const uchar *nax_data,
    device const uchar *nax_scale,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane,
    device const bfloat *rms_w = nullptr,
    float inv_rms0 = 1.0f,
    float inv_rms1 = 1.0f,
    float w_off = 0.0f,
    device atomic_uint *rms_sq_buf = nullptr,
    uint sq_slot = 0u) {
  static_assert(BN == 16u || BN == 32u, "BN must be 16 or 32");
  static_assert(ROWS_SG == 1u || ROWS_SG == 2u || ROWS_SG == 4u,
                "ROWS_SG must be 1, 2, or 4");
  const uint row_sg = (tg_local * 2u + sg) * ROWS_SG;
  if (row_sg >= n) {
    return;
  }
  const uint k_eff = k & 0x1FFFFFFFu;
  const uint k_blocks = k_eff / 128u;
  const uint tile_n = row_sg / BN;
  const uint rn0 = row_sg % BN;
  constexpr ulong tile_code_bytes = ulong(BN) * 64ul;
  constexpr ulong tile_scale_bytes = ulong(BN) * 4ul;

  const uint b_sub = lane >> 4u;
  const uint k_l = lane & 15u;
  const uint sub32 = k_l >> 2u;

  float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
  float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

  const float4 off4 = float4(w_off);
  const ulong tile_base = ulong(tile_n) * k_blocks;
  device const bfloat *x1 = x + ulong(k_eff);
  if constexpr (ALLOW_FWHT) {
    const bool do_fwht = (k & 0x80000000u) != 0u;
    for (uint blk = 0u; blk < k_blocks; blk += 2u) {
      const uint cur_blk = blk + b_sub;
      float4 f0_0 = float4(0.0f), f0_1 = float4(0.0f);
      float4 f1_0 = float4(0.0f), f1_1 = float4(0.0f);
      if (cur_blk < k_blocks) {
        const ulong x_off = ulong(cur_blk) * 128ul + ulong(k_l) * 8ul;
        device const bfloat4 *xb0 = reinterpret_cast<device const bfloat4 *>(x + x_off);
        device const bfloat4 *xb1 = reinterpret_cast<device const bfloat4 *>(x1 + x_off);
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb = reinterpret_cast<device const bfloat4 *>(rms_w + x_off);
          const float4 w0 = float4(wb[0]) + off4;
          const float4 w1 = float4(wb[1]) + off4;
          f0_0 = float4(bfloat4(float4(xb0[0]) * inv_rms0 * w0));
          f0_1 = float4(bfloat4(float4(xb0[1]) * inv_rms0 * w1));
          f1_0 = float4(bfloat4(float4(xb1[0]) * inv_rms1 * w0));
          f1_1 = float4(bfloat4(float4(xb1[1]) * inv_rms1 * w1));
        } else {
          (void)rms_w; (void)inv_rms0; (void)inv_rms1; (void)off4;
          f0_0 = float4(xb0[0]);
          f0_1 = float4(xb0[1]);
          f1_0 = float4(xb1[0]);
          f1_1 = float4(xb1[1]);
        }
      }
      if (do_fwht) {
        omlx_m5_fwht64_sub8(f0_0, f0_1, lane);
        omlx_m5_fwht64_sub8(f1_0, f1_1, lane);
      }
      if (cur_blk < k_blocks) {
        const half4 h0_0 = half4(f0_0);
        const half4 h0_1 = half4(f0_1);
        const half4 h1_0 = half4(f1_0);
        const half4 h1_1 = half4(f1_1);
        const ulong idx = tile_base + cur_blk;
        device const uchar *d_tile = nax_data + idx * tile_code_bytes;
        device const uchar *s_tile = nax_scale + idx * tile_scale_bytes;
        pretiled_mxfp4_m2_row_fma(d_tile, s_tile, rn0 + 0u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, a0_0, a1_0);
        pretiled_mxfp4_m2_row_fma(d_tile, s_tile, rn0 + 1u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, a0_1, a1_1);
        if constexpr (ROWS_SG == 4u) {
          pretiled_mxfp4_m2_row_fma(d_tile, s_tile, rn0 + 2u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, a0_2, a1_2);
          pretiled_mxfp4_m2_row_fma(d_tile, s_tile, rn0 + 3u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, a0_3, a1_3);
        }
      }
    }
  } else {
    for (uint blk = 0u; blk < k_blocks; blk += 2u) {
      const uint cur_blk = blk + b_sub;
      if (cur_blk < k_blocks) {
        const ulong x_off = ulong(cur_blk) * 128ul + ulong(k_l) * 8ul;
        device const bfloat4 *xb0 = reinterpret_cast<device const bfloat4 *>(x + x_off);
        device const bfloat4 *xb1 = reinterpret_cast<device const bfloat4 *>(x1 + x_off);
        half4 h0_0, h0_1, h1_0, h1_1;
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb = reinterpret_cast<device const bfloat4 *>(rms_w + x_off);
          const float4 w0 = float4(wb[0]) + off4;
          const float4 w1 = float4(wb[1]) + off4;
          h0_0 = half4(float4(bfloat4(float4(xb0[0]) * inv_rms0 * w0)));
          h0_1 = half4(float4(bfloat4(float4(xb0[1]) * inv_rms0 * w1)));
          h1_0 = half4(float4(bfloat4(float4(xb1[0]) * inv_rms1 * w0)));
          h1_1 = half4(float4(bfloat4(float4(xb1[1]) * inv_rms1 * w1)));
        } else {
          (void)rms_w; (void)inv_rms0; (void)inv_rms1; (void)off4;
          h0_0 = half4(float4(xb0[0]));
          h0_1 = half4(float4(xb0[1]));
          h1_0 = half4(float4(xb1[0]));
          h1_1 = half4(float4(xb1[1]));
        }
        const ulong idx = tile_base + cur_blk;
        device const uchar *d_tile = nax_data + idx * tile_code_bytes;
        device const uchar *s_tile = nax_scale + idx * tile_scale_bytes;
        pretiled_mxfp4_m2_row_fma(d_tile, s_tile, rn0 + 0u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, a0_0, a1_0);
        pretiled_mxfp4_m2_row_fma(d_tile, s_tile, rn0 + 1u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, a0_1, a1_1);
        if constexpr (ROWS_SG == 4u) {
          pretiled_mxfp4_m2_row_fma(d_tile, s_tile, rn0 + 2u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, a0_2, a1_2);
          pretiled_mxfp4_m2_row_fma(d_tile, s_tile, rn0 + 3u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, a0_3, a1_3);
        }
      }
    }
  }

  if constexpr (EPILOGUE_ADD_SQ) {
    float sg_sq0 = 0.0f;
    float sg_sq1 = 0.0f;
    pretiled_m2_epilogue_add_sq_row(a0_0, a1_0, y, row_sg + 0u, n, lane, sg_sq0, sg_sq1);
    pretiled_m2_epilogue_add_sq_row(a0_1, a1_1, y, row_sg + 1u, n, lane, sg_sq0, sg_sq1);
    if constexpr (ROWS_SG == 4u) {
      pretiled_m2_epilogue_add_sq_row(a0_2, a1_2, y, row_sg + 2u, n, lane, sg_sq0, sg_sq1);
      pretiled_m2_epilogue_add_sq_row(a0_3, a1_3, y, row_sg + 3u, n, lane, sg_sq0, sg_sq1);
    }
    if (lane == 0u) {
      omlx_m5_rms_sq_atomic_add(rms_sq_buf, sq_slot * 2u + 0u, sg_sq0);
      omlx_m5_rms_sq_atomic_add(rms_sq_buf, sq_slot * 2u + 1u, sg_sq1);
    }
  } else {
    (void)rms_sq_buf; (void)sq_slot;
    pretiled_m2_epilogue_row(a0_0, a1_0, y, row_sg + 0u, n, lane);
    pretiled_m2_epilogue_row(a0_1, a1_1, y, row_sg + 1u, n, lane);
    if constexpr (ROWS_SG == 4u) {
      pretiled_m2_epilogue_row(a0_2, a1_2, y, row_sg + 2u, n, lane);
      pretiled_m2_epilogue_row(a0_3, a1_3, y, row_sg + 3u, n, lane);
    }
  }
}

template <uint ROWS_SG, uint BN, bool PROLOGUE_NORM = false, bool ALLOW_FWHT = false>
inline void pretiled_qmv_mxfp4_swiglu_kl32_m2_impl(
    device const bfloat *x,
    device const uchar *g_data,
    device const uchar *g_scale,
    device const uchar *u_data,
    device const uchar *u_scale,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane,
    device const bfloat *rms_w = nullptr,
    float inv_rms0 = 1.0f,
    float inv_rms1 = 1.0f,
    float w_off = 0.0f) {
  static_assert(BN == 16u || BN == 32u, "BN must be 16 or 32");
  static_assert(ROWS_SG == 1u || ROWS_SG == 2u || ROWS_SG == 4u,
                "ROWS_SG must be 1, 2, or 4");
  const uint row_sg = (tg_local * 2u + sg) * ROWS_SG;
  if (row_sg >= n) {
    return;
  }
  const uint k_eff = k & 0x1FFFFFFFu;
  const uint k_blocks = k_eff / 128u;
  const uint tile_n = row_sg / BN;
  const uint rn0 = row_sg % BN;
  constexpr ulong tile_code_bytes = ulong(BN) * 64ul;
  constexpr ulong tile_scale_bytes = ulong(BN) * 4ul;

  const uint b_sub = lane >> 4u;
  const uint k_l = lane & 15u;
  const uint sub32 = k_l >> 2u;

  float ag0_0 = 0.0f, ag0_1 = 0.0f, ag0_2 = 0.0f, ag0_3 = 0.0f;
  float ag1_0 = 0.0f, ag1_1 = 0.0f, ag1_2 = 0.0f, ag1_3 = 0.0f;
  float au0_0 = 0.0f, au0_1 = 0.0f, au0_2 = 0.0f, au0_3 = 0.0f;
  float au1_0 = 0.0f, au1_1 = 0.0f, au1_2 = 0.0f, au1_3 = 0.0f;

  const float4 off4 = float4(w_off);
  const ulong tile_base = ulong(tile_n) * k_blocks;
  device const bfloat *x1 = x + ulong(k_eff);
  if constexpr (ALLOW_FWHT) {
    const bool do_fwht = (k & 0x80000000u) != 0u;
    for (uint blk = 0u; blk < k_blocks; blk += 2u) {
      const uint cur_blk = blk + b_sub;
      float4 f0_0 = float4(0.0f), f0_1 = float4(0.0f);
      float4 f1_0 = float4(0.0f), f1_1 = float4(0.0f);
      if (cur_blk < k_blocks) {
        const ulong x_off = ulong(cur_blk) * 128ul + ulong(k_l) * 8ul;
        device const bfloat4 *xb0 = reinterpret_cast<device const bfloat4 *>(x + x_off);
        device const bfloat4 *xb1 = reinterpret_cast<device const bfloat4 *>(x1 + x_off);
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb = reinterpret_cast<device const bfloat4 *>(rms_w + x_off);
          const float4 w0 = float4(wb[0]) + off4;
          const float4 w1 = float4(wb[1]) + off4;
          f0_0 = float4(bfloat4(float4(xb0[0]) * inv_rms0 * w0));
          f0_1 = float4(bfloat4(float4(xb0[1]) * inv_rms0 * w1));
          f1_0 = float4(bfloat4(float4(xb1[0]) * inv_rms1 * w0));
          f1_1 = float4(bfloat4(float4(xb1[1]) * inv_rms1 * w1));
        } else {
          (void)rms_w; (void)inv_rms0; (void)inv_rms1; (void)off4;
          f0_0 = float4(xb0[0]);
          f0_1 = float4(xb0[1]);
          f1_0 = float4(xb1[0]);
          f1_1 = float4(xb1[1]);
        }
      }
      if (do_fwht) {
        omlx_m5_fwht64_sub8(f0_0, f0_1, lane);
        omlx_m5_fwht64_sub8(f1_0, f1_1, lane);
      }
      if (cur_blk < k_blocks) {
        const half4 h0_0 = half4(f0_0);
        const half4 h0_1 = half4(f0_1);
        const half4 h1_0 = half4(f1_0);
        const half4 h1_1 = half4(f1_1);
        const ulong idx = tile_base + cur_blk;
        device const uchar *gd_tile = g_data + idx * tile_code_bytes;
        device const uchar *gs_tile = g_scale + idx * tile_scale_bytes;
        device const uchar *ud_tile = u_data + idx * tile_code_bytes;
        device const uchar *us_tile = u_scale + idx * tile_scale_bytes;
        pretiled_mxfp4_m2_row_fma(gd_tile, gs_tile, rn0 + 0u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, ag0_0, ag1_0);
        pretiled_mxfp4_m2_row_fma(ud_tile, us_tile, rn0 + 0u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, au0_0, au1_0);
        pretiled_mxfp4_m2_row_fma(gd_tile, gs_tile, rn0 + 1u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, ag0_1, ag1_1);
        pretiled_mxfp4_m2_row_fma(ud_tile, us_tile, rn0 + 1u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, au0_1, au1_1);
        if constexpr (ROWS_SG == 4u) {
          pretiled_mxfp4_m2_row_fma(gd_tile, gs_tile, rn0 + 2u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, ag0_2, ag1_2);
          pretiled_mxfp4_m2_row_fma(ud_tile, us_tile, rn0 + 2u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, au0_2, au1_2);
          pretiled_mxfp4_m2_row_fma(gd_tile, gs_tile, rn0 + 3u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, ag0_3, ag1_3);
          pretiled_mxfp4_m2_row_fma(ud_tile, us_tile, rn0 + 3u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, au0_3, au1_3);
        }
      }
    }
  } else {
    for (uint blk = 0u; blk < k_blocks; blk += 2u) {
      const uint cur_blk = blk + b_sub;
      if (cur_blk < k_blocks) {
        const ulong x_off = ulong(cur_blk) * 128ul + ulong(k_l) * 8ul;
        device const bfloat4 *xb0 = reinterpret_cast<device const bfloat4 *>(x + x_off);
        device const bfloat4 *xb1 = reinterpret_cast<device const bfloat4 *>(x1 + x_off);
        half4 h0_0, h0_1, h1_0, h1_1;
        if constexpr (PROLOGUE_NORM) {
          device const bfloat4 *wb = reinterpret_cast<device const bfloat4 *>(rms_w + x_off);
          const float4 w0 = float4(wb[0]) + off4;
          const float4 w1 = float4(wb[1]) + off4;
          h0_0 = half4(float4(bfloat4(float4(xb0[0]) * inv_rms0 * w0)));
          h0_1 = half4(float4(bfloat4(float4(xb0[1]) * inv_rms0 * w1)));
          h1_0 = half4(float4(bfloat4(float4(xb1[0]) * inv_rms1 * w0)));
          h1_1 = half4(float4(bfloat4(float4(xb1[1]) * inv_rms1 * w1)));
        } else {
          (void)rms_w; (void)inv_rms0; (void)inv_rms1; (void)off4;
          h0_0 = half4(float4(xb0[0]));
          h0_1 = half4(float4(xb0[1]));
          h1_0 = half4(float4(xb1[0]));
          h1_1 = half4(float4(xb1[1]));
        }
        const ulong idx = tile_base + cur_blk;
        device const uchar *gd_tile = g_data + idx * tile_code_bytes;
        device const uchar *gs_tile = g_scale + idx * tile_scale_bytes;
        device const uchar *ud_tile = u_data + idx * tile_code_bytes;
        device const uchar *us_tile = u_scale + idx * tile_scale_bytes;
        pretiled_mxfp4_m2_row_fma(gd_tile, gs_tile, rn0 + 0u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, ag0_0, ag1_0);
        pretiled_mxfp4_m2_row_fma(ud_tile, us_tile, rn0 + 0u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, au0_0, au1_0);
        pretiled_mxfp4_m2_row_fma(gd_tile, gs_tile, rn0 + 1u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, ag0_1, ag1_1);
        pretiled_mxfp4_m2_row_fma(ud_tile, us_tile, rn0 + 1u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, au0_1, au1_1);
        if constexpr (ROWS_SG == 4u) {
          pretiled_mxfp4_m2_row_fma(gd_tile, gs_tile, rn0 + 2u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, ag0_2, ag1_2);
          pretiled_mxfp4_m2_row_fma(ud_tile, us_tile, rn0 + 2u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, au0_2, au1_2);
          pretiled_mxfp4_m2_row_fma(gd_tile, gs_tile, rn0 + 3u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, ag0_3, ag1_3);
          pretiled_mxfp4_m2_row_fma(ud_tile, us_tile, rn0 + 3u, k_l, sub32, h0_0, h0_1, h1_0, h1_1, au0_3, au1_3);
        }
      }
    }
  }

  pretiled_m2_epilogue_swiglu_row(ag0_0, au0_0, ag1_0, au1_0, y, row_sg + 0u, n, lane);
  pretiled_m2_epilogue_swiglu_row(ag0_1, au0_1, ag1_1, au1_1, y, row_sg + 1u, n, lane);
  if constexpr (ROWS_SG == 4u) {
    pretiled_m2_epilogue_swiglu_row(ag0_2, au0_2, ag1_2, au1_2, y, row_sg + 2u, n, lane);
    pretiled_m2_epilogue_swiglu_row(ag0_3, au0_3, ag1_3, au1_3, y, row_sg + 3u, n, lane);
  }
}

#define OMLX_M5_DEF_MXFP4_M2_SPEC(NAME, ROWS_SG, BN, ALLOW_FWHT)                \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *nax_data [[buffer(1)]],                               \
      device const uchar *nax_scale [[buffer(2)]],                              \
      device bfloat *y [[buffer(3)]],                                           \
      constant QmvT1Params &p [[buffer(4)]],                                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    pretiled_qmv_mxfp4_kl32_m2_impl<ROWS_SG, BN, false, false, ALLOW_FWHT>(     \
        x, nax_data, nax_scale, y, p.output_features, p.input_features, tg.x,   \
        sg, lane);                                                              \
  }

OMLX_M5_DEF_MXFP4_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r4_m2, 4u, 16u, false)
OMLX_M5_DEF_MXFP4_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r2_m2, 2u, 16u, false)
OMLX_M5_DEF_MXFP4_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn32_r4_m2, 4u, 32u, false)
OMLX_M5_DEF_MXFP4_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r4_fwht_m2, 4u, 16u, true)
OMLX_M5_DEF_MXFP4_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r2_fwht_m2, 2u, 16u, true)

#define OMLX_M5_DEF_MXFP4_SWIGLU_M2_SPEC(NAME, ROWS_SG, BN)                     \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *g_data [[buffer(1)]],                                 \
      device const uchar *g_scale [[buffer(2)]],                                \
      device const uchar *u_data [[buffer(3)]],                                 \
      device const uchar *u_scale [[buffer(4)]],                                \
      device bfloat *y [[buffer(5)]],                                           \
      constant QmvT1Params &p [[buffer(6)]],                                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    pretiled_qmv_mxfp4_swiglu_kl32_m2_impl<ROWS_SG, BN>(                        \
        x, g_data, g_scale, u_data, u_scale, y, p.output_features,              \
        p.input_features, tg.x, sg, lane);                                      \
  }

OMLX_M5_DEF_MXFP4_SWIGLU_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_swiglu_bn16_r4_m2, 4u, 16u)
OMLX_M5_DEF_MXFP4_SWIGLU_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_swiglu_bn16_r2_m2, 2u, 16u)

#define OMLX_M5_DEF_MXFP4_CONCAT3_M2_SPEC(NAME, ROWS_SG)                        \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *d0 [[buffer(1)]],                                     \
      device const uchar *s0 [[buffer(2)]],                                     \
      device const uchar *d1 [[buffer(3)]],                                     \
      device const uchar *s1 [[buffer(4)]],                                     \
      device const uchar *d2 [[buffer(5)]],                                     \
      device const uchar *s2 [[buffer(6)]],                                     \
      device bfloat *y0 [[buffer(7)]],                                          \
      device bfloat *y1 [[buffer(8)]],                                          \
      device bfloat *y2 [[buffer(9)]],                                          \
      constant PretiledQmvMxfp4Params &p [[buffer(10)]],                        \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    device const uchar *ds = (tg.x < tgs0) ? d0 : ((tg.x < tgs0 + tgs1) ? d1 : d2); \
    device const uchar *ss = (tg.x < tgs0) ? s0 : ((tg.x < tgs0 + tgs1) ? s1 : s2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2);  \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    pretiled_qmv_mxfp4_kl32_m2_impl<ROWS_SG, 16u>(x, ds, ss, ys, ns, p.k, tgl, sg, lane); \
  }

OMLX_M5_DEF_MXFP4_CONCAT3_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat3_bn16_r4_m2, 4u)
OMLX_M5_DEF_MXFP4_CONCAT3_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat3_bn16_r2_m2, 2u)

#define OMLX_M5_DEF_MXFP4_CONCAT4_M2_SPEC(NAME, ROWS_SG)                        \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *d0 [[buffer(1)]],                                     \
      device const uchar *s0 [[buffer(2)]],                                     \
      device const uchar *d1 [[buffer(3)]],                                     \
      device const uchar *s1 [[buffer(4)]],                                     \
      device const uchar *d2 [[buffer(5)]],                                     \
      device const uchar *s2 [[buffer(6)]],                                     \
      device const uchar *d3 [[buffer(7)]],                                     \
      device const uchar *s3 [[buffer(8)]],                                     \
      device bfloat *y0 [[buffer(9)]],                                          \
      device bfloat *y1 [[buffer(10)]],                                         \
      device bfloat *y2 [[buffer(11)]],                                         \
      device bfloat *y3 [[buffer(12)]],                                         \
      constant PretiledQmvConcat4Mxfp4Params &p [[buffer(13)]],                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    const uint tgs2 = (p.n2 + RPTG - 1u) / RPTG;                                \
    device const uchar *ds = d3;                                                \
    device const uchar *ss = s3;                                                \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) { ds = d0; ss = s0; ys = y0; ns = p.n0; tgl = tg.x; }      \
    else if (tg.x < tgs0 + tgs1) { ds = d1; ss = s1; ys = y1; ns = p.n1; tgl = tg.x - tgs0; } \
    else if (tg.x < tgs0 + tgs1 + tgs2) { ds = d2; ss = s2; ys = y2; ns = p.n2; tgl = tg.x - tgs0 - tgs1; } \
    pretiled_qmv_mxfp4_kl32_m2_impl<ROWS_SG, 16u>(x, ds, ss, ys, ns, p.k, tgl, sg, lane); \
  }

OMLX_M5_DEF_MXFP4_CONCAT4_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat4_r4_m2, 4u)
OMLX_M5_DEF_MXFP4_CONCAT4_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat4_r2_m2, 2u)

#define OMLX_M5_DEF_MXFP4_ADD_SQ_M2_SPEC(NAME, ROWS_SG, BN, ALLOW_FWHT)         \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *nax_data [[buffer(1)]],                               \
      device const uchar *nax_scale [[buffer(2)]],                              \
      device bfloat *hidden_inout [[buffer(3)]],                                \
      device atomic_uint *rms_sq_buf [[buffer(4)]],                            \
      constant PretiledQmvFusedNormParams &p [[buffer(5)]],                     \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    pretiled_qmv_mxfp4_kl32_m2_impl<ROWS_SG, BN, false, true, ALLOW_FWHT>(      \
        x, nax_data, nax_scale, hidden_inout, p.n0, p.k, tg.x, sg, lane,        \
        nullptr, 1.0f, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);                      \
  }

OMLX_M5_DEF_MXFP4_ADD_SQ_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r4_add_sq_m2, 4u, 16u, false)
OMLX_M5_DEF_MXFP4_ADD_SQ_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r2_add_sq_m2, 2u, 16u, false)
OMLX_M5_DEF_MXFP4_ADD_SQ_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r4_fwht_add_sq_m2, 4u, 16u, true)
OMLX_M5_DEF_MXFP4_ADD_SQ_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r2_fwht_add_sq_m2, 2u, 16u, true)

#define OMLX_M5_DEF_MXFP4_NORM_M2_SPEC(NAME, ROWS_SG, BN)                       \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *nax_data [[buffer(3)]],                               \
      device const uchar *nax_scale [[buffer(4)]],                              \
      device bfloat *y [[buffer(5)]],                                           \
      constant PretiledQmvFusedNormParams &p [[buffer(6)]],                     \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    const float inv0 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 0u) * p.inv_k + p.eps); \
    const float inv1 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 1u) * p.inv_k + p.eps); \
    pretiled_qmv_mxfp4_kl32_m2_impl<ROWS_SG, BN, true, false>(                  \
        hidden, nax_data, nax_scale, y, p.n0, p.k, tg.x, sg, lane,              \
        rms_w, inv0, inv1, p.w_off);                                            \
  }

OMLX_M5_DEF_MXFP4_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn32_r4_norm_m2, 4u, 32u)
OMLX_M5_DEF_MXFP4_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_bn16_r4_norm_m2, 4u, 16u)

#define OMLX_M5_DEF_MXFP4_SWIGLU_NORM_M2_SPEC(NAME, ROWS_SG, BN)                \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *gd [[buffer(3)]],                                     \
      device const uchar *gs [[buffer(4)]],                                     \
      device const uchar *ud [[buffer(5)]],                                     \
      device const uchar *us [[buffer(6)]],                                     \
      device bfloat *y [[buffer(7)]],                                           \
      constant PretiledQmvFusedNormParams &p [[buffer(8)]],                     \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    const float inv0 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 0u) * p.inv_k + p.eps); \
    const float inv1 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 1u) * p.inv_k + p.eps); \
    pretiled_qmv_mxfp4_swiglu_kl32_m2_impl<ROWS_SG, BN, true>(                  \
        hidden, gd, gs, ud, us, y, p.n0, p.k, tg.x, sg, lane,                   \
        rms_w, inv0, inv1, p.w_off);                                            \
  }

OMLX_M5_DEF_MXFP4_SWIGLU_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_swiglu_bn16_r4_norm_m2, 4u, 16u)
OMLX_M5_DEF_MXFP4_SWIGLU_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_swiglu_bn16_r2_norm_m2, 2u, 16u)

#define OMLX_M5_DEF_MXFP4_CONCAT3_NORM_M2_SPEC(NAME, ROWS_SG)                   \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *d0 [[buffer(3)]],                                     \
      device const uchar *s0 [[buffer(4)]],                                     \
      device const uchar *d1 [[buffer(5)]],                                     \
      device const uchar *s1 [[buffer(6)]],                                     \
      device const uchar *d2 [[buffer(7)]],                                     \
      device const uchar *s2 [[buffer(8)]],                                     \
      device bfloat *y0 [[buffer(9)]],                                          \
      device bfloat *y1 [[buffer(10)]],                                         \
      device bfloat *y2 [[buffer(11)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(12)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    device const uchar *ds = (tg.x < tgs0) ? d0 : ((tg.x < tgs0 + tgs1) ? d1 : d2); \
    device const uchar *ss = (tg.x < tgs0) ? s0 : ((tg.x < tgs0 + tgs1) ? s1 : s2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2);  \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    const float inv0 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 0u) * p.inv_k + p.eps); \
    const float inv1 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 1u) * p.inv_k + p.eps); \
    pretiled_qmv_mxfp4_kl32_m2_impl<ROWS_SG, 16u, true, false>(                 \
        hidden, ds, ss, ys, ns, p.k, tgl, sg, lane, rms_w, inv0, inv1, p.w_off); \
  }

OMLX_M5_DEF_MXFP4_CONCAT3_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat3_bn16_r4_norm_m2, 4u)
OMLX_M5_DEF_MXFP4_CONCAT3_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat3_bn16_r2_norm_m2, 2u)

#define OMLX_M5_DEF_MXFP4_CONCAT4_NORM_M2_SPEC(NAME, ROWS_SG)                   \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *d0 [[buffer(3)]],                                     \
      device const uchar *s0 [[buffer(4)]],                                     \
      device const uchar *d1 [[buffer(5)]],                                     \
      device const uchar *s1 [[buffer(6)]],                                     \
      device const uchar *d2 [[buffer(7)]],                                     \
      device const uchar *s2 [[buffer(8)]],                                     \
      device const uchar *d3 [[buffer(9)]],                                     \
      device const uchar *s3 [[buffer(10)]],                                    \
      device bfloat *y0 [[buffer(11)]],                                         \
      device bfloat *y1 [[buffer(12)]],                                         \
      device bfloat *y2 [[buffer(13)]],                                         \
      device bfloat *y3 [[buffer(14)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(15)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    constexpr uint RPTG = (ROWS_SG) * 2u;                                       \
    const uint tgs0 = (p.n0 + RPTG - 1u) / RPTG;                                \
    const uint tgs1 = (p.n1 + RPTG - 1u) / RPTG;                                \
    const uint tgs2 = (p.n2 + RPTG - 1u) / RPTG;                                \
    device const uchar *ds = d3;                                                \
    device const uchar *ss = s3;                                                \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) { ds = d0; ss = s0; ys = y0; ns = p.n0; tgl = tg.x; }      \
    else if (tg.x < tgs0 + tgs1) { ds = d1; ss = s1; ys = y1; ns = p.n1; tgl = tg.x - tgs0; } \
    else if (tg.x < tgs0 + tgs1 + tgs2) { ds = d2; ss = s2; ys = y2; ns = p.n2; tgl = tg.x - tgs0 - tgs1; } \
    const float inv0 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 0u) * p.inv_k + p.eps); \
    const float inv1 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 1u) * p.inv_k + p.eps); \
    pretiled_qmv_mxfp4_kl32_m2_impl<ROWS_SG, 16u, true, false>(                 \
        hidden, ds, ss, ys, ns, p.k, tgl, sg, lane, rms_w, inv0, inv1, p.w_off); \
  }

OMLX_M5_DEF_MXFP4_CONCAT4_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat4_r4_norm_m2, 4u)
OMLX_M5_DEF_MXFP4_CONCAT4_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mxfp4_concat4_r2_norm_m2, 2u)

// --- Affine M=2 ONLY Scalar KL32-BM2 (r2, zero-spill, Q4/Q5/Q6/Q8 + Q5High1 + sb_tiled) ---
__attribute__((always_inline)) inline void pretiled_affine_fma4_m2(
    uint q0, uint q1, uint q2, uint q3,
    float4 x0, float4 x1,
    thread float &d0, thread float &d1) {
  const float w0 = float(as_type<half>(ushort(0x6400u | q0)));
  const float w1 = float(as_type<half>(ushort(0x6400u | q1)));
  const float w2 = float(as_type<half>(ushort(0x6400u | q2)));
  const float w3 = float(as_type<half>(ushort(0x6400u | q3)));
  d0 = fma(x0.x, w0, d0); d1 = fma(x1.x, w0, d1);
  d0 = fma(x0.y, w1, d0); d1 = fma(x1.y, w1, d1);
  d0 = fma(x0.z, w2, d0); d1 = fma(x1.z, w2, d1);
  d0 = fma(x0.w, w3, d0); d1 = fma(x1.w, w3, d1);
}

template <uint Codebook>
__attribute__((always_inline)) inline float2 pretiled_mivfp4_dot16_f32_m2(
    device const uchar *c_tile,
    uint rn,
    uint k_l,
    uint ms_u,
    bool is_lane_v2,
    float4 x0_0, float4 x0_1, float4 x0_2, float4 x0_3,
    float4 x1_0, float4 x1_1, float4 x1_2, float4 x1_3) {
  const uint2 cw =
      reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
  const float u0 = float((ms_u >> (16u + (is_lane_v2 ? 0u : (k_l & 3u)) * 4u)) & 0xFu);
  const float u1 = float((ms_u >> (16u + (is_lane_v2 ? 1u : (k_l & 3u)) * 4u)) & 0xFu);
  const float u2 = float((ms_u >> (16u + (is_lane_v2 ? 2u : (k_l & 3u)) * 4u)) & 0xFu);
  const float u3 = float((ms_u >> (16u + (is_lane_v2 ? 3u : (k_l & 3u)) * 4u)) & 0xFu);
  float s0_0, s1_0, s0_1, s1_1, s0_2, s1_2, s0_3, s1_3;
  {
    const float w0 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x);
    const float w1 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >>  4u);
    const float w2 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >>  8u);
    const float w3 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >> 12u);
    s0_0 = fma(x0_0.w, w3, fma(x0_0.z, w2, fma(x0_0.y, w1, x0_0.x * w0)));
    s1_0 = fma(x1_0.w, w3, fma(x1_0.z, w2, fma(x1_0.y, w1, x1_0.x * w0)));
  }
  {
    const float w0 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >> 16u);
    const float w1 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >> 20u);
    const float w2 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >> 24u);
    const float w3 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.x >> 28u);
    s0_1 = fma(x0_1.w, w3, fma(x0_1.z, w2, fma(x0_1.y, w1, x0_1.x * w0)));
    s1_1 = fma(x1_1.w, w3, fma(x1_1.z, w2, fma(x1_1.y, w1, x1_1.x * w0)));
  }
  {
    const float w0 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y);
    const float w1 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >>  4u);
    const float w2 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >>  8u);
    const float w3 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >> 12u);
    s0_2 = fma(x0_2.w, w3, fma(x0_2.z, w2, fma(x0_2.y, w1, x0_2.x * w0)));
    s1_2 = fma(x1_2.w, w3, fma(x1_2.z, w2, fma(x1_2.y, w1, x1_2.x * w0)));
  }
  {
    const float w0 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >> 16u);
    const float w1 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >> 20u);
    const float w2 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >> 24u);
    const float w3 = omlx_m5_mivfp4_decode_unit_f32<Codebook>(cw.y >> 28u);
    s0_3 = fma(x0_3.w, w3, fma(x0_3.z, w2, fma(x0_3.y, w1, x0_3.x * w0)));
    s1_3 = fma(x1_3.w, w3, fma(x1_3.z, w2, fma(x1_3.y, w1, x1_3.x * w0)));
  }
  return float2(
      fma(u0, s0_0, fma(u1, s0_1, fma(u2, s0_2, u3 * s0_3))),
      fma(u0, s1_0, fma(u1, s1_1, fma(u2, s1_2, u3 * s1_3))));
}

__attribute__((always_inline)) inline float2 pretiled_mivfp4_dot16_f32_m2_lut(
    device const uchar *c_tile,
    uint rn,
    uint k_l,
    uint ms_u,
    bool is_lane_v2,
    float4 x0_0, float4 x0_1, float4 x0_2, float4 x0_3,
    float4 x1_0, float4 x1_1, float4 x1_2, float4 x1_3,
    threadgroup const half2 *lut2) {
  const uint2 cw =
      reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
  const half4 uh = is_lane_v2
      ? pretiled_mivfp4_decode_u4_h4(ms_u)
      : half4(as_type<half>(ushort(0x6400u | ((ms_u >> (16u + (k_l & 3u) * 4u)) & 0xFu))) - 1024.0h);
  half2 p0 = lut2[cw.x & 0xFFu];
  half2 p1 = lut2[(cw.x >> 8u) & 0xFFu];
  float d0 = float(uh.x) * fma(x0_0.w, float(p1.y), fma(x0_0.z, float(p1.x), fma(x0_0.y, float(p0.y), x0_0.x * float(p0.x))));
  float d1 = float(uh.x) * fma(x1_0.w, float(p1.y), fma(x1_0.z, float(p1.x), fma(x1_0.y, float(p0.y), x1_0.x * float(p0.x))));
  p0 = lut2[(cw.x >> 16u) & 0xFFu];
  p1 = lut2[cw.x >> 24u];
  d0 = fma(float(uh.y), fma(x0_1.w, float(p1.y), fma(x0_1.z, float(p1.x), fma(x0_1.y, float(p0.y), x0_1.x * float(p0.x)))), d0);
  d1 = fma(float(uh.y), fma(x1_1.w, float(p1.y), fma(x1_1.z, float(p1.x), fma(x1_1.y, float(p0.y), x1_1.x * float(p0.x)))), d1);
  p0 = lut2[cw.y & 0xFFu];
  p1 = lut2[(cw.y >> 8u) & 0xFFu];
  d0 = fma(float(uh.z), fma(x0_2.w, float(p1.y), fma(x0_2.z, float(p1.x), fma(x0_2.y, float(p0.y), x0_2.x * float(p0.x)))), d0);
  d1 = fma(float(uh.z), fma(x1_2.w, float(p1.y), fma(x1_2.z, float(p1.x), fma(x1_2.y, float(p0.y), x1_2.x * float(p0.x)))), d1);
  p0 = lut2[(cw.y >> 16u) & 0xFFu];
  p1 = lut2[cw.y >> 24u];
  d0 = fma(float(uh.w), fma(x0_3.w, float(p1.y), fma(x0_3.z, float(p1.x), fma(x0_3.y, float(p0.y), x0_3.x * float(p0.x)))), d0);
  d1 = fma(float(uh.w), fma(x1_3.w, float(p1.y), fma(x1_3.z, float(p1.x), fma(x1_3.y, float(p0.y), x1_3.x * float(p0.x)))), d1);
  return float2(d0, d1);
}

template <uint BITS>
__attribute__((always_inline)) inline float2 pretiled_affine_dot16_f32_m2(
    device const uchar *c_tile,
    device const uchar *h_tile,
    uint rn,
    uint k_l,
    float4 x0_0, float4 x0_1, float4 x0_2, float4 x0_3,
    float4 x1_0, float4 x1_1, float4 x1_2, float4 x1_3,
    uint sb_p = 0u,
    bool is_lane_v2 = true) {
  if constexpr (BITS == 40u || BITS == 41u) {
    (void)h_tile;
    return pretiled_mivfp4_dot16_f32_m2<(BITS == 41u) ? 1u : 0u>(
        c_tile, rn, k_l, sb_p, is_lane_v2, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3);
  }
  (void)sb_p; (void)is_lane_v2;
  float d0 = 0.0f;
  float d1 = 0.0f;
  if constexpr (BITS == 4u) {
    (void)h_tile;
    const uint2 cw =
        reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
    pretiled_affine_fma4_m2(cw.x & 0xFu, (cw.x >> 4u) & 0xFu, (cw.x >> 8u) & 0xFu, (cw.x >> 12u) & 0xFu, x0_0, x1_0, d0, d1);
    pretiled_affine_fma4_m2((cw.x >> 16u) & 0xFu, (cw.x >> 20u) & 0xFu, (cw.x >> 24u) & 0xFu, (cw.x >> 28u) & 0xFu, x0_1, x1_1, d0, d1);
    pretiled_affine_fma4_m2(cw.y & 0xFu, (cw.y >> 4u) & 0xFu, (cw.y >> 8u) & 0xFu, (cw.y >> 12u) & 0xFu, x0_2, x1_2, d0, d1);
    pretiled_affine_fma4_m2((cw.y >> 16u) & 0xFu, (cw.y >> 20u) & 0xFu, (cw.y >> 24u) & 0xFu, (cw.y >> 28u) & 0xFu, x0_3, x1_3, d0, d1);
  } else if constexpr (BITS == 6u) {
    const uint2 cw =
        reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
    const uint hw =
        reinterpret_cast<device const uint *>(h_tile + ulong(rn) * 16ul)[k_l];
    pretiled_affine_fma4_m2(
        (cw.x & 0xFu) | ((hw & 3u) << 4u),
        ((cw.x >> 4u) & 0xFu) | (((hw >> 2u) & 3u) << 4u),
        ((cw.x >> 8u) & 0xFu) | (((hw >> 4u) & 3u) << 4u),
        ((cw.x >> 12u) & 0xFu) | (((hw >> 6u) & 3u) << 4u),
        x0_0, x1_0, d0, d1);
    pretiled_affine_fma4_m2(
        ((cw.x >> 16u) & 0xFu) | (((hw >> 8u) & 3u) << 4u),
        ((cw.x >> 20u) & 0xFu) | (((hw >> 10u) & 3u) << 4u),
        ((cw.x >> 24u) & 0xFu) | (((hw >> 12u) & 3u) << 4u),
        ((cw.x >> 28u) & 0xFu) | (((hw >> 14u) & 3u) << 4u),
        x0_1, x1_1, d0, d1);
    pretiled_affine_fma4_m2(
        (cw.y & 0xFu) | (((hw >> 16u) & 3u) << 4u),
        ((cw.y >> 4u) & 0xFu) | (((hw >> 18u) & 3u) << 4u),
        ((cw.y >> 8u) & 0xFu) | (((hw >> 20u) & 3u) << 4u),
        ((cw.y >> 12u) & 0xFu) | (((hw >> 22u) & 3u) << 4u),
        x0_2, x1_2, d0, d1);
    pretiled_affine_fma4_m2(
        ((cw.y >> 16u) & 0xFu) | (((hw >> 24u) & 3u) << 4u),
        ((cw.y >> 20u) & 0xFu) | (((hw >> 26u) & 3u) << 4u),
        ((cw.y >> 24u) & 0xFu) | (((hw >> 28u) & 3u) << 4u),
        ((cw.y >> 28u) & 0xFu) | (((hw >> 30u) & 3u) << 4u),
        x0_3, x1_3, d0, d1);
  } else if constexpr (BITS == 5u) {
    const uint2 cw =
        reinterpret_cast<device const uint2 *>(c_tile + ulong(rn) * 32ul)[k_l];
    const uint hw = uint(
        reinterpret_cast<device const ushort *>(h_tile + ulong(rn) * 8ul)[k_l]);
    pretiled_affine_fma4_m2(
        (cw.x & 0xFu) | ((hw & 1u) << 4u),
        ((cw.x >> 4u) & 0xFu) | (((hw >> 1u) & 1u) << 4u),
        ((cw.x >> 8u) & 0xFu) | (((hw >> 2u) & 1u) << 4u),
        ((cw.x >> 12u) & 0xFu) | (((hw >> 3u) & 1u) << 4u),
        x0_0, x1_0, d0, d1);
    pretiled_affine_fma4_m2(
        ((cw.x >> 16u) & 0xFu) | (((hw >> 4u) & 1u) << 4u),
        ((cw.x >> 20u) & 0xFu) | (((hw >> 5u) & 1u) << 4u),
        ((cw.x >> 24u) & 0xFu) | (((hw >> 6u) & 1u) << 4u),
        ((cw.x >> 28u) & 0xFu) | (((hw >> 7u) & 1u) << 4u),
        x0_1, x1_1, d0, d1);
    pretiled_affine_fma4_m2(
        (cw.y & 0xFu) | (((hw >> 8u) & 1u) << 4u),
        ((cw.y >> 4u) & 0xFu) | (((hw >> 9u) & 1u) << 4u),
        ((cw.y >> 8u) & 0xFu) | (((hw >> 10u) & 1u) << 4u),
        ((cw.y >> 12u) & 0xFu) | (((hw >> 11u) & 1u) << 4u),
        x0_2, x1_2, d0, d1);
    pretiled_affine_fma4_m2(
        ((cw.y >> 16u) & 0xFu) | (((hw >> 12u) & 1u) << 4u),
        ((cw.y >> 20u) & 0xFu) | (((hw >> 13u) & 1u) << 4u),
        ((cw.y >> 24u) & 0xFu) | (((hw >> 14u) & 1u) << 4u),
        ((cw.y >> 28u) & 0xFu) | (((hw >> 15u) & 1u) << 4u),
        x0_3, x1_3, d0, d1);
  } else if constexpr (BITS == 8u) {
    (void)h_tile;
    const uint4 cb =
        reinterpret_cast<device const uint4 *>(c_tile + ulong(rn) * 64ul)[k_l];
    pretiled_affine_fma4_m2(cb.x & 0xFFu, (cb.x >> 8u) & 0xFFu, (cb.x >> 16u) & 0xFFu, cb.x >> 24u, x0_0, x1_0, d0, d1);
    pretiled_affine_fma4_m2(cb.y & 0xFFu, (cb.y >> 8u) & 0xFFu, (cb.y >> 16u) & 0xFFu, cb.y >> 24u, x0_1, x1_1, d0, d1);
    pretiled_affine_fma4_m2(cb.z & 0xFFu, (cb.z >> 8u) & 0xFFu, (cb.z >> 16u) & 0xFFu, cb.z >> 24u, x0_2, x1_2, d0, d1);
    pretiled_affine_fma4_m2(cb.w & 0xFFu, (cb.w >> 8u) & 0xFFu, (cb.w >> 16u) & 0xFFu, cb.w >> 24u, x0_3, x1_3, d0, d1);
  } else {
    const uint lw =
        reinterpret_cast<device const uint *>(c_tile + ulong(rn) * 16ul)[k_l];
    const uint hw = uint(
        reinterpret_cast<device const ushort *>(h_tile + ulong(rn) * 8ul)[k_l]);
    pretiled_affine_fma4_m2(
        (lw & 3u) | ((hw & 1u) << 2u),
        ((lw >> 2u) & 3u) | (((hw >> 1u) & 1u) << 2u),
        ((lw >> 4u) & 3u) | (((hw >> 2u) & 1u) << 2u),
        ((lw >> 6u) & 3u) | (((hw >> 3u) & 1u) << 2u),
        x0_0, x1_0, d0, d1);
    pretiled_affine_fma4_m2(
        ((lw >> 8u) & 3u) | (((hw >> 4u) & 1u) << 2u),
        ((lw >> 10u) & 3u) | (((hw >> 5u) & 1u) << 2u),
        ((lw >> 12u) & 3u) | (((hw >> 6u) & 1u) << 2u),
        ((lw >> 14u) & 3u) | (((hw >> 7u) & 1u) << 2u),
        x0_1, x1_1, d0, d1);
    pretiled_affine_fma4_m2(
        ((lw >> 16u) & 3u) | (((hw >> 8u) & 1u) << 2u),
        ((lw >> 18u) & 3u) | (((hw >> 9u) & 1u) << 2u),
        ((lw >> 20u) & 3u) | (((hw >> 10u) & 1u) << 2u),
        ((lw >> 22u) & 3u) | (((hw >> 11u) & 1u) << 2u),
        x0_2, x1_2, d0, d1);
    pretiled_affine_fma4_m2(
        ((lw >> 24u) & 3u) | (((hw >> 12u) & 1u) << 2u),
        ((lw >> 26u) & 3u) | (((hw >> 13u) & 1u) << 2u),
        ((lw >> 28u) & 3u) | (((hw >> 14u) & 1u) << 2u),
        ((lw >> 30u) & 3u) | (((hw >> 15u) & 1u) << 2u),
        x0_3, x1_3, d0, d1);
  }
  return float2(d0, d1);
}

__attribute__((always_inline)) inline float2 pretiled_affine_dot16_f32_m2_dyn(
    device const uchar *c_tile,
    device const uchar *h_tile,
    uint rn,
    uint bits,
    uint k_l,
    float4 x0_0, float4 x0_1, float4 x0_2, float4 x0_3,
    float4 x1_0, float4 x1_1, float4 x1_2, float4 x1_3,
    uint sb_p = 0u,
    bool is_lane_v2 = true) {
  if (bits == 40u) return pretiled_mivfp4_dot16_f32_m2<0u>(c_tile, rn, k_l, sb_p, is_lane_v2, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3);
  if (bits == 41u) return pretiled_mivfp4_dot16_f32_m2<1u>(c_tile, rn, k_l, sb_p, is_lane_v2, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3);
  if (bits == 4u) return pretiled_affine_dot16_f32_m2<4u>(c_tile, h_tile, rn, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3);
  if (bits == 6u) return pretiled_affine_dot16_f32_m2<6u>(c_tile, h_tile, rn, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3);
  if (bits == 8u) return pretiled_affine_dot16_f32_m2<8u>(c_tile, h_tile, rn, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3);
  if (bits == 5u) return pretiled_affine_dot16_f32_m2<5u>(c_tile, h_tile, rn, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3);
  return pretiled_affine_dot16_f32_m2<3u>(c_tile, h_tile, rn, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3);
}

template <bool PROLOGUE_NORM, bool ALLOW_FWHT = false>
__attribute__((always_inline)) inline void pretiled_affine_load16_m2(
    device const bfloat *x0,
    device const bfloat *x1,
    device const bfloat *rms_w,
    ulong group_base,
    uint k_l,
    uint lane,
    bool valid_g,
    bool is_lane_v2,
    bool do_fwht,
    float inv_rms0,
    float inv_rms1,
    float4 off4,
    thread float4 &x0_0, thread float4 &x0_1, thread float4 &x0_2, thread float4 &x0_3,
    thread float4 &x1_0, thread float4 &x1_1, thread float4 &x1_2, thread float4 &x1_3,
    thread float &lsum0, thread float &lsum1) {
  float4 v0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  float4 v1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  if (valid_g) {
    if (is_lane_v2) {
      device const bfloat4 *xb0 = reinterpret_cast<device const bfloat4 *>(x0 + group_base);
      device const bfloat4 *xb1 = reinterpret_cast<device const bfloat4 *>(x1 + group_base);
      if constexpr (PROLOGUE_NORM) {
        device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + group_base);
#pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
          const uint idx4 = s * 4u + k_l;
          const float4 w = float4(wb4[idx4]) + off4;
          v0[s] = float4(bfloat4(float4(xb0[idx4]) * inv_rms0 * w));
          v1[s] = float4(bfloat4(float4(xb1[idx4]) * inv_rms1 * w));
        }
      } else {
        (void)rms_w; (void)inv_rms0; (void)inv_rms1; (void)off4;
#pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
          const uint idx4 = s * 4u + k_l;
          v0[s] = float4(xb0[idx4]);
          v1[s] = float4(xb1[idx4]);
        }
      }
    } else {
      const ulong x_off = group_base + ulong(k_l) * 16ul;
      device const bfloat4 *xb0 = reinterpret_cast<device const bfloat4 *>(x0 + x_off);
      device const bfloat4 *xb1 = reinterpret_cast<device const bfloat4 *>(x1 + x_off);
      if constexpr (PROLOGUE_NORM) {
        device const bfloat4 *wb4 = reinterpret_cast<device const bfloat4 *>(rms_w + x_off);
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          const float4 w = float4(wb4[i]) + off4;
          v0[i] = float4(bfloat4(float4(xb0[i]) * inv_rms0 * w));
          v1[i] = float4(bfloat4(float4(xb1[i]) * inv_rms1 * w));
        }
      } else {
        (void)rms_w; (void)inv_rms0; (void)inv_rms1; (void)off4;
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          v0[i] = float4(xb0[i]);
          v1[i] = float4(xb1[i]);
        }
      }
    }
  }
  if constexpr (ALLOW_FWHT) {
    if (do_fwht) {
      if (is_lane_v2) {
        omlx_m5_fwht64_sub4_pi64(v0, lane);
        omlx_m5_fwht64_sub4_pi64(v1, lane);
      } else {
        omlx_m5_fwht64_sub4_linear(v0, lane);
        omlx_m5_fwht64_sub4_linear(v1, lane);
      }
    }
  } else {
    (void)do_fwht; (void)lane;
  }
  x0_0 = v0[0]; x0_1 = v0[1]; x0_2 = v0[2]; x0_3 = v0[3];
  x1_0 = v1[0]; x1_1 = v1[1]; x1_2 = v1[2]; x1_3 = v1[3];
  lsum0 = ((x0_0.x + x0_0.y) + (x0_0.z + x0_0.w)) +
          ((x0_1.x + x0_1.y) + (x0_1.z + x0_1.w)) +
          ((x0_2.x + x0_2.y) + (x0_2.z + x0_2.w)) +
          ((x0_3.x + x0_3.y) + (x0_3.z + x0_3.w));
  lsum1 = ((x1_0.x + x1_0.y) + (x1_0.z + x1_0.w)) +
          ((x1_1.x + x1_1.y) + (x1_1.z + x1_1.w)) +
          ((x1_2.x + x1_2.y) + (x1_2.z + x1_2.w)) +
          ((x1_3.x + x1_3.y) + (x1_3.z + x1_3.w));
}

template <uint BITS, uint BN, bool PROLOGUE_NORM = false, bool EPILOGUE_ADD_SQ = false, bool ALLOW_FWHT = false>
inline void pretiled_qmv_affine_kl32_m2_impl(
    device const bfloat *x,
    device const uchar *nax_codes,
    device const uchar *nax_high,
    device const uint *nax_sb,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane,
    device const bfloat *rms_w = nullptr,
    float inv_rms0 = 1.0f,
    float inv_rms1 = 1.0f,
    float w_off = 0.0f,
    device atomic_uint *rms_sq_buf = nullptr,
    uint sq_slot = 0u,
    threadgroup const half2 *miv_lut = nullptr) {
  static_assert(BN == 16u || BN == 32u, "BN must be 16 or 32");
  const uint row_sg = (tg_local * 2u + sg) * 2u;
  if (row_sg >= n) {
    return;
  }
  const bool is_lane_v2 = (k & 0x40000000u) != 0u;
  const bool do_fwht = ALLOW_FWHT && ((k & 0x80000000u) != 0u);
  const bool direct_ms = ((BITS == 40u || BITS == 41u) && ((k & 0x20000000u) != 0u));
  const uint k_eff = k & 0x1FFFFFFFu;
  const uint groups = k_eff / 64u;
  const uint tile_n = row_sg / BN;
  const uint rn0 = row_sg % BN;
  const ulong sb_stride = direct_ms ? ulong(((n + BN - 1u) / BN) * BN) : ulong(BN);
  const ulong sb_base = direct_ms ? ulong(row_sg) : (ulong(tile_n) * groups * ulong(BN) + ulong(rn0));
  constexpr ulong code_tile_bytes =
      ulong(BN) * ((BITS == 3u) ? 16ul : ((BITS == 8u) ? 64ul : 32ul));
  constexpr ulong high_tile_bytes =
      ulong(BN) * ((BITS == 3u || BITS == 5u) ? 8ul : ((BITS == 6u) ? 16ul : 0ul));

  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  float a0_0 = 0.0f, a0_1 = 0.0f;
  float a1_0 = 0.0f, a1_1 = 0.0f;

  const float4 off4 = float4(w_off);
  const ulong tile_base = ulong(tile_n) * groups;
  device const bfloat *x1 = x + ulong(k_eff);
  for (uint g = 0u; g < groups; g += 8u) {
    const uint cur_g = g + g_sub;
    float4 x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3;
    float lsum0, lsum1;
    if constexpr (ALLOW_FWHT) {
      pretiled_affine_load16_m2<PROLOGUE_NORM, true>(
          x, x1, rms_w, ulong(cur_g) * 64ul, k_l, lane, cur_g < groups,
          is_lane_v2, do_fwht, inv_rms0, inv_rms1, off4,
          x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, lsum0, lsum1);
    }
    if (cur_g < groups) {
      if constexpr (!ALLOW_FWHT) {
        pretiled_affine_load16_m2<PROLOGUE_NORM, false>(
            x, x1, rms_w, ulong(cur_g) * 64ul, k_l, lane, true,
            is_lane_v2, false, inv_rms0, inv_rms1, off4,
            x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, lsum0, lsum1);
      }
      const ulong idx = tile_base + cur_g;
      device const uchar *c_tile = nax_codes + idx * code_tile_bytes;
      device const uchar *h_tile = nax_high + idx * high_tile_bytes;
      const uint2 sb2 = *reinterpret_cast<device const uint2 *>(nax_sb + sb_base + ulong(cur_g) * sb_stride);
      {
        const float sc = as_type<float>((sb2.x & 0xFFFFu) << 16u);
        const float2 dv = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
            ? pretiled_mivfp4_dot16_f32_m2_lut(c_tile, rn0 + 0u, k_l, sb2.x, is_lane_v2, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, miv_lut)
            : pretiled_affine_dot16_f32_m2<BITS>(c_tile, h_tile, rn0 + 0u, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, sb2.x, is_lane_v2);
        if constexpr (BITS == 40u || BITS == 41u) {
          a0_0 = fma(sc, dv.x, a0_0);
          a1_0 = fma(sc, dv.y, a1_0);
        } else {
          const float bi = as_type<float>(sb2.x & 0xFFFF0000u) - 1024.0f * sc;
          a0_0 = fma(sc, dv.x, fma(bi, lsum0, a0_0));
          a1_0 = fma(sc, dv.y, fma(bi, lsum1, a1_0));
        }
      }
      {
        const float sc = as_type<float>((sb2.y & 0xFFFFu) << 16u);
        const float2 dv = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
            ? pretiled_mivfp4_dot16_f32_m2_lut(c_tile, rn0 + 1u, k_l, sb2.y, is_lane_v2, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, miv_lut)
            : pretiled_affine_dot16_f32_m2<BITS>(c_tile, h_tile, rn0 + 1u, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, sb2.y, is_lane_v2);
        if constexpr (BITS == 40u || BITS == 41u) {
          a0_1 = fma(sc, dv.x, a0_1);
          a1_1 = fma(sc, dv.y, a1_1);
        } else {
          const float bi = as_type<float>(sb2.y & 0xFFFF0000u) - 1024.0f * sc;
          a0_1 = fma(sc, dv.x, fma(bi, lsum0, a0_1));
          a1_1 = fma(sc, dv.y, fma(bi, lsum1, a1_1));
        }
      }
    }
  }

  if constexpr (EPILOGUE_ADD_SQ) {
    float sg_sq0 = 0.0f;
    float sg_sq1 = 0.0f;
    pretiled_m2_epilogue_add_sq_row(a0_0, a1_0, y, row_sg + 0u, n, lane, sg_sq0, sg_sq1);
    pretiled_m2_epilogue_add_sq_row(a0_1, a1_1, y, row_sg + 1u, n, lane, sg_sq0, sg_sq1);
    if (lane == 0u) {
      omlx_m5_rms_sq_atomic_add(rms_sq_buf, sq_slot * 2u + 0u, sg_sq0);
      omlx_m5_rms_sq_atomic_add(rms_sq_buf, sq_slot * 2u + 1u, sg_sq1);
    }
  } else {
    (void)rms_sq_buf; (void)sq_slot;
    pretiled_m2_epilogue_row(a0_0, a1_0, y, row_sg + 0u, n, lane);
    pretiled_m2_epilogue_row(a0_1, a1_1, y, row_sg + 1u, n, lane);
  }
}

template <uint BITS, bool PROLOGUE_NORM = false, bool ALLOW_FWHT = false>
inline void pretiled_qmv_affine_swiglu_kl32_m2_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const uint *u_sb,
    device bfloat *y,
    uint n,
    uint k,
    uint tg_local,
    uint sg,
    uint lane,
    device const bfloat *rms_w = nullptr,
    float inv_rms0 = 1.0f,
    float inv_rms1 = 1.0f,
    float w_off = 0.0f,
    threadgroup const half2 *miv_lut = nullptr) {
  constexpr uint BN = 16u;
  const uint row_sg = (tg_local * 2u + sg) * 2u;
  if (row_sg >= n) {
    return;
  }
  const bool is_lane_v2 = (k & 0x40000000u) != 0u;
  const bool do_fwht = ALLOW_FWHT && ((k & 0x80000000u) != 0u);
  const bool direct_ms = ((BITS == 40u || BITS == 41u) && ((k & 0x20000000u) != 0u));
  const uint k_eff = k & 0x1FFFFFFFu;
  const uint groups = k_eff / 64u;
  const uint tile_n = row_sg / BN;
  const uint rn0 = row_sg % BN;
  const ulong sb_stride = direct_ms ? ulong(((n + BN - 1u) / BN) * BN) : ulong(BN);
  const ulong sb_base = direct_ms ? ulong(row_sg) : (ulong(tile_n) * groups * ulong(BN) + ulong(rn0));
  constexpr ulong c_tile_bytes =
      ulong(BN) * ((BITS == 3u) ? 16ul : ((BITS == 8u) ? 64ul : 32ul));
  constexpr ulong h_tile_bytes =
      ulong(BN) * ((BITS == 3u || BITS == 5u) ? 8ul : ((BITS == 6u) ? 16ul : 0ul));

  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  float ag0_0 = 0.0f, ag0_1 = 0.0f, ag1_0 = 0.0f, ag1_1 = 0.0f;
  float au0_0 = 0.0f, au0_1 = 0.0f, au1_0 = 0.0f, au1_1 = 0.0f;

  const float4 off4 = float4(w_off);
  const ulong tile_base = ulong(tile_n) * groups;
  device const bfloat *x1 = x + ulong(k_eff);
  for (uint g = 0u; g < groups; g += 8u) {
    const uint cur_g = g + g_sub;
    float4 x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3;
    float lsum0, lsum1;
    if constexpr (ALLOW_FWHT) {
      pretiled_affine_load16_m2<PROLOGUE_NORM, true>(
          x, x1, rms_w, ulong(cur_g) * 64ul, k_l, lane, cur_g < groups,
          is_lane_v2, do_fwht, inv_rms0, inv_rms1, off4,
          x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, lsum0, lsum1);
    }
    if (cur_g < groups) {
      if constexpr (!ALLOW_FWHT) {
        pretiled_affine_load16_m2<PROLOGUE_NORM, false>(
            x, x1, rms_w, ulong(cur_g) * 64ul, k_l, lane, true,
            is_lane_v2, false, inv_rms0, inv_rms1, off4,
            x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, lsum0, lsum1);
      }
      const ulong idx = tile_base + cur_g;
      device const uchar *gc_t = g_codes + idx * c_tile_bytes;
      device const uchar *gh_t = g_high + idx * h_tile_bytes;
      device const uchar *uc_t = u_codes + idx * c_tile_bytes;
      device const uchar *uh_t = u_high + idx * h_tile_bytes;
      const uint2 gp2 = *reinterpret_cast<device const uint2 *>(g_sb + sb_base + ulong(cur_g) * sb_stride);
      const uint2 up2 = *reinterpret_cast<device const uint2 *>(u_sb + sb_base + ulong(cur_g) * sb_stride);
      {
        const float gsc = as_type<float>((gp2.x & 0xFFFFu) << 16u);
        const float usc = as_type<float>((up2.x & 0xFFFFu) << 16u);
        const float2 dg = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
            ? pretiled_mivfp4_dot16_f32_m2_lut(gc_t, rn0 + 0u, k_l, gp2.x, is_lane_v2, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, miv_lut)
            : pretiled_affine_dot16_f32_m2<BITS>(gc_t, gh_t, rn0 + 0u, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, gp2.x, is_lane_v2);
        const float2 du = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
            ? pretiled_mivfp4_dot16_f32_m2_lut(uc_t, rn0 + 0u, k_l, up2.x, is_lane_v2, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, miv_lut)
            : pretiled_affine_dot16_f32_m2<BITS>(uc_t, uh_t, rn0 + 0u, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, up2.x, is_lane_v2);
        if constexpr (BITS == 40u || BITS == 41u) {
          ag0_0 = fma(gsc, dg.x, ag0_0);
          ag1_0 = fma(gsc, dg.y, ag1_0);
          au0_0 = fma(usc, du.x, au0_0);
          au1_0 = fma(usc, du.y, au1_0);
        } else {
          const float gbi = as_type<float>(gp2.x & 0xFFFF0000u) - 1024.0f * gsc;
          const float ubi = as_type<float>(up2.x & 0xFFFF0000u) - 1024.0f * usc;
          ag0_0 = fma(gsc, dg.x, fma(gbi, lsum0, ag0_0));
          ag1_0 = fma(gsc, dg.y, fma(gbi, lsum1, ag1_0));
          au0_0 = fma(usc, du.x, fma(ubi, lsum0, au0_0));
          au1_0 = fma(usc, du.y, fma(ubi, lsum1, au1_0));
        }
      }
      {
        const float gsc = as_type<float>((gp2.y & 0xFFFFu) << 16u);
        const float usc = as_type<float>((up2.y & 0xFFFFu) << 16u);
        const float2 dg = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
            ? pretiled_mivfp4_dot16_f32_m2_lut(gc_t, rn0 + 1u, k_l, gp2.y, is_lane_v2, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, miv_lut)
            : pretiled_affine_dot16_f32_m2<BITS>(gc_t, gh_t, rn0 + 1u, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, gp2.y, is_lane_v2);
        const float2 du = ((BITS == 40u || BITS == 41u) && miv_lut != nullptr)
            ? pretiled_mivfp4_dot16_f32_m2_lut(uc_t, rn0 + 1u, k_l, up2.y, is_lane_v2, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, miv_lut)
            : pretiled_affine_dot16_f32_m2<BITS>(uc_t, uh_t, rn0 + 1u, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, up2.y, is_lane_v2);
        if constexpr (BITS == 40u || BITS == 41u) {
          ag0_1 = fma(gsc, dg.x, ag0_1);
          ag1_1 = fma(gsc, dg.y, ag1_1);
          au0_1 = fma(usc, du.x, au0_1);
          au1_1 = fma(usc, du.y, au1_1);
        } else {
          const float gbi = as_type<float>(gp2.y & 0xFFFF0000u) - 1024.0f * gsc;
          const float ubi = as_type<float>(up2.y & 0xFFFF0000u) - 1024.0f * usc;
          ag0_1 = fma(gsc, dg.x, fma(gbi, lsum0, ag0_1));
          ag1_1 = fma(gsc, dg.y, fma(gbi, lsum1, ag1_1));
          au0_1 = fma(usc, du.x, fma(ubi, lsum0, au0_1));
          au1_1 = fma(usc, du.y, fma(ubi, lsum1, au1_1));
        }
      }
    }
  }
  pretiled_m2_epilogue_swiglu_row(ag0_0, au0_0, ag1_0, au1_0, y, row_sg + 0u, n, lane);
  pretiled_m2_epilogue_swiglu_row(ag0_1, au0_1, ag1_1, au1_1, y, row_sg + 1u, n, lane);
}

template <bool PROLOGUE_NORM = false>
inline void pretiled_qmv_affine_swiglu_kl32_m2_mixed_fallback(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const uint *u_sb,
    device bfloat *y,
    uint n,
    uint k,
    uint g_bits,
    uint u_bits,
    uint tg_local,
    uint sg,
    uint lane,
    device const bfloat *rms_w = nullptr,
    float inv_rms0 = 1.0f,
    float inv_rms1 = 1.0f,
    float w_off = 0.0f) {
  const uint bn = (n >= 65536u) ? 32u : 16u;
  const uint row_sg = (tg_local * 2u + sg) * 2u;
  if (row_sg >= n) return;
  const bool is_lane_v2 = (k & 0x40000000u) != 0u;
  const bool do_fwht = (k & 0x80000000u) != 0u;
  const bool direct_ms_flag = (k & 0x20000000u) != 0u;
  const bool g_direct = direct_ms_flag && (g_bits == 40u || g_bits == 41u);
  const bool u_direct = direct_ms_flag && (u_bits == 40u || u_bits == 41u);
  const uint k_eff = k & 0x1FFFFFFFu;
  const uint groups = k_eff / 64u;
  const uint tile_n = row_sg / bn;
  const uint rn0 = row_sg % bn;
  const ulong padded_n = ulong(((n + bn - 1u) / bn) * bn);
  const ulong g_sb_stride = g_direct ? padded_n : ulong(bn);
  const ulong g_sb_base = g_direct ? ulong(row_sg) : (ulong(tile_n) * groups * ulong(bn) + ulong(rn0));
  const ulong u_sb_stride = u_direct ? padded_n : ulong(bn);
  const ulong u_sb_base = u_direct ? ulong(row_sg) : (ulong(tile_n) * groups * ulong(bn) + ulong(rn0));
  const ulong gc_tile_bytes = ulong(bn) * ((g_bits == 3u) ? 16ul : ((g_bits == 8u) ? 64ul : 32ul));
  const ulong gh_tile_bytes = ulong(bn) * ((g_bits == 3u || g_bits == 5u) ? 8ul : ((g_bits == 6u) ? 16ul : 0ul));
  const ulong uc_tile_bytes = ulong(bn) * ((u_bits == 3u) ? 16ul : ((u_bits == 8u) ? 64ul : 32ul));
  const ulong uh_tile_bytes = ulong(bn) * ((u_bits == 3u || u_bits == 5u) ? 8ul : ((u_bits == 6u) ? 16ul : 0ul));

  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  float ag0_0 = 0.0f, ag0_1 = 0.0f, ag1_0 = 0.0f, ag1_1 = 0.0f;
  float au0_0 = 0.0f, au0_1 = 0.0f, au1_0 = 0.0f, au1_1 = 0.0f;

  const float4 off4 = float4(w_off);
  const ulong tile_base = ulong(tile_n) * groups;
  device const bfloat *x1 = x + ulong(k_eff);
  for (uint g = 0u; g < groups; g += 8u) {
    const uint cur_g = g + g_sub;
    float4 x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3;
    float lsum0, lsum1;
    pretiled_affine_load16_m2<PROLOGUE_NORM, true>(
        x, x1, rms_w, ulong(cur_g) * 64ul, k_l, lane, cur_g < groups,
        is_lane_v2, do_fwht, inv_rms0, inv_rms1, off4,
        x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, lsum0, lsum1);
    if (cur_g < groups) {
      const ulong idx = tile_base + cur_g;
      device const uchar *gc_t = g_codes + idx * gc_tile_bytes;
      device const uchar *gh_t = g_high + idx * gh_tile_bytes;
      device const uchar *uc_t = u_codes + idx * uc_tile_bytes;
      device const uchar *uh_t = u_high + idx * uh_tile_bytes;
      device const uint *gsb_r = g_sb + g_sb_base + ulong(cur_g) * g_sb_stride;
      device const uint *usb_r = u_sb + u_sb_base + ulong(cur_g) * u_sb_stride;
      {
        const uint gp = gsb_r[0];
        const uint up = usb_r[0];
        const float gsc = as_type<float>((gp & 0xFFFFu) << 16u);
        const float usc = as_type<float>((up & 0xFFFFu) << 16u);
        const float2 dg = pretiled_affine_dot16_f32_m2_dyn(gc_t, gh_t, rn0 + 0u, g_bits, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, gp, is_lane_v2);
        const float2 du = pretiled_affine_dot16_f32_m2_dyn(uc_t, uh_t, rn0 + 0u, u_bits, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, up, is_lane_v2);
        if (g_bits == 40u || g_bits == 41u) {
          ag0_0 = fma(gsc, dg.x, ag0_0); ag1_0 = fma(gsc, dg.y, ag1_0);
        } else {
          const float gbi = as_type<float>(gp & 0xFFFF0000u) - 1024.0f * gsc;
          ag0_0 = fma(gsc, dg.x, fma(gbi, lsum0, ag0_0)); ag1_0 = fma(gsc, dg.y, fma(gbi, lsum1, ag1_0));
        }
        if (u_bits == 40u || u_bits == 41u) {
          au0_0 = fma(usc, du.x, au0_0); au1_0 = fma(usc, du.y, au1_0);
        } else {
          const float ubi = as_type<float>(up & 0xFFFF0000u) - 1024.0f * usc;
          au0_0 = fma(usc, du.x, fma(ubi, lsum0, au0_0)); au1_0 = fma(usc, du.y, fma(ubi, lsum1, au1_0));
        }
      }
      {
        const uint gp = gsb_r[1];
        const uint up = usb_r[1];
        const float gsc = as_type<float>((gp & 0xFFFFu) << 16u);
        const float usc = as_type<float>((up & 0xFFFFu) << 16u);
        const float2 dg = pretiled_affine_dot16_f32_m2_dyn(gc_t, gh_t, rn0 + 1u, g_bits, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, gp, is_lane_v2);
        const float2 du = pretiled_affine_dot16_f32_m2_dyn(uc_t, uh_t, rn0 + 1u, u_bits, k_l, x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3, up, is_lane_v2);
        if (g_bits == 40u || g_bits == 41u) {
          ag0_1 = fma(gsc, dg.x, ag0_1); ag1_1 = fma(gsc, dg.y, ag1_1);
        } else {
          const float gbi = as_type<float>(gp & 0xFFFF0000u) - 1024.0f * gsc;
          ag0_1 = fma(gsc, dg.x, fma(gbi, lsum0, ag0_1)); ag1_1 = fma(gsc, dg.y, fma(gbi, lsum1, ag1_1));
        }
        if (u_bits == 40u || u_bits == 41u) {
          au0_1 = fma(usc, du.x, au0_1); au1_1 = fma(usc, du.y, au1_1);
        } else {
          const float ubi = as_type<float>(up & 0xFFFF0000u) - 1024.0f * usc;
          au0_1 = fma(usc, du.x, fma(ubi, lsum0, au0_1)); au1_1 = fma(usc, du.y, fma(ubi, lsum1, au1_1));
        }
      }
    }
  }
  pretiled_m2_epilogue_swiglu_row(ag0_0, au0_0, ag1_0, au1_0, y, row_sg + 0u, n, lane);
  pretiled_m2_epilogue_swiglu_row(ag0_1, au0_1, ag1_1, au1_1, y, row_sg + 1u, n, lane);
}

template <bool PROLOGUE_NORM = false>
inline void pretiled_qmv_affine_kl32_m2_bn16_dispatch(
    device const bfloat *x, device const uchar *c, device const uchar *h,
    device const uint *sb, device bfloat *y, uint n, uint k, uint bits,
    uint tg_l, uint sg, uint lane,
    device const bfloat *rms_w = nullptr, float inv0 = 1.0f, float inv1 = 1.0f, float w_off = 0.0f) {
  if (bits == 40u) pretiled_qmv_affine_kl32_m2_impl<40u, 16u, PROLOGUE_NORM, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv0, inv1, w_off);
  else if (bits == 41u) pretiled_qmv_affine_kl32_m2_impl<41u, 16u, PROLOGUE_NORM, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv0, inv1, w_off);
  else if (bits == 4u) pretiled_qmv_affine_kl32_m2_impl<4u, 16u, PROLOGUE_NORM, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv0, inv1, w_off);
  else if (bits == 5u) pretiled_qmv_affine_kl32_m2_impl<5u, 16u, PROLOGUE_NORM, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv0, inv1, w_off);
  else if (bits == 6u) pretiled_qmv_affine_kl32_m2_impl<6u, 16u, PROLOGUE_NORM, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv0, inv1, w_off);
  else if (bits == 8u) pretiled_qmv_affine_kl32_m2_impl<8u, 16u, PROLOGUE_NORM, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv0, inv1, w_off);
  else pretiled_qmv_affine_kl32_m2_impl<3u, 16u, PROLOGUE_NORM, false, true>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv0, inv1, w_off);
}

template <bool PROLOGUE_NORM = false>
inline void pretiled_qmv_affine_kl32_m2_bn16_q456_dispatch(
    device const bfloat *x, device const uchar *c, device const uchar *h,
    device const uint *sb, device bfloat *y, uint n, uint k, uint bits,
    uint tg_l, uint sg, uint lane,
    device const bfloat *rms_w = nullptr, float inv0 = 1.0f, float inv1 = 1.0f, float w_off = 0.0f) {
  if (bits == 5u) pretiled_qmv_affine_kl32_m2_impl<5u, 16u, PROLOGUE_NORM, false>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv0, inv1, w_off);
  else if (bits == 4u) pretiled_qmv_affine_kl32_m2_impl<4u, 16u, PROLOGUE_NORM, false>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv0, inv1, w_off);
  else pretiled_qmv_affine_kl32_m2_impl<6u, 16u, PROLOGUE_NORM, false>(x, c, h, sb, y, n, k, tg_l, sg, lane, rms_w, inv0, inv1, w_off);
}

#define OMLX_M5_DEF_AFFINE_M2_SPEC(NAME, BITS, BN)                              \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c [[buffer(1)]],                                      \
      device const uchar *h [[buffer(2)]],                                      \
      device const uint *sb [[buffer(3)]],                                      \
      device bfloat *y [[buffer(4)]],                                           \
      constant PretiledQmvAffineParams &p [[buffer(5)]],                        \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    pretiled_qmv_affine_kl32_m2_impl<BITS, BN>(                                 \
        x, c, h, sb, y, p.n0, p.k, tg.x, sg, lane,                              \
        nullptr, 1.0f, 1.0f, 0.0f, nullptr, 0u,                                 \
        (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr);                  \
  }

OMLX_M5_DEF_AFFINE_M2_SPEC(omlx_m5_pretiled_qmv_affine_q4_bn16_r2_m2, 4u, 16u)
OMLX_M5_DEF_AFFINE_M2_SPEC(omlx_m5_pretiled_qmv_affine_q5_bn16_r2_m2, 5u, 16u)
OMLX_M5_DEF_AFFINE_M2_SPEC(omlx_m5_pretiled_qmv_affine_q6_bn16_r2_m2, 6u, 16u)
OMLX_M5_DEF_AFFINE_M2_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn16_r2_m2, 8u, 16u)
OMLX_M5_DEF_AFFINE_M2_SPEC(omlx_m5_pretiled_qmv_affine_q4_bn32_r2_m2, 4u, 32u)
OMLX_M5_DEF_AFFINE_M2_SPEC(omlx_m5_pretiled_qmv_affine_q5_bn32_r2_m2, 5u, 32u)
OMLX_M5_DEF_AFFINE_M2_SPEC(omlx_m5_pretiled_qmv_affine_q6_bn32_r2_m2, 6u, 32u)
OMLX_M5_DEF_AFFINE_M2_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn32_r2_m2, 8u, 32u)
OMLX_M5_DEF_AFFINE_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r2_m2, 40u, 16u)
OMLX_M5_DEF_AFFINE_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_m2, 41u, 16u)
OMLX_M5_DEF_AFFINE_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn32_r2_m2, 40u, 32u)
OMLX_M5_DEF_AFFINE_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn32_r2_m2, 41u, 32u)

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_r2_m2(
    device const bfloat *x [[buffer(0)]],
    device const uchar *c [[buffer(1)]],
    device const uchar *h [[buffer(2)]],
    device const uint *sb [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant PretiledQmvAffineParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint bits = p.bits & 0xFFu;
  if (p.n0 >= 65536u) {
    if (bits == 40u) pretiled_qmv_affine_kl32_m2_impl<40u, 32u, false, false, true>(x, c, h, sb, y, p.n0, p.k, tg.x, sg, lane);
    else if (bits == 41u) pretiled_qmv_affine_kl32_m2_impl<41u, 32u, false, false, true>(x, c, h, sb, y, p.n0, p.k, tg.x, sg, lane);
    else if (bits == 6u) pretiled_qmv_affine_kl32_m2_impl<6u, 32u, false, false, true>(x, c, h, sb, y, p.n0, p.k, tg.x, sg, lane);
    else if (bits == 4u) pretiled_qmv_affine_kl32_m2_impl<4u, 32u, false, false, true>(x, c, h, sb, y, p.n0, p.k, tg.x, sg, lane);
    else if (bits == 5u) pretiled_qmv_affine_kl32_m2_impl<5u, 32u, false, false, true>(x, c, h, sb, y, p.n0, p.k, tg.x, sg, lane);
    else if (bits == 8u) pretiled_qmv_affine_kl32_m2_impl<8u, 32u, false, false, true>(x, c, h, sb, y, p.n0, p.k, tg.x, sg, lane);
    else pretiled_qmv_affine_kl32_m2_impl<3u, 32u, false, false, true>(x, c, h, sb, y, p.n0, p.k, tg.x, sg, lane);
  } else {
    pretiled_qmv_affine_kl32_m2_bn16_dispatch<false>(x, c, h, sb, y, p.n0, p.k, bits, tg.x, sg, lane);
  }
}

#define OMLX_M5_DEF_AFFINE_SWIGLU_M2_SPEC(NAME, BITS)                           \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *gc [[buffer(1)]],                                     \
      device const uchar *gh [[buffer(2)]],                                     \
      device const uint *gsb [[buffer(3)]],                                     \
      device const uchar *uc [[buffer(4)]],                                     \
      device const uchar *uh [[buffer(5)]],                                     \
      device const uint *usb [[buffer(6)]],                                     \
      device bfloat *y [[buffer(7)]],                                           \
      constant PretiledQmvAffineParams &p [[buffer(8)]],                        \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    pretiled_qmv_affine_swiglu_kl32_m2_impl<BITS>(                              \
        x, gc, gh, gsb, uc, uh, usb, y, p.n0, p.k, tg.x, sg, lane,              \
        nullptr, 1.0f, 1.0f, 0.0f,                                              \
        (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr);                  \
  }

OMLX_M5_DEF_AFFINE_SWIGLU_M2_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q4_r2_m2, 4u)
OMLX_M5_DEF_AFFINE_SWIGLU_M2_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q5_r2_m2, 5u)
OMLX_M5_DEF_AFFINE_SWIGLU_M2_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q6_r2_m2, 6u)
OMLX_M5_DEF_AFFINE_SWIGLU_M2_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q8_r2_m2, 8u)
OMLX_M5_DEF_AFFINE_SWIGLU_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_swiglu_r2_m2, 40u)
OMLX_M5_DEF_AFFINE_SWIGLU_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_swiglu_r2_m2, 41u)

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_swiglu_r2_m2(
    device const bfloat *x [[buffer(0)]],
    device const uchar *gc [[buffer(1)]],
    device const uchar *gh [[buffer(2)]],
    device const uint *gsb [[buffer(3)]],
    device const uchar *uc [[buffer(4)]],
    device const uchar *uh [[buffer(5)]],
    device const uint *usb [[buffer(6)]],
    device bfloat *y [[buffer(7)]],
    constant PretiledQmvAffineParams &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint g_bits = p.bits & 0xFFu;
  const uint u_hi = (p.bits >> 8u) & 0xFFu;
  const uint u_bits = (u_hi != 0u) ? u_hi : g_bits;
  pretiled_qmv_affine_swiglu_kl32_m2_mixed_fallback<false>(
      x, gc, gh, gsb, uc, uh, usb, y, p.n0, p.k, g_bits, u_bits, tg.x, sg, lane);
}

#define OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_M2_SPEC(NAME, BITS)                     \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c0 [[buffer(1)]],                                     \
      device const uchar *h0 [[buffer(2)]],                                     \
      device const uint *sb0 [[buffer(3)]],                                     \
      device const uchar *c1 [[buffer(4)]],                                     \
      device const uchar *h1 [[buffer(5)]],                                     \
      device const uint *sb1 [[buffer(6)]],                                     \
      device const uchar *c2 [[buffer(7)]],                                     \
      device const uchar *h2 [[buffer(8)]],                                     \
      device const uint *sb2 [[buffer(9)]],                                     \
      device bfloat *y0 [[buffer(10)]],                                         \
      device bfloat *y1 [[buffer(11)]],                                         \
      device bfloat *y2 [[buffer(12)]],                                         \
      constant PretiledQmvAffineParams &p [[buffer(13)]],                       \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    const uint tgs0 = (p.n0 + 3u) / 4u;                                         \
    const uint tgs1 = (p.n1 + 3u) / 4u;                                         \
    device const uchar *cs = (tg.x < tgs0) ? c0 : ((tg.x < tgs0 + tgs1) ? c1 : c2); \
    device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : h2); \
    device const uint *sbs = (tg.x < tgs0) ? sb0 : ((tg.x < tgs0 + tgs1) ? sb1 : sb2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2);  \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    pretiled_qmv_affine_kl32_m2_impl<BITS, 16u>(x, cs, hs, sbs, ys, ns, p.k, tgl, sg, lane, \
        nullptr, 1.0f, 1.0f, 0.0f, nullptr, 0u, (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr); \
  }

OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q4_r2_m2, 4u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q5_r2_m2, 5u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q6_r2_m2, 6u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_r2_m2, 40u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_r2_m2, 41u)

#define OMLX_M5_DEF_AFFINE_CONCAT3_M2_SPEC(NAME, DISPATCH_FN)                   \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c0 [[buffer(1)]],                                     \
      device const uchar *h0 [[buffer(2)]],                                     \
      device const uint *sb0 [[buffer(3)]],                                     \
      device const uchar *c1 [[buffer(4)]],                                     \
      device const uchar *h1 [[buffer(5)]],                                     \
      device const uint *sb1 [[buffer(6)]],                                     \
      device const uchar *c2 [[buffer(7)]],                                     \
      device const uchar *h2 [[buffer(8)]],                                     \
      device const uint *sb2 [[buffer(9)]],                                     \
      device bfloat *y0 [[buffer(10)]],                                         \
      device bfloat *y1 [[buffer(11)]],                                         \
      device bfloat *y2 [[buffer(12)]],                                         \
      constant PretiledQmvAffineParams &p [[buffer(13)]],                       \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    const uint b0 = p.bits & 0xFFu;                                             \
    const uint b1_r = (p.bits >> 8u) & 0xFFu;                                   \
    const uint b2_r = (p.bits >> 16u) & 0xFFu;                                  \
    const uint b1 = (b1_r != 0u) ? b1_r : b0;                                   \
    const uint b2 = (b2_r != 0u) ? b2_r : b0;                                   \
    const uint tgs0 = (p.n0 + 3u) / 4u;                                         \
    const uint tgs1 = (p.n1 + 3u) / 4u;                                         \
    device const uchar *cs = (tg.x < tgs0) ? c0 : ((tg.x < tgs0 + tgs1) ? c1 : c2); \
    device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : h2); \
    device const uint *sbs = (tg.x < tgs0) ? sb0 : ((tg.x < tgs0 + tgs1) ? sb1 : sb2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2);  \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint bs = (tg.x < tgs0) ? b0 : ((tg.x < tgs0 + tgs1) ? b1 : b2);      \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    DISPATCH_FN<false>(x, cs, hs, sbs, ys, ns, p.k, bs, tgl, sg, lane);         \
  }

OMLX_M5_DEF_AFFINE_CONCAT3_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q456_r2_m2, pretiled_qmv_affine_kl32_m2_bn16_q456_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT3_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat3_r2_m2, pretiled_qmv_affine_kl32_m2_bn16_dispatch)

#define OMLX_M5_DEF_AFFINE_CONCAT4_M2_SPEC(NAME, DISPATCH_FN)                   \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c0 [[buffer(1)]],                                     \
      device const uchar *h0 [[buffer(2)]],                                     \
      device const uint *sb0 [[buffer(3)]],                                     \
      device const uchar *c1 [[buffer(4)]],                                     \
      device const uchar *h1 [[buffer(5)]],                                     \
      device const uint *sb1 [[buffer(6)]],                                     \
      device const uchar *c2 [[buffer(7)]],                                     \
      device const uchar *h2 [[buffer(8)]],                                     \
      device const uint *sb2 [[buffer(9)]],                                     \
      device const uchar *c3 [[buffer(10)]],                                    \
      device const uchar *h3 [[buffer(11)]],                                    \
      device const uint *sb3 [[buffer(12)]],                                    \
      device bfloat *y0 [[buffer(13)]],                                         \
      device bfloat *y1 [[buffer(14)]],                                         \
      device bfloat *y2 [[buffer(15)]],                                         \
      device bfloat *y3 [[buffer(16)]],                                         \
      constant PretiledQmvConcat4AffineParams &p [[buffer(17)]],                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    const uint b0 = p.bits & 0xFFu;                                             \
    const uint b1_r = (p.bits >> 8u) & 0xFFu;                                   \
    const uint b2_r = (p.bits >> 16u) & 0xFFu;                                  \
    const uint b3_r = (p.bits >> 24u) & 0xFFu;                                  \
    const uint b1 = (b1_r != 0u) ? b1_r : b0;                                   \
    const uint b2 = (b2_r != 0u) ? b2_r : b0;                                   \
    const uint b3 = (b3_r != 0u) ? b3_r : b0;                                   \
    const uint tgs0 = (p.n0 + 3u) / 4u;                                         \
    const uint tgs1 = (p.n1 + 3u) / 4u;                                         \
    const uint tgs2 = (p.n2 + 3u) / 4u;                                         \
    device const uchar *cs = c3;                                                \
    device const uchar *hs = h3;                                                \
    device const uint *sbs = sb3;                                               \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint bs = b3;                                                               \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) { cs = c0; hs = h0; sbs = sb0; ys = y0; ns = p.n0; bs = b0; tgl = tg.x; } \
    else if (tg.x < tgs0 + tgs1) { cs = c1; hs = h1; sbs = sb1; ys = y1; ns = p.n1; bs = b1; tgl = tg.x - tgs0; } \
    else if (tg.x < tgs0 + tgs1 + tgs2) { cs = c2; hs = h2; sbs = sb2; ys = y2; ns = p.n2; bs = b2; tgl = tg.x - tgs0 - tgs1; } \
    DISPATCH_FN<false>(x, cs, hs, sbs, ys, ns, p.k, bs, tgl, sg, lane);         \
  }

OMLX_M5_DEF_AFFINE_CONCAT4_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat4_q456_r2_m2, pretiled_qmv_affine_kl32_m2_bn16_q456_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT4_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat4_r2_m2, pretiled_qmv_affine_kl32_m2_bn16_dispatch)

#define OMLX_M5_DEF_MIVFP4_CONCAT4_M2_SPEC(NAME, BITS)                          \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c0 [[buffer(1)]],                                     \
      device const uchar *h0 [[buffer(2)]],                                     \
      device const uint *sb0 [[buffer(3)]],                                     \
      device const uchar *c1 [[buffer(4)]],                                     \
      device const uchar *h1 [[buffer(5)]],                                     \
      device const uint *sb1 [[buffer(6)]],                                     \
      device const uchar *c2 [[buffer(7)]],                                     \
      device const uchar *h2 [[buffer(8)]],                                     \
      device const uint *sb2 [[buffer(9)]],                                     \
      device const uchar *c3 [[buffer(10)]],                                    \
      device const uchar *h3 [[buffer(11)]],                                    \
      device const uint *sb3 [[buffer(12)]],                                    \
      device bfloat *y0 [[buffer(13)]],                                         \
      device bfloat *y1 [[buffer(14)]],                                         \
      device bfloat *y2 [[buffer(15)]],                                         \
      device bfloat *y3 [[buffer(16)]],                                         \
      constant PretiledQmvConcat4AffineParams &p [[buffer(17)]],                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    const uint b0 = p.bits & 0xFFu;                                             \
    const uint b1_r = (p.bits >> 8u) & 0xFFu;                                   \
    const uint b2_r = (p.bits >> 16u) & 0xFFu;                                  \
    const uint b3_r = (p.bits >> 24u) & 0xFFu;                                  \
    const uint b1 = (b1_r != 0u) ? b1_r : b0;                                   \
    const uint b2 = (b2_r != 0u) ? b2_r : b0;                                   \
    const uint b3 = (b3_r != 0u) ? b3_r : b0;                                   \
    const uint tgs0 = (p.n0 + 3u) / 4u;                                         \
    const uint tgs1 = (p.n1 + 3u) / 4u;                                         \
    const uint tgs2 = (p.n2 + 3u) / 4u;                                         \
    device const uchar *cs = c3;                                                \
    device const uchar *hs = h3;                                                \
    device const uint *sbs = sb3;                                               \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint bs = b3;                                                               \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) { cs = c0; hs = h0; sbs = sb0; ys = y0; ns = p.n0; bs = b0; tgl = tg.x; } \
    else if (tg.x < tgs0 + tgs1) { cs = c1; hs = h1; sbs = sb1; ys = y1; ns = p.n1; bs = b1; tgl = tg.x - tgs0; } \
    else if (tg.x < tgs0 + tgs1 + tgs2) { cs = c2; hs = h2; sbs = sb2; ys = y2; ns = p.n2; bs = b2; tgl = tg.x - tgs0 - tgs1; } \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    if (bs == 8u) {                                                             \
      pretiled_qmv_affine_kl32_m2_impl<8u, 16u, false, false, false>(           \
          x, cs, hs, sbs, ys, ns, p.k, tgl, sg, lane);                          \
    } else {                                                                    \
      pretiled_qmv_affine_kl32_m2_impl<BITS, 16u, false, false, false>(         \
          x, cs, hs, sbs, ys, ns, p.k, tgl, sg, lane,                           \
          nullptr, 1.0f, 1.0f, 0.0f, nullptr, 0u, miv_lut_buf);                 \
    }                                                                           \
  }

OMLX_M5_DEF_MIVFP4_CONCAT4_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_r2_m2, 40u)
OMLX_M5_DEF_MIVFP4_CONCAT4_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_r2_m2, 41u)

#define OMLX_M5_DEF_AFFINE_ADD_SQ_M2_SPEC(NAME, BITS, BN)                       \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c [[buffer(1)]],                                      \
      device const uchar *h [[buffer(2)]],                                      \
      device const uint *sb [[buffer(3)]],                                      \
      device bfloat *hidden_inout [[buffer(4)]],                                \
      device atomic_uint *rms_sq_buf [[buffer(5)]],                            \
      constant PretiledQmvFusedNormParams &p [[buffer(6)]],                     \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    pretiled_qmv_affine_kl32_m2_impl<BITS, BN, false, true>(                    \
        x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane,                   \
        nullptr, 1.0f, 1.0f, 0.0f, rms_sq_buf, p.sq_slot,                       \
        (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr);                  \
  }

OMLX_M5_DEF_AFFINE_ADD_SQ_M2_SPEC(omlx_m5_pretiled_qmv_affine_q4_bn16_r2_add_sq_m2, 4u, 16u)
OMLX_M5_DEF_AFFINE_ADD_SQ_M2_SPEC(omlx_m5_pretiled_qmv_affine_q5_bn16_r2_add_sq_m2, 5u, 16u)
OMLX_M5_DEF_AFFINE_ADD_SQ_M2_SPEC(omlx_m5_pretiled_qmv_affine_q6_bn16_r2_add_sq_m2, 6u, 16u)
OMLX_M5_DEF_AFFINE_ADD_SQ_M2_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn16_r2_add_sq_m2, 8u, 16u)
OMLX_M5_DEF_AFFINE_ADD_SQ_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r2_add_sq_m2, 40u, 16u)
OMLX_M5_DEF_AFFINE_ADD_SQ_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_add_sq_m2, 41u, 16u)

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_r2_add_sq_m2(
    device const bfloat *x [[buffer(0)]],
    device const uchar *c [[buffer(1)]],
    device const uchar *h [[buffer(2)]],
    device const uint *sb [[buffer(3)]],
    device bfloat *hidden_inout [[buffer(4)]],
    device atomic_uint *rms_sq_buf [[buffer(5)]],
    constant PretiledQmvFusedNormParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint bits = p.bits & 0xFFu;
  if (bits == 40u) pretiled_qmv_affine_kl32_m2_impl<40u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
  else if (bits == 41u) pretiled_qmv_affine_kl32_m2_impl<41u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
  else if (bits == 4u) pretiled_qmv_affine_kl32_m2_impl<4u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
  else if (bits == 5u) pretiled_qmv_affine_kl32_m2_impl<5u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
  else if (bits == 6u) pretiled_qmv_affine_kl32_m2_impl<6u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
  else if (bits == 8u) pretiled_qmv_affine_kl32_m2_impl<8u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
  else pretiled_qmv_affine_kl32_m2_impl<3u, 16u, false, true, true>(x, c, h, sb, hidden_inout, p.n0, p.k, tg.x, sg, lane, nullptr, 1.0f, 1.0f, 0.0f, rms_sq_buf, p.sq_slot);
}

#define OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(NAME, BITS, BN)                         \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *c [[buffer(3)]],                                      \
      device const uchar *h [[buffer(4)]],                                      \
      device const uint *sb [[buffer(5)]],                                      \
      device bfloat *y [[buffer(6)]],                                           \
      constant PretiledQmvFusedNormParams &p [[buffer(7)]],                     \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    const float inv0 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 0u) * p.inv_k + p.eps); \
    const float inv1 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 1u) * p.inv_k + p.eps); \
    pretiled_qmv_affine_kl32_m2_impl<BITS, BN, true, false>(                    \
        hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv0, inv1, p.w_off, \
        nullptr, 0u, (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr);     \
  }

OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_q4_bn32_r2_norm_m2, 4u, 32u)
OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_q5_bn32_r2_norm_m2, 5u, 32u)
OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_q6_bn32_r2_norm_m2, 6u, 32u)
OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn32_r2_norm_m2, 8u, 32u)
OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_q4_bn16_r2_norm_m2, 4u, 16u)
OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_q5_bn16_r2_norm_m2, 5u, 16u)
OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_q6_bn16_r2_norm_m2, 6u, 16u)
OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_q8_bn16_r2_norm_m2, 8u, 16u)
OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn32_r2_norm_m2, 40u, 32u)
OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn32_r2_norm_m2, 41u, 32u)
OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_bn16_r2_norm_m2, 40u, 16u)
OMLX_M5_DEF_AFFINE_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_norm_m2, 41u, 16u)

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_r2_norm_m2(
    device const bfloat *hidden [[buffer(0)]],
    device const bfloat *rms_w [[buffer(1)]],
    device const uint *rms_sq_buf [[buffer(2)]],
    device const uchar *c [[buffer(3)]],
    device const uchar *h [[buffer(4)]],
    device const uint *sb [[buffer(5)]],
    device bfloat *y [[buffer(6)]],
    constant PretiledQmvFusedNormParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint bits = p.bits & 0xFFu;
  const float inv0 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 0u) * p.inv_k + p.eps);
  const float inv1 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 1u) * p.inv_k + p.eps);
  if (p.n0 >= 65536u) {
    if (bits == 40u) pretiled_qmv_affine_kl32_m2_impl<40u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv0, inv1, p.w_off);
    else if (bits == 41u) pretiled_qmv_affine_kl32_m2_impl<41u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv0, inv1, p.w_off);
    else if (bits == 6u) pretiled_qmv_affine_kl32_m2_impl<6u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv0, inv1, p.w_off);
    else if (bits == 4u) pretiled_qmv_affine_kl32_m2_impl<4u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv0, inv1, p.w_off);
    else if (bits == 5u) pretiled_qmv_affine_kl32_m2_impl<5u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv0, inv1, p.w_off);
    else if (bits == 8u) pretiled_qmv_affine_kl32_m2_impl<8u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv0, inv1, p.w_off);
    else pretiled_qmv_affine_kl32_m2_impl<3u, 32u, true, false, true>(hidden, c, h, sb, y, p.n0, p.k, tg.x, sg, lane, rms_w, inv0, inv1, p.w_off);
  } else {
    pretiled_qmv_affine_kl32_m2_bn16_dispatch<true>(hidden, c, h, sb, y, p.n0, p.k, bits, tg.x, sg, lane, rms_w, inv0, inv1, p.w_off);
  }
}

#define OMLX_M5_DEF_AFFINE_SWIGLU_NORM_M2_SPEC(NAME, BITS)                      \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *gc [[buffer(3)]],                                     \
      device const uchar *gh [[buffer(4)]],                                     \
      device const uint *gsb [[buffer(5)]],                                     \
      device const uchar *uc [[buffer(6)]],                                     \
      device const uchar *uh [[buffer(7)]],                                     \
      device const uint *usb [[buffer(8)]],                                     \
      device bfloat *y [[buffer(9)]],                                           \
      constant PretiledQmvFusedNormParams &p [[buffer(10)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    const float inv0 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 0u) * p.inv_k + p.eps); \
    const float inv1 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 1u) * p.inv_k + p.eps); \
    pretiled_qmv_affine_swiglu_kl32_m2_impl<BITS, true>(                        \
        hidden, gc, gh, gsb, uc, uh, usb, y, p.n0, p.k, tg.x, sg, lane,         \
        rms_w, inv0, inv1, p.w_off,                                             \
        (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr);                  \
  }

OMLX_M5_DEF_AFFINE_SWIGLU_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q4_r2_norm_m2, 4u)
OMLX_M5_DEF_AFFINE_SWIGLU_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q5_r2_norm_m2, 5u)
OMLX_M5_DEF_AFFINE_SWIGLU_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q6_r2_norm_m2, 6u)
OMLX_M5_DEF_AFFINE_SWIGLU_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_swiglu_q8_r2_norm_m2, 8u)
OMLX_M5_DEF_AFFINE_SWIGLU_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_swiglu_r2_norm_m2, 40u)
OMLX_M5_DEF_AFFINE_SWIGLU_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_swiglu_r2_norm_m2, 41u)

[[max_total_threads_per_threadgroup(64)]]
kernel void omlx_m5_pretiled_qmv_affine_swiglu_r2_norm_m2(
    device const bfloat *hidden [[buffer(0)]],
    device const bfloat *rms_w [[buffer(1)]],
    device const uint *rms_sq_buf [[buffer(2)]],
    device const uchar *gc [[buffer(3)]],
    device const uchar *gh [[buffer(4)]],
    device const uint *gsb [[buffer(5)]],
    device const uchar *uc [[buffer(6)]],
    device const uchar *uh [[buffer(7)]],
    device const uint *usb [[buffer(8)]],
    device bfloat *y [[buffer(9)]],
    constant PretiledQmvFusedNormParams &p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint g_bits = p.bits & 0xFFu;
  const uint u_hi = (p.bits >> 8u) & 0xFFu;
  const uint u_bits = (u_hi != 0u) ? u_hi : g_bits;
  const float inv0 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 0u) * p.inv_k + p.eps);
  const float inv1 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 1u) * p.inv_k + p.eps);
  pretiled_qmv_affine_swiglu_kl32_m2_mixed_fallback<true>(
      hidden, gc, gh, gsb, uc, uh, usb, y, p.n0, p.k, g_bits, u_bits, tg.x, sg,
      lane, rms_w, inv0, inv1, p.w_off);
}

#define OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_NORM_M2_SPEC(NAME, BITS)                \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *c0 [[buffer(3)]],                                     \
      device const uchar *h0 [[buffer(4)]],                                     \
      device const uint *sb0 [[buffer(5)]],                                     \
      device const uchar *c1 [[buffer(6)]],                                     \
      device const uchar *h1 [[buffer(7)]],                                     \
      device const uint *sb1 [[buffer(8)]],                                     \
      device const uchar *c2 [[buffer(9)]],                                     \
      device const uchar *h2 [[buffer(10)]],                                    \
      device const uint *sb2 [[buffer(11)]],                                    \
      device bfloat *y0 [[buffer(12)]],                                         \
      device bfloat *y1 [[buffer(13)]],                                         \
      device bfloat *y2 [[buffer(14)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(15)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    const uint tgs0 = (p.n0 + 3u) / 4u;                                         \
    const uint tgs1 = (p.n1 + 3u) / 4u;                                         \
    device const uchar *cs = (tg.x < tgs0) ? c0 : ((tg.x < tgs0 + tgs1) ? c1 : c2); \
    device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : h2); \
    device const uint *sbs = (tg.x < tgs0) ? sb0 : ((tg.x < tgs0 + tgs1) ? sb1 : sb2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2);  \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    const float inv0 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 0u) * p.inv_k + p.eps); \
    const float inv1 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 1u) * p.inv_k + p.eps); \
    pretiled_qmv_affine_kl32_m2_impl<BITS, 16u, true, false>(                   \
        hidden, cs, hs, sbs, ys, ns, p.k, tgl, sg, lane, rms_w, inv0, inv1, p.w_off, \
        nullptr, 0u, (BITS == 40u || BITS == 41u) ? miv_lut_buf : nullptr);     \
  }

OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q4_r2_norm_m2, 4u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q5_r2_norm_m2, 5u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q6_r2_norm_m2, 6u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat3_r2_norm_m2, 40u)
OMLX_M5_DEF_AFFINE_CONCAT3_HOMO_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat3_r2_norm_m2, 41u)

#define OMLX_M5_DEF_AFFINE_CONCAT3_NORM_M2_SPEC(NAME, DISPATCH_FN)              \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *c0 [[buffer(3)]],                                     \
      device const uchar *h0 [[buffer(4)]],                                     \
      device const uint *sb0 [[buffer(5)]],                                     \
      device const uchar *c1 [[buffer(6)]],                                     \
      device const uchar *h1 [[buffer(7)]],                                     \
      device const uint *sb1 [[buffer(8)]],                                     \
      device const uchar *c2 [[buffer(9)]],                                     \
      device const uchar *h2 [[buffer(10)]],                                    \
      device const uint *sb2 [[buffer(11)]],                                    \
      device bfloat *y0 [[buffer(12)]],                                         \
      device bfloat *y1 [[buffer(13)]],                                         \
      device bfloat *y2 [[buffer(14)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(15)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    const uint b0 = p.bits & 0xFFu;                                             \
    const uint b1_r = (p.bits >> 8u) & 0xFFu;                                   \
    const uint b2_r = (p.bits >> 16u) & 0xFFu;                                  \
    const uint b1 = (b1_r != 0u) ? b1_r : b0;                                   \
    const uint b2 = (b2_r != 0u) ? b2_r : b0;                                   \
    const uint tgs0 = (p.n0 + 3u) / 4u;                                         \
    const uint tgs1 = (p.n1 + 3u) / 4u;                                         \
    device const uchar *cs = (tg.x < tgs0) ? c0 : ((tg.x < tgs0 + tgs1) ? c1 : c2); \
    device const uchar *hs = (tg.x < tgs0) ? h0 : ((tg.x < tgs0 + tgs1) ? h1 : h2); \
    device const uint *sbs = (tg.x < tgs0) ? sb0 : ((tg.x < tgs0 + tgs1) ? sb1 : sb2); \
    device bfloat *ys = (tg.x < tgs0) ? y0 : ((tg.x < tgs0 + tgs1) ? y1 : y2);  \
    const uint ns = (tg.x < tgs0) ? p.n0 : ((tg.x < tgs0 + tgs1) ? p.n1 : p.n2); \
    const uint bs = (tg.x < tgs0) ? b0 : ((tg.x < tgs0 + tgs1) ? b1 : b2);      \
    const uint tgl = (tg.x < tgs0) ? tg.x : ((tg.x < tgs0 + tgs1) ? (tg.x - tgs0) : (tg.x - tgs0 - tgs1)); \
    const float inv0 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 0u) * p.inv_k + p.eps); \
    const float inv1 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 1u) * p.inv_k + p.eps); \
    DISPATCH_FN<true>(hidden, cs, hs, sbs, ys, ns, p.k, bs, tgl, sg, lane, rms_w, inv0, inv1, p.w_off); \
  }

OMLX_M5_DEF_AFFINE_CONCAT3_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat3_q456_r2_norm_m2, pretiled_qmv_affine_kl32_m2_bn16_q456_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT3_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat3_r2_norm_m2, pretiled_qmv_affine_kl32_m2_bn16_dispatch)

#define OMLX_M5_DEF_AFFINE_CONCAT4_NORM_M2_SPEC(NAME, DISPATCH_FN)              \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *c0 [[buffer(3)]],                                     \
      device const uchar *h0 [[buffer(4)]],                                     \
      device const uint *sb0 [[buffer(5)]],                                     \
      device const uchar *c1 [[buffer(6)]],                                     \
      device const uchar *h1 [[buffer(7)]],                                     \
      device const uint *sb1 [[buffer(8)]],                                     \
      device const uchar *c2 [[buffer(9)]],                                     \
      device const uchar *h2 [[buffer(10)]],                                    \
      device const uint *sb2 [[buffer(11)]],                                    \
      device const uchar *c3 [[buffer(12)]],                                    \
      device const uchar *h3 [[buffer(13)]],                                    \
      device const uint *sb3 [[buffer(14)]],                                    \
      device bfloat *y0 [[buffer(15)]],                                         \
      device bfloat *y1 [[buffer(16)]],                                         \
      device bfloat *y2 [[buffer(17)]],                                         \
      device bfloat *y3 [[buffer(18)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(19)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    const uint b0 = p.bits & 0xFFu;                                             \
    const uint b1_r = (p.bits >> 8u) & 0xFFu;                                   \
    const uint b2_r = (p.bits >> 16u) & 0xFFu;                                  \
    const uint b3_r = (p.bits >> 24u) & 0xFFu;                                  \
    const uint b1 = (b1_r != 0u) ? b1_r : b0;                                   \
    const uint b2 = (b2_r != 0u) ? b2_r : b0;                                   \
    const uint b3 = (b3_r != 0u) ? b3_r : b0;                                   \
    const uint tgs0 = (p.n0 + 3u) / 4u;                                         \
    const uint tgs1 = (p.n1 + 3u) / 4u;                                         \
    const uint tgs2 = (p.n2 + 3u) / 4u;                                         \
    device const uchar *cs = c3;                                                \
    device const uchar *hs = h3;                                                \
    device const uint *sbs = sb3;                                               \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint bs = b3;                                                               \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) { cs = c0; hs = h0; sbs = sb0; ys = y0; ns = p.n0; bs = b0; tgl = tg.x; } \
    else if (tg.x < tgs0 + tgs1) { cs = c1; hs = h1; sbs = sb1; ys = y1; ns = p.n1; bs = b1; tgl = tg.x - tgs0; } \
    else if (tg.x < tgs0 + tgs1 + tgs2) { cs = c2; hs = h2; sbs = sb2; ys = y2; ns = p.n2; bs = b2; tgl = tg.x - tgs0 - tgs1; } \
    const float inv0 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 0u) * p.inv_k + p.eps); \
    const float inv1 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 1u) * p.inv_k + p.eps); \
    DISPATCH_FN<true>(hidden, cs, hs, sbs, ys, ns, p.k, bs, tgl, sg, lane, rms_w, inv0, inv1, p.w_off); \
  }

OMLX_M5_DEF_AFFINE_CONCAT4_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat4_q456_r2_norm_m2, pretiled_qmv_affine_kl32_m2_bn16_q456_dispatch)
OMLX_M5_DEF_AFFINE_CONCAT4_NORM_M2_SPEC(omlx_m5_pretiled_qmv_affine_concat4_r2_norm_m2, pretiled_qmv_affine_kl32_m2_bn16_dispatch)

#define OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_M2_SPEC(NAME, BITS)                     \
  [[max_total_threads_per_threadgroup(64)]]                                     \
  kernel void NAME(                                                             \
      device const bfloat *hidden [[buffer(0)]],                                \
      device const bfloat *rms_w [[buffer(1)]],                                 \
      device const uint *rms_sq_buf [[buffer(2)]],                             \
      device const uchar *c0 [[buffer(3)]],                                     \
      device const uchar *h0 [[buffer(4)]],                                     \
      device const uint *sb0 [[buffer(5)]],                                     \
      device const uchar *c1 [[buffer(6)]],                                     \
      device const uchar *h1 [[buffer(7)]],                                     \
      device const uint *sb1 [[buffer(8)]],                                     \
      device const uchar *c2 [[buffer(9)]],                                     \
      device const uchar *h2 [[buffer(10)]],                                    \
      device const uint *sb2 [[buffer(11)]],                                    \
      device const uchar *c3 [[buffer(12)]],                                    \
      device const uchar *h3 [[buffer(13)]],                                    \
      device const uint *sb3 [[buffer(14)]],                                    \
      device bfloat *y0 [[buffer(15)]],                                         \
      device bfloat *y1 [[buffer(16)]],                                         \
      device bfloat *y2 [[buffer(17)]],                                         \
      device bfloat *y3 [[buffer(18)]],                                         \
      constant PretiledQmvFusedNormParams &p [[buffer(19)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    const uint b0 = p.bits & 0xFFu;                                             \
    const uint b1_r = (p.bits >> 8u) & 0xFFu;                                   \
    const uint b2_r = (p.bits >> 16u) & 0xFFu;                                  \
    const uint b3_r = (p.bits >> 24u) & 0xFFu;                                  \
    const uint b1 = (b1_r != 0u) ? b1_r : b0;                                   \
    const uint b2 = (b2_r != 0u) ? b2_r : b0;                                   \
    const uint b3 = (b3_r != 0u) ? b3_r : b0;                                   \
    const uint tgs0 = (p.n0 + 3u) / 4u;                                         \
    const uint tgs1 = (p.n1 + 3u) / 4u;                                         \
    const uint tgs2 = (p.n2 + 3u) / 4u;                                         \
    device const uchar *cs = c3;                                                \
    device const uchar *hs = h3;                                                \
    device const uint *sbs = sb3;                                               \
    device bfloat *ys = y3;                                                     \
    uint ns = p.n3;                                                             \
    uint bs = b3;                                                               \
    uint tgl = tg.x - tgs0 - tgs1 - tgs2;                                       \
    if (tg.x < tgs0) { cs = c0; hs = h0; sbs = sb0; ys = y0; ns = p.n0; bs = b0; tgl = tg.x; } \
    else if (tg.x < tgs0 + tgs1) { cs = c1; hs = h1; sbs = sb1; ys = y1; ns = p.n1; bs = b1; tgl = tg.x - tgs0; } \
    else if (tg.x < tgs0 + tgs1 + tgs2) { cs = c2; hs = h2; sbs = sb2; ys = y2; ns = p.n2; bs = b2; tgl = tg.x - tgs0 - tgs1; } \
    OMLX_M5_INIT_MIV_LUT2(BITS, sg, lane)                                       \
    const float inv0 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 0u) * p.inv_k + p.eps); \
    const float inv1 = rsqrt(omlx_m5_rms_sq_load(rms_sq_buf, p.sq_slot * 2u + 1u) * p.inv_k + p.eps); \
    if (bs == 8u) {                                                             \
      pretiled_qmv_affine_kl32_m2_impl<8u, 16u, true, false, false>(            \
          hidden, cs, hs, sbs, ys, ns, p.k, tgl, sg, lane, rms_w, inv0, inv1, p.w_off); \
    } else {                                                                    \
      pretiled_qmv_affine_kl32_m2_impl<BITS, 16u, true, false, false>(          \
          hidden, cs, hs, sbs, ys, ns, p.k, tgl, sg, lane, rms_w, inv0, inv1, p.w_off, \
          nullptr, 0u, miv_lut_buf);                                            \
    }                                                                           \
  }

OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_e2m1_concat4_r2_norm_m2, 40u)
OMLX_M5_DEF_MIVFP4_CONCAT4_NORM_M2_SPEC(omlx_m5_pretiled_qmv_mivfp4_gauss_concat4_r2_norm_m2, 41u)
