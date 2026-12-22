#include "common_math.h"
#include "fp4_codec.h"
#include "fwht64.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct AffineNaxRepackParams {
  uint n;
  uint k;
  uint src_padded_k;
  uint padded_n;
  uint bits;       // 3, 4, 5, 6, or 8
  uint group_size; // 64 or 128
  uint dst_row_offset;
};

struct AffineNaxSbCopyParams {
  uint groups;
  uint src_padded_n;
  uint src_n;
  uint dst_padded_n;
  uint dst_row_offset;
};

struct AffineNaxXsumParams {
  uint k;
  uint mp;
  uint reserved;
  uint rows;
};

struct AffineRmsNormXsumParams {
  uint k;
  uint rows;
  uint mp;
  float epsilon;
  float weight_offset;
};

struct AffineNaxParams {
  uint n;
  uint k;
  uint mp;
  uint rows;
  uint padded_n;
  uint sk;
};

struct AffineNaxTwoSpanParams {
  uint active_n;
  uint k;
  uint mp;
  uint rows;
  uint sb_stride_n;
  uint sk;
  uint prefix_tiles;
  uint tail_start_tile;
  uint full_n;
};

struct AffineNaxSliceParams {
  uint n;          // slice column count (N or N - row_offset)
  uint k;
  uint mp;
  uint rows;       // word 3 (dynamic token patch)
  uint padded_n;   // full weight padded_n for sb stride
  uint sk;         // 1
  uint row_offset; // % 64 == 0 (starting output channel in weight & y)
  uint out_stride; // output row stride in elements (0 => row_offset + n)
};

// Fast GPU xsum for 64-element sub-groups:
// xs[g * mp + row] = sum_{i=0..63} float(x[row * k + g * 64 + i]).
// Shared across both g64 and g128 affine NAX weights!
kernel void omlx_m5_affine_nax_xsum_g64(
    device const bfloat *x [[buffer(0)]],
    device float *xs [[buffer(1)]],
    constant AffineNaxXsumParams &p [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint g = tg.x;
  const uint row = tg.y;
  const uint groups = p.k / 64u;
  if (g >= groups || row >= p.mp) {
    return;
  }
  if (row >= p.rows) {
    if (lane == 0u) {
      xs[ulong(g) * p.mp + row] = 0.0f;
    }
    return;
  }
  device const bfloat2 *xv = reinterpret_cast<device const bfloat2 *>(
      x + ulong(row) * p.k + ulong(g) * 64u);
  const float2 pair = float2(xv[lane]);
  const float sum = simd_sum(pair.x + pair.y);
  if (lane == 0u) {
    xs[ulong(g) * p.mp + row] = sum;
  }
}

// Single-pass FWHT-64 BF16 rotation + group-64 xsum (0 B TG SRAM).
// Writes x_rot_dst[row, g*64..+63] = bfloat(x[row, g*64..+63] @ H_64) and
// xs[g * mp + row] = sum_{i=0..63} float(x_rot_dst[row, g*64 + i]).
[[max_total_threads_per_threadgroup(32)]]
kernel void omlx_m5_affine_fwht64_xsum_g64(
    device const bfloat *x [[buffer(0)]],
    device bfloat *x_rot_dst [[buffer(1)]],
    device float *xs [[buffer(2)]],
    constant AffineNaxXsumParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint g = tg.x;
  const uint row = tg.y;
  const uint groups = p.k / 64u;
  if (g >= groups || row >= p.mp) {
    return;
  }
  if (row >= p.rows) {
    if (lane == 0u) {
      xs[ulong(g) * p.mp + row] = 0.0f;
    }
    return;
  }
  const ulong off = ulong(row) * p.k + ulong(g) * 64ul;
  const bfloat2 pair = reinterpret_cast<device const bfloat2 *>(x + off)[lane];
  float v0 = float(pair.x);
  float v1 = float(pair.y);
  omlx_m5_fwht64_sg32(v0, v1, lane);
  const bfloat2 out2 = bfloat2(bfloat(v0), bfloat(v1));
  reinterpret_cast<device bfloat2 *>(x_rot_dst + off)[lane] = out2;
  const float sum = simd_sum(float(out2.x) + float(out2.y));
  if (lane == 0u) {
    xs[ulong(g) * p.mp + row] = sum;
  }
}

// 0-ULP fused RMSNorm -> BF16 + Affine group-64 xsum (eliminates standalone xsum_g64
// dispatch + barrier while matching omlx_m5_rmsnorm_a16 + omlx_m5_affine_nax_xsum_g64 bit-for-bit).
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_affine_rmsnorm_xsum_g64(
    device const bfloat *input [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device bfloat *output_a16 [[buffer(2)]],
    device float *xs [[buffer(3)]],
    constant AffineRmsNormXsumParams &p [[buffer(4)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  constexpr uint threads = 128u;
  constexpr uint simdgroups = 4u;
  const uint row = tg_position.y;
  if (row >= p.mp) {
    return;
  }
  const uint groups = p.k / 64u;
  if (row >= p.rows) {
    for (uint g = simdgroup; g < groups; g += simdgroups) {
      if (lane == 0u) {
        xs[ulong(g) * p.mp + row] = 0.0f;
      }
    }
    return;
  }
  const ulong row_base = ulong(row) * p.k;
  device const bfloat *in_row = input + row_base;
  device bfloat *out_row = output_a16 + row_base;

  float square_sum = 0.0f;
  for (uint column = thread_index; column < p.k; column += threads) {
    const float value = float(in_row[column]);
    square_sum = fma(value, value, square_sum);
  }
  square_sum = simd_sum(square_sum);
  threadgroup float simd_sums[4];
  if (lane == 0u) {
    simd_sums[simdgroup] = square_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint index = 0u; index < simdgroups; ++index) {
    total += simd_sums[index];
  }
  const float inv = rsqrt(total / float(p.k) + p.epsilon);
  const float2 off2 = float2(p.weight_offset);
  for (uint g = simdgroup; g < groups; g += simdgroups) {
    const ulong col_off = ulong(g) * 64ul;
    const bfloat2 x2 = reinterpret_cast<device const bfloat2 *>(in_row + col_off)[lane];
    const bfloat2 w2 = reinterpret_cast<device const bfloat2 *>(weight + col_off)[lane];
    const bfloat2 o2 = bfloat2(float2(x2) * inv * (float2(w2) + off2));
    reinterpret_cast<device bfloat2 *>(out_row + col_off)[lane] = o2;
    const float2 pair = float2(o2);
    const float sum = simd_sum(pair.x + pair.y);
    if (lane == 0u) {
      xs[ulong(g) * p.mp + row] = sum;
    }
  }
}

// 0-ULP fused residual Add + RMSNorm -> BF16 + Affine group-64 xsum (matches
// omlx_m5_add_rmsnorm_a16 + omlx_m5_affine_nax_xsum_g64 bit-for-bit).
[[max_total_threads_per_threadgroup(128)]]
kernel void omlx_m5_affine_add_rmsnorm_xsum_g64(
    device bfloat *hidden [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *weight [[buffer(2)]],
    device bfloat *output_a16 [[buffer(3)]],
    device float *xs [[buffer(4)]],
    constant AffineRmsNormXsumParams &p [[buffer(5)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  constexpr uint threads = 128u;
  constexpr uint simdgroups = 4u;
  const uint row = tg_position.y;
  if (row >= p.mp) {
    return;
  }
  const uint groups = p.k / 64u;
  if (row >= p.rows) {
    for (uint g = simdgroup; g < groups; g += simdgroups) {
      if (lane == 0u) {
        xs[ulong(g) * p.mp + row] = 0.0f;
      }
    }
    return;
  }
  const ulong row_base = ulong(row) * p.k;
  device bfloat *h_row = hidden + row_base;
  device const bfloat *d_row = delta + row_base;
  device bfloat *o_row = output_a16 + row_base;

  threadgroup float simd_sums[4];
  float square_sum = 0.0f;
  float inv = 1.0f;
  if (p.k == 5120u) {
    device bfloat4 *hv = reinterpret_cast<device bfloat4 *>(h_row);
    device const bfloat4 *dv = reinterpret_cast<device const bfloat4 *>(d_row);
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 10u; ++i) {
      const uint v = thread_index + i * threads;
      const bfloat4 s4 = bfloat4(float4(hv[v]) + float4(dv[v]));
      hv[v] = s4;
      const float4 sf = float4(s4);
      square_sum = fma(sf.x, sf.x, square_sum);
      square_sum = fma(sf.y, sf.y, square_sum);
      square_sum = fma(sf.z, sf.z, square_sum);
      square_sum = fma(sf.w, sf.w, square_sum);
    }
    square_sum = simd_sum(square_sum);
    if (lane == 0u) simd_sums[simdgroup] = square_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total =
        ((simd_sums[0] + simd_sums[1]) + simd_sums[2]) + simd_sums[3];
    inv = rsqrt(total * (1.0f / 5120.0f) + p.epsilon);
  } else if (p.k == 2048u) {
    device bfloat4 *hv = reinterpret_cast<device bfloat4 *>(h_row);
    device const bfloat4 *dv = reinterpret_cast<device const bfloat4 *>(d_row);
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      const uint v = thread_index + i * threads;
      const bfloat4 s4 = bfloat4(float4(hv[v]) + float4(dv[v]));
      hv[v] = s4;
      const float4 sf = float4(s4);
      square_sum = fma(sf.x, sf.x, square_sum);
      square_sum = fma(sf.y, sf.y, square_sum);
      square_sum = fma(sf.z, sf.z, square_sum);
      square_sum = fma(sf.w, sf.w, square_sum);
    }
    square_sum = simd_sum(square_sum);
    if (lane == 0u) simd_sums[simdgroup] = square_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total =
        ((simd_sums[0] + simd_sums[1]) + simd_sums[2]) + simd_sums[3];
    inv = rsqrt(total * (1.0f / 2048.0f) + p.epsilon);
  } else if ((p.k & 511u) == 0u) {
    device bfloat4 *hv = reinterpret_cast<device bfloat4 *>(h_row);
    device const bfloat4 *dv = reinterpret_cast<device const bfloat4 *>(d_row);
    const uint vecs = p.k >> 2u;
    for (uint v = thread_index; v < vecs; v += threads) {
      const bfloat4 s4 = bfloat4(float4(hv[v]) + float4(dv[v]));
      hv[v] = s4;
      const float4 sf = float4(s4);
      square_sum = fma(sf.x, sf.x, square_sum);
      square_sum = fma(sf.y, sf.y, square_sum);
      square_sum = fma(sf.z, sf.z, square_sum);
      square_sum = fma(sf.w, sf.w, square_sum);
    }
    square_sum = simd_sum(square_sum);
    if (lane == 0u) simd_sums[simdgroup] = square_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total =
        ((simd_sums[0] + simd_sums[1]) + simd_sums[2]) + simd_sums[3];
    inv = rsqrt(total / float(p.k) + p.epsilon);
  } else {
    for (uint column = thread_index; column < p.k; column += threads) {
      const bfloat sum = bfloat(float(h_row[column]) + float(d_row[column]));
      h_row[column] = sum;
      const float value = float(sum);
      square_sum = fma(value, value, square_sum);
    }
    square_sum = simd_sum(square_sum);
    if (lane == 0u) simd_sums[simdgroup] = square_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total =
        ((simd_sums[0] + simd_sums[1]) + simd_sums[2]) + simd_sums[3];
    inv = rsqrt(total / float(p.k) + p.epsilon);
  }

  // Note: Pass 2 reads h_row updated by other threads in this TG; ensure device visibility.
  threadgroup_barrier(mem_flags::mem_device);

  const float2 off2 = float2(p.weight_offset);
  for (uint g = simdgroup; g < groups; g += simdgroups) {
    const ulong col_off = ulong(g) * 64ul;
    const bfloat2 h2 = reinterpret_cast<device const bfloat2 *>(h_row + col_off)[lane];
    const bfloat2 w2 = reinterpret_cast<device const bfloat2 *>(weight + col_off)[lane];
    const bfloat2 o2 = bfloat2(float2(h2) * inv * (float2(w2) + off2));
    reinterpret_cast<device bfloat2 *>(o_row + col_off)[lane] = o2;
    const float2 pair = float2(o2);
    const float sum = simd_sum(pair.x + pair.y);
    if (lane == 0u) {
      xs[ulong(g) * p.mp + row] = sum;
    }
  }
}

// GPU repack: row-major oq_affine_q{3,4,5,6,8}_g{64,128} -> tiled [padded_n/BN, k/64, BN, 64]
// - bits == 3: src_base = low_2bit (k/4 B), src_high = high_bit (k/8 B)
//              -> dst_codes: BN*16 B/tile (uint2b), dst_high2: BN*8 B/tile (1-bit)
// - bits == 4,5,6: src_base = base_code (k/2 B) -> dst_codes: BN*32 B/tile (uint4b)
//                  dst_high2: BN*16 B/tile (uint2b, written for bits==5 or 6)
// - bits == 8: src_base = code (k B) -> dst_codes: BN*64 B/tile (uint8_t)
// - dst_sb: [k/64, padded_n] packed uint (low16 = scale bf16, high16 = bias bf16;
//           repeated across both 64-weight halves when group_size == 128).
template <uint BN>
inline void repack_affine_g64_impl(
    device const uchar *src_base,
    device const uchar *src_high,
    device const ushort *src_scale,
    device const ushort *src_bias,
    device uchar *dst_codes,
    device uchar *dst_high2,
    device uint *dst_sb,
    constant AffineNaxRepackParams &p,
    uint2 gid) {
  const uint g = gid.x;
  const uint local_row = gid.y;
  const uint groups = p.k / 64u;
  const uint slice_rows = min(p.padded_n - p.dst_row_offset,
                              ((p.n + BN - 1u) / BN) * BN);
  if (g >= groups || local_row >= slice_rows) {
    return;
  }
  const uint dst_row = p.dst_row_offset + local_row;
  const ulong tile_idx = ulong(dst_row / BN) * ulong(groups) + ulong(g);
  const uint rn = dst_row % BN;
  const uint gs = (p.group_size == 128u) ? 128u : 64u;

  if (local_row < p.n) {
    const uint sb_g = (gs == 128u) ? (g >> 1u) : g;
    const ulong sb_src = ulong(local_row) * ulong(p.src_padded_k / gs) + ulong(sb_g);
    const uint packed_sb = uint(src_scale[sb_src]) | (uint(src_bias[sb_src]) << 16u);
    dst_sb[ulong(g) * p.padded_n + dst_row] = packed_sb;

    if (p.bits == 3u) {
      device uchar *dc =
          dst_codes + tile_idx * (ulong(BN) * 16ul) + ulong(rn) * 16ul;
      device const uchar *sc =
          src_base + ulong(local_row) * ulong(p.src_padded_k / 4u) + ulong(g) * 16ul;
      #pragma clang loop unroll(full)
      for (uint c_s = 0u; c_s < 16u; ++c_s) {
        dc[c_s] = sc[omlx_m5_pi16(c_s)];
      }
      device uchar *dh =
          dst_high2 + tile_idx * (ulong(BN) * 8ul) + ulong(rn) * 8ul;
      device const uchar *sh =
          src_high + ulong(local_row) * ulong(p.src_padded_k / 8u) + ulong(g) * 8ul;
      #pragma clang loop unroll(full)
      for (uint b = 0u; b < 8u; ++b) {
        const uint s0 = omlx_m5_pi16(b * 2u + 0u);
        const uint s1 = omlx_m5_pi16(b * 2u + 1u);
        const uint n0 = (uint(sh[s0 >> 1u]) >> ((s0 & 1u) * 4u)) & 0x0fu;
        const uint n1 = (uint(sh[s1 >> 1u]) >> ((s1 & 1u) * 4u)) & 0x0fu;
        dh[b] = uchar(n0 | (n1 << 4u));
      }
    } else if (p.bits == 8u) {
      device uint *dc = reinterpret_cast<device uint *>(
          dst_codes + tile_idx * (ulong(BN) * 64ul) + ulong(rn) * 64ul);
      device const uint *sc = reinterpret_cast<device const uint *>(
          src_base + ulong(local_row) * ulong(p.src_padded_k) + ulong(g) * 64ul);
      #pragma clang loop unroll(full)
      for (uint c_s = 0u; c_s < 16u; ++c_s) {
        dc[c_s] = sc[omlx_m5_pi16(c_s)];
      }
    } else {
      device ushort *dc = reinterpret_cast<device ushort *>(
          dst_codes + tile_idx * (ulong(BN) * 32ul) + ulong(rn) * 32ul);
      device const ushort *sc = reinterpret_cast<device const ushort *>(
          src_base + ulong(local_row) * ulong(p.src_padded_k / 2u) + ulong(g) * 32ul);
      #pragma clang loop unroll(full)
      for (uint c_s = 0u; c_s < 16u; ++c_s) {
        dc[c_s] = sc[omlx_m5_pi16(c_s)];
      }
      if (p.bits == 5u) {
        device const uchar *sh =
            src_high + ulong(local_row) * ulong(p.src_padded_k / 8u) + ulong(g) * 8ul;
        device uchar *dh =
            dst_high2 + tile_idx * (ulong(BN) * 16ul) + ulong(rn) * 16ul;
        #pragma clang loop unroll(full)
        for (uint c_s = 0u; c_s < 16u; ++c_s) {
          const uint s = omlx_m5_pi16(c_s);
          const uint nib = (uint(sh[s >> 1u]) >> ((s & 1u) * 4u)) & 0x0fu;
          dh[c_s] = expand_4x1bit_to_4x2bit(nib);
        }
      } else if (p.bits == 6u) {
        device const uchar *sh =
            src_high + ulong(local_row) * ulong(p.src_padded_k / 4u) + ulong(g) * 16ul;
        device uchar *dh =
            dst_high2 + tile_idx * (ulong(BN) * 16ul) + ulong(rn) * 16ul;
        #pragma clang loop unroll(full)
        for (uint c_s = 0u; c_s < 16u; ++c_s) {
          dh[c_s] = sh[omlx_m5_pi16(c_s)];
        }
      }
    }
  } else {
    dst_sb[ulong(g) * p.padded_n + dst_row] = 0u;
    if (p.bits == 3u) {
      device uint4 *dc = reinterpret_cast<device uint4 *>(
          dst_codes + tile_idx * (ulong(BN) * 16ul) + ulong(rn) * 16ul);
      dc[0] = uint4(0u);
      device uint2 *dh = reinterpret_cast<device uint2 *>(
          dst_high2 + tile_idx * (ulong(BN) * 8ul) + ulong(rn) * 8ul);
      dh[0] = uint2(0u);
    } else if (p.bits == 8u) {
      device uint4 *dc = reinterpret_cast<device uint4 *>(
          dst_codes + tile_idx * (ulong(BN) * 64ul) + ulong(rn) * 64ul);
      dc[0] = uint4(0u);
      dc[1] = uint4(0u);
      dc[2] = uint4(0u);
      dc[3] = uint4(0u);
    } else {
      device uint4 *dc = reinterpret_cast<device uint4 *>(
          dst_codes + tile_idx * (ulong(BN) * 32ul) + ulong(rn) * 32ul);
      dc[0] = uint4(0u);
      dc[1] = uint4(0u);
      if (p.bits == 5u || p.bits == 6u) {
        device uint4 *dh = reinterpret_cast<device uint4 *>(
            dst_high2 + tile_idx * (ulong(BN) * 16ul) + ulong(rn) * 16ul);
        dh[0] = uint4(0u);
      }
    }
  }
}

kernel void omlx_m5_repack_affine_g64_bn16(
    device const uchar *src_base [[buffer(0)]],
    device const uchar *src_high [[buffer(1)]],
    device const ushort *src_scale [[buffer(2)]],
    device const ushort *src_bias [[buffer(3)]],
    device uchar *dst_codes [[buffer(4)]],
    device uchar *dst_high2 [[buffer(5)]],
    device uint *dst_sb [[buffer(6)]],
    constant AffineNaxRepackParams &p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
  repack_affine_g64_impl<16u>(src_base, src_high, src_scale, src_bias,
                              dst_codes, dst_high2, dst_sb, p, gid);
}

kernel void omlx_m5_repack_affine_g64_bn32(
    device const uchar *src_base [[buffer(0)]],
    device const uchar *src_high [[buffer(1)]],
    device const ushort *src_scale [[buffer(2)]],
    device const ushort *src_bias [[buffer(3)]],
    device uchar *dst_codes [[buffer(4)]],
    device uchar *dst_high2 [[buffer(5)]],
    device uint *dst_sb [[buffer(6)]],
    constant AffineNaxRepackParams &p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
  repack_affine_g64_impl<32u>(src_base, src_high, src_scale, src_bias,
                              dst_codes, dst_high2, dst_sb, p, gid);
}

kernel void omlx_m5_copy_affine_u32_words(
    device const uint *src [[buffer(0)]],
    device uint *dst [[buffer(1)]],
    constant uint &word_count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < word_count) {
    dst[gid] = src[gid];
  }
}

kernel void omlx_m5_copy_affine_sb_slice(
    device const uint *src_sb [[buffer(0)]],
    device uint *dst_sb [[buffer(1)]],
    constant AffineNaxSbCopyParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint g = gid.x;
  const uint local_r = gid.y;
  const uint slice_rows = min(p.dst_padded_n - p.dst_row_offset, p.src_padded_n);
  if (g >= p.groups || local_r >= slice_rows) {
    return;
  }
  const uint val = (local_r < p.src_n) ? src_sb[ulong(g) * p.src_padded_n + local_r] : 0u;
  dst_sb[ulong(g) * p.dst_padded_n + p.dst_row_offset + local_r] = val;
}

struct AffineV1ToLaneV2Params {
  uint row_groups; // total 64-element row-groups = padded_n * (k / 64)
  uint bits;       // 3, 4, 5, 6, or 8
};

// Load-time zero-reconversion .miv v1 -> lane_v2 (pi_64) repack kernel (0 B SRAM).
// Each thread permutes one contiguous 64-element row-group (16 x 4-elem chunks via pi_16).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_repack_oq_v1_to_lane_v2(
    device const uchar *src_codes [[buffer(0)]],
    device const uchar *src_high [[buffer(1)]],
    device uchar *dst_codes [[buffer(2)]],
    device uchar *dst_high [[buffer(3)]],
    constant AffineV1ToLaneV2Params &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= p.row_groups) {
    return;
  }
  const ulong rg = ulong(gid);
  if (p.bits == 3u) {
    device const uchar *sc = src_codes + rg * 16ul;
    device uchar *dc = dst_codes + rg * 16ul;
    #pragma clang loop unroll(full)
    for (uint c_s = 0u; c_s < 16u; ++c_s) {
      dc[c_s] = sc[omlx_m5_pi16(c_s)];
    }
    device const uchar *sh = src_high + rg * 8ul;
    device uchar *dh = dst_high + rg * 8ul;
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 8u; ++b) {
      const uint s0 = omlx_m5_pi16(b * 2u + 0u);
      const uint s1 = omlx_m5_pi16(b * 2u + 1u);
      const uint n0 = (uint(sh[s0 >> 1u]) >> ((s0 & 1u) * 4u)) & 0x0fu;
      const uint n1 = (uint(sh[s1 >> 1u]) >> ((s1 & 1u) * 4u)) & 0x0fu;
      dh[b] = uchar(n0 | (n1 << 4u));
    }
  } else if (p.bits == 8u) {
    device const uint *sc = reinterpret_cast<device const uint *>(src_codes + rg * 64ul);
    device uint *dc = reinterpret_cast<device uint *>(dst_codes + rg * 64ul);
    #pragma clang loop unroll(full)
    for (uint c_s = 0u; c_s < 16u; ++c_s) {
      dc[c_s] = sc[omlx_m5_pi16(c_s)];
    }
  } else {
    device const ushort *sc = reinterpret_cast<device const ushort *>(src_codes + rg * 32ul);
    device ushort *dc = reinterpret_cast<device ushort *>(dst_codes + rg * 32ul);
    #pragma clang loop unroll(full)
    for (uint c_s = 0u; c_s < 16u; ++c_s) {
      dc[c_s] = sc[omlx_m5_pi16(c_s)];
    }
    if (p.bits == 5u || p.bits == 6u) {
      device const uchar *sh = src_high + rg * 16ul;
      device uchar *dh = dst_high + rg * 16ul;
      #pragma clang loop unroll(full)
      for (uint c_s = 0u; c_s < 16u; ++c_s) {
        dh[c_s] = sh[omlx_m5_pi16(c_s)];
      }
    }
  }
}

template <uint BN>
inline void repack_mivfp4_g64_impl(
    device const uchar *src_codes,
    device const uint *src_ms,
    device uchar *dst_codes,
    device uint *dst_ms,
    constant AffineNaxRepackParams &p,
    uint2 gid) {
  const uint g = gid.x;
  const uint local_r = gid.y;
  const uint groups = p.k / 64u;
  const uint dst_r = p.dst_row_offset + local_r;
  if (g >= groups || dst_r >= p.padded_n) {
    return;
  }
  const uint tile_n = dst_r / BN;
  const uint rn = dst_r % BN;
  device ushort *dc = reinterpret_cast<device ushort *>(
      dst_codes + (ulong(tile_n) * ulong(groups) + ulong(g)) * (ulong(BN) * 32ul) +
      ulong(rn) * 32ul);
  const uint src_groups = p.src_padded_k / 64u;
  if (local_r < p.n && g < src_groups) {
    device const ushort *sc = reinterpret_cast<device const ushort *>(
        src_codes + ulong(local_r) * ulong(p.src_padded_k >> 1u) + ulong(g) * 32ul);
    #pragma clang loop unroll(full)
    for (uint c_s = 0u; c_s < 16u; ++c_s) {
      dc[c_s] = sc[omlx_m5_pi16(c_s)];
    }
    dst_ms[ulong(g) * ulong(p.padded_n) + dst_r] =
        src_ms[ulong(local_r) * ulong(src_groups) + g];
  } else {
    #pragma clang loop unroll(full)
    for (uint c_s = 0u; c_s < 16u; ++c_s) {
      dc[c_s] = 0u;
    }
    dst_ms[ulong(g) * ulong(p.padded_n) + dst_r] = 0u;
  }
}

kernel void omlx_m5_repack_mivfp4_g64_bn16(
    device const uchar *src_codes [[buffer(0)]],
    device const uint *src_ms [[buffer(1)]],
    device uchar *dst_codes [[buffer(2)]],
    device uint *dst_ms [[buffer(3)]],
    constant AffineNaxRepackParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  repack_mivfp4_g64_impl<16u>(src_codes, src_ms, dst_codes, dst_ms, p, gid);
}

kernel void omlx_m5_repack_mivfp4_g64_bn32(
    device const uchar *src_codes [[buffer(0)]],
    device const uint *src_ms [[buffer(1)]],
    device uchar *dst_codes [[buffer(2)]],
    device uint *dst_ms [[buffer(3)]],
    constant AffineNaxRepackParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  repack_mivfp4_g64_impl<32u>(src_codes, src_ms, dst_codes, dst_ms, p, gid);
}

// Helper: Stage SubBM x 64 activation slice into threadgroup bfloat in pi_64 (lane_v2) order.
template <uint SubBM>
inline void affine_stage_x_pi64_sg(
    device const bfloat *x,
    threadgroup bfloat *dst,
    uint rb_slice,
    uint g,
    uint k,
    uint rows,
    uint lane) {
  threadgroup bfloat4 *dst4 = reinterpret_cast<threadgroup bfloat4 *>(dst);
  const ulong k_off = ulong(g) * 64ul;
  #pragma clang loop unroll(full)
  for (uint idx = lane; idx < SubBM * 16u; idx += 32u) {
    const uint rr = idx >> 4u;
    const uint c4 = idx & 15u;
    const uint row = rb_slice + rr;
    const bfloat4 v = (row < rows)
        ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * k + k_off + ulong(c4) * 4ul)
        : bfloat4(bfloat(0.0f));
    dst4[rr * 16u + omlx_m5_pi16(c4)] = v;
  }
}

template <uint AElem, uint H2Bytes>
struct AffineKLoopBuf {
  alignas(16) bfloat tg_a[AElem];
  uchar tg_h2[H2Bytes];
  threadgroup uchar *h2_ptr() threadgroup { return tg_h2; }
};

template <uint AElem>
struct AffineKLoopBuf<AElem, 0u> {
  alignas(16) bfloat tg_a[AElem];
  threadgroup uchar *h2_ptr() threadgroup { return nullptr; }
};

template <uint BN, uint SK, uint Mode, uint NSG>
struct AffineLinearN16TgStorage {
  enum : uint {
    kCap = (16u * BN) / 32u,
    kH2Bytes = (Mode == 2u) ? (NSG * SK * BN * 16u) : 0u,
  };
  union {
    AffineKLoopBuf<SK * 8u * 64u, kH2Bytes> kloop;
    alignas(16) float parts[NSG * (SK > 1u ? SK - 1u : 1u) * kCap * 32u];
  };
};

template <uint SK, uint Mode>
struct AffineSwigluN16TgStorage {
  enum : uint {
    kH2Bytes = (Mode == 2u) ? (SK * 2u * 16u * 16u) : 0u,
  };
  union {
    AffineKLoopBuf<SK * 8u * 64u, kH2Bytes> kloop;
    alignas(16) float parts[(SK > 1u ? SK - 1u : 1u) * 16u * 32u];
  };
};

// Mode: 0 = q4 (uint4b), 1 = q56 (uint4b + uint2b), 2 = q3 (uint2b + 1-bit high1), 3 = q8 (uint8_t)
template <uint BN, uint SK, uint Mode, uint RF = 1u, uint NSG = 1u>
inline void affine_nax_linear_impl(
    device const bfloat *x,
    device const uchar *codes,
    device const uchar *high_plane,
    device const uint *sb,
    device const float *xs,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup AffineLinearN16TgStorage<BN, SK, Mode, NSG> &tg_mem,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(sizeof(AffineLinearN16TgStorage<BN, SK, Mode, NSG>) <= kApple10MaxPrefillTgSramBytes,
                "AffineLinearN16TgStorage exceeds 16.0 KiB");
  constexpr uint BM = 8u;
  constexpr uint GS = 64u;
  constexpr uint kCap = (16u * BN) / 32u;
  const uint rb = tg.y * (BM * RF);
  const uint tg_n0 = tg.x * (BN * NSG);
  if (rb >= p.rows || tg_n0 >= p.n) {
    return;
  }

  const uint sg_n = (NSG > 1u) ? (sg / SK) : 0u;
  const uint sg_k = (NSG > 1u) ? (sg % SK) : sg;
  const uint tile_n = tg.x * NSG + sg_n;
  const uint n0 = tile_n * BN;
  const bool col_active = (sg_n < NSG) && (n0 < p.n);

  const uint groups = p.k / GS;
  const uint g0 = (sg_k * groups) / SK;
  const uint g1 = ((sg_k + 1u) * groups) / SK;

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  float acc[RF][kCap];
  for (uint r = 0u; r < RF; ++r) {
    for (uint i = 0u; i < kCap; ++i) {
      acc[r][i] = 0.0f;
    }
  }

  const ulong tile_base = ulong(tile_n) * groups;
  threadgroup bfloat *my_tg_a = tg_mem.kloop.tg_a + sg_k * (BM * GS);
  threadgroup uchar *my_tg_h2 =
      (Mode == 2u) ? (tg_mem.kloop.h2_ptr() + sg * (BN * 16u)) : nullptr;

  const uint max_g = (NSG > 1u) ? ((groups + SK - 1u) / SK) : (g1 - g0);
  for (uint it = 0u; it < max_g; ++it) {
    const uint g = g0 + it;
    const bool g_live = (g < g1);
    const ulong idx = tile_base + g;
    device const uint *sb_g =
        (p.padded_n == 0u) ? (sb + idx * BN) : (sb + ulong(g) * p.padded_n + n0);
    float inline_xsum0 = 0.0f;
    if (p.rows == 1u && col_active && g_live) {
      device const bfloat2 *xv0 =
          reinterpret_cast<device const bfloat2 *>(x + ulong(g) * 64ul);
      const float2 pair0 = float2(xv0[lane]);
      inline_xsum0 = simd_sum(pair0.x + pair0.y);
    }

    if constexpr (Mode == 2u) {
      if (col_active && g_live) {
        device const uchar *sh1 = high_plane + idx * (ulong(BN) * 8ul);
        for (uint j = lane; j < BN * 8u; j += 32u) {
          const uint b = uint(sh1[j]);
          my_tg_h2[j * 2u] = expand_4x1bit_to_4x2bit(b & 0x0fu);
          my_tg_h2[j * 2u + 1u] = expand_4x1bit_to_4x2bit(b >> 4u);
        }
      }
      if constexpr (NSG == 1u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    for (uint r = 0u; r < RF; ++r) {
      const uint rb_r = rb + r * BM;
      if (rb_r >= p.rows) {
        break;
      }
      if ((NSG == 1u ? col_active : (sg_n == 0u)) && g_live) {
        affine_stage_x_pi64_sg<BM>(x, my_tg_a, rb_r, g, p.k, p.rows, lane);
      }
      if constexpr (NSG > 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }

      if (col_active && g_live) {
        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a(
            my_tg_a, dextents<int32_t, 2>(GS, BM));

        if constexpr (Mode == 0u) {
          tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b4(
              (device uchar *)(codes + idx * (ulong(BN) * 32ul)),
              dextents<int32_t, 2>(GS, BN));
          auto prod4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b4), float>();
          op.run(a, b4, prod4);
          const uint elems = prod4.get_capacity();
          for (uint i = 0u; i < elems; ++i) {
            if (prod4.is_valid_element(i)) {
              const auto coord = prod4.get_multidimensional_index(i);
              const uint col_local = uint(coord[0]);
              const uint row = rb_r + uint(coord[1]);
              const vec<bfloat, 2> pair = as_type<vec<bfloat, 2>>(sb_g[col_local]);
              const float xsum = (p.rows == 1u)
                                     ? ((row == 0u) ? inline_xsum0 : 0.0f)
                                     : (row < p.mp ? xs[ulong(g) * p.mp + row] : 0.0f);
              acc[r][i] = fma(float(pair[0]), prod4[i], fma(float(pair[1]), xsum, acc[r][i]));
            }
          }
        } else if constexpr (Mode == 1u) {
          tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b4(
              (device uchar *)(codes + idx * (ulong(BN) * 32ul)),
              dextents<int32_t, 2>(GS, BN));
          tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> b2(
              (device uchar *)(high_plane + idx * (ulong(BN) * 16ul)),
              dextents<int32_t, 2>(GS, BN));
          auto prod4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b4), float>();
          auto prod2 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b2), float>();
          op.run(a, b4, prod4);
          op.run(a, b2, prod2);
          const uint elems = prod4.get_capacity();
          for (uint i = 0u; i < elems; ++i) {
            if (prod4.is_valid_element(i)) {
              const auto coord = prod4.get_multidimensional_index(i);
              const uint col_local = uint(coord[0]);
              const uint row = rb_r + uint(coord[1]);
              const vec<bfloat, 2> pair = as_type<vec<bfloat, 2>>(sb_g[col_local]);
              const float dot = fma(16.0f, prod2[i], prod4[i]);
              const float xsum = (p.rows == 1u)
                                     ? ((row == 0u) ? inline_xsum0 : 0.0f)
                                     : (row < p.mp ? xs[ulong(g) * p.mp + row] : 0.0f);
              acc[r][i] = fma(float(pair[0]), dot, fma(float(pair[1]), xsum, acc[r][i]));
            }
          }
        } else if constexpr (Mode == 2u) {
          tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> blo(
              (device uchar *)(codes + idx * (ulong(BN) * 16ul)),
              dextents<int32_t, 2>(GS, BN));
          tensor<threadgroup uint2b_format, dextents<int32_t, 2>, tensor_inline> bhi(
              my_tg_h2, dextents<int32_t, 2>(GS, BN));
          auto prod_lo = op.template get_destination_cooperative_tensor<decltype(a), decltype(blo), float>();
          auto prod_hi = op.template get_destination_cooperative_tensor<decltype(a), decltype(bhi), float>();
          op.run(a, blo, prod_lo);
          op.run(a, bhi, prod_hi);
          const uint elems = prod_lo.get_capacity();
          for (uint i = 0u; i < elems; ++i) {
            if (prod_lo.is_valid_element(i)) {
              const auto coord = prod_lo.get_multidimensional_index(i);
              const uint col_local = uint(coord[0]);
              const uint row = rb_r + uint(coord[1]);
              const vec<bfloat, 2> pair = as_type<vec<bfloat, 2>>(sb_g[col_local]);
              const float dot = fma(4.0f, prod_hi[i], prod_lo[i]);
              const float xsum = (p.rows == 1u)
                                     ? ((row == 0u) ? inline_xsum0 : 0.0f)
                                     : (row < p.mp ? xs[ulong(g) * p.mp + row] : 0.0f);
              acc[r][i] = fma(float(pair[0]), dot, fma(float(pair[1]), xsum, acc[r][i]));
            }
          }
        } else {
          tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> b8(
              (device uchar *)(codes + idx * (ulong(BN) * 64ul)),
              dextents<int32_t, 2>(GS, BN));
          auto prod8 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b8), float>();
          op.run(a, b8, prod8);
          const uint elems = prod8.get_capacity();
          for (uint i = 0u; i < elems; ++i) {
            if (prod8.is_valid_element(i)) {
              const auto coord = prod8.get_multidimensional_index(i);
              const uint col_local = uint(coord[0]);
              const uint row = rb_r + uint(coord[1]);
              const vec<bfloat, 2> pair = as_type<vec<bfloat, 2>>(sb_g[col_local]);
              const float xsum = (p.rows == 1u)
                                     ? ((row == 0u) ? inline_xsum0 : 0.0f)
                                     : (row < p.mp ? xs[ulong(g) * p.mp + row] : 0.0f);
              acc[r][i] = fma(float(pair[0]), prod8[i], fma(float(pair[1]), xsum, acc[r][i]));
            }
          }
        }
      }
      if constexpr (NSG > 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  constexpr uint kPartStride = (SK > 1u ? (SK - 1u) : 1u) * kCap * 32u;
  threadgroup float *my_parts =
      tg_mem.parts + ((NSG > 1u && sg_n < NSG) ? (sg_n * kPartStride) : 0u);

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a0_lay(
      my_tg_a, dextents<int32_t, 2>(GS, BM));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0_lay(
      (device uchar *)codes, dextents<int32_t, 2>(GS, BN));
  auto layout = op.template get_destination_cooperative_tensor<decltype(a0_lay), decltype(b0_lay), float>();
  const uint elems = layout.get_capacity();

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint r = 0u; r < RF; ++r) {
    const uint rb_r = rb + r * BM;
    if (rb_r >= p.rows) {
      break;
    }
    if constexpr (SK > 1u) {
      if (r > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (sg_k > 0u && col_active) {
        for (uint i = 0u; i < kCap; ++i) {
          my_parts[((sg_k - 1u) * kCap + i) * 32u + lane] = acc[r][i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_k == 0u && col_active) {
        for (uint s = 1u; s < SK; ++s) {
          for (uint i = 0u; i < kCap; ++i) {
            acc[r][i] += my_parts[((s - 1u) * kCap + i) * 32u + lane];
          }
        }
      }
    }
    if (sg_k == 0u && col_active) {
      for (uint i = 0u; i < elems; ++i) {
        if (layout.is_valid_element(i)) {
          const auto coord = layout.get_multidimensional_index(i);
          const uint col = n0 + uint(coord[0]);
          const uint row = rb_r + uint(coord[1]);
          if (row < p.rows && col < p.n) {
            y[ulong(row) * p.n + col] = bfloat(acc[r][i]);
          }
        }
      }
    }
  }
}

template <uint SK, uint Mode, uint RF = 1u>
inline void affine_nax_swiglu_n16_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const uint *u_sb,
    device const float *xs,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup AffineSwigluN16TgStorage<SK, Mode> &tg_mem,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(sizeof(AffineSwigluN16TgStorage<SK, Mode>) <= kApple10MaxPrefillTgSramBytes,
                "AffineSwigluN16TgStorage exceeds 16.0 KiB");
  constexpr uint BM = 8u;
  constexpr uint BN = 16u;
  constexpr uint GS = 64u;
  constexpr uint kCap = (16u * BN) / 32u;
  const uint rb = tg.y * (BM * RF);
  const uint n0 = tg.x * BN;
  if (rb >= p.rows || n0 >= p.n) {
    return;
  }

  const uint groups = p.k / GS;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  float acc_g[RF][kCap];
  float acc_u[RF][kCap];
  for (uint r = 0u; r < RF; ++r) {
    for (uint i = 0u; i < kCap; ++i) {
      acc_g[r][i] = 0.0f;
      acc_u[r][i] = 0.0f;
    }
  }

  const ulong tile_base = ulong(tg.x) * groups;
  threadgroup bfloat *my_tg_a = tg_mem.kloop.tg_a + sg * (BM * GS);
  threadgroup uchar *my_tg_gh2 =
      (Mode == 2u) ? (tg_mem.kloop.h2_ptr() + sg * (2u * BN * 16u)) : nullptr;
  threadgroup uchar *my_tg_uh2 =
      (Mode == 2u) ? (my_tg_gh2 + BN * 16u) : nullptr;

  for (uint g = g0; g < g1; ++g) {
    const ulong idx = tile_base + g;
    device const uint *gsb_g =
        (p.padded_n == 0u) ? (g_sb + idx * BN) : (g_sb + ulong(g) * p.padded_n + n0);
    device const uint *usb_g =
        (p.padded_n == 0u) ? (u_sb + idx * BN) : (u_sb + ulong(g) * p.padded_n + n0);
    float inline_xsum0 = 0.0f;
    if (p.rows == 1u) {
      device const bfloat2 *xv0 =
          reinterpret_cast<device const bfloat2 *>(x + ulong(g) * 64ul);
      const float2 pair0 = float2(xv0[lane]);
      inline_xsum0 = simd_sum(pair0.x + pair0.y);
    }

    if constexpr (Mode == 2u) {
      device const uchar *gsh1 = g_high + idx * (ulong(BN) * 8ul);
      device const uchar *ush1 = u_high + idx * (ulong(BN) * 8ul);
      for (uint j = lane; j < BN * 8u; j += 32u) {
        const uint gb = uint(gsh1[j]);
        const uint ub = uint(ush1[j]);
        my_tg_gh2[j * 2u] = expand_4x1bit_to_4x2bit(gb & 0x0fu);
        my_tg_gh2[j * 2u + 1u] = expand_4x1bit_to_4x2bit(gb >> 4u);
        my_tg_uh2[j * 2u] = expand_4x1bit_to_4x2bit(ub & 0x0fu);
        my_tg_uh2[j * 2u + 1u] = expand_4x1bit_to_4x2bit(ub >> 4u);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < RF; ++r) {
      const uint rb_r = rb + r * BM;
      if (rb_r >= p.rows) {
        break;
      }
      affine_stage_x_pi64_sg<BM>(x, my_tg_a, rb_r, g, p.k, p.rows, lane);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a(
          my_tg_a, dextents<int32_t, 2>(GS, BM));

      if constexpr (Mode == 0u) {
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bg(
            (device uchar *)(g_codes + idx * (ulong(BN) * 32ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bu(
            (device uchar *)(u_codes + idx * (ulong(BN) * 32ul)),
            dextents<int32_t, 2>(GS, BN));
        auto pg = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg), float>();
        auto pu = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu), float>();
        op.run(a, bg, pg);
        op.run(a, bu, pu);
        const uint elems = pg.get_capacity();
        for (uint i = 0u; i < elems; ++i) {
          if (pg.is_valid_element(i)) {
            const auto coord = pg.get_multidimensional_index(i);
            const uint col_local = uint(coord[0]);
            const uint row = rb_r + uint(coord[1]);
            const vec<bfloat, 2> gp = as_type<vec<bfloat, 2>>(gsb_g[col_local]);
            const vec<bfloat, 2> up = as_type<vec<bfloat, 2>>(usb_g[col_local]);
            const float xsum = (p.rows == 1u)
                                   ? ((row == 0u) ? inline_xsum0 : 0.0f)
                                   : (row < p.mp ? xs[ulong(g) * p.mp + row] : 0.0f);
            acc_g[r][i] = fma(float(gp[0]), pg[i], fma(float(gp[1]), xsum, acc_g[r][i]));
            acc_u[r][i] = fma(float(up[0]), pu[i], fma(float(up[1]), xsum, acc_u[r][i]));
          }
        }
      } else if constexpr (Mode == 1u) {
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bg4(
            (device uchar *)(g_codes + idx * (ulong(BN) * 32ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bg2(
            (device uchar *)(g_high + idx * (ulong(BN) * 16ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bu4(
            (device uchar *)(u_codes + idx * (ulong(BN) * 32ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bu2(
            (device uchar *)(u_high + idx * (ulong(BN) * 16ul)),
            dextents<int32_t, 2>(GS, BN));
        auto pg4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg4), float>();
        auto pg2 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg2), float>();
        auto pu4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu4), float>();
        auto pu2 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu2), float>();
        op.run(a, bg4, pg4);
        op.run(a, bg2, pg2);
        op.run(a, bu4, pu4);
        op.run(a, bu2, pu2);
        const uint elems = pg4.get_capacity();
        for (uint i = 0u; i < elems; ++i) {
          if (pg4.is_valid_element(i)) {
            const auto coord = pg4.get_multidimensional_index(i);
            const uint col_local = uint(coord[0]);
            const uint row = rb_r + uint(coord[1]);
            const vec<bfloat, 2> gp = as_type<vec<bfloat, 2>>(gsb_g[col_local]);
            const vec<bfloat, 2> up = as_type<vec<bfloat, 2>>(usb_g[col_local]);
            const float xsum = (p.rows == 1u)
                                   ? ((row == 0u) ? inline_xsum0 : 0.0f)
                                   : (row < p.mp ? xs[ulong(g) * p.mp + row] : 0.0f);
            const float dg = fma(16.0f, pg2[i], pg4[i]);
            const float du = fma(16.0f, pu2[i], pu4[i]);
            acc_g[r][i] = fma(float(gp[0]), dg, fma(float(gp[1]), xsum, acc_g[r][i]));
            acc_u[r][i] = fma(float(up[0]), du, fma(float(up[1]), xsum, acc_u[r][i]));
          }
        }
      } else if constexpr (Mode == 2u) {
        tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bglo(
            (device uchar *)(g_codes + idx * (ulong(BN) * 16ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<threadgroup uint2b_format, dextents<int32_t, 2>, tensor_inline> bghi(
            my_tg_gh2, dextents<int32_t, 2>(GS, BN));
        tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bulo(
            (device uchar *)(u_codes + idx * (ulong(BN) * 16ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<threadgroup uint2b_format, dextents<int32_t, 2>, tensor_inline> buhi(
            my_tg_uh2, dextents<int32_t, 2>(GS, BN));
        auto pglo = op.template get_destination_cooperative_tensor<decltype(a), decltype(bglo), float>();
        auto pghi = op.template get_destination_cooperative_tensor<decltype(a), decltype(bghi), float>();
        auto pulo = op.template get_destination_cooperative_tensor<decltype(a), decltype(bulo), float>();
        auto puhi = op.template get_destination_cooperative_tensor<decltype(a), decltype(buhi), float>();
        op.run(a, bglo, pglo);
        op.run(a, bghi, pghi);
        op.run(a, bulo, pulo);
        op.run(a, buhi, puhi);
        const uint elems = pglo.get_capacity();
        for (uint i = 0u; i < elems; ++i) {
          if (pglo.is_valid_element(i)) {
            const auto coord = pglo.get_multidimensional_index(i);
            const uint col_local = uint(coord[0]);
            const uint row = rb_r + uint(coord[1]);
            const vec<bfloat, 2> gp = as_type<vec<bfloat, 2>>(gsb_g[col_local]);
            const vec<bfloat, 2> up = as_type<vec<bfloat, 2>>(usb_g[col_local]);
            const float xsum = (p.rows == 1u)
                                   ? ((row == 0u) ? inline_xsum0 : 0.0f)
                                   : (row < p.mp ? xs[ulong(g) * p.mp + row] : 0.0f);
            const float dg = fma(4.0f, pghi[i], pglo[i]);
            const float du = fma(4.0f, puhi[i], pulo[i]);
            acc_g[r][i] = fma(float(gp[0]), dg, fma(float(gp[1]), xsum, acc_g[r][i]));
            acc_u[r][i] = fma(float(up[0]), du, fma(float(up[1]), xsum, acc_u[r][i]));
          }
        }
      } else {
        tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> bg8(
            (device uchar *)(g_codes + idx * (ulong(BN) * 64ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> bu8(
            (device uchar *)(u_codes + idx * (ulong(BN) * 64ul)),
            dextents<int32_t, 2>(GS, BN));
        auto pg8 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg8), float>();
        auto pu8 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu8), float>();
        op.run(a, bg8, pg8);
        op.run(a, bu8, pu8);
        const uint elems = pg8.get_capacity();
        for (uint i = 0u; i < elems; ++i) {
          if (pg8.is_valid_element(i)) {
            const auto coord = pg8.get_multidimensional_index(i);
            const uint col_local = uint(coord[0]);
            const uint row = rb_r + uint(coord[1]);
            const vec<bfloat, 2> gp = as_type<vec<bfloat, 2>>(gsb_g[col_local]);
            const vec<bfloat, 2> up = as_type<vec<bfloat, 2>>(usb_g[col_local]);
            const float xsum = (p.rows == 1u)
                                   ? ((row == 0u) ? inline_xsum0 : 0.0f)
                                   : (row < p.mp ? xs[ulong(g) * p.mp + row] : 0.0f);
            acc_g[r][i] = fma(float(gp[0]), pg8[i], fma(float(gp[1]), xsum, acc_g[r][i]));
            acc_u[r][i] = fma(float(up[0]), pu8[i], fma(float(up[1]), xsum, acc_u[r][i]));
          }
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a0_lay(
      my_tg_a, dextents<int32_t, 2>(GS, BM));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0_lay(
      (device uchar *)g_codes, dextents<int32_t, 2>(GS, BN));
  auto layout = op.template get_destination_cooperative_tensor<decltype(a0_lay), decltype(b0_lay), float>();
  const uint elems = layout.get_capacity();

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint r = 0u; r < RF; ++r) {
    const uint rb_r = rb + r * BM;
    if (rb_r >= p.rows) {
      break;
    }
    if constexpr (SK > 1u) {
      if (r > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (sg > 0u) {
        for (uint i = 0u; i < kCap; ++i) {
          tg_mem.parts[((sg - 1u) * (2u * kCap) + i) * 32u + lane] = acc_g[r][i];
          tg_mem.parts[((sg - 1u) * (2u * kCap) + kCap + i) * 32u + lane] = acc_u[r][i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          for (uint i = 0u; i < kCap; ++i) {
            acc_g[r][i] += tg_mem.parts[((s - 1u) * (2u * kCap) + i) * 32u + lane];
            acc_u[r][i] += tg_mem.parts[((s - 1u) * (2u * kCap) + kCap + i) * 32u + lane];
          }
        }
      }
    }
    if (sg == 0u) {
      for (uint i = 0u; i < elems; ++i) {
        if (layout.is_valid_element(i)) {
          const auto coord = layout.get_multidimensional_index(i);
          const uint col = n0 + uint(coord[0]);
          const uint row = rb_r + uint(coord[1]);
          if (row < p.rows && col < p.n) {
            const float gv = float(bfloat(acc_g[r][i]));
            const float uv = float(bfloat(acc_u[r][i]));
            y[ulong(row) * p.n + col] = bfloat(nax_silu_f32(gv) * uv);
          }
        }
      }
    }
  }
}

// Kernel entry-point wrappers (5-arg signature for q4/q8, 6-arg signature for q3/q56)
#define OMLX_M5_AFFINE_NO_HIGH_KERNEL(NAME, BN, SK, MODE, RF, NSG)             \
  [[max_total_threads_per_threadgroup((NSG) * (SK) * 32u)]]                    \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uint *sb [[buffer(2)]],                                     \
      device const float *xs [[buffer(3)]],                                    \
      device bfloat *y [[buffer(4)]],                                          \
      constant AffineNaxParams &p [[buffer(5)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup AffineLinearN16TgStorage<BN, SK, MODE, NSG> tg_mem;            \
    affine_nax_linear_impl<BN, SK, MODE, RF, NSG>(                             \
        x, codes, nullptr, sb, xs, y, p, tg_mem, lane, sg, tg);                \
  }

#define OMLX_M5_AFFINE_Q56_KERNEL(NAME, BN, SK, RF, NSG)                       \
  [[max_total_threads_per_threadgroup((NSG) * (SK) * 32u)]]                    \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uchar *high2 [[buffer(2)]],                                 \
      device const uint *sb [[buffer(3)]],                                     \
      device const float *xs [[buffer(4)]],                                    \
      device bfloat *y [[buffer(5)]],                                          \
      constant AffineNaxParams &p [[buffer(6)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup AffineLinearN16TgStorage<BN, SK, 1u, NSG> tg_mem;              \
    affine_nax_linear_impl<BN, SK, 1u, RF, NSG>(                               \
        x, codes, high2, sb, xs, y, p, tg_mem, lane, sg, tg);                  \
  }

#define OMLX_M5_AFFINE_Q3_KERNEL(NAME, BN, SK, RF, NSG)                        \
  [[max_total_threads_per_threadgroup((NSG) * (SK) * 32u)]]                    \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uchar *high1 [[buffer(2)]],                                 \
      device const uint *sb [[buffer(3)]],                                     \
      device const float *xs [[buffer(4)]],                                    \
      device bfloat *y [[buffer(5)]],                                          \
      constant AffineNaxParams &p [[buffer(6)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup AffineLinearN16TgStorage<BN, SK, 2u, NSG> tg_mem;              \
    affine_nax_linear_impl<BN, SK, 2u, RF, NSG>(                               \
        x, codes, high1, sb, xs, y, p, tg_mem, lane, sg, tg);                  \
  }

#define OMLX_M5_AFFINE_SWIGLU_NO_HIGH_KERNEL(NAME, SK, MODE, RF)               \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                            \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uint *g_sb [[buffer(2)]],                                   \
      device const uchar *u_codes [[buffer(3)]],                               \
      device const uint *u_sb [[buffer(4)]],                                   \
      device const float *xs [[buffer(5)]],                                    \
      device bfloat *y [[buffer(6)]],                                          \
      constant AffineNaxParams &p [[buffer(7)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup AffineSwigluN16TgStorage<SK, MODE> tg_mem;                     \
    affine_nax_swiglu_n16_impl<SK, MODE, RF>(                                  \
        x, g_codes, nullptr, g_sb, u_codes, nullptr, u_sb, xs, y, p, tg_mem,   \
        lane, sg, tg);                                                         \
  }

#define OMLX_M5_AFFINE_SWIGLU_Q56_KERNEL(NAME, SK, RF)                         \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                            \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uchar *g_high [[buffer(2)]],                                \
      device const uint *g_sb [[buffer(3)]],                                   \
      device const uchar *u_codes [[buffer(4)]],                               \
      device const uchar *u_high [[buffer(5)]],                                \
      device const uint *u_sb [[buffer(6)]],                                   \
      device const float *xs [[buffer(7)]],                                    \
      device bfloat *y [[buffer(8)]],                                          \
      constant AffineNaxParams &p [[buffer(9)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup AffineSwigluN16TgStorage<SK, 1u> tg_mem;                       \
    affine_nax_swiglu_n16_impl<SK, 1u, RF>(                                    \
        x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, xs, y, p, tg_mem,     \
        lane, sg, tg);                                                         \
  }

#define OMLX_M5_AFFINE_SWIGLU_Q3_KERNEL(NAME, SK, RF)                          \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                            \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uchar *g_high [[buffer(2)]],                                \
      device const uint *g_sb [[buffer(3)]],                                   \
      device const uchar *u_codes [[buffer(4)]],                               \
      device const uchar *u_high [[buffer(5)]],                                \
      device const uint *u_sb [[buffer(6)]],                                   \
      device const float *xs [[buffer(7)]],                                    \
      device bfloat *y [[buffer(8)]],                                          \
      constant AffineNaxParams &p [[buffer(9)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup AffineSwigluN16TgStorage<SK, 2u> tg_mem;                       \
    affine_nax_swiglu_n16_impl<SK, 2u, RF>(                                    \
        x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, xs, y, p, tg_mem,     \
        lane, sg, tg);                                                         \
  }

#define OMLX_M5_AFFINE_NAX_N16_BASE(SK)                                        \
  OMLX_M5_AFFINE_NO_HIGH_KERNEL(omlx_m5_affine_nax_q4_n16_sk##SK, 16u, SK, 0u, 1u, 1u) \
  OMLX_M5_AFFINE_NO_HIGH_KERNEL(omlx_m5_affine_nax_q4_n16_sk##SK##_rf1_nsg2, 16u, SK, 0u, 1u, 2u) \
  OMLX_M5_AFFINE_Q56_KERNEL(omlx_m5_affine_nax_q56_n16_sk##SK, 16u, SK, 1u, 1u) \
  OMLX_M5_AFFINE_Q56_KERNEL(omlx_m5_affine_nax_q56_n16_sk##SK##_rf1_nsg2, 16u, SK, 1u, 2u) \
  OMLX_M5_AFFINE_Q3_KERNEL(omlx_m5_affine_nax_q3_n16_sk##SK, 16u, SK, 1u, 1u)  \
  OMLX_M5_AFFINE_Q3_KERNEL(omlx_m5_affine_nax_q3_n16_sk##SK##_rf1_nsg2, 16u, SK, 1u, 2u) \
  OMLX_M5_AFFINE_NO_HIGH_KERNEL(omlx_m5_affine_nax_q8_n16_sk##SK, 16u, SK, 3u, 1u, 1u) \
  OMLX_M5_AFFINE_NO_HIGH_KERNEL(omlx_m5_affine_nax_q8_n16_sk##SK##_rf1_nsg2, 16u, SK, 3u, 1u, 2u) \
  OMLX_M5_AFFINE_SWIGLU_NO_HIGH_KERNEL(omlx_m5_affine_nax_q4_swiglu_n16_sk##SK, SK, 0u, 1u) \
  OMLX_M5_AFFINE_SWIGLU_Q56_KERNEL(omlx_m5_affine_nax_q56_swiglu_n16_sk##SK, SK, 1u) \
  OMLX_M5_AFFINE_SWIGLU_Q3_KERNEL(omlx_m5_affine_nax_q3_swiglu_n16_sk##SK, SK, 1u) \
  OMLX_M5_AFFINE_SWIGLU_NO_HIGH_KERNEL(omlx_m5_affine_nax_q8_swiglu_n16_sk##SK, SK, 3u, 1u)

#define OMLX_M5_AFFINE_NAX_N16_RF(SK, RF)                                      \
  OMLX_M5_AFFINE_NO_HIGH_KERNEL(omlx_m5_affine_nax_q4_n16_sk##SK##_rf##RF##_nsg1, 16u, SK, 0u, RF, 1u) \
  OMLX_M5_AFFINE_NO_HIGH_KERNEL(omlx_m5_affine_nax_q4_n16_sk##SK##_rf##RF##_nsg2, 16u, SK, 0u, RF, 2u) \
  OMLX_M5_AFFINE_Q56_KERNEL(omlx_m5_affine_nax_q56_n16_sk##SK##_rf##RF##_nsg1, 16u, SK, RF, 1u) \
  OMLX_M5_AFFINE_Q56_KERNEL(omlx_m5_affine_nax_q56_n16_sk##SK##_rf##RF##_nsg2, 16u, SK, RF, 2u) \
  OMLX_M5_AFFINE_Q3_KERNEL(omlx_m5_affine_nax_q3_n16_sk##SK##_rf##RF##_nsg1, 16u, SK, RF, 1u) \
  OMLX_M5_AFFINE_Q3_KERNEL(omlx_m5_affine_nax_q3_n16_sk##SK##_rf##RF##_nsg2, 16u, SK, RF, 2u) \
  OMLX_M5_AFFINE_NO_HIGH_KERNEL(omlx_m5_affine_nax_q8_n16_sk##SK##_rf##RF##_nsg1, 16u, SK, 3u, RF, 1u) \
  OMLX_M5_AFFINE_NO_HIGH_KERNEL(omlx_m5_affine_nax_q8_n16_sk##SK##_rf##RF##_nsg2, 16u, SK, 3u, RF, 2u) \
  OMLX_M5_AFFINE_SWIGLU_NO_HIGH_KERNEL(omlx_m5_affine_nax_q4_swiglu_n16_sk##SK##_rf##RF, SK, 0u, RF) \
  OMLX_M5_AFFINE_SWIGLU_Q56_KERNEL(omlx_m5_affine_nax_q56_swiglu_n16_sk##SK##_rf##RF, SK, RF) \
  OMLX_M5_AFFINE_SWIGLU_Q3_KERNEL(omlx_m5_affine_nax_q3_swiglu_n16_sk##SK##_rf##RF, SK, RF) \
  OMLX_M5_AFFINE_SWIGLU_NO_HIGH_KERNEL(omlx_m5_affine_nax_q8_swiglu_n16_sk##SK##_rf##RF, SK, 3u, RF)

#define OMLX_M5_AFFINE_NAX_N16_ALL(SK)                                         \
  OMLX_M5_AFFINE_NAX_N16_BASE(SK)                                              \
  OMLX_M5_AFFINE_NAX_N16_RF(SK, 2)                                             \
  OMLX_M5_AFFINE_NAX_N16_RF(SK, 3)                                             \
  OMLX_M5_AFFINE_NAX_N16_RF(SK, 4)                                             \
  OMLX_M5_AFFINE_NAX_N16_RF(SK, 6)                                             \
  OMLX_M5_AFFINE_NAX_N16_RF(SK, 8)

#define OMLX_M5_AFFINE_NAX_N32_BASE(SK)                                        \
  OMLX_M5_AFFINE_NO_HIGH_KERNEL(omlx_m5_affine_nax_q4_n32_sk##SK, 32u, SK, 0u, 1u, 1u) \
  OMLX_M5_AFFINE_Q56_KERNEL(omlx_m5_affine_nax_q56_n32_sk##SK, 32u, SK, 1u, 1u) \
  OMLX_M5_AFFINE_Q3_KERNEL(omlx_m5_affine_nax_q3_n32_sk##SK, 32u, SK, 1u, 1u)  \
  OMLX_M5_AFFINE_NO_HIGH_KERNEL(omlx_m5_affine_nax_q8_n32_sk##SK, 32u, SK, 3u, 1u, 1u)

#define OMLX_M5_AFFINE_NAX_N32_RF(SK, RF)                                      \
  OMLX_M5_AFFINE_NO_HIGH_KERNEL(omlx_m5_affine_nax_q4_n32_sk##SK##_rf##RF, 32u, SK, 0u, RF, 1u) \
  OMLX_M5_AFFINE_Q56_KERNEL(omlx_m5_affine_nax_q56_n32_sk##SK##_rf##RF, 32u, SK, RF, 1u) \
  OMLX_M5_AFFINE_Q3_KERNEL(omlx_m5_affine_nax_q3_n32_sk##SK##_rf##RF, 32u, SK, RF, 1u) \
  OMLX_M5_AFFINE_NO_HIGH_KERNEL(omlx_m5_affine_nax_q8_n32_sk##SK##_rf##RF, 32u, SK, 3u, RF, 1u)

#define OMLX_M5_AFFINE_NAX_N32_ALL(SK)                                         \
  OMLX_M5_AFFINE_NAX_N32_BASE(SK)                                              \
  OMLX_M5_AFFINE_NAX_N32_RF(SK, 2)                                             \
  OMLX_M5_AFFINE_NAX_N32_RF(SK, 3)                                             \
  OMLX_M5_AFFINE_NAX_N32_RF(SK, 4)                                             \
  OMLX_M5_AFFINE_NAX_N32_RF(SK, 6)                                             \
  OMLX_M5_AFFINE_NAX_N32_RF(SK, 8)

OMLX_M5_AFFINE_NAX_N16_ALL(1)
OMLX_M5_AFFINE_NAX_N16_ALL(2)
OMLX_M5_AFFINE_NAX_N16_ALL(4)
OMLX_M5_AFFINE_NAX_N16_ALL(8)
OMLX_M5_AFFINE_NAX_N32_ALL(1)
OMLX_M5_AFFINE_NAX_N32_ALL(2)
OMLX_M5_AFFINE_NAX_N32_ALL(4)
OMLX_M5_AFFINE_NAX_N32_ALL(8)

// ============================================================================
// v0.8.0-m5rt.14 0-ULP Hardware NAX BM=16 & BM=32, BN=16/32, SK=1..8
// Proven on M5 Ultra cold-DRAM micro-probe: 1.62x at M=16 (BM=16 SK=8),
// 1.65x at M=32 (BM=32 SK=8), strict 0-ULP bit-identical to BM=8 SK=8!
// ============================================================================

template <uint BM, uint BN, uint SK, uint Mode>
struct AffineLinearBmTgStorage {
  enum : uint {
    kH2Bytes = (Mode == 2u) ? (SK * BN * 16u) : 0u,
    kAOpBM =
        (SK * BM * 128u + kH2Bytes <= kApple10MaxPrefillTgSramBytes)
            ? BM
            : ((BM >= 16u && SK * 16u * 128u + kH2Bytes <= kApple10MaxPrefillTgSramBytes)
                   ? 16u
                   : 8u),
    kSubCap = (kAOpBM * BN) / 32u,
  };
  union {
    AffineKLoopBuf<SK * kAOpBM * 64u, kH2Bytes> kloop;
    alignas(16) float parts[(SK > 1u ? SK - 1u : 1u) * kSubCap * 32u];
  };
};

template <uint BM, uint SK, uint Mode>
struct AffineSwigluBmTgStorage {
  enum : uint {
    kH2Bytes = (Mode == 2u) ? (SK * 2u * 16u * 16u) : 0u,
    kAOpBM =
        (SK * BM * 128u + kH2Bytes <= kApple10MaxPrefillTgSramBytes)
            ? BM
            : ((BM >= 16u && SK * 16u * 128u + kH2Bytes <= kApple10MaxPrefillTgSramBytes)
                   ? 16u
                   : 8u),
    kSubCap = (kAOpBM * 16u) / 32u,
  };
  union {
    AffineKLoopBuf<SK * kAOpBM * 64u, kH2Bytes> kloop;
    alignas(16) float parts[(SK > 1u ? SK - 1u : 1u) * 2u * kSubCap * 32u];
  };
};

template <uint BM, uint BN, uint SK, uint Mode>
inline void affine_nax_linear_bm_impl_core(
    device const bfloat *x,
    device const uchar *codes,
    device const uchar *high_plane,
    device const uint *sb,
    device const float *xs,
    device bfloat *y,
    uint k,
    uint mp,
    uint rows,
    uint sb_stride_n,
    uint out_n,
    uint src_tile,
    uint out_n0,
    threadgroup AffineLinearBmTgStorage<BM, BN, SK, Mode> &tg_mem,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(sizeof(AffineLinearBmTgStorage<BM, BN, SK, Mode>) <= kApple10MaxPrefillTgSramBytes,
                "AffineLinearBmTgStorage exceeds 16.0 KiB");
  constexpr uint GS = 64u;
  constexpr uint kAOpBM = AffineLinearBmTgStorage<BM, BN, SK, Mode>::kAOpBM;
  constexpr uint kASub = BM / kAOpBM;
  constexpr uint kSubCap = (kAOpBM * BN) / 32u;
  const uint rb = tg.y * BM;
  const uint src_n0 = src_tile * BN;
  if (rb >= rows || out_n0 >= out_n) {
    return;
  }

  const uint groups = k / GS;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  constexpr auto desc = matmul2d_descriptor(
      kAOpBM, BN, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  float acc[kASub][kSubCap];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < kASub; ++r) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < kSubCap; ++i) {
      acc[r][i] = 0.0f;
    }
  }

  const ulong tile_base = ulong(src_tile) * groups;
  threadgroup bfloat *my_tg_a = tg_mem.kloop.tg_a + sg * (kAOpBM * GS);
  threadgroup uchar *my_tg_h2 =
      (Mode == 2u) ? (tg_mem.kloop.h2_ptr() + sg * (BN * 16u)) : nullptr;

  for (uint g = g0; g < g1; ++g) {
    const ulong idx = tile_base + g;
    device const uint *sb_g =
        (sb_stride_n == 0u) ? (sb + idx * BN) : (sb + ulong(g) * sb_stride_n + src_n0);
    if constexpr (Mode == 2u) {
      device const uchar *sh1 = high_plane + idx * (ulong(BN) * 8ul);
      for (uint j = lane; j < BN * 8u; j += 32u) {
        const uint b = uint(sh1[j]);
        my_tg_h2[j * 2u] = expand_4x1bit_to_4x2bit(b & 0x0fu);
        my_tg_h2[j * 2u + 1u] = expand_4x1bit_to_4x2bit(b >> 4u);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < kASub; ++r) {
      const uint rb_r = rb + r * kAOpBM;
      if (rb_r >= rows) {
        break;
      }
      affine_stage_x_pi64_sg<kAOpBM>(x, my_tg_a, rb_r, g, k, rows, lane);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a(
          my_tg_a, dextents<int32_t, 2>(GS, kAOpBM));

      if constexpr (Mode == 0u) {
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b4(
            (device uchar *)(codes + idx * (ulong(BN) * 32ul)),
            dextents<int32_t, 2>(GS, BN));
        auto prod4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b4), float>();
        op.run(a, b4, prod4);
        const uint elems = prod4.get_capacity();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < elems; ++i) {
          if (prod4.is_valid_element(i)) {
            const auto coord = prod4.get_multidimensional_index(i);
            const uint col_local = uint(coord[0]);
            const uint row = rb_r + uint(coord[1]);
            const vec<bfloat, 2> pair = as_type<vec<bfloat, 2>>(sb_g[col_local]);
            const float xsum = (row < mp) ? xs[ulong(g) * mp + row] : 0.0f;
            acc[r][i] = fma(float(pair[0]), prod4[i], fma(float(pair[1]), xsum, acc[r][i]));
          }
        }
      } else if constexpr (Mode == 1u) {
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b4(
            (device uchar *)(codes + idx * (ulong(BN) * 32ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> b2(
            (device uchar *)(high_plane + idx * (ulong(BN) * 16ul)),
            dextents<int32_t, 2>(GS, BN));
        auto prod4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b4), float>();
        auto prod2 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b2), float>();
        op.run(a, b4, prod4);
        op.run(a, b2, prod2);
        const uint elems = prod4.get_capacity();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < elems; ++i) {
          if (prod4.is_valid_element(i)) {
            const auto coord = prod4.get_multidimensional_index(i);
            const uint col_local = uint(coord[0]);
            const uint row = rb_r + uint(coord[1]);
            const vec<bfloat, 2> pair = as_type<vec<bfloat, 2>>(sb_g[col_local]);
            const float dot = fma(16.0f, prod2[i], prod4[i]);
            const float xsum = (row < mp) ? xs[ulong(g) * mp + row] : 0.0f;
            acc[r][i] = fma(float(pair[0]), dot, fma(float(pair[1]), xsum, acc[r][i]));
          }
        }
      } else if constexpr (Mode == 2u) {
        tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> blo(
            (device uchar *)(codes + idx * (ulong(BN) * 16ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<threadgroup uint2b_format, dextents<int32_t, 2>, tensor_inline> bhi(
            my_tg_h2, dextents<int32_t, 2>(GS, BN));
        auto prod_lo = op.template get_destination_cooperative_tensor<decltype(a), decltype(blo), float>();
        auto prod_hi = op.template get_destination_cooperative_tensor<decltype(a), decltype(bhi), float>();
        op.run(a, blo, prod_lo);
        op.run(a, bhi, prod_hi);
        const uint elems = prod_lo.get_capacity();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < elems; ++i) {
          if (prod_lo.is_valid_element(i)) {
            const auto coord = prod_lo.get_multidimensional_index(i);
            const uint col_local = uint(coord[0]);
            const uint row = rb_r + uint(coord[1]);
            const vec<bfloat, 2> pair = as_type<vec<bfloat, 2>>(sb_g[col_local]);
            const float dot = fma(4.0f, prod_hi[i], prod_lo[i]);
            const float xsum = (row < mp) ? xs[ulong(g) * mp + row] : 0.0f;
            acc[r][i] = fma(float(pair[0]), dot, fma(float(pair[1]), xsum, acc[r][i]));
          }
        }
      } else {
        tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> b8(
            (device uchar *)(codes + idx * (ulong(BN) * 64ul)),
            dextents<int32_t, 2>(GS, BN));
        auto prod8 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b8), float>();
        op.run(a, b8, prod8);
        const uint elems = prod8.get_capacity();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < elems; ++i) {
          if (prod8.is_valid_element(i)) {
            const auto coord = prod8.get_multidimensional_index(i);
            const uint col_local = uint(coord[0]);
            const uint row = rb_r + uint(coord[1]);
            const vec<bfloat, 2> pair = as_type<vec<bfloat, 2>>(sb_g[col_local]);
            const float xsum = (row < mp) ? xs[ulong(g) * mp + row] : 0.0f;
            acc[r][i] = fma(float(pair[0]), prod8[i], fma(float(pair[1]), xsum, acc[r][i]));
          }
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a0_lay(
      my_tg_a, dextents<int32_t, 2>(GS, kAOpBM));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0_lay(
      (device uchar *)codes, dextents<int32_t, 2>(GS, BN));
  auto layout = op.template get_destination_cooperative_tensor<decltype(a0_lay), decltype(b0_lay), float>();
  const uint elems = layout.get_capacity();

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint r = 0u; r < kASub; ++r) {
    const uint rb_r = rb + r * kAOpBM;
    if (rb_r >= rows) {
      break;
    }
    if constexpr (SK > 1u) {
      if (r > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (sg > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < kSubCap; ++i) {
          tg_mem.parts[((sg - 1u) * kSubCap + i) * 32u + lane] = acc[r][i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < kSubCap; ++i) {
            acc[r][i] += tg_mem.parts[((s - 1u) * kSubCap + i) * 32u + lane];
          }
        }
      }
    }
    if (sg == 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < elems; ++i) {
        if (layout.is_valid_element(i)) {
          const auto coord = layout.get_multidimensional_index(i);
          const uint col = out_n0 + uint(coord[0]);
          const uint row = rb_r + uint(coord[1]);
          if (row < rows && col < out_n) {
            y[ulong(row) * out_n + col] = bfloat(acc[r][i]);
          }
        }
      }
    }
  }
}

template <uint BM, uint BN, uint SK, uint Mode>
inline void affine_nax_linear_bm_impl(
    device const bfloat *x,
    device const uchar *codes,
    device const uchar *high_plane,
    device const uint *sb,
    device const float *xs,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup AffineLinearBmTgStorage<BM, BN, SK, Mode> &tg_mem,
    uint lane,
    uint sg,
    uint3 tg) {
  affine_nax_linear_bm_impl_core<BM, BN, SK, Mode>(
      x, codes, high_plane, sb, xs, y, p.k, p.mp, p.rows, p.padded_n, p.n,
      tg.x, tg.x * BN, tg_mem, lane, sg, tg);
}

template <uint BM, uint SK, uint Mode>
inline void affine_nax_swiglu_bm_n16_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const uint *u_sb,
    device const float *xs,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup AffineSwigluBmTgStorage<BM, SK, Mode> &tg_mem,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(sizeof(AffineSwigluBmTgStorage<BM, SK, Mode>) <= kApple10MaxPrefillTgSramBytes,
                "AffineSwigluBmTgStorage exceeds 16.0 KiB");
  constexpr uint BN = 16u;
  constexpr uint GS = 64u;
  constexpr uint kAOpBM = AffineSwigluBmTgStorage<BM, SK, Mode>::kAOpBM;
  constexpr uint kASub = BM / kAOpBM;
  constexpr uint kSubCap = (kAOpBM * BN) / 32u;
  const uint rb = tg.y * BM;
  const uint n0 = tg.x * BN;
  if (rb >= p.rows || n0 >= p.n) {
    return;
  }

  const uint groups = p.k / GS;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  constexpr auto desc = matmul2d_descriptor(
      kAOpBM, BN, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  float acc_g[kASub][kSubCap];
  float acc_u[kASub][kSubCap];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < kASub; ++r) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < kSubCap; ++i) {
      acc_g[r][i] = 0.0f;
      acc_u[r][i] = 0.0f;
    }
  }

  const ulong tile_base = ulong(tg.x) * groups;
  threadgroup bfloat *my_tg_a = tg_mem.kloop.tg_a + sg * (kAOpBM * GS);
  threadgroup uchar *my_tg_gh2 =
      (Mode == 2u) ? (tg_mem.kloop.h2_ptr() + sg * (2u * BN * 16u)) : nullptr;
  threadgroup uchar *my_tg_uh2 =
      (Mode == 2u) ? (my_tg_gh2 + BN * 16u) : nullptr;

  for (uint g = g0; g < g1; ++g) {
    const ulong idx = tile_base + g;
    device const uint *gsb_g =
        (p.padded_n == 0u) ? (g_sb + idx * BN) : (g_sb + ulong(g) * p.padded_n + n0);
    device const uint *usb_g =
        (p.padded_n == 0u) ? (u_sb + idx * BN) : (u_sb + ulong(g) * p.padded_n + n0);
    if constexpr (Mode == 2u) {
      device const uchar *gsh1 = g_high + idx * (ulong(BN) * 8ul);
      device const uchar *ush1 = u_high + idx * (ulong(BN) * 8ul);
      for (uint j = lane; j < BN * 8u; j += 32u) {
        const uint gb = uint(gsh1[j]);
        const uint ub = uint(ush1[j]);
        my_tg_gh2[j * 2u] = expand_4x1bit_to_4x2bit(gb & 0x0fu);
        my_tg_gh2[j * 2u + 1u] = expand_4x1bit_to_4x2bit(gb >> 4u);
        my_tg_uh2[j * 2u] = expand_4x1bit_to_4x2bit(ub & 0x0fu);
        my_tg_uh2[j * 2u + 1u] = expand_4x1bit_to_4x2bit(ub >> 4u);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < kASub; ++r) {
      const uint rb_r = rb + r * kAOpBM;
      if (rb_r >= p.rows) {
        break;
      }
      affine_stage_x_pi64_sg<kAOpBM>(x, my_tg_a, rb_r, g, p.k, p.rows, lane);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a(
          my_tg_a, dextents<int32_t, 2>(GS, kAOpBM));

      if constexpr (Mode == 0u) {
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bg(
            (device uchar *)(g_codes + idx * (ulong(BN) * 32ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bu(
            (device uchar *)(u_codes + idx * (ulong(BN) * 32ul)),
            dextents<int32_t, 2>(GS, BN));
        auto pg = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg), float>();
        auto pu = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu), float>();
        op.run(a, bg, pg);
        op.run(a, bu, pu);
        const uint elems = pg.get_capacity();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < elems; ++i) {
          if (pg.is_valid_element(i)) {
            const auto coord = pg.get_multidimensional_index(i);
            const uint col_local = uint(coord[0]);
            const uint row = rb_r + uint(coord[1]);
            const vec<bfloat, 2> gp = as_type<vec<bfloat, 2>>(gsb_g[col_local]);
            const vec<bfloat, 2> up = as_type<vec<bfloat, 2>>(usb_g[col_local]);
            const float xsum = (row < p.mp) ? xs[ulong(g) * p.mp + row] : 0.0f;
            acc_g[r][i] = fma(float(gp[0]), pg[i], fma(float(gp[1]), xsum, acc_g[r][i]));
            acc_u[r][i] = fma(float(up[0]), pu[i], fma(float(up[1]), xsum, acc_u[r][i]));
          }
        }
      } else if constexpr (Mode == 1u) {
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bg4(
            (device uchar *)(g_codes + idx * (ulong(BN) * 32ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bg2(
            (device uchar *)(g_high + idx * (ulong(BN) * 16ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bu4(
            (device uchar *)(u_codes + idx * (ulong(BN) * 32ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bu2(
            (device uchar *)(u_high + idx * (ulong(BN) * 16ul)),
            dextents<int32_t, 2>(GS, BN));
        auto pg4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg4), float>();
        auto pg2 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg2), float>();
        auto pu4 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu4), float>();
        auto pu2 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu2), float>();
        op.run(a, bg4, pg4);
        op.run(a, bg2, pg2);
        op.run(a, bu4, pu4);
        op.run(a, bu2, pu2);
        const uint elems = pg4.get_capacity();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < elems; ++i) {
          if (pg4.is_valid_element(i)) {
            const auto coord = pg4.get_multidimensional_index(i);
            const uint col_local = uint(coord[0]);
            const uint row = rb_r + uint(coord[1]);
            const vec<bfloat, 2> gp = as_type<vec<bfloat, 2>>(gsb_g[col_local]);
            const vec<bfloat, 2> up = as_type<vec<bfloat, 2>>(usb_g[col_local]);
            const float xsum = (row < p.mp) ? xs[ulong(g) * p.mp + row] : 0.0f;
            const float dg = fma(16.0f, pg2[i], pg4[i]);
            const float du = fma(16.0f, pu2[i], pu4[i]);
            acc_g[r][i] = fma(float(gp[0]), dg, fma(float(gp[1]), xsum, acc_g[r][i]));
            acc_u[r][i] = fma(float(up[0]), du, fma(float(up[1]), xsum, acc_u[r][i]));
          }
        }
      } else if constexpr (Mode == 2u) {
        tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bglo(
            (device uchar *)(g_codes + idx * (ulong(BN) * 16ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<threadgroup uint2b_format, dextents<int32_t, 2>, tensor_inline> bghi(
            my_tg_gh2, dextents<int32_t, 2>(GS, BN));
        tensor<device uint2b_format, dextents<int32_t, 2>, tensor_inline> bulo(
            (device uchar *)(u_codes + idx * (ulong(BN) * 16ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<threadgroup uint2b_format, dextents<int32_t, 2>, tensor_inline> buhi(
            my_tg_uh2, dextents<int32_t, 2>(GS, BN));
        auto pglo = op.template get_destination_cooperative_tensor<decltype(a), decltype(bglo), float>();
        auto pghi = op.template get_destination_cooperative_tensor<decltype(a), decltype(bghi), float>();
        auto pulo = op.template get_destination_cooperative_tensor<decltype(a), decltype(bulo), float>();
        auto puhi = op.template get_destination_cooperative_tensor<decltype(a), decltype(buhi), float>();
        op.run(a, bglo, pglo);
        op.run(a, bghi, pghi);
        op.run(a, bulo, pulo);
        op.run(a, buhi, puhi);
        const uint elems = pglo.get_capacity();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < elems; ++i) {
          if (pglo.is_valid_element(i)) {
            const auto coord = pglo.get_multidimensional_index(i);
            const uint col_local = uint(coord[0]);
            const uint row = rb_r + uint(coord[1]);
            const vec<bfloat, 2> gp = as_type<vec<bfloat, 2>>(gsb_g[col_local]);
            const vec<bfloat, 2> up = as_type<vec<bfloat, 2>>(usb_g[col_local]);
            const float xsum = (row < p.mp) ? xs[ulong(g) * p.mp + row] : 0.0f;
            const float dg = fma(4.0f, pghi[i], pglo[i]);
            const float du = fma(4.0f, puhi[i], pulo[i]);
            acc_g[r][i] = fma(float(gp[0]), dg, fma(float(gp[1]), xsum, acc_g[r][i]));
            acc_u[r][i] = fma(float(up[0]), du, fma(float(up[1]), xsum, acc_u[r][i]));
          }
        }
      } else {
        tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> bg8(
            (device uchar *)(g_codes + idx * (ulong(BN) * 64ul)),
            dextents<int32_t, 2>(GS, BN));
        tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> bu8(
            (device uchar *)(u_codes + idx * (ulong(BN) * 64ul)),
            dextents<int32_t, 2>(GS, BN));
        auto pg8 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bg8), float>();
        auto pu8 = op.template get_destination_cooperative_tensor<decltype(a), decltype(bu8), float>();
        op.run(a, bg8, pg8);
        op.run(a, bu8, pu8);
        const uint elems = pg8.get_capacity();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < elems; ++i) {
          if (pg8.is_valid_element(i)) {
            const auto coord = pg8.get_multidimensional_index(i);
            const uint col_local = uint(coord[0]);
            const uint row = rb_r + uint(coord[1]);
            const vec<bfloat, 2> gp = as_type<vec<bfloat, 2>>(gsb_g[col_local]);
            const vec<bfloat, 2> up = as_type<vec<bfloat, 2>>(usb_g[col_local]);
            const float xsum = (row < p.mp) ? xs[ulong(g) * p.mp + row] : 0.0f;
            acc_g[r][i] = fma(float(gp[0]), pg8[i], fma(float(gp[1]), xsum, acc_g[r][i]));
            acc_u[r][i] = fma(float(up[0]), pu8[i], fma(float(up[1]), xsum, acc_u[r][i]));
          }
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a0_lay(
      my_tg_a, dextents<int32_t, 2>(GS, kAOpBM));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0_lay(
      (device uchar *)g_codes, dextents<int32_t, 2>(GS, BN));
  auto layout = op.template get_destination_cooperative_tensor<decltype(a0_lay), decltype(b0_lay), float>();
  const uint elems = layout.get_capacity();

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint r = 0u; r < kASub; ++r) {
    const uint rb_r = rb + r * kAOpBM;
    if (rb_r >= p.rows) {
      break;
    }
    if constexpr (SK > 1u) {
      if (r > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (sg > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < kSubCap; ++i) {
          tg_mem.parts[((sg - 1u) * (2u * kSubCap) + i) * 32u + lane] = acc_g[r][i];
          tg_mem.parts[((sg - 1u) * (2u * kSubCap) + kSubCap + i) * 32u + lane] = acc_u[r][i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < kSubCap; ++i) {
            acc_g[r][i] += tg_mem.parts[((s - 1u) * (2u * kSubCap) + i) * 32u + lane];
            acc_u[r][i] += tg_mem.parts[((s - 1u) * (2u * kSubCap) + kSubCap + i) * 32u + lane];
          }
        }
      }
    }
    if (sg == 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < elems; ++i) {
        if (layout.is_valid_element(i)) {
          const auto coord = layout.get_multidimensional_index(i);
          const uint col = n0 + uint(coord[0]);
          const uint row = rb_r + uint(coord[1]);
          if (row < p.rows && col < p.n) {
            const float gv = float(bfloat(acc_g[r][i]));
            const float uv = float(bfloat(acc_u[r][i]));
            y[ulong(row) * p.n + col] = bfloat(nax_silu_f32(gv) * uv);
          }
        }
      }
    }
  }
}

#define OMLX_M5_AFFINE_BM_NO_HIGH_KERNEL(NAME, BM, BN, SK, MODE)               \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                            \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uint *sb [[buffer(2)]],                                     \
      device const float *xs [[buffer(3)]],                                    \
      device bfloat *y [[buffer(4)]],                                          \
      constant AffineNaxParams &p [[buffer(5)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup AffineLinearBmTgStorage<BM, BN, SK, MODE> tg_mem;              \
    affine_nax_linear_bm_impl<BM, BN, SK, MODE>(                               \
        x, codes, nullptr, sb, xs, y, p, tg_mem, lane, sg, tg);                \
  }

#define OMLX_M5_AFFINE_BM_Q56_KERNEL(NAME, BM, BN, SK)                         \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                            \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uchar *high2 [[buffer(2)]],                                 \
      device const uint *sb [[buffer(3)]],                                     \
      device const float *xs [[buffer(4)]],                                    \
      device bfloat *y [[buffer(5)]],                                          \
      constant AffineNaxParams &p [[buffer(6)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup AffineLinearBmTgStorage<BM, BN, SK, 1u> tg_mem;                \
    affine_nax_linear_bm_impl<BM, BN, SK, 1u>(                                 \
        x, codes, high2, sb, xs, y, p, tg_mem, lane, sg, tg);                  \
  }

#define OMLX_M5_AFFINE_BM_Q3_KERNEL(NAME, BM, BN, SK)                          \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                            \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uchar *high1 [[buffer(2)]],                                 \
      device const uint *sb [[buffer(3)]],                                     \
      device const float *xs [[buffer(4)]],                                    \
      device bfloat *y [[buffer(5)]],                                          \
      constant AffineNaxParams &p [[buffer(6)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup AffineLinearBmTgStorage<BM, BN, SK, 2u> tg_mem;                \
    affine_nax_linear_bm_impl<BM, BN, SK, 2u>(                                 \
        x, codes, high1, sb, xs, y, p, tg_mem, lane, sg, tg);                  \
  }

#define OMLX_M5_AFFINE_BM_SWIGLU_NO_HIGH_KERNEL(NAME, BM, SK, MODE)            \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                            \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uint *g_sb [[buffer(2)]],                                   \
      device const uchar *u_codes [[buffer(3)]],                               \
      device const uint *u_sb [[buffer(4)]],                                   \
      device const float *xs [[buffer(5)]],                                    \
      device bfloat *y [[buffer(6)]],                                          \
      constant AffineNaxParams &p [[buffer(7)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup AffineSwigluBmTgStorage<BM, SK, MODE> tg_mem;                  \
    affine_nax_swiglu_bm_n16_impl<BM, SK, MODE>(                               \
        x, g_codes, nullptr, g_sb, u_codes, nullptr, u_sb, xs, y, p, tg_mem,   \
        lane, sg, tg);                                                         \
  }

#define OMLX_M5_AFFINE_BM_SWIGLU_Q56_KERNEL(NAME, BM, SK)                      \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                            \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uchar *g_high [[buffer(2)]],                                \
      device const uint *g_sb [[buffer(3)]],                                   \
      device const uchar *u_codes [[buffer(4)]],                               \
      device const uchar *u_high [[buffer(5)]],                                \
      device const uint *u_sb [[buffer(6)]],                                   \
      device const float *xs [[buffer(7)]],                                    \
      device bfloat *y [[buffer(8)]],                                          \
      constant AffineNaxParams &p [[buffer(9)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup AffineSwigluBmTgStorage<BM, SK, 1u> tg_mem;                    \
    affine_nax_swiglu_bm_n16_impl<BM, SK, 1u>(                                 \
        x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, xs, y, p, tg_mem,     \
        lane, sg, tg);                                                         \
  }

#define OMLX_M5_AFFINE_BM_SWIGLU_Q3_KERNEL(NAME, BM, SK)                       \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                            \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uchar *g_high [[buffer(2)]],                                \
      device const uint *g_sb [[buffer(3)]],                                   \
      device const uchar *u_codes [[buffer(4)]],                               \
      device const uchar *u_high [[buffer(5)]],                                \
      device const uint *u_sb [[buffer(6)]],                                   \
      device const float *xs [[buffer(7)]],                                    \
      device bfloat *y [[buffer(8)]],                                          \
      constant AffineNaxParams &p [[buffer(9)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup AffineSwigluBmTgStorage<BM, SK, 2u> tg_mem;                    \
    affine_nax_swiglu_bm_n16_impl<BM, SK, 2u>(                                 \
        x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, xs, y, p, tg_mem,     \
        lane, sg, tg);                                                         \
  }

#define OMLX_M5_AFFINE_NAX_BM_N16_LINEAR(BM, SK)                               \
  OMLX_M5_AFFINE_BM_NO_HIGH_KERNEL(omlx_m5_affine_nax_q4_bm##BM##_n16_sk##SK, BM##u, 16u, SK, 0u) \
  OMLX_M5_AFFINE_BM_Q56_KERNEL(omlx_m5_affine_nax_q56_bm##BM##_n16_sk##SK, BM##u, 16u, SK) \
  OMLX_M5_AFFINE_BM_Q3_KERNEL(omlx_m5_affine_nax_q3_bm##BM##_n16_sk##SK, BM##u, 16u, SK) \
  OMLX_M5_AFFINE_BM_NO_HIGH_KERNEL(omlx_m5_affine_nax_q8_bm##BM##_n16_sk##SK, BM##u, 16u, SK, 3u)

#define OMLX_M5_AFFINE_NAX_BM_N16_SWIGLU(BM, SK)                               \
  OMLX_M5_AFFINE_BM_SWIGLU_NO_HIGH_KERNEL(omlx_m5_affine_nax_q4_swiglu_bm##BM##_n16_sk##SK, BM##u, SK, 0u) \
  OMLX_M5_AFFINE_BM_SWIGLU_Q56_KERNEL(omlx_m5_affine_nax_q56_swiglu_bm##BM##_n16_sk##SK, BM##u, SK) \
  OMLX_M5_AFFINE_BM_SWIGLU_Q3_KERNEL(omlx_m5_affine_nax_q3_swiglu_bm##BM##_n16_sk##SK, BM##u, SK) \
  OMLX_M5_AFFINE_BM_SWIGLU_NO_HIGH_KERNEL(omlx_m5_affine_nax_q8_swiglu_bm##BM##_n16_sk##SK, BM##u, SK, 3u)

#define OMLX_M5_AFFINE_NAX_BM_N16(BM, SK)                                      \
  OMLX_M5_AFFINE_NAX_BM_N16_LINEAR(BM, SK)                                     \
  OMLX_M5_AFFINE_NAX_BM_N16_SWIGLU(BM, SK)

#define OMLX_M5_AFFINE_NAX_BM_N32(BM, SK)                                      \
  OMLX_M5_AFFINE_BM_NO_HIGH_KERNEL(omlx_m5_affine_nax_q4_bm##BM##_n32_sk##SK, BM##u, 32u, SK, 0u) \
  OMLX_M5_AFFINE_BM_Q56_KERNEL(omlx_m5_affine_nax_q56_bm##BM##_n32_sk##SK, BM##u, 32u, SK) \
  OMLX_M5_AFFINE_BM_Q3_KERNEL(omlx_m5_affine_nax_q3_bm##BM##_n32_sk##SK, BM##u, 32u, SK) \
  OMLX_M5_AFFINE_BM_NO_HIGH_KERNEL(omlx_m5_affine_nax_q8_bm##BM##_n32_sk##SK, BM##u, 32u, SK, 3u)

OMLX_M5_AFFINE_NAX_BM_N16(16, 1)
OMLX_M5_AFFINE_NAX_BM_N16(16, 2)
OMLX_M5_AFFINE_NAX_BM_N16(16, 4)
OMLX_M5_AFFINE_NAX_BM_N16(16, 8)
OMLX_M5_AFFINE_NAX_BM_N16(32, 1)
OMLX_M5_AFFINE_NAX_BM_N16(32, 2)
OMLX_M5_AFFINE_NAX_BM_N16(32, 4)
// WP3.1: bm32_n16_sk8 SwiGLU (28 KiB) removed; Linear (14 KiB) retained.
OMLX_M5_AFFINE_NAX_BM_N16_LINEAR(32, 8)
OMLX_M5_AFFINE_NAX_BM_N32(16, 1)
OMLX_M5_AFFINE_NAX_BM_N32(16, 2)
OMLX_M5_AFFINE_NAX_BM_N32(32, 1)
OMLX_M5_AFFINE_NAX_BM_N32(32, 2)

[[max_total_threads_per_threadgroup(64u)]]
kernel void omlx_m5_affine_nax_q4_bm32_n32_sk2_twospan(
    device const bfloat *x [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const uint *sb [[buffer(2)]],
    device const float *xs [[buffer(3)]],
    device bfloat *y [[buffer(4)]],
    constant AffineNaxTwoSpanParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup AffineLinearBmTgStorage<32u, 32u, 2u, 0u> tg_mem;
  const uint src_tile =
      (tg.x < p.prefix_tiles) ? tg.x : (p.tail_start_tile + (tg.x - p.prefix_tiles));
  affine_nax_linear_bm_impl_core<32u, 32u, 2u, 0u>(
      x, codes, nullptr, sb, xs, y, p.k, p.mp, p.rows, p.sb_stride_n,
      p.active_n, src_tile, tg.x * 32u, tg_mem, lane, sg, tg);
}

// ============================================================================
// Step 2 (M2) + Tier-1 (T1-A): Cooperative TG-SRAM Staged + SRAM-Dequant Wide SK=1
// Affine NAX (As[64][64] + Ws[64][64] = 16 KiB Linear, 24 KiB SwiGLU <= 32 KiB)
// - Zero omlx_m5_affine_nax_xsum_g64 launch needed on Wide SK=1
// - 1x bfloat x bfloat NAX matmul2d across all K (eliminates 2x q3/q5/q6 ops &
//   all per-group scalar FP32 FMA stalls)
// - L2 GROUP_M=8 swizzling for 8x SLC/L2 weight reuse
// ============================================================================

inline uint2 affine_swizzle_tg_group_m8(uint2 tg_xy, uint num_pid_n, uint num_pid_m) {
  constexpr uint GROUP_M = 8u;
  if (num_pid_n == 0u || num_pid_m == 0u) {
    return tg_xy;
  }
  const uint pid = tg_xy.y * num_pid_n + tg_xy.x;
  const uint num_pid_in_group = GROUP_M * num_pid_n;
  const uint group_id = pid / num_pid_in_group;
  const uint first_pid_m = group_id * GROUP_M;
  const uint group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
  const uint pid_m = first_pid_m + (pid % group_size_m);
  const uint pid_n = (pid % num_pid_in_group) / group_size_m;
  return uint2(pid_n, pid_m);
}

inline void affine_mma_16x32x16_bf16(
    thread vec<float, 8> &Cn0,
    thread vec<float, 8> &Cn1,
    thread const vec<bfloat, 8> &A,
    thread const vec<bfloat, 8> &Bn0,
    thread const vec<bfloat, 8> &Bn1) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;
  auto ct_a =
      gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b =
      gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>,
      remove_addrspace_t<decltype(ct_b)>,
      float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 8u; ++i) {
    ct_a[i] = A[i];
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 8u; ++i) {
    ct_b[i] = Bn0[i];
    ct_b[8u + i] = Bn1[i];
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 8u; ++i) {
    ct_c[i] = Cn0[i];
    ct_c[8u + i] = Cn1[i];
  }
  gemm_op.run(ct_a, ct_b, ct_c);
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 8u; ++i) {
    Cn0[i] = ct_c[i];
    Cn1[i] = ct_c[8u + i];
  }
}

inline bool affine_has_apple10_nax_layout() {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;
  auto ct_a =
      gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  const auto c0 = ct_a.get_multidimensional_index(ushort(0u));
  const auto c2 = ct_a.get_multidimensional_index(ushort(2u));
  return (int(c2[0]) - int(c0[0]) == 2) && (int(c2[1]) == int(c0[1]));
}

template <uint Mode>
struct AffineRaw32 {
  uint sb_u;
  uint4 r0;
  uint4 r1;
};

template <uint Mode, uint BN_STORED>
inline AffineRaw32<Mode> affine_fetch_raw_32_fast(
    device const uchar *wc_row,
    device const uchar *wh_row,
    device const uint *sb_col_base,
    uint padded_n,
    uint g,
    uint half_k) {
  AffineRaw32<Mode> out;
  out.sb_u = sb_col_base[ulong(g) * ulong(padded_n)];
  out.r1 = uint4(0u);
  if constexpr (Mode == 0u || Mode == 4u || Mode == 5u) {
    out.r0 = reinterpret_cast<device const uint4 *>(
        wc_row + ulong(g) * (ulong(BN_STORED) * 32ul))[half_k];
  } else if constexpr (Mode == 1u) {
    out.r0 = reinterpret_cast<device const uint4 *>(
        wc_row + ulong(g) * (ulong(BN_STORED) * 32ul))[half_k];
    const uint2 hi2 = reinterpret_cast<device const uint2 *>(
        wh_row + ulong(g) * (ulong(BN_STORED) * 16ul))[half_k];
    out.r1 = uint4(hi2.x, hi2.y, 0u, 0u);
  } else if constexpr (Mode == 2u) {
    const uint2 lo2 = reinterpret_cast<device const uint2 *>(
        wc_row + ulong(g) * (ulong(BN_STORED) * 16ul))[half_k];
    const uint hi1 = reinterpret_cast<device const uint *>(
        wh_row + ulong(g) * (ulong(BN_STORED) * 8ul))[half_k];
    out.r0 = uint4(lo2.x, lo2.y, hi1, 0u);
  } else {
    device const uint4 *p4 = reinterpret_cast<device const uint4 *>(
        wc_row + ulong(g) * (ulong(BN_STORED) * 64ul)) + half_k * 2u;
    out.r0 = p4[0];
    out.r1 = p4[1];
  }
  return out;
}

template <uint Mode, uint BN_STORED>
inline AffineRaw32<Mode> affine_fetch_raw_32_checked(
    device const uchar *codes,
    device const uchar *high_plane,
    device const uint *sb,
    uint col,
    uint n_limit,
    uint padded_n,
    uint groups,
    uint g,
    uint half_k) {
  AffineRaw32<Mode> out = {0u, uint4(0u), uint4(0u)};
  if (col >= n_limit) {
    return out;
  }
  const uint tile_n = col / BN_STORED;
  const uint rn = col % BN_STORED;
  const ulong tile_base = ulong(tile_n) * ulong(groups);
  out.sb_u = sb[ulong(g) * ulong(padded_n) + col];
  if constexpr (Mode == 0u || Mode == 4u || Mode == 5u) {
    out.r0 = reinterpret_cast<device const uint4 *>(
        codes + (tile_base + ulong(g)) * (ulong(BN_STORED) * 32ul) + ulong(rn) * 32ul)[half_k];
  } else if constexpr (Mode == 1u) {
    out.r0 = reinterpret_cast<device const uint4 *>(
        codes + (tile_base + ulong(g)) * (ulong(BN_STORED) * 32ul) + ulong(rn) * 32ul)[half_k];
    const uint2 hi2 = reinterpret_cast<device const uint2 *>(
        high_plane + (tile_base + ulong(g)) * (ulong(BN_STORED) * 16ul) + ulong(rn) * 16ul)[half_k];
    out.r1 = uint4(hi2.x, hi2.y, 0u, 0u);
  } else if constexpr (Mode == 2u) {
    const uint2 lo2 = reinterpret_cast<device const uint2 *>(
        codes + (tile_base + ulong(g)) * (ulong(BN_STORED) * 16ul) + ulong(rn) * 16ul)[half_k];
    const uint hi1 = reinterpret_cast<device const uint *>(
        high_plane + (tile_base + ulong(g)) * (ulong(BN_STORED) * 8ul) + ulong(rn) * 8ul)[half_k];
    out.r0 = uint4(lo2.x, lo2.y, hi1, 0u);
  } else {
    device const uint4 *p4 = reinterpret_cast<device const uint4 *>(
        codes + (tile_base + ulong(g)) * (ulong(BN_STORED) * 64ul) + ulong(rn) * 64ul) + half_k * 2u;
    out.r0 = p4[0];
    out.r1 = p4[1];
  }
  return out;
}

// Branchless 4-lane u4 -> half4 bit-trick (0 int->float converts, 0-ULP exact).
inline half4 affine_mivfp4_decode_u4_h4(uint ms_u) {
  return as_type<half4>(ushort4(
      0x6400u | ((ms_u >> 16u) & 0xFu),
      0x6400u | ((ms_u >> 20u) & 0xFu),
      0x6400u | ((ms_u >> 24u) & 0xFu),
      0x6400u | ((ms_u >> 28u) & 0xFu))) - half4(1024.0h);
}

template <uint Codebook, uint NumThreads>
inline void affine_mivfp4_init_lut2(threadgroup half2 *lut2, uint tid) {
  #pragma clang loop unroll(full)
  for (uint idx = tid; idx < 256u; idx += NumThreads) {
    lut2[idx] = half2(
        half(omlx_m5_mivfp4_decode_unit_f32<Codebook>(idx & 0xFu)),
        half(omlx_m5_mivfp4_decode_unit_f32<Codebook>(idx >> 4u)));
  }
}

// Unpacks 32 lane_v2 (pi_64) weights (stored half_k in {0, 1}) into logical K positions in Ws row.
template <uint Mode>
inline void affine_unpack_raw_32(
    const AffineRaw32<Mode> raw,
    threadgroup bfloat4 *w_row_dst4,
    uint half_k,
    threadgroup const half2 *miv_lut = nullptr) {
  const uint base_c4 = half_k * 8u;
  if constexpr (Mode == 4u || Mode == 5u) {
    constexpr uint kCb = (Mode == 5u) ? 1u : 0u;
    const float sc = omlx_m5_mivfp4_super_scale_f32(raw.sb_u);
    const float4 sc_u = sc * float4(affine_mivfp4_decode_u4_h4(raw.sb_u));
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
      const uint wd = raw.r0[w];
      const float se = (w & 1u) ? sc_u.z : sc_u.x;
      const float so = (w & 1u) ? sc_u.w : sc_u.y;
      bfloat4 lo4, hi4;
      if (miv_lut != nullptr) {
        const half2 p0 = miv_lut[wd & 0xFFu];
        const half2 p1 = miv_lut[(wd >> 8u) & 0xFFu];
        const half2 p2 = miv_lut[(wd >> 16u) & 0xFFu];
        const half2 p3 = miv_lut[wd >> 24u];
        lo4 = bfloat4(float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y)) * se);
        hi4 = bfloat4(float4(float(p2.x), float(p2.y), float(p3.x), float(p3.y)) * so);
      } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          lo4[j] = bfloat(omlx_m5_mivfp4_decode_unit_f32<kCb>(wd >> (j * 4u)) * se);
          hi4[j] = bfloat(omlx_m5_mivfp4_decode_unit_f32<kCb>(wd >> (16u + j * 4u)) * so);
        }
      }
      w_row_dst4[omlx_m5_pi16(base_c4 + w * 2u + 0u)] = lo4;
      w_row_dst4[omlx_m5_pi16(base_c4 + w * 2u + 1u)] = hi4;
    }
    return;
  }
  (void)miv_lut;
  const vec<bfloat, 2> pair = as_type<vec<bfloat, 2>>(raw.sb_u);
  const float sc = float(pair[0]);
  const float bi = float(pair[1]);
  if constexpr (Mode == 0u) {
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
      const uint wd = raw.r0[w];
      bfloat4 lo4, hi4;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        lo4[j] = bfloat(fma(sc, float((wd >> (j * 4u)) & 0x0fu), bi));
        hi4[j] = bfloat(fma(sc, float((wd >> (16u + j * 4u)) & 0x0fu), bi));
      }
      w_row_dst4[omlx_m5_pi16(base_c4 + w * 2u + 0u)] = lo4;
      w_row_dst4[omlx_m5_pi16(base_c4 + w * 2u + 1u)] = hi4;
    }
  } else if constexpr (Mode == 1u) {
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
      const uint wd = raw.r0[w];
      const uint h16 = (w < 2u) ? (raw.r1.x >> (w * 16u)) : (raw.r1.y >> ((w - 2u) * 16u));
      bfloat4 lo4, hi4;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        lo4[j] = bfloat(fma(sc, float(((wd >> (j * 4u)) & 0x0fu) | (((h16 >> (j * 2u)) & 3u) << 4u)), bi));
        hi4[j] = bfloat(fma(sc, float(((wd >> (16u + j * 4u)) & 0x0fu) | (((h16 >> (8u + j * 2u)) & 3u) << 4u)), bi));
      }
      w_row_dst4[omlx_m5_pi16(base_c4 + w * 2u + 0u)] = lo4;
      w_row_dst4[omlx_m5_pi16(base_c4 + w * 2u + 1u)] = hi4;
    }
  } else if constexpr (Mode == 2u) {
    #pragma clang loop unroll(full)
    for (uint q16 = 0u; q16 < 2u; ++q16) {
      const uint lword = (q16 == 0u) ? raw.r0.x : raw.r0.y;
      const uint h16 = (raw.r0.z >> (q16 * 16u)) & 0xffffu;
      #pragma clang loop unroll(full)
      for (uint half8 = 0u; half8 < 2u; ++half8) {
        const uint l16 = lword >> (half8 * 16u);
        const uint h8 = h16 >> (half8 * 8u);
        bfloat4 lo4, hi4;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          lo4[j] = bfloat(fma(sc, float(((l16 >> (j * 2u)) & 3u) | (((h8 >> j) & 1u) << 2u)), bi));
          hi4[j] = bfloat(fma(sc, float(((l16 >> (8u + j * 2u)) & 3u) | (((h8 >> (4u + j)) & 1u) << 2u)), bi));
        }
        const uint c4 = base_c4 + (q16 * 2u + half8) * 2u;
        w_row_dst4[omlx_m5_pi16(c4 + 0u)] = lo4;
        w_row_dst4[omlx_m5_pi16(c4 + 1u)] = hi4;
      }
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint q16 = 0u; q16 < 2u; ++q16) {
      const uint4 pk = (q16 == 0u) ? raw.r0 : raw.r1;
      #pragma clang loop unroll(full)
      for (uint half8 = 0u; half8 < 2u; ++half8) {
        const uint w0 = pk[half8 * 2u + 0u];
        const uint w1 = pk[half8 * 2u + 1u];
        const uint c4 = base_c4 + (q16 * 2u + half8) * 2u;
        w_row_dst4[omlx_m5_pi16(c4 + 0u)] = bfloat4(
            bfloat(fma(sc, float((w0 >>  0u) & 0xffu), bi)),
            bfloat(fma(sc, float((w0 >>  8u) & 0xffu), bi)),
            bfloat(fma(sc, float((w0 >> 16u) & 0xffu), bi)),
            bfloat(fma(sc, float((w0 >> 24u) & 0xffu), bi)));
        w_row_dst4[omlx_m5_pi16(c4 + 1u)] = bfloat4(
            bfloat(fma(sc, float((w1 >>  0u) & 0xffu), bi)),
            bfloat(fma(sc, float((w1 >>  8u) & 0xffu), bi)),
            bfloat(fma(sc, float((w1 >> 16u) & 0xffu), bi)),
            bfloat(fma(sc, float((w1 >> 24u) & 0xffu), bi)));
      }
    }
  }
}

template <uint Mode, uint BN_STORED, uint WM, uint WN>
inline void affine_nax_wide_sk1_linear_apple9(
    device const bfloat *x,
    device const uchar *codes,
    device const uchar *high_plane,
    device const uint *sb,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat *Ws,
    uint tid,
    uint sg_m,
    uint sg_n,
    uint rb_tg,
    uint n0_tg) {
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint SM = 32u;
  constexpr uint SN = 32u;
  constexpr uint BN_TG = WN * SN;
  constexpr uint TPTG = WM * WN * 32u;
  constexpr uint kFetches = (BN_TG * 2u) / TPTG;

  const uint rb_sg = rb_tg + sg_m * SM;
  const uint n0_sg = n0_tg + sg_n * SN;
  const bool sg_active = (sg_m < WM) && (sg_n < WN) && (rb_sg < p.rows) && (n0_sg < p.n);
  const uint groups = p.k / kBK;

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 16u; ++i) {
    ct_c0[i] = 0.0f;
    ct_c1[i] = 0.0f;
  }

  for (uint g = 0u; g < groups; ++g) {
    const uint k_off = g * kBK;
    AffineRaw32<Mode> raw_f[kFetches];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < kFetches; ++f) {
      const uint idx32 = tid + f * TPTG;
      raw_f[f] = affine_fetch_raw_32_checked<Mode, BN_STORED>(
          codes, high_plane, sb, n0_tg + (idx32 >> 1u), p.n, p.padded_n,
          groups, g, idx32 & 1u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < kFetches; ++f) {
      const uint idx32 = tid + f * TPTG;
      threadgroup bfloat4 *w_row_dst4 = reinterpret_cast<threadgroup bfloat4 *>(
          Ws + (idx32 >> 1u) * kBKP);
      affine_unpack_raw_32<Mode>(raw_f[f], w_row_dst4, idx32 & 1u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      #pragma clang loop unroll(full)
      for (uint kk = 0u; kk < kBK; kk += 16u) {
        const threadgroup bfloat *ws_sub = Ws + (sg_n * SN) * kBKP + kk;
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          const auto idx_b = ct_b.get_multidimensional_index(i);
          ct_b[i] = ws_sub[uint(idx_b[1]) * kBKP + uint(idx_b[0])];
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 8u; ++i) {
          const auto idx_a = ct_a.get_multidimensional_index(i);
          const uint r0 = rb_sg + uint(idx_a[1]);
          ct_a[i] = (r0 < p.rows) ? x[ulong(r0) * p.k + k_off + kk + uint(idx_a[0])] : bfloat(0.0f);
        }
        gemm_op.run(ct_a, ct_b, ct_c0);
        if (rb_sg + 16u < p.rows) {
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 8u; ++i) {
            const auto idx_a = ct_a.get_multidimensional_index(i);
            const uint r1 = rb_sg + 16u + uint(idx_a[1]);
            ct_a[i] = (r1 < p.rows) ? x[ulong(r1) * p.k + k_off + kk + uint(idx_a[0])] : bfloat(0.0f);
          }
          gemm_op.run(ct_a, ct_b, ct_c1);
        }
      }
    }
  }

  if (sg_active) {
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) {
      const auto idx = ct_c0.get_multidimensional_index(i);
      const uint col = n0_sg + uint(idx[0]);
      const uint r0 = rb_sg + uint(idx[1]);
      if (r0 < p.rows && col < p.n) {
        y[ulong(r0) * p.n + col] = bfloat(ct_c0[i]);
      }
      const uint r1 = r0 + 16u;
      if (r1 < p.rows && col < p.n) {
        y[ulong(r1) * p.n + col] = bfloat(ct_c1[i]);
      }
    }
  }
}

template <uint Mode, uint WM, uint WN>
inline void affine_nax_wide_sk1_swiglu_apple9(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const uint *u_sb,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat *Ws,
    uint tid,
    uint sg_m,
    uint sg_n,
    uint rb_tg,
    uint n0_tg) {
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint SM = 32u;
  constexpr uint OUT_SN = 16u;
  constexpr uint WS_ROWS = WN * 32u;
  constexpr uint TPTG = WM * WN * 32u;
  constexpr uint kFetches = (WS_ROWS * 2u) / TPTG;

  const uint rb_sg = rb_tg + sg_m * SM;
  const uint n0_sg = n0_tg + sg_n * OUT_SN;
  const bool sg_active = (sg_m < WM) && (sg_n < WN) && (rb_sg < p.rows) && (n0_sg < p.n);
  const uint groups = p.k / kBK;

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 16u; ++i) {
    ct_c0[i] = 0.0f;
    ct_c1[i] = 0.0f;
  }

  for (uint g = 0u; g < groups; ++g) {
    const uint k_off = g * kBK;
    AffineRaw32<Mode> raw_f[kFetches];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < kFetches; ++f) {
      const uint idx32 = tid + f * TPTG;
      const uint w_row = idx32 >> 1u;
      const bool is_up = ((w_row >> 4u) & 1u) != 0u;
      const uint out_col = n0_tg + ((w_row >> 5u) * 16u) + (w_row & 15u);
      raw_f[f] = affine_fetch_raw_32_checked<Mode, 16u>(
          is_up ? u_codes : g_codes, is_up ? u_high : g_high,
          is_up ? u_sb : g_sb, out_col, p.n, p.padded_n, groups, g, idx32 & 1u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < kFetches; ++f) {
      const uint idx32 = tid + f * TPTG;
      threadgroup bfloat4 *w_row_dst4 = reinterpret_cast<threadgroup bfloat4 *>(
          Ws + (idx32 >> 1u) * kBKP);
      affine_unpack_raw_32<Mode>(raw_f[f], w_row_dst4, idx32 & 1u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      #pragma clang loop unroll(full)
      for (uint kk = 0u; kk < kBK; kk += 16u) {
        const threadgroup bfloat *ws_sub = Ws + (sg_n * 32u) * kBKP + kk;
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          const auto idx_b = ct_b.get_multidimensional_index(i);
          ct_b[i] = ws_sub[uint(idx_b[1]) * kBKP + uint(idx_b[0])];
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 8u; ++i) {
          const auto idx_a = ct_a.get_multidimensional_index(i);
          const uint r0 = rb_sg + uint(idx_a[1]);
          ct_a[i] = (r0 < p.rows) ? x[ulong(r0) * p.k + k_off + kk + uint(idx_a[0])] : bfloat(0.0f);
        }
        gemm_op.run(ct_a, ct_b, ct_c0);
        if (rb_sg + 16u < p.rows) {
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 8u; ++i) {
            const auto idx_a = ct_a.get_multidimensional_index(i);
            const uint r1 = rb_sg + 16u + uint(idx_a[1]);
            ct_a[i] = (r1 < p.rows) ? x[ulong(r1) * p.k + k_off + kk + uint(idx_a[0])] : bfloat(0.0f);
          }
          gemm_op.run(ct_a, ct_b, ct_c1);
        }
      }
    }
  }

  if (sg_active) {
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < 2u; ++mm) {
      if (rb_sg + mm * 16u < p.rows) {
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          const auto idx_g = ct_c0.get_multidimensional_index(i);
          const uint c_g = uint(idx_g[0]);
          const uint r_g = uint(idx_g[1]);
          if (c_g < 16u) {
            const uint col = n0_sg + c_g;
            const uint row = rb_sg + mm * 16u + r_g;
            if (row < p.rows && col < p.n) {
              float gv = (mm == 0u) ? ct_c0[i] : ct_c1[i];
              float uv = 0.0f;
              #pragma clang loop unroll(full)
              for (ushort j = 0u; j < 16u; ++j) {
                const auto idx_u = ct_c0.get_multidimensional_index(j);
                if (uint(idx_u[0]) == c_g + 16u && uint(idx_u[1]) == r_g) {
                  uv = (mm == 0u) ? ct_c0[j] : ct_c1[j];
                }
              }
              gv = float(bfloat(gv));
              uv = float(bfloat(uv));
              y[ulong(row) * p.n + col] = bfloat(nax_silu_f32(gv) * uv);
            }
          }
        }
      }
    }
  }
}

template <uint Mode, uint GroupSize, uint BN_STORED, uint WM, uint WN>
inline void affine_nax_wide_sk1_linear_impl(
    device const bfloat *x,
    device const uchar *codes,
    device const uchar *high_plane,
    device const uint *sb,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat *Ws,
    uint lane,
    uint sg,
    uint3 tg,
    threadgroup const half2 *miv_lut = nullptr) {
  (void)GroupSize;
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint SM = 32u;
  constexpr uint SN = 32u;
  constexpr uint BM_TG = WM * SM;
  constexpr uint BN_TG = WN * SN;
  constexpr uint TPTG = WM * WN * 32u;
  constexpr uint kFetches = (BN_TG * 2u) / TPTG;

  const uint num_pid_n = (p.n + BN_TG - 1u) / BN_TG;
  const uint num_pid_m = (p.mp + BM_TG - 1u) / BM_TG;
  const uint2 pid_nm = affine_swizzle_tg_group_m8(tg.xy, num_pid_n, num_pid_m);
  const uint rb_tg = pid_nm.y * BM_TG;
  const uint n0_tg = pid_nm.x * BN_TG;
  if (rb_tg >= p.rows || n0_tg >= p.n) {
    return;
  }

  const uint tid = sg * 32u + lane;
  const uint sg_m = (WM > 1u) ? (sg / WN) : 0u;
  const uint sg_n = (WN > 1u) ? (sg % WN) : sg;
  if (!affine_has_apple10_nax_layout()) {
    affine_nax_wide_sk1_linear_apple9<Mode, BN_STORED, WM, WN>(
        x, codes, high_plane, sb, y, p, Ws, tid, sg_m, sg_n, rb_tg, n0_tg);
    return;
  }

  const uint rb_sg = rb_tg + sg_m * SM;
  const uint n0_sg = n0_tg + sg_n * SN;
  const uint groups = p.k / kBK;
  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

  vec<float, 8> D[2][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < 2u; ++mm) {
    D[mm][0] = vec<float, 8>(0.0f);
    D[mm][1] = vec<float, 8>(0.0f);
  }

  constexpr ulong kCodeBytes = (Mode == 2u) ? 16ul : (Mode == 3u) ? 64ul : 32ul;
  constexpr ulong kHighBytes = (Mode == 1u) ? 16ul : (Mode == 2u) ? 8ul : 0ul;
  const bool full_tile = (rb_tg + BM_TG <= p.rows) && (n0_tg + BN_TG <= p.n);
  if (full_tile) {
    device const uchar *wc_row[kFetches];
    device const uchar *wh_row[kFetches];
    device const uint *sb_col[kFetches];
    uint half_k_f[kFetches];
    threadgroup bfloat4 *w_dst4[kFetches];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < kFetches; ++f) {
      const uint idx32 = tid + f * TPTG;
      const uint w_row = idx32 >> 1u;
      const uint half_k = idx32 & 1u;
      const uint col = n0_tg + w_row;
      const uint tile_n = col / BN_STORED;
      const uint rn = col % BN_STORED;
      const ulong tile_base = ulong(tile_n) * ulong(groups);
      wc_row[f] = codes + tile_base * (ulong(BN_STORED) * kCodeBytes) + ulong(rn) * kCodeBytes;
      wh_row[f] = (kHighBytes > 0ul)
          ? (high_plane + tile_base * (ulong(BN_STORED) * kHighBytes) + ulong(rn) * kHighBytes)
          : nullptr;
      sb_col[f] = sb + col;
      half_k_f[f] = half_k;
      w_dst4[f] = reinterpret_cast<threadgroup bfloat4 *>(Ws + w_row * kBKP);
    }
    device const bfloat *x_sg = x + ulong(rb_sg + fm) * p.k + fn;
    const threadgroup bfloat *ws_sg = Ws + (sg_n * 32u + fm) * kBKP + fn;

    for (uint g = 0u; g < groups; ++g) {
      const uint k0 = g * kBK;
      AffineRaw32<Mode> raw_f[kFetches];
      #pragma clang loop unroll(full)
      for (uint f = 0u; f < kFetches; ++f) {
        raw_f[f] = affine_fetch_raw_32_fast<Mode, BN_STORED>(
            wc_row[f], wh_row[f], sb_col[f], p.padded_n, g, half_k_f[f]);
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint f = 0u; f < kFetches; ++f) {
        affine_unpack_raw_32<Mode>(raw_f[f], w_dst4[f], half_k_f[f], miv_lut);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < kBK; kk += 32u) {
        vec<bfloat, 8> a00, a01, a10, a11, b00, b01, b10, b11;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const bfloat4 va0 = *reinterpret_cast<device const bfloat4 *>(x_sg + ulong(r * 8u) * p.k + k0 + kk + 0u);
          const bfloat4 va1 = *reinterpret_cast<device const bfloat4 *>(x_sg + ulong(r * 8u) * p.k + k0 + kk + 16u);
          const bfloat4 va2 = *reinterpret_cast<device const bfloat4 *>(x_sg + ulong(16u + r * 8u) * p.k + k0 + kk + 0u);
          const bfloat4 va3 = *reinterpret_cast<device const bfloat4 *>(x_sg + ulong(16u + r * 8u) * p.k + k0 + kk + 16u);
          const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
          const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
          const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
          const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            a00[r * 4u + c] = va0[c]; a01[r * 4u + c] = va1[c];
            a10[r * 4u + c] = va2[c]; a11[r * 4u + c] = va3[c];
            b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
            b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
          }
        }
        affine_mma_16x32x16_bf16(D[0][0], D[0][1], a00, b00, b10);
        affine_mma_16x32x16_bf16(D[0][0], D[0][1], a01, b01, b11);
        affine_mma_16x32x16_bf16(D[1][0], D[1][1], a10, b00, b10);
        affine_mma_16x32x16_bf16(D[1][0], D[1][1], a11, b01, b11);
      }
    }
  } else {
    const bool sg_active = (sg_m < WM) && (sg_n < WN) && (rb_sg < p.rows) && (n0_sg < p.n);
    const threadgroup bfloat *ws_sg = Ws + (sg_n * SN + fm) * kBKP + fn;
    for (uint g = 0u; g < groups; ++g) {
      const uint k_off = g * kBK;
      AffineRaw32<Mode> raw_f[kFetches];
      #pragma clang loop unroll(full)
      for (uint f = 0u; f < kFetches; ++f) {
        const uint idx32 = tid + f * TPTG;
        raw_f[f] = affine_fetch_raw_32_checked<Mode, BN_STORED>(
            codes, high_plane, sb, n0_tg + (idx32 >> 1u), p.n, p.padded_n,
            groups, g, idx32 & 1u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint f = 0u; f < kFetches; ++f) {
        const uint idx32 = tid + f * TPTG;
        threadgroup bfloat4 *w_row_dst4 = reinterpret_cast<threadgroup bfloat4 *>(
            Ws + (idx32 >> 1u) * kBKP);
        affine_unpack_raw_32<Mode>(raw_f[f], w_row_dst4, idx32 & 1u, miv_lut);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        #pragma clang loop unroll(disable)
        for (uint kk = 0u; kk < kBK; kk += 32u) {
          vec<bfloat, 8> b00, b01, b10, b11;
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 2u; ++r) {
            const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
            const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
            const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
            const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
              b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
              b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
            }
          }
          #pragma clang loop unroll(full)
          for (uint mm = 0u; mm < 2u; ++mm) {
            if (rb_sg + mm * 16u < p.rows) {
              vec<bfloat, 8> a0, a1;
              #pragma clang loop unroll(full)
              for (uint r = 0u; r < 2u; ++r) {
                const uint row = rb_sg + mm * 16u + fm + r * 8u;
                const bfloat4 va0 = (row < p.rows)
                    ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.k + k_off + kk + fn)
                    : bfloat4(bfloat(0.0f));
                const bfloat4 va1 = (row < p.rows)
                    ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.k + k_off + kk + 16u + fn)
                    : bfloat4(bfloat(0.0f));
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                  a0[r * 4u + c] = va0[c];
                  a1[r * 4u + c] = va1[c];
                }
              }
              affine_mma_16x32x16_bf16(D[mm][0], D[mm][1], a0, b00, b10);
              affine_mma_16x32x16_bf16(D[mm][0], D[mm][1], a1, b01, b11);
            }
          }
        }
      }
    }
  }

  const bool sg_active = (sg_m < WM) && (sg_n < WN) && (rb_sg < p.rows) && (n0_sg < p.n);
  if (sg_active) {
    const bool aligned_n = ((p.n & 3u) == 0u);
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < 2u; ++mm) {
      if (rb_sg + mm * 16u < p.rows) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
          const uint row = rb_sg + mm * 16u + fm + h * 8u;
          if (row < p.rows) {
            const uint e = h * 4u;
            #pragma clang loop unroll(full)
            for (uint nn = 0u; nn < 2u; ++nn) {
              const uint col = n0_sg + nn * 16u + fn;
              if (col < p.n) {
                const bfloat4 out_v = bfloat4(
                    bfloat(D[mm][nn][e + 0u]),
                    bfloat(D[mm][nn][e + 1u]),
                    bfloat(D[mm][nn][e + 2u]),
                    bfloat(D[mm][nn][e + 3u]));
                if (aligned_n && col + 4u <= p.n) {
                  *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col) = out_v;
                } else {
                  #pragma clang loop unroll(full)
                  for (uint j = 0u; j < 4u; ++j) {
                    if (col + j < p.n) {
                      y[ulong(row) * p.n + col + j] = out_v[j];
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

template <uint Mode, uint GroupSize, uint WM, uint WN>
inline void affine_nax_wide_sk1_swiglu_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const uint *u_sb,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat *Ws,
    uint lane,
    uint sg,
    uint3 tg,
    threadgroup const half2 *miv_lut = nullptr) {
  (void)GroupSize;
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint SM = 32u;
  constexpr uint OUT_SN = 16u;
  constexpr uint BM_TG = WM * SM;
  constexpr uint OUT_N_TG = WN * OUT_SN;
  constexpr uint WS_ROWS = WN * 32u;
  constexpr uint TPTG = WM * WN * 32u;
  constexpr uint kFetches = (WS_ROWS * 2u) / TPTG;

  const uint num_pid_n = (p.n + OUT_N_TG - 1u) / OUT_N_TG;
  const uint num_pid_m = (p.mp + BM_TG - 1u) / BM_TG;
  const uint2 pid_nm = affine_swizzle_tg_group_m8(tg.xy, num_pid_n, num_pid_m);
  const uint rb_tg = pid_nm.y * BM_TG;
  const uint n0_tg = pid_nm.x * OUT_N_TG;
  if (rb_tg >= p.rows || n0_tg >= p.n) {
    return;
  }

  const uint tid = sg * 32u + lane;
  const uint sg_m = (WM > 1u) ? (sg / WN) : 0u;
  const uint sg_n = (WN > 1u) ? (sg % WN) : sg;
  if (!affine_has_apple10_nax_layout()) {
    affine_nax_wide_sk1_swiglu_apple9<Mode, WM, WN>(
        x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p, Ws, tid,
        sg_m, sg_n, rb_tg, n0_tg);
    return;
  }

  const uint rb_sg = rb_tg + sg_m * SM;
  const uint n0_sg = n0_tg + sg_n * OUT_SN;
  const uint groups = p.k / kBK;
  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

  vec<float, 8> D[2][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < 2u; ++mm) {
    D[mm][0] = vec<float, 8>(0.0f);
    D[mm][1] = vec<float, 8>(0.0f);
  }

  constexpr ulong kCodeBytes = (Mode == 2u) ? 16ul : (Mode == 3u) ? 64ul : 32ul;
  constexpr ulong kHighBytes = (Mode == 1u) ? 16ul : (Mode == 2u) ? 8ul : 0ul;
  const bool full_tile = (rb_tg + BM_TG <= p.rows) && (n0_tg + OUT_N_TG <= p.n);
  if (full_tile) {
    device const uchar *wc_row[kFetches];
    device const uchar *wh_row[kFetches];
    device const uint *sb_col[kFetches];
    uint half_k_f[kFetches];
    threadgroup bfloat4 *w_dst4[kFetches];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < kFetches; ++f) {
      const uint idx32 = tid + f * TPTG;
      const uint w_row = idx32 >> 1u;
      const uint half_k = idx32 & 1u;
      const bool is_up = ((w_row >> 4u) & 1u) != 0u;
      const uint out_col = n0_tg + ((w_row >> 5u) * 16u) + (w_row & 15u);
      const uint tile_n = out_col >> 4u;
      const uint rn = out_col & 15u;
      const ulong tile_base = ulong(tile_n) * ulong(groups);
      device const uchar *sel_c = is_up ? u_codes : g_codes;
      device const uchar *sel_h = is_up ? u_high : g_high;
      wc_row[f] = sel_c + tile_base * (16ul * kCodeBytes) + ulong(rn) * kCodeBytes;
      wh_row[f] = (kHighBytes > 0ul)
          ? (sel_h + tile_base * (16ul * kHighBytes) + ulong(rn) * kHighBytes)
          : nullptr;
      sb_col[f] = (is_up ? u_sb : g_sb) + out_col;
      half_k_f[f] = half_k;
      w_dst4[f] = reinterpret_cast<threadgroup bfloat4 *>(Ws + w_row * kBKP);
    }
    device const bfloat *x_sg = x + ulong(rb_sg + fm) * p.k + fn;
    const threadgroup bfloat *ws_sg = Ws + (sg_n * 32u + fm) * kBKP + fn;

    for (uint g = 0u; g < groups; ++g) {
      const uint k0 = g * kBK;
      AffineRaw32<Mode> raw_f[kFetches];
      #pragma clang loop unroll(full)
      for (uint f = 0u; f < kFetches; ++f) {
        raw_f[f] = affine_fetch_raw_32_fast<Mode, 16u>(
            wc_row[f], wh_row[f], sb_col[f], p.padded_n, g, half_k_f[f]);
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint f = 0u; f < kFetches; ++f) {
        affine_unpack_raw_32<Mode>(raw_f[f], w_dst4[f], half_k_f[f], miv_lut);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < kBK; kk += 32u) {
        vec<bfloat, 8> a00, a01, a10, a11, b00, b01, b10, b11;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const bfloat4 va0 = *reinterpret_cast<device const bfloat4 *>(x_sg + ulong(r * 8u) * p.k + k0 + kk + 0u);
          const bfloat4 va1 = *reinterpret_cast<device const bfloat4 *>(x_sg + ulong(r * 8u) * p.k + k0 + kk + 16u);
          const bfloat4 va2 = *reinterpret_cast<device const bfloat4 *>(x_sg + ulong(16u + r * 8u) * p.k + k0 + kk + 0u);
          const bfloat4 va3 = *reinterpret_cast<device const bfloat4 *>(x_sg + ulong(16u + r * 8u) * p.k + k0 + kk + 16u);
          const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
          const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
          const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
          const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            a00[r * 4u + c] = va0[c]; a01[r * 4u + c] = va1[c];
            a10[r * 4u + c] = va2[c]; a11[r * 4u + c] = va3[c];
            b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
            b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
          }
        }
        affine_mma_16x32x16_bf16(D[0][0], D[0][1], a00, b00, b10);
        affine_mma_16x32x16_bf16(D[0][0], D[0][1], a01, b01, b11);
        affine_mma_16x32x16_bf16(D[1][0], D[1][1], a10, b00, b10);
        affine_mma_16x32x16_bf16(D[1][0], D[1][1], a11, b01, b11);
      }
    }
  } else {
    const bool sg_active = (sg_m < WM) && (sg_n < WN) && (rb_sg < p.rows) && (n0_sg < p.n);
    const threadgroup bfloat *ws_sg = Ws + (sg_n * 32u + fm) * kBKP + fn;
    for (uint g = 0u; g < groups; ++g) {
      const uint k_off = g * kBK;
      AffineRaw32<Mode> raw_f[kFetches];
      #pragma clang loop unroll(full)
      for (uint f = 0u; f < kFetches; ++f) {
        const uint idx32 = tid + f * TPTG;
        const uint w_row = idx32 >> 1u;
        const bool is_up = ((w_row >> 4u) & 1u) != 0u;
        const uint out_col = n0_tg + ((w_row >> 5u) * 16u) + (w_row & 15u);
        raw_f[f] = affine_fetch_raw_32_checked<Mode, 16u>(
            is_up ? u_codes : g_codes, is_up ? u_high : g_high,
            is_up ? u_sb : g_sb, out_col, p.n, p.padded_n, groups, g, idx32 & 1u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint f = 0u; f < kFetches; ++f) {
        const uint idx32 = tid + f * TPTG;
        threadgroup bfloat4 *w_row_dst4 = reinterpret_cast<threadgroup bfloat4 *>(
            Ws + (idx32 >> 1u) * kBKP);
        affine_unpack_raw_32<Mode>(raw_f[f], w_row_dst4, idx32 & 1u, miv_lut);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        #pragma clang loop unroll(disable)
        for (uint kk = 0u; kk < kBK; kk += 32u) {
          vec<bfloat, 8> b00, b01, b10, b11;
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 2u; ++r) {
            const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
            const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
            const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
            const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
              b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
              b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
            }
          }
          #pragma clang loop unroll(full)
          for (uint mm = 0u; mm < 2u; ++mm) {
            if (rb_sg + mm * 16u < p.rows) {
              vec<bfloat, 8> a0, a1;
              #pragma clang loop unroll(full)
              for (uint r = 0u; r < 2u; ++r) {
                const uint row = rb_sg + mm * 16u + fm + r * 8u;
                const bfloat4 va0 = (row < p.rows)
                    ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.k + k_off + kk + fn)
                    : bfloat4(bfloat(0.0f));
                const bfloat4 va1 = (row < p.rows)
                    ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.k + k_off + kk + 16u + fn)
                    : bfloat4(bfloat(0.0f));
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                  a0[r * 4u + c] = va0[c];
                  a1[r * 4u + c] = va1[c];
                }
              }
              affine_mma_16x32x16_bf16(D[mm][0], D[mm][1], a0, b00, b10);
              affine_mma_16x32x16_bf16(D[mm][0], D[mm][1], a1, b01, b11);
            }
          }
        }
      }
    }
  }

  const bool sg_active = (sg_m < WM) && (sg_n < WN) && (rb_sg < p.rows) && (n0_sg < p.n);
  if (sg_active) {
    const bool aligned_n = ((p.n & 3u) == 0u);
    const uint col = n0_sg + fn;
    if (col < p.n) {
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < 2u; ++mm) {
        if (rb_sg + mm * 16u < p.rows) {
          #pragma clang loop unroll(full)
          for (uint h = 0u; h < 2u; ++h) {
            const uint row = rb_sg + mm * 16u + fm + h * 8u;
            if (row < p.rows) {
              const uint e = h * 4u;
              bfloat4 out_b;
              #pragma clang loop unroll(full)
              for (uint j = 0u; j < 4u; ++j) {
                const float gv = float(bfloat(D[mm][0][e + j]));
                const float uv = float(bfloat(D[mm][1][e + j]));
                out_b[j] = bfloat(nax_silu_f32(gv) * uv);
              }
              if (aligned_n && col + 4u <= p.n) {
                *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col) = out_b;
              } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                  if (col + j < p.n) {
                    y[ulong(row) * p.n + col + j] = out_b[j];
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

#define OMLX_M5_AFFINE_WIDE_NO_HIGH_LINEAR(NAME, MODE, GS, BNS, WM, WN)        \
  [[max_total_threads_per_threadgroup((WM) * (WN) * 32u)]]                     \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uint *sb [[buffer(2)]],                                     \
      device bfloat *y [[buffer(3)]],                                          \
      constant AffineNaxParams &p [[buffer(4)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[(WN) * 32u * 72u];                       \
    affine_nax_wide_sk1_linear_impl<MODE, GS, BNS, WM, WN>(                    \
        x, codes, nullptr, sb, y, p, Ws, lane, sg, tg);                        \
  }

#define OMLX_M5_AFFINE_WIDE_Q56_LINEAR(NAME, GS, BNS, WM, WN)                  \
  [[max_total_threads_per_threadgroup((WM) * (WN) * 32u)]]                     \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uchar *high2 [[buffer(2)]],                                 \
      device const uint *sb [[buffer(3)]],                                     \
      device bfloat *y [[buffer(4)]],                                          \
      constant AffineNaxParams &p [[buffer(5)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[(WN) * 32u * 72u];                       \
    affine_nax_wide_sk1_linear_impl<1u, GS, BNS, WM, WN>(                      \
        x, codes, high2, sb, y, p, Ws, lane, sg, tg);                          \
  }

#define OMLX_M5_AFFINE_WIDE_Q3_LINEAR(NAME, GS, BNS, WM, WN)                   \
  [[max_total_threads_per_threadgroup((WM) * (WN) * 32u)]]                     \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uchar *high1 [[buffer(2)]],                                 \
      device const uint *sb [[buffer(3)]],                                     \
      device bfloat *y [[buffer(4)]],                                          \
      constant AffineNaxParams &p [[buffer(5)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[(WN) * 32u * 72u];                       \
    affine_nax_wide_sk1_linear_impl<2u, GS, BNS, WM, WN>(                      \
        x, codes, high1, sb, y, p, Ws, lane, sg, tg);                          \
  }

#define OMLX_M5_AFFINE_WIDE_NO_HIGH_SWIGLU(NAME, MODE, GS, WM, WN)             \
  [[max_total_threads_per_threadgroup((WM) * (WN) * 32u)]]                     \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uint *g_sb [[buffer(2)]],                                   \
      device const uchar *u_codes [[buffer(3)]],                               \
      device const uint *u_sb [[buffer(4)]],                                   \
      device bfloat *y [[buffer(5)]],                                          \
      constant AffineNaxParams &p [[buffer(6)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[(WN) * 32u * 72u];                       \
    affine_nax_wide_sk1_swiglu_impl<MODE, GS, WM, WN>(                         \
        x, g_codes, nullptr, g_sb, u_codes, nullptr, u_sb, y, p, Ws,           \
        lane, sg, tg);                                                         \
  }

#define OMLX_M5_AFFINE_WIDE_Q56_SWIGLU(NAME, GS, WM, WN)                       \
  [[max_total_threads_per_threadgroup((WM) * (WN) * 32u)]]                     \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uchar *g_high [[buffer(2)]],                                \
      device const uint *g_sb [[buffer(3)]],                                   \
      device const uchar *u_codes [[buffer(4)]],                               \
      device const uchar *u_high [[buffer(5)]],                                \
      device const uint *u_sb [[buffer(6)]],                                   \
      device bfloat *y [[buffer(7)]],                                          \
      constant AffineNaxParams &p [[buffer(8)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[(WN) * 32u * 72u];                       \
    affine_nax_wide_sk1_swiglu_impl<1u, GS, WM, WN>(                           \
        x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p, Ws,             \
        lane, sg, tg);                                                         \
  }

#define OMLX_M5_AFFINE_WIDE_Q3_SWIGLU(NAME, GS, WM, WN)                        \
  [[max_total_threads_per_threadgroup((WM) * (WN) * 32u)]]                     \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uchar *g_high [[buffer(2)]],                                \
      device const uint *g_sb [[buffer(3)]],                                   \
      device const uchar *u_codes [[buffer(4)]],                               \
      device const uchar *u_high [[buffer(5)]],                                \
      device const uint *u_sb [[buffer(6)]],                                   \
      device bfloat *y [[buffer(7)]],                                          \
      constant AffineNaxParams &p [[buffer(8)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[(WN) * 32u * 72u];                       \
    affine_nax_wide_sk1_swiglu_impl<2u, GS, WM, WN>(                           \
        x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y, p, Ws,             \
        lane, sg, tg);                                                         \
  }

#define OMLX_M5_AFFINE_WIDE_INSTANTIATE_GS(GS)                                 \
  OMLX_M5_AFFINE_WIDE_NO_HIGH_LINEAR(omlx_m5_affine_nax_q4_g##GS##_bm64_bn64_bns16_sk1, 0u, GS##u, 16u, 2u, 2u) \
  OMLX_M5_AFFINE_WIDE_NO_HIGH_LINEAR(omlx_m5_affine_nax_q4_g##GS##_bm64_bn64_bns32_sk1, 0u, GS##u, 32u, 2u, 2u) \
  OMLX_M5_AFFINE_WIDE_NO_HIGH_LINEAR(omlx_m5_affine_nax_q4_g##GS##_bm32_bn32_bns16_sk1, 0u, GS##u, 16u, 1u, 1u) \
  OMLX_M5_AFFINE_WIDE_NO_HIGH_LINEAR(omlx_m5_affine_nax_q4_g##GS##_bm32_bn32_bns32_sk1, 0u, GS##u, 32u, 1u, 1u) \
  OMLX_M5_AFFINE_WIDE_Q56_LINEAR(omlx_m5_affine_nax_q56_g##GS##_bm64_bn64_bns16_sk1, GS##u, 16u, 2u, 2u) \
  OMLX_M5_AFFINE_WIDE_Q56_LINEAR(omlx_m5_affine_nax_q56_g##GS##_bm64_bn64_bns32_sk1, GS##u, 32u, 2u, 2u) \
  OMLX_M5_AFFINE_WIDE_Q56_LINEAR(omlx_m5_affine_nax_q56_g##GS##_bm32_bn32_bns16_sk1, GS##u, 16u, 1u, 1u) \
  OMLX_M5_AFFINE_WIDE_Q56_LINEAR(omlx_m5_affine_nax_q56_g##GS##_bm32_bn32_bns32_sk1, GS##u, 32u, 1u, 1u) \
  OMLX_M5_AFFINE_WIDE_Q3_LINEAR(omlx_m5_affine_nax_q3_g##GS##_bm64_bn64_bns16_sk1, GS##u, 16u, 2u, 2u) \
  OMLX_M5_AFFINE_WIDE_Q3_LINEAR(omlx_m5_affine_nax_q3_g##GS##_bm64_bn64_bns32_sk1, GS##u, 32u, 2u, 2u) \
  OMLX_M5_AFFINE_WIDE_Q3_LINEAR(omlx_m5_affine_nax_q3_g##GS##_bm32_bn32_bns16_sk1, GS##u, 16u, 1u, 1u) \
  OMLX_M5_AFFINE_WIDE_Q3_LINEAR(omlx_m5_affine_nax_q3_g##GS##_bm32_bn32_bns32_sk1, GS##u, 32u, 1u, 1u) \
  OMLX_M5_AFFINE_WIDE_NO_HIGH_LINEAR(omlx_m5_affine_nax_q8_g##GS##_bm64_bn64_bns16_sk1, 3u, GS##u, 16u, 2u, 2u) \
  OMLX_M5_AFFINE_WIDE_NO_HIGH_LINEAR(omlx_m5_affine_nax_q8_g##GS##_bm64_bn64_bns32_sk1, 3u, GS##u, 32u, 2u, 2u) \
  OMLX_M5_AFFINE_WIDE_NO_HIGH_LINEAR(omlx_m5_affine_nax_q8_g##GS##_bm32_bn32_bns16_sk1, 3u, GS##u, 16u, 1u, 1u) \
  OMLX_M5_AFFINE_WIDE_NO_HIGH_LINEAR(omlx_m5_affine_nax_q8_g##GS##_bm32_bn32_bns32_sk1, 3u, GS##u, 32u, 1u, 1u) \
  OMLX_M5_AFFINE_WIDE_NO_HIGH_SWIGLU(omlx_m5_affine_nax_q4_g##GS##_swiglu_bm64_bn64_sk1, 0u, GS##u, 2u, 2u) \
  OMLX_M5_AFFINE_WIDE_NO_HIGH_SWIGLU(omlx_m5_affine_nax_q4_g##GS##_swiglu_bm32_bn32_sk1, 0u, GS##u, 1u, 1u) \
  OMLX_M5_AFFINE_WIDE_Q56_SWIGLU(omlx_m5_affine_nax_q56_g##GS##_swiglu_bm64_bn64_sk1, GS##u, 2u, 2u) \
  OMLX_M5_AFFINE_WIDE_Q56_SWIGLU(omlx_m5_affine_nax_q56_g##GS##_swiglu_bm32_bn32_sk1, GS##u, 1u, 1u) \
  OMLX_M5_AFFINE_WIDE_Q3_SWIGLU(omlx_m5_affine_nax_q3_g##GS##_swiglu_bm64_bn64_sk1, GS##u, 2u, 2u) \
  OMLX_M5_AFFINE_WIDE_Q3_SWIGLU(omlx_m5_affine_nax_q3_g##GS##_swiglu_bm32_bn32_sk1, GS##u, 1u, 1u) \
  OMLX_M5_AFFINE_WIDE_NO_HIGH_SWIGLU(omlx_m5_affine_nax_q8_g##GS##_swiglu_bm64_bn64_sk1, 3u, GS##u, 2u, 2u) \
  OMLX_M5_AFFINE_WIDE_NO_HIGH_SWIGLU(omlx_m5_affine_nax_q8_g##GS##_swiglu_bm32_bn32_sk1, 3u, GS##u, 1u, 1u)

OMLX_M5_AFFINE_WIDE_INSTANTIATE_GS(64)
OMLX_M5_AFFINE_WIDE_INSTANTIATE_GS(128)
#define OMLX_M5_AFFINE_MIVFP4_WIDE_LINEAR(NAME, MODE, GS, BNS, WM, WN)         \
  [[max_total_threads_per_threadgroup((WM) * (WN) * 32u)]]                     \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uint *sb [[buffer(2)]],                                     \
      device bfloat *y [[buffer(3)]],                                          \
      constant AffineNaxParams &p [[buffer(4)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[(WN) * 32u * 72u];                       \
    threadgroup half2 miv_lut[256u];                                           \
    affine_mivfp4_init_lut2<((MODE) == 5u) ? 1u : 0u, (WM) * (WN) * 32u>(      \
        miv_lut, sg * 32u + lane);                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    affine_nax_wide_sk1_linear_impl<MODE, GS, BNS, WM, WN>(                    \
        x, codes, nullptr, sb, y, p, Ws, lane, sg, tg, miv_lut);               \
  }

#define OMLX_M5_AFFINE_MIVFP4_WIDE_SWIGLU(NAME, MODE, GS, WM, WN)              \
  [[max_total_threads_per_threadgroup((WM) * (WN) * 32u)]]                     \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uint *g_sb [[buffer(2)]],                                   \
      device const uchar *u_codes [[buffer(3)]],                               \
      device const uint *u_sb [[buffer(4)]],                                   \
      device bfloat *y [[buffer(5)]],                                          \
      constant AffineNaxParams &p [[buffer(6)]],                               \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    alignas(16) threadgroup bfloat Ws[(WN) * 32u * 72u];                       \
    threadgroup half2 miv_lut[256u];                                           \
    affine_mivfp4_init_lut2<((MODE) == 5u) ? 1u : 0u, (WM) * (WN) * 32u>(      \
        miv_lut, sg * 32u + lane);                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    affine_nax_wide_sk1_swiglu_impl<MODE, GS, WM, WN>(                         \
        x, g_codes, nullptr, g_sb, u_codes, nullptr, u_sb, y, p, Ws,           \
        lane, sg, tg, miv_lut);                                                \
  }

OMLX_M5_AFFINE_MIVFP4_WIDE_LINEAR(omlx_m5_affine_nax_mivfp4_e2m1_g64_bm64_bn64_bns16_sk1, 4u, 64u, 16u, 2u, 2u)
OMLX_M5_AFFINE_MIVFP4_WIDE_LINEAR(omlx_m5_affine_nax_mivfp4_e2m1_g64_bm64_bn64_bns32_sk1, 4u, 64u, 32u, 2u, 2u)
OMLX_M5_AFFINE_MIVFP4_WIDE_LINEAR(omlx_m5_affine_nax_mivfp4_e2m1_g64_bm32_bn32_bns16_sk1, 4u, 64u, 16u, 1u, 1u)
OMLX_M5_AFFINE_MIVFP4_WIDE_LINEAR(omlx_m5_affine_nax_mivfp4_e2m1_g64_bm32_bn32_bns32_sk1, 4u, 64u, 32u, 1u, 1u)
OMLX_M5_AFFINE_MIVFP4_WIDE_SWIGLU(omlx_m5_affine_nax_mivfp4_e2m1_g64_swiglu_bm64_bn64_sk1, 4u, 64u, 2u, 2u)
OMLX_M5_AFFINE_MIVFP4_WIDE_SWIGLU(omlx_m5_affine_nax_mivfp4_e2m1_g64_swiglu_bm32_bn32_sk1, 4u, 64u, 1u, 1u)
OMLX_M5_AFFINE_MIVFP4_WIDE_LINEAR(omlx_m5_affine_nax_mivfp4_gauss_g64_bm64_bn64_bns16_sk1, 5u, 64u, 16u, 2u, 2u)
OMLX_M5_AFFINE_MIVFP4_WIDE_LINEAR(omlx_m5_affine_nax_mivfp4_gauss_g64_bm64_bn64_bns32_sk1, 5u, 64u, 32u, 2u, 2u)
OMLX_M5_AFFINE_MIVFP4_WIDE_LINEAR(omlx_m5_affine_nax_mivfp4_gauss_g64_bm32_bn32_bns16_sk1, 5u, 64u, 16u, 1u, 1u)
OMLX_M5_AFFINE_MIVFP4_WIDE_LINEAR(omlx_m5_affine_nax_mivfp4_gauss_g64_bm32_bn32_bns32_sk1, 5u, 64u, 32u, 1u, 1u)
OMLX_M5_AFFINE_MIVFP4_WIDE_SWIGLU(omlx_m5_affine_nax_mivfp4_gauss_g64_swiglu_bm64_bn64_sk1, 5u, 64u, 2u, 2u)
OMLX_M5_AFFINE_MIVFP4_WIDE_SWIGLU(omlx_m5_affine_nax_mivfp4_gauss_g64_swiglu_bm32_bn32_sk1, 5u, 64u, 1u, 1u)

// ============================================================================
// WP3.1: Compact Ws-Staged 2-Pass (BM=64, BN_out=64, BK=64) Direct-L1-X
// Affine Gate+Up+SwiGLU (9,216 B = 9.00 KiB <= 10.0 KiB, 0 spills!)
// - Mode A (BF16): 4 SGs = 128 thr (WM=2, WN=2), 2-pass x BN_out=32, pipelined g+1
// - Mode B (Fused FWHT-64 + GS64 INT8): 8 SGs = 256 thr (WM=4, WN=2), 1-phase SwiBuf[64*68]
// + Dual-ANE Output-Channel-Split (`row_offset` % 64 == 0, `out_stride`)
// ============================================================================

struct AffineOut64TgStorage {
  union {
    alignas(16) bfloat Ws[64u * 72u];      // 9,216 B (9.00 KiB)
    alignas(16) bfloat SwiBuf[64u * 68u];  // 8,704 B (Mode B 1-phase epilogue)
  };
};
static_assert(sizeof(AffineOut64TgStorage) == 9216ul,
              "AffineOut64TgStorage must be 9,216 B (9.00 KiB)");
static_assert(sizeof(AffineOut64TgStorage) <= kApple10HighOccTgSramBytes,
              "AffineOut64TgStorage exceeds 10.0 KiB");

inline void affine_out64_epilogue_a8_single_phase(
    threadgroup bfloat *SwiBuf,
    uint rb_tg,
    uint rows,
    uint gcol_base,
    uint out_stride,
    uint a8_mp,
    uint n_limit,
    uint n0_tg_base,
    bool also_bf16,
    device bfloat *y_bf16,
    device int8_t *qa_out,
    device float *sa_out,
    device float *ra_out,
    uint lane,
    uint sg,
    bool skip_ra = false) {
  constexpr uint kSwiStride = 68u;
  const uint g_col = gcol_base / 64u;
  const uint base_r = sg * 8u;
  #pragma clang loop unroll(disable)
  for (uint rr = 0u; rr < 8u; ++rr) {
    const uint r_l = base_r + rr;
    const uint row = rb_tg + r_l;
    if (row >= a8_mp) {
      continue;
    }
    const ulong q_off = ulong(row) * ulong(out_stride) + ulong(g_col) * 64ul;
    if (row >= rows) {
      reinterpret_cast<device char2 *>(qa_out + q_off)[lane] = char2(0);
      if (lane == 0u) {
        sa_out[ulong(g_col) * ulong(a8_mp) + row] = 0.0f;
        if (!skip_ra) {
          ra_out[ulong(g_col) * ulong(a8_mp) + row] = 0.0f;
        }
      }
      continue;
    }
    const bfloat2 s2 =
        reinterpret_cast<const threadgroup bfloat2 *>(SwiBuf + r_l * kSwiStride)[lane];
    if (also_bf16) {
      if (n0_tg_base + lane * 2u + 1u < n_limit) {
        reinterpret_cast<device bfloat2 *>(y_bf16 + q_off)[lane] = s2;
      } else if (n0_tg_base + lane * 2u < n_limit) {
        y_bf16[q_off + lane * 2u] = s2.x;
      }
    }
    float v0 = float(s2.x);
    float v1 = float(s2.y);
    omlx_m5_fwht64_sg32(v0, v1, lane);
    if (skip_ra) {
      omlx_m5_quantize_pair_g64_f32_opt_ra<false>(
          v0, v1, lane, qa_out + q_off,
          sa_out + ulong(g_col) * ulong(a8_mp) + row, nullptr);
    } else {
      omlx_m5_quantize_pair_g64_f32_opt_ra<true>(
          v0, v1, lane, qa_out + q_off,
          sa_out + ulong(g_col) * ulong(a8_mp) + row,
          ra_out + ulong(g_col) * ulong(a8_mp) + row);
    }
  }
}

template <uint ModeG, uint ModeU, bool OutputA8>
inline void affine_nax_wide_sk1_swiglu_out64_apple9(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const uint *u_sb,
    device bfloat *y_bf16,
    device int8_t *qa_out,
    device float *sa_out,
    device float *ra_out,
    constant AffineNaxSliceParams &p,
    threadgroup AffineOut64TgStorage &tg_mem,
    uint lane,
    uint sg,
    uint rb_tg,
    uint n0_tg_base,
    threadgroup const half2 *miv_lut = nullptr) {
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint kSwiStride = 68u;
  constexpr uint WM = OutputA8 ? 4u : 2u;
  constexpr uint SM = OutputA8 ? 16u : 32u;
  constexpr uint OUT_SN = 16u;
  const uint tid = sg * 32u + lane;
  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const uint rb_sg = rb_tg + sg_m * SM;
  const uint out_stride = (p.out_stride == 0u) ? (p.row_offset + p.n) : p.out_stride;
  const uint col_limit = p.row_offset + p.n;
  const uint groups = p.k / kBK;

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;

  const bool do_w_load = (tid < 128u);
  const uint w_row = do_w_load ? (tid >> 1u) : 0u;
  const uint half_k = tid & 1u;
  const bool is_up = ((w_row >> 4u) & 1u) != 0u;
  const uint w_col_in32 = ((w_row >> 5u) * 16u) + (w_row & 15u);
  threadgroup bfloat4 *w_row_dst4 =
      reinterpret_cast<threadgroup bfloat4 *>(tg_mem.Ws + w_row * kBKP);

  vec<bfloat, 8> swi_save_lo = vec<bfloat, 8>(bfloat(0.0f));
  vec<bfloat, 8> swi_save_hi = vec<bfloat, 8>(bfloat(0.0f));

  constexpr uint kPasses = OutputA8 ? 2u : 1u;
  #pragma clang loop unroll(full)
  for (uint hn = 0u; hn < kPasses; ++hn) {
    const uint n0_tg = n0_tg_base + hn * 32u;
    const uint n0_sg = n0_tg + sg_n * OUT_SN;
    const bool sg_active = (sg_m < WM) && (rb_sg < p.rows) && (n0_sg < p.n);
    const uint gcol_w = p.row_offset + n0_tg + w_col_in32;

    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
    auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) { ct_c0[i] = 0.0f; ct_c1[i] = 0.0f; }

    for (uint g = 0u; g < groups; ++g) {
      const uint k_off = g * kBK;
      AffineRaw32<ModeG> raw_g = {0u, uint4(0u), uint4(0u)};
      AffineRaw32<ModeU> raw_u = {0u, uint4(0u), uint4(0u)};
      if (do_w_load) {
        if (!is_up) {
          raw_g = affine_fetch_raw_32_checked<ModeG, 16u>(
              g_codes, g_high, g_sb, gcol_w, col_limit, p.padded_n, groups, g, half_k);
        } else {
          raw_u = affine_fetch_raw_32_checked<ModeU, 16u>(
              u_codes, u_high, u_sb, gcol_w, col_limit, p.padded_n, groups, g, half_k);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (do_w_load) {
        if (!is_up) {
          affine_unpack_raw_32<ModeG>(raw_g, w_row_dst4, half_k, miv_lut);
        } else {
          affine_unpack_raw_32<ModeU>(raw_u, w_row_dst4, half_k, miv_lut);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        #pragma clang loop unroll(disable)
        for (uint kk = 0u; kk < kBK; kk += 16u) {
          const threadgroup bfloat *ws_sub = tg_mem.Ws + (sg_n * 32u) * kBKP + kk;
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto ib = ct_b.get_multidimensional_index(i);
            ct_b[i] = ws_sub[uint(ib[1]) * kBKP + uint(ib[0])];
          }
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 8u; ++i) {
            const auto ia = ct_a.get_multidimensional_index(i);
            const uint r0 = rb_sg + uint(ia[1]);
            ct_a[i] = (r0 < p.rows) ? x[ulong(r0) * p.k + k_off + kk + uint(ia[0])] : bfloat(0.0f);
          }
          gemm_op.run(ct_a, ct_b, ct_c0);
          if constexpr (!OutputA8) {
            if (rb_sg + 16u < p.rows) {
              #pragma clang loop unroll(full)
              for (ushort i = 0u; i < 8u; ++i) {
                const auto ia = ct_a.get_multidimensional_index(i);
                const uint r1 = rb_sg + 16u + uint(ia[1]);
                ct_a[i] = (r1 < p.rows) ? x[ulong(r1) * p.k + k_off + kk + uint(ia[0])] : bfloat(0.0f);
              }
              gemm_op.run(ct_a, ct_b, ct_c1);
            }
          }
        }
      }
    }

    if constexpr (!OutputA8) {
      if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint mm = 0u; mm < 2u; ++mm) {
          if (rb_sg + mm * 16u < p.rows) {
            #pragma clang loop unroll(full)
            for (ushort i = 0u; i < 16u; ++i) {
              const auto idx_g = ct_c0.get_multidimensional_index(i);
              const uint c_g = uint(idx_g[0]);
              const uint r_g = uint(idx_g[1]);
              if (c_g < 16u) {
                const uint lcol = n0_sg + c_g;
                const uint row = rb_sg + mm * 16u + r_g;
                if (row < p.rows && lcol < p.n) {
                  float gv = (mm == 0u) ? ct_c0[i] : ct_c1[i];
                  float uv = 0.0f;
                  #pragma clang loop unroll(full)
                  for (ushort j = 0u; j < 16u; ++j) {
                    const auto idx_u = ct_c0.get_multidimensional_index(j);
                    if (uint(idx_u[0]) == c_g + 16u && uint(idx_u[1]) == r_g) {
                      uv = (mm == 0u) ? ct_c0[j] : ct_c1[j];
                    }
                  }
                  y_bf16[ulong(row) * ulong(out_stride) + ulong(p.row_offset + lcol)] =
                      bfloat(nax_silu_f32(float(bfloat(gv))) * float(bfloat(uv)));
                }
              }
            }
          }
        }
      }
    } else {
      if (hn == 0u) {
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          const auto idx_g = ct_c0.get_multidimensional_index(i);
          const uint c_g = uint(idx_g[0]);
          const uint r_g = uint(idx_g[1]);
          if (c_g < 16u) {
            const uint lcol = n0_sg + c_g;
            const uint row = rb_sg + r_g;
            if (sg_active && row < p.rows && lcol < p.n) {
              float uv = 0.0f;
              #pragma clang loop unroll(full)
              for (ushort j = 0u; j < 16u; ++j) {
                const auto idx_u = ct_c0.get_multidimensional_index(j);
                if (uint(idx_u[0]) == c_g + 16u && uint(idx_u[1]) == r_g) uv = ct_c0[j];
              }
              const bfloat sv =
                  bfloat(nax_silu_f32(float(bfloat(ct_c0[i]))) * float(bfloat(uv)));
              if (i < 8u) {
                swi_save_lo[i] = sv;
              } else {
                swi_save_hi[i - 8u] = sv;
              }
            } else {
              if (i < 8u) {
                swi_save_lo[i] = bfloat(0.0f);
              } else {
                swi_save_hi[i - 8u] = bfloat(0.0f);
              }
            }
          }
        }
      } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          const auto idx_g = ct_c0.get_multidimensional_index(i);
          const uint c_g = uint(idx_g[0]);
          const uint r_g = uint(idx_g[1]);
          if (c_g < 16u) {
            const uint r_in_tg = sg_m * SM + r_g;
            const uint c0_in_tg = sg_n * OUT_SN + c_g;
            const uint lcol1 = n0_sg + c_g;
            const uint row = rb_tg + r_in_tg;
            bfloat v1 = bfloat(0.0f);
            if (sg_active && row < p.rows && lcol1 < p.n) {
              float uv = 0.0f;
              #pragma clang loop unroll(full)
              for (ushort j = 0u; j < 16u; ++j) {
                const auto idx_u = ct_c0.get_multidimensional_index(j);
                if (uint(idx_u[0]) == c_g + 16u && uint(idx_u[1]) == r_g) uv = ct_c0[j];
              }
              v1 = bfloat(nax_silu_f32(float(bfloat(ct_c0[i]))) * float(bfloat(uv)));
            }
            const bfloat v0 = (i < 8u) ? swi_save_lo[i] : swi_save_hi[i - 8u];
            tg_mem.SwiBuf[r_in_tg * kSwiStride + c0_in_tg] = v0;
            tg_mem.SwiBuf[r_in_tg * kSwiStride + 32u + c0_in_tg] = v1;
          }
        }
      }
    }
  }

  if constexpr (OutputA8) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    affine_out64_epilogue_a8_single_phase(
        tg_mem.SwiBuf, rb_tg, p.rows, p.row_offset + n0_tg_base, out_stride,
        p.mp, p.n, n0_tg_base, (p.sk & 1u) != 0u, y_bf16, qa_out, sa_out,
        ra_out, lane, sg);
  } else {
    (void)qa_out; (void)sa_out; (void)ra_out;
  }
}

template <uint ModeG, uint ModeU, uint GroupSize, bool OutputA8>
inline void affine_nax_wide_sk1_swiglu_out64_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uchar *u_high,
    device const uint *u_sb,
    device bfloat *y_bf16,
    device int8_t *qa_out,
    device float *sa_out,
    device float *ra_out,
    constant AffineNaxSliceParams &p,
    threadgroup AffineOut64TgStorage &tg_mem,
    uint lane,
    uint sg,
    uint3 tg,
    uint3 grid_tgs,
    threadgroup const half2 *miv_lut = nullptr) {
  (void)GroupSize;
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint kSwiStride = 68u;
  constexpr uint BM_TG = 64u;
  constexpr uint OUT_N_TG = OutputA8 ? 64u : 32u;
  constexpr uint SM = OutputA8 ? 16u : 32u;
  constexpr uint OUT_SN = 16u;

  const uint2 pid_nm = affine_swizzle_tg_group_m8(tg.xy, grid_tgs.x, grid_tgs.y);
  const uint rb_tg = pid_nm.y * BM_TG;
  const uint n0_tg_base = pid_nm.x * OUT_N_TG;
  const uint row_bound = OutputA8 ? p.mp : p.rows;
  if (rb_tg >= row_bound || n0_tg_base >= p.n) {
    return;
  }

  const uint out_stride = (p.out_stride == 0u) ? (p.row_offset + p.n) : p.out_stride;
  if constexpr (OutputA8) {
    const bool skip_ra = (p.sk & 2u) != 0u;
    if (rb_tg >= p.rows) {
      const uint g_col = (p.row_offset + n0_tg_base) >> 6u;
      for (uint r = sg; r < 64u; r += 8u) {
        const uint row = rb_tg + r;
        if (row < p.mp) {
          const ulong q_off = ulong(row) * ulong(out_stride) + ulong(g_col) * 64ul;
          reinterpret_cast<device char2 *>(qa_out + q_off)[lane] = char2(0);
          if (lane == 0u) {
            sa_out[ulong(g_col) * ulong(p.mp) + row] = 0.0f;
            if (!skip_ra) {
              ra_out[ulong(g_col) * ulong(p.mp) + row] = 0.0f;
            }
          }
        }
      }
      return;
    }
  }

  const uint tid = sg * 32u + lane;
  if (!affine_has_apple10_nax_layout()) {
    affine_nax_wide_sk1_swiglu_out64_apple9<ModeG, ModeU, OutputA8>(
        x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y_bf16,
        qa_out, sa_out, ra_out, p, tg_mem, lane, sg, rb_tg, n0_tg_base);
    return;
  }

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const uint rb_sg = rb_tg + sg_m * SM;
  const uint col_limit = p.row_offset + p.n;
  const uint groups = p.k / kBK;
  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

  const bool do_w_load = (tid < 128u);
  const uint w_row = do_w_load ? (tid >> 1u) : 0u;
  const uint half_k = tid & 1u;
  const bool is_up = ((w_row >> 4u) & 1u) != 0u;
  const uint w_col_in32 = ((w_row >> 5u) * 16u) + (w_row & 15u);
  threadgroup bfloat4 *w_row_dst4 =
      reinterpret_cast<threadgroup bfloat4 *>(tg_mem.Ws + w_row * kBKP);
  const threadgroup bfloat *ws_sg = tg_mem.Ws + (sg_n * 32u + fm) * kBKP + fn;

  const bool full_tile = (rb_tg + BM_TG <= p.rows) && (n0_tg_base + OUT_N_TG <= p.n);
  const bool aligned_out = ((out_stride & 3u) == 0u) && ((p.row_offset & 3u) == 0u);

  constexpr ulong kCodeBytesG = (ModeG == 2u) ? 16ul : (ModeG == 3u) ? 64ul : 32ul;
  constexpr ulong kHighBytesG = (ModeG == 1u) ? 16ul : (ModeG == 2u) ? 8ul : 0ul;
  constexpr ulong kCodeBytesU = (ModeU == 2u) ? 16ul : (ModeU == 3u) ? 64ul : 32ul;
  constexpr ulong kHighBytesU = (ModeU == 1u) ? 16ul : (ModeU == 2u) ? 8ul : 0ul;
  const ulong code_step_hn = ulong(2u * groups) * 16ul * (is_up ? kCodeBytesU : kCodeBytesG);
  const ulong high_step_hn = ulong(2u * groups) * 16ul * (is_up ? kHighBytesU : kHighBytesG);
  device const uchar *wc_base = nullptr;
  device const uchar *wh_base = nullptr;
  device const uint *sb_base = nullptr;
  if (do_w_load) {
    const uint gcol0 = p.row_offset + n0_tg_base + w_col_in32;
    if (gcol0 < col_limit) {
      const uint tile_n = gcol0 >> 4u;
      const uint rn = gcol0 & 15u;
      const ulong tile_base = ulong(tile_n) * ulong(groups);
      if (!is_up) {
        wc_base = g_codes + tile_base * (16ul * kCodeBytesG) + ulong(rn) * kCodeBytesG;
        wh_base = (kHighBytesG > 0ul)
            ? (g_high + tile_base * (16ul * kHighBytesG) + ulong(rn) * kHighBytesG)
            : nullptr;
        sb_base = g_sb + gcol0;
      } else {
        wc_base = u_codes + tile_base * (16ul * kCodeBytesU) + ulong(rn) * kCodeBytesU;
        wh_base = (kHighBytesU > 0ul)
            ? (u_high + tile_base * (16ul * kHighBytesU) + ulong(rn) * kHighBytesU)
            : nullptr;
        sb_base = u_sb + gcol0;
      }
    }
  }

  if constexpr (!OutputA8) {
    (void)qa_out; (void)sa_out; (void)ra_out; (void)code_step_hn; (void)high_step_hn;
    device const bfloat *x_sg = x + ulong(rb_sg + fm) * p.k + fn;
    const uint n0_tg = n0_tg_base;
    const uint n0_sg = n0_tg + sg_n * OUT_SN;
    const bool sg_active = (rb_sg < p.rows) && (n0_sg < p.n);
    const bool w_live = (p.row_offset + n0_tg + w_col_in32) < col_limit;

    vec<float, 8> D00 = vec<float, 8>(0.0f), D01 = vec<float, 8>(0.0f);
    vec<float, 8> D10 = vec<float, 8>(0.0f), D11 = vec<float, 8>(0.0f);

    if (full_tile) {
      for (uint g = 0u; g < groups; ++g) {
        const uint k0 = g * kBK;
        if constexpr (ModeG == ModeU) {
          const AffineRaw32<ModeG> raw_w = affine_fetch_raw_32_fast<ModeG, 16u>(
              wc_base, wh_base, sb_base, p.padded_n, g, half_k);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          affine_unpack_raw_32<ModeG>(raw_w, w_row_dst4, half_k, miv_lut);
          threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
          AffineRaw32<3u> raw_w = {0u, uint4(0u), uint4(0u)};
          if (!is_up) {
            const AffineRaw32<ModeG> r = affine_fetch_raw_32_fast<ModeG, 16u>(wc_base, wh_base, sb_base, p.padded_n, g, half_k);
            raw_w.sb_u = r.sb_u; raw_w.r0 = r.r0; raw_w.r1 = r.r1;
          } else {
            const AffineRaw32<ModeU> r = affine_fetch_raw_32_fast<ModeU, 16u>(wc_base, wh_base, sb_base, p.padded_n, g, half_k);
            raw_w.sb_u = r.sb_u; raw_w.r0 = r.r0; raw_w.r1 = r.r1;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (!is_up) {
            const AffineRaw32<ModeG> r = {raw_w.sb_u, raw_w.r0, raw_w.r1};
            affine_unpack_raw_32<ModeG>(r, w_row_dst4, half_k);
          } else {
            const AffineRaw32<ModeU> r = {raw_w.sb_u, raw_w.r0, raw_w.r1};
            affine_unpack_raw_32<ModeU>(r, w_row_dst4, half_k);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(disable)
        for (uint kk = 0u; kk < kBK; kk += 32u) {
          vec<bfloat, 8> a00, a01, a10, a11, b00, b01, b10, b11;
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 2u; ++r) {
            const bfloat4 va0 = *reinterpret_cast<device const bfloat4 *>(x_sg + ulong(r * 8u) * p.k + k0 + kk + 0u);
            const bfloat4 va1 = *reinterpret_cast<device const bfloat4 *>(x_sg + ulong(r * 8u) * p.k + k0 + kk + 16u);
            const bfloat4 va2 = *reinterpret_cast<device const bfloat4 *>(x_sg + ulong(16u + r * 8u) * p.k + k0 + kk + 0u);
            const bfloat4 va3 = *reinterpret_cast<device const bfloat4 *>(x_sg + ulong(16u + r * 8u) * p.k + k0 + kk + 16u);
            const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
            const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
            const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
            const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
              a00[r * 4u + c] = va0[c]; a01[r * 4u + c] = va1[c];
              a10[r * 4u + c] = va2[c]; a11[r * 4u + c] = va3[c];
              b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
              b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
            }
          }
          affine_mma_16x32x16_bf16(D00, D01, a00, b00, b10);
          affine_mma_16x32x16_bf16(D00, D01, a01, b01, b11);
          affine_mma_16x32x16_bf16(D10, D11, a10, b00, b10);
          affine_mma_16x32x16_bf16(D10, D11, a11, b01, b11);
        }
      }
    } else {
      for (uint g = 0u; g < groups; ++g) {
        const uint k0 = g * kBK;
        AffineRaw32<3u> raw_w = {0u, uint4(0u), uint4(0u)};
        if (w_live) {
          if (!is_up) {
            const AffineRaw32<ModeG> r = affine_fetch_raw_32_fast<ModeG, 16u>(wc_base, wh_base, sb_base, p.padded_n, g, half_k);
            raw_w.sb_u = r.sb_u; raw_w.r0 = r.r0; raw_w.r1 = r.r1;
          } else {
            const AffineRaw32<ModeU> r = affine_fetch_raw_32_fast<ModeU, 16u>(wc_base, wh_base, sb_base, p.padded_n, g, half_k);
            raw_w.sb_u = r.sb_u; raw_w.r0 = r.r0; raw_w.r1 = r.r1;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!is_up) {
          const AffineRaw32<ModeG> r = {raw_w.sb_u, raw_w.r0, raw_w.r1};
          affine_unpack_raw_32<ModeG>(r, w_row_dst4, half_k, miv_lut);
        } else {
          const AffineRaw32<ModeU> r = {raw_w.sb_u, raw_w.r0, raw_w.r1};
          affine_unpack_raw_32<ModeU>(r, w_row_dst4, half_k, miv_lut);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
          #pragma clang loop unroll(disable)
          for (uint kk = 0u; kk < kBK; kk += 32u) {
            vec<bfloat, 8> b00, b01, b10, b11;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
              const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
              const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
              const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
              const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
              #pragma clang loop unroll(full)
              for (uint c = 0u; c < 4u; ++c) {
                b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
                b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
              }
            }
            {
              vec<bfloat, 8> a0, a1;
              #pragma clang loop unroll(full)
              for (uint r = 0u; r < 2u; ++r) {
                const uint row = rb_sg + fm + r * 8u;
                const bfloat4 va0 = (row < p.rows)
                    ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.k + k0 + kk + fn)
                    : bfloat4(bfloat(0.0f));
                const bfloat4 va1 = (row < p.rows)
                    ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.k + k0 + kk + 16u + fn)
                    : bfloat4(bfloat(0.0f));
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) { a0[r * 4u + c] = va0[c]; a1[r * 4u + c] = va1[c]; }
              }
              affine_mma_16x32x16_bf16(D00, D01, a0, b00, b10);
              affine_mma_16x32x16_bf16(D00, D01, a1, b01, b11);
            }
            if (rb_sg + 16u < p.rows) {
              vec<bfloat, 8> a0, a1;
              #pragma clang loop unroll(full)
              for (uint r = 0u; r < 2u; ++r) {
                const uint row = rb_sg + 16u + fm + r * 8u;
                const bfloat4 va0 = (row < p.rows)
                    ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.k + k0 + kk + fn)
                    : bfloat4(bfloat(0.0f));
                const bfloat4 va1 = (row < p.rows)
                    ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.k + k0 + kk + 16u + fn)
                    : bfloat4(bfloat(0.0f));
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) { a0[r * 4u + c] = va0[c]; a1[r * 4u + c] = va1[c]; }
              }
              affine_mma_16x32x16_bf16(D10, D11, a0, b00, b10);
              affine_mma_16x32x16_bf16(D10, D11, a1, b01, b11);
            }
          }
        }
      }
    }

    if (sg_active) {
      const uint lcol = n0_sg + fn;
      const uint gcol = p.row_offset + lcol;
      if (lcol < p.n) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
          const uint row0 = rb_sg + fm + h * 8u;
          const uint row1 = row0 + 16u;
          const uint e = h * 4u;
          if (row0 < p.rows) {
            bfloat4 ob;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
              ob[j] = bfloat(nax_silu_f32(float(bfloat(D00[e + j]))) * float(bfloat(D01[e + j])));
            }
            if (aligned_out && lcol + 4u <= p.n) {
              *reinterpret_cast<device bfloat4 *>(y_bf16 + ulong(row0) * ulong(out_stride) + ulong(gcol)) = ob;
            } else {
              #pragma clang loop unroll(full)
              for (uint j = 0u; j < 4u; ++j)
                if (lcol + j < p.n) y_bf16[ulong(row0) * ulong(out_stride) + ulong(gcol + j)] = ob[j];
            }
          }
          if (row1 < p.rows) {
            bfloat4 ob;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
              ob[j] = bfloat(nax_silu_f32(float(bfloat(D10[e + j]))) * float(bfloat(D11[e + j])));
            }
            if (aligned_out && lcol + 4u <= p.n) {
              *reinterpret_cast<device bfloat4 *>(y_bf16 + ulong(row1) * ulong(out_stride) + ulong(gcol)) = ob;
            } else {
              #pragma clang loop unroll(full)
              for (uint j = 0u; j < 4u; ++j)
                if (lcol + j < p.n) y_bf16[ulong(row1) * ulong(out_stride) + ulong(gcol + j)] = ob[j];
            }
          }
        }
      }
    }
    return;
  }

  // Mode B (256 thr, WM=4, WN=2 -> SM=16, only 16 acc regs + 4 swi_save regs -> 0 B spills, 1-phase SwiBuf!)
  bfloat4 swi_save[2];
  #pragma clang loop unroll(disable)
  for (uint hn = 0u; hn < 2u; ++hn) {
    const uint n0_tg = n0_tg_base + hn * 32u;
    const uint n0_sg = n0_tg + sg_n * OUT_SN;
    const bool sg_active = (rb_sg < p.rows) && (n0_sg < p.n);
    const uint gcol_w = p.row_offset + n0_tg + w_col_in32;
    device const uchar *wc_row = wc_base + ulong(hn) * code_step_hn;
    device const uchar *wh_row = wh_base + ulong(hn) * high_step_hn;
    device const uint *sb_col = sb_base + ulong(hn * 32u);

    vec<float, 8> D0 = vec<float, 8>(0.0f), D1 = vec<float, 8>(0.0f);

    for (uint g = 0u; g < groups; ++g) {
      const uint k0 = g * kBK;
      AffineRaw32<ModeG> raw_g = {0u, uint4(0u), uint4(0u)};
      AffineRaw32<ModeU> raw_u = {0u, uint4(0u), uint4(0u)};
      if (do_w_load) {
        if (full_tile) {
          if (!is_up) {
            raw_g = affine_fetch_raw_32_fast<ModeG, 16u>(wc_row, wh_row, sb_col, p.padded_n, g, half_k);
          } else {
            raw_u = affine_fetch_raw_32_fast<ModeU, 16u>(wc_row, wh_row, sb_col, p.padded_n, g, half_k);
          }
        } else {
          if (!is_up) {
            raw_g = affine_fetch_raw_32_checked<ModeG, 16u>(
                g_codes, g_high, g_sb, gcol_w, col_limit, p.padded_n, groups, g, half_k);
          } else {
            raw_u = affine_fetch_raw_32_checked<ModeU, 16u>(
                u_codes, u_high, u_sb, gcol_w, col_limit, p.padded_n, groups, g, half_k);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (do_w_load) {
        if (!is_up) {
          affine_unpack_raw_32<ModeG>(raw_g, w_row_dst4, half_k, miv_lut);
        } else {
          affine_unpack_raw_32<ModeU>(raw_u, w_row_dst4, half_k, miv_lut);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        #pragma clang loop unroll(disable)
        for (uint kk = 0u; kk < kBK; kk += 32u) {
          vec<bfloat, 8> a0, a1, b00, b01, b10, b11;
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < 2u; ++r) {
            const uint row = rb_sg + fm + r * 8u;
            const bfloat4 va0 = (full_tile || row < p.rows)
                ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.k + k0 + kk + fn)
                : bfloat4(bfloat(0.0f));
            const bfloat4 va1 = (full_tile || row < p.rows)
                ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.k + k0 + kk + 16u + fn)
                : bfloat4(bfloat(0.0f));
            const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
            const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
            const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
            const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
              a0[r * 4u + c] = va0[c]; a1[r * 4u + c] = va1[c];
              b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
              b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
            }
          }
          affine_mma_16x32x16_bf16(D0, D1, a0, b00, b10);
          affine_mma_16x32x16_bf16(D0, D1, a1, b01, b11);
        }
      }
    }

    const uint lcol = n0_sg + fn;
    if (hn == 0u) {
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 2u; ++h) {
        const uint row = rb_sg + fm + h * 8u;
        bfloat4 out_b = bfloat4(bfloat(0.0f));
        if (row < p.rows && lcol < p.n) {
          const uint e = h * 4u;
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 4u; ++j) {
            if (lcol + j < p.n) {
              out_b[j] = bfloat(nax_silu_f32(float(bfloat(D0[e + j]))) * float(bfloat(D1[e + j])));
            }
          }
        }
        swi_save[h] = out_b;
      }
    } else {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 2u; ++h) {
        const uint r_in_tg = sg_m * SM + fm + h * 8u;
        const uint row = rb_tg + r_in_tg;
        bfloat4 out_b = bfloat4(bfloat(0.0f));
        if (row < p.rows && lcol < p.n) {
          const uint e = h * 4u;
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 4u; ++j) {
            if (lcol + j < p.n) {
              out_b[j] = bfloat(nax_silu_f32(float(bfloat(D0[e + j]))) * float(bfloat(D1[e + j])));
            }
          }
        }
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.SwiBuf + r_in_tg * kSwiStride + sg_n * 16u + fn) = swi_save[h];
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.SwiBuf + r_in_tg * kSwiStride + 32u + sg_n * 16u + fn) = out_b;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  affine_out64_epilogue_a8_single_phase(
      tg_mem.SwiBuf, rb_tg, p.rows, p.row_offset + n0_tg_base, out_stride,
      p.mp, p.n, n0_tg_base, (p.sk & 1u) != 0u, y_bf16, qa_out, sa_out,
      ra_out, lane, sg, (p.sk & 2u) != 0u);
}

template <uint Mode, uint GroupSize, uint BN_STORED>
inline void affine_nax_wide_sk1_linear_slice_impl(
    device const bfloat *x,
    device const uchar *codes,
    device const uchar *high_plane,
    device const uint *sb,
    device bfloat *y,
    constant AffineNaxSliceParams &p,
    threadgroup bfloat *Ws,
    uint lane,
    uint sg,
    uint3 tg,
    uint3 grid_tgs,
    threadgroup const half2 *miv_lut = nullptr) {
  (void)GroupSize;
  constexpr uint kBK = 64u;
  constexpr uint kBKP = 72u;
  constexpr uint SM = 32u;
  constexpr uint SN = 32u;
  constexpr uint BM_TG = 64u;
  constexpr uint BN_TG = 64u;

  const uint out_stride = (p.out_stride == 0u) ? (p.row_offset + p.n) : p.out_stride;
  const uint2 pid_nm = affine_swizzle_tg_group_m8(tg.xy, grid_tgs.x, grid_tgs.y);
  const uint rb_tg = pid_nm.y * BM_TG;
  const uint n0_tg = pid_nm.x * BN_TG;
  if (rb_tg >= p.rows || n0_tg >= p.n) {
    return;
  }

  const uint tid = sg * 32u + lane;
  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const uint rb_sg = rb_tg + sg_m * SM;
  const uint n0_sg = n0_tg + sg_n * SN;
  const uint groups = p.k / kBK;
  const uint col_limit = p.row_offset + p.n;
  const bool sg_active = (sg_m < 2u) && (sg_n < 2u) && (rb_sg < p.rows) && (n0_sg < p.n);

  if (!affine_has_apple10_nax_layout()) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, /*relaxed_precision=*/true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
    auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) {
      ct_c0[i] = 0.0f;
      ct_c1[i] = 0.0f;
    }
    const uint w_row = tid >> 1u;
    const uint half_k = tid & 1u;
    const uint gcol_w = p.row_offset + n0_tg + w_row;
    threadgroup bfloat4 *w_row_dst4 =
        reinterpret_cast<threadgroup bfloat4 *>(Ws + w_row * kBKP);
    for (uint g = 0u; g < groups; ++g) {
      const uint k_off = g * kBK;
      const AffineRaw32<Mode> raw = affine_fetch_raw_32_checked<Mode, BN_STORED>(
          codes, high_plane, sb, gcol_w, col_limit, p.padded_n, groups, g, half_k);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      affine_unpack_raw_32<Mode>(raw, w_row_dst4, half_k);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_active) {
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < kBK; kk += 16u) {
          const threadgroup bfloat *ws_sub = Ws + (sg_n * SN) * kBKP + kk;
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            const auto idx_b = ct_b.get_multidimensional_index(i);
            ct_b[i] = ws_sub[uint(idx_b[1]) * kBKP + uint(idx_b[0])];
          }
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 8u; ++i) {
            const auto idx_a = ct_a.get_multidimensional_index(i);
            const uint r0 = rb_sg + uint(idx_a[1]);
            ct_a[i] = (r0 < p.rows) ? x[ulong(r0) * p.k + k_off + kk + uint(idx_a[0])] : bfloat(0.0f);
          }
          gemm_op.run(ct_a, ct_b, ct_c0);
          if (rb_sg + 16u < p.rows) {
            #pragma clang loop unroll(full)
            for (ushort i = 0u; i < 8u; ++i) {
              const auto idx_a = ct_a.get_multidimensional_index(i);
              const uint r1 = rb_sg + 16u + uint(idx_a[1]);
              ct_a[i] = (r1 < p.rows) ? x[ulong(r1) * p.k + k_off + kk + uint(idx_a[0])] : bfloat(0.0f);
            }
            gemm_op.run(ct_a, ct_b, ct_c1);
          }
        }
      }
    }
    if (sg_active) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        const auto idx = ct_c0.get_multidimensional_index(i);
        const uint lcol = n0_sg + uint(idx[0]);
        const uint r0 = rb_sg + uint(idx[1]);
        if (r0 < p.rows && lcol < p.n) {
          y[ulong(r0) * ulong(out_stride) + ulong(p.row_offset + lcol)] = bfloat(ct_c0[i]);
        }
        const uint r1 = r0 + 16u;
        if (r1 < p.rows && lcol < p.n) {
          y[ulong(r1) * ulong(out_stride) + ulong(p.row_offset + lcol)] = bfloat(ct_c1[i]);
        }
      }
    }
    return;
  }

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  vec<float, 8> D[2][2];
  #pragma clang loop unroll(full)
  for (uint mm = 0u; mm < 2u; ++mm) {
    D[mm][0] = vec<float, 8>(0.0f);
    D[mm][1] = vec<float, 8>(0.0f);
  }
  const uint w_row = tid >> 1u;
  const uint half_k = tid & 1u;
  const uint gcol_w = p.row_offset + n0_tg + w_row;
  threadgroup bfloat4 *w_row_dst4 =
      reinterpret_cast<threadgroup bfloat4 *>(Ws + w_row * kBKP);
  const threadgroup bfloat *ws_sg = Ws + (sg_n * SN + fm) * kBKP + fn;

  for (uint g = 0u; g < groups; ++g) {
    const uint k_off = g * kBK;
    const AffineRaw32<Mode> raw = affine_fetch_raw_32_checked<Mode, BN_STORED>(
        codes, high_plane, sb, gcol_w, col_limit, p.padded_n, groups, g, half_k);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    affine_unpack_raw_32<Mode>(raw, w_row_dst4, half_k, miv_lut);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
      #pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < kBK; kk += 32u) {
        vec<bfloat, 8> b00, b01, b10, b11;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
          const bfloat4 vb0 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 0u);
          const bfloat4 vb1 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + r * 8u * kBKP + kk + 16u);
          const bfloat4 vb2 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 0u);
          const bfloat4 vb3 = *reinterpret_cast<const threadgroup bfloat4 *>(ws_sg + (16u + r * 8u) * kBKP + kk + 16u);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
            b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
          }
        }
        #pragma clang loop unroll(full)
        for (uint mm = 0u; mm < 2u; ++mm) {
          if (rb_sg + mm * 16u < p.rows) {
            vec<bfloat, 8> a0, a1;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
              const uint row = rb_sg + mm * 16u + fm + r * 8u;
              const bfloat4 va0 = (row < p.rows)
                  ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.k + k_off + kk + fn)
                  : bfloat4(bfloat(0.0f));
              const bfloat4 va1 = (row < p.rows)
                  ? *reinterpret_cast<device const bfloat4 *>(x + ulong(row) * p.k + k_off + kk + 16u + fn)
                  : bfloat4(bfloat(0.0f));
              #pragma clang loop unroll(full)
              for (uint c = 0u; c < 4u; ++c) {
                a0[r * 4u + c] = va0[c];
                a1[r * 4u + c] = va1[c];
              }
            }
            affine_mma_16x32x16_bf16(D[mm][0], D[mm][1], a0, b00, b10);
            affine_mma_16x32x16_bf16(D[mm][0], D[mm][1], a1, b01, b11);
          }
        }
      }
    }
  }

  if (sg_active) {
    const bool aligned_out = ((out_stride & 3u) == 0u) && ((p.row_offset & 3u) == 0u);
    #pragma clang loop unroll(full)
    for (uint mm = 0u; mm < 2u; ++mm) {
      if (rb_sg + mm * 16u < p.rows) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
          const uint row = rb_sg + mm * 16u + fm + h * 8u;
          if (row < p.rows) {
            const uint e = h * 4u;
            #pragma clang loop unroll(full)
            for (uint nn = 0u; nn < 2u; ++nn) {
              const uint lcol = n0_sg + nn * 16u + fn;
              const uint gcol = p.row_offset + lcol;
              if (lcol < p.n) {
                const bfloat4 out_v = bfloat4(
                    bfloat(D[mm][nn][e + 0u]), bfloat(D[mm][nn][e + 1u]),
                    bfloat(D[mm][nn][e + 2u]), bfloat(D[mm][nn][e + 3u]));
                if (aligned_out && lcol + 4u <= p.n) {
                  *reinterpret_cast<device bfloat4 *>(y + ulong(row) * ulong(out_stride) + ulong(gcol)) = out_v;
                } else {
                  #pragma clang loop unroll(full)
                  for (uint j = 0u; j < 4u; ++j) {
                    if (lcol + j < p.n) {
                      y[ulong(row) * ulong(out_stride) + ulong(gcol + j)] = out_v[j];
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

#define OMLX_M5_AFFINE_OUT64_NO_HIGH_SWIGLU(NAME, MODE, GS)                    \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uint *g_sb [[buffer(2)]],                                   \
      device const uchar *u_codes [[buffer(3)]],                               \
      device const uint *u_sb [[buffer(4)]],                                   \
      device bfloat *y [[buffer(5)]],                                          \
      constant AffineNaxSliceParams &p [[buffer(6)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]],                               \
      uint3 grid_tgs [[threadgroups_per_grid]]) {                              \
    threadgroup AffineOut64TgStorage tg_mem;                                   \
    affine_nax_wide_sk1_swiglu_out64_impl<MODE, MODE, GS, false>(              \
        x, g_codes, nullptr, g_sb, u_codes, nullptr, u_sb, y,                  \
        nullptr, nullptr, nullptr, p, tg_mem, lane, sg, tg, grid_tgs);         \
  }                                                                            \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void NAME##_fwht64_a8(                                                \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uint *g_sb [[buffer(2)]],                                   \
      device const uchar *u_codes [[buffer(3)]],                               \
      device const uint *u_sb [[buffer(4)]],                                   \
      device int8_t *qa_out [[buffer(5)]],                                     \
      device float *sa_out [[buffer(6)]],                                      \
      device float *ra_out [[buffer(7)]],                                      \
      device bfloat *opt_y_bf16 [[buffer(8)]],                                 \
      constant AffineNaxSliceParams &p [[buffer(9)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]],                               \
      uint3 grid_tgs [[threadgroups_per_grid]]) {                              \
    threadgroup AffineOut64TgStorage tg_mem;                                   \
    affine_nax_wide_sk1_swiglu_out64_impl<MODE, MODE, GS, true>(               \
        x, g_codes, nullptr, g_sb, u_codes, nullptr, u_sb, opt_y_bf16,         \
        qa_out, sa_out, ra_out, p, tg_mem, lane, sg, tg, grid_tgs);            \
  }

#define OMLX_M5_AFFINE_OUT64_WITH_HIGH_SWIGLU(NAME, MODEG, MODEU, GS)          \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uchar *g_high [[buffer(2)]],                                \
      device const uint *g_sb [[buffer(3)]],                                   \
      device const uchar *u_codes [[buffer(4)]],                               \
      device const uchar *u_high [[buffer(5)]],                                \
      device const uint *u_sb [[buffer(6)]],                                   \
      device bfloat *y [[buffer(7)]],                                          \
      constant AffineNaxSliceParams &p [[buffer(8)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]],                               \
      uint3 grid_tgs [[threadgroups_per_grid]]) {                              \
    threadgroup AffineOut64TgStorage tg_mem;                                   \
    affine_nax_wide_sk1_swiglu_out64_impl<MODEG, MODEU, GS, false>(            \
        x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, y,                    \
        nullptr, nullptr, nullptr, p, tg_mem, lane, sg, tg, grid_tgs);         \
  }                                                                            \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void NAME##_fwht64_a8(                                                \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uchar *g_high [[buffer(2)]],                                \
      device const uint *g_sb [[buffer(3)]],                                   \
      device const uchar *u_codes [[buffer(4)]],                               \
      device const uchar *u_high [[buffer(5)]],                                \
      device const uint *u_sb [[buffer(6)]],                                   \
      device int8_t *qa_out [[buffer(7)]],                                     \
      device float *sa_out [[buffer(8)]],                                      \
      device float *ra_out [[buffer(9)]],                                      \
      device bfloat *opt_y_bf16 [[buffer(10)]],                                \
      constant AffineNaxSliceParams &p [[buffer(11)]],                         \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]],                               \
      uint3 grid_tgs [[threadgroups_per_grid]]) {                              \
    threadgroup AffineOut64TgStorage tg_mem;                                   \
    affine_nax_wide_sk1_swiglu_out64_impl<MODEG, MODEU, GS, true>(             \
        x, g_codes, g_high, g_sb, u_codes, u_high, u_sb, opt_y_bf16,           \
        qa_out, sa_out, ra_out, p, tg_mem, lane, sg, tg, grid_tgs);            \
  }

#define OMLX_M5_AFFINE_SLICE_NO_HIGH_LINEAR(NAME, MODE, GS, BNS)               \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uint *sb [[buffer(2)]],                                     \
      device bfloat *y [[buffer(3)]],                                          \
      constant AffineNaxSliceParams &p [[buffer(4)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]],                               \
      uint3 grid_tgs [[threadgroups_per_grid]]) {                              \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                              \
    affine_nax_wide_sk1_linear_slice_impl<MODE, GS, BNS>(                      \
        x, codes, nullptr, sb, y, p, Ws, lane, sg, tg, grid_tgs);              \
  }

#define OMLX_M5_AFFINE_SLICE_WITH_HIGH_LINEAR(NAME, MODE, GS, BNS)             \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uchar *high_p [[buffer(2)]],                                \
      device const uint *sb [[buffer(3)]],                                     \
      device bfloat *y [[buffer(4)]],                                          \
      constant AffineNaxSliceParams &p [[buffer(5)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]],                               \
      uint3 grid_tgs [[threadgroups_per_grid]]) {                              \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                              \
    affine_nax_wide_sk1_linear_slice_impl<MODE, GS, BNS>(                      \
        x, codes, high_p, sb, y, p, Ws, lane, sg, tg, grid_tgs);               \
  }

#define OMLX_M5_AFFINE_OUT64_INSTANTIATE_GS(GS)                                \
  OMLX_M5_AFFINE_OUT64_NO_HIGH_SWIGLU(omlx_m5_affine_nax_q4_g##GS##_swiglu_bm64_bn64_out64_sk1, 0u, GS##u) \
  OMLX_M5_AFFINE_OUT64_WITH_HIGH_SWIGLU(omlx_m5_affine_nax_q56_g##GS##_swiglu_bm64_bn64_out64_sk1, 1u, 1u, GS##u) \
  OMLX_M5_AFFINE_OUT64_WITH_HIGH_SWIGLU(omlx_m5_affine_nax_q3_g##GS##_swiglu_bm64_bn64_out64_sk1, 2u, 2u, GS##u) \
  OMLX_M5_AFFINE_OUT64_NO_HIGH_SWIGLU(omlx_m5_affine_nax_q8_g##GS##_swiglu_bm64_bn64_out64_sk1, 3u, GS##u) \
  OMLX_M5_AFFINE_OUT64_WITH_HIGH_SWIGLU(omlx_m5_affine_nax_q4_q56_g##GS##_swiglu_bm64_bn64_out64_sk1, 0u, 1u, GS##u) \
  OMLX_M5_AFFINE_OUT64_WITH_HIGH_SWIGLU(omlx_m5_affine_nax_q56_q4_g##GS##_swiglu_bm64_bn64_out64_sk1, 1u, 0u, GS##u) \
  OMLX_M5_AFFINE_SLICE_NO_HIGH_LINEAR(omlx_m5_affine_nax_q4_g##GS##_bm64_bn64_bns16_slice_sk1, 0u, GS##u, 16u) \
  OMLX_M5_AFFINE_SLICE_NO_HIGH_LINEAR(omlx_m5_affine_nax_q4_g##GS##_bm64_bn64_bns32_slice_sk1, 0u, GS##u, 32u) \
  OMLX_M5_AFFINE_SLICE_WITH_HIGH_LINEAR(omlx_m5_affine_nax_q56_g##GS##_bm64_bn64_bns16_slice_sk1, 1u, GS##u, 16u) \
  OMLX_M5_AFFINE_SLICE_WITH_HIGH_LINEAR(omlx_m5_affine_nax_q56_g##GS##_bm64_bn64_bns32_slice_sk1, 1u, GS##u, 32u) \
  OMLX_M5_AFFINE_SLICE_WITH_HIGH_LINEAR(omlx_m5_affine_nax_q3_g##GS##_bm64_bn64_bns16_slice_sk1, 2u, GS##u, 16u) \
  OMLX_M5_AFFINE_SLICE_WITH_HIGH_LINEAR(omlx_m5_affine_nax_q3_g##GS##_bm64_bn64_bns32_slice_sk1, 2u, GS##u, 32u) \
  OMLX_M5_AFFINE_SLICE_NO_HIGH_LINEAR(omlx_m5_affine_nax_q8_g##GS##_bm64_bn64_bns16_slice_sk1, 3u, GS##u, 16u) \
  OMLX_M5_AFFINE_SLICE_NO_HIGH_LINEAR(omlx_m5_affine_nax_q8_g##GS##_bm64_bn64_bns32_slice_sk1, 3u, GS##u, 32u)

OMLX_M5_AFFINE_OUT64_INSTANTIATE_GS(64)
OMLX_M5_AFFINE_OUT64_INSTANTIATE_GS(128)
#define OMLX_M5_AFFINE_MIVFP4_OUT64_SWIGLU(NAME, MODE, GS)                     \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uint *g_sb [[buffer(2)]],                                   \
      device const uchar *u_codes [[buffer(3)]],                               \
      device const uint *u_sb [[buffer(4)]],                                   \
      device bfloat *y [[buffer(5)]],                                          \
      constant AffineNaxSliceParams &p [[buffer(6)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]],                               \
      uint3 grid_tgs [[threadgroups_per_grid]]) {                              \
    threadgroup AffineOut64TgStorage tg_mem;                                   \
    threadgroup half2 miv_lut[256u];                                           \
    affine_mivfp4_init_lut2<((MODE) == 5u) ? 1u : 0u, 128u>(                   \
        miv_lut, sg * 32u + lane);                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    affine_nax_wide_sk1_swiglu_out64_impl<MODE, MODE, GS, false>(              \
        x, g_codes, nullptr, g_sb, u_codes, nullptr, u_sb, y,                  \
        nullptr, nullptr, nullptr, p, tg_mem, lane, sg, tg, grid_tgs, miv_lut);\
  }                                                                            \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void NAME##_fwht64_a8(                                                \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *g_codes [[buffer(1)]],                               \
      device const uint *g_sb [[buffer(2)]],                                   \
      device const uchar *u_codes [[buffer(3)]],                               \
      device const uint *u_sb [[buffer(4)]],                                   \
      device int8_t *qa_out [[buffer(5)]],                                     \
      device float *sa_out [[buffer(6)]],                                      \
      device float *ra_out [[buffer(7)]],                                      \
      device bfloat *opt_y_bf16 [[buffer(8)]],                                 \
      constant AffineNaxSliceParams &p [[buffer(9)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]],                               \
      uint3 grid_tgs [[threadgroups_per_grid]]) {                              \
    threadgroup AffineOut64TgStorage tg_mem;                                   \
    threadgroup half2 miv_lut[256u];                                           \
    affine_mivfp4_init_lut2<((MODE) == 5u) ? 1u : 0u, 256u>(                   \
        miv_lut, sg * 32u + lane);                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    affine_nax_wide_sk1_swiglu_out64_impl<MODE, MODE, GS, true>(               \
        x, g_codes, nullptr, g_sb, u_codes, nullptr, u_sb, opt_y_bf16,         \
        qa_out, sa_out, ra_out, p, tg_mem, lane, sg, tg, grid_tgs, miv_lut);   \
  }

#define OMLX_M5_AFFINE_MIVFP4_SLICE_LINEAR(NAME, MODE, GS, BNS)                \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *x [[buffer(0)]],                                    \
      device const uchar *codes [[buffer(1)]],                                 \
      device const uint *sb [[buffer(2)]],                                     \
      device bfloat *y [[buffer(3)]],                                          \
      constant AffineNaxSliceParams &p [[buffer(4)]],                          \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]],                               \
      uint3 grid_tgs [[threadgroups_per_grid]]) {                              \
    alignas(16) threadgroup bfloat Ws[64u * 72u];                              \
    threadgroup half2 miv_lut[256u];                                           \
    affine_mivfp4_init_lut2<((MODE) == 5u) ? 1u : 0u, 128u>(                   \
        miv_lut, sg * 32u + lane);                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    affine_nax_wide_sk1_linear_slice_impl<MODE, GS, BNS>(                      \
        x, codes, nullptr, sb, y, p, Ws, lane, sg, tg, grid_tgs, miv_lut);     \
  }

OMLX_M5_AFFINE_MIVFP4_OUT64_SWIGLU(omlx_m5_affine_nax_mivfp4_e2m1_g64_swiglu_bm64_bn64_out64_sk1, 4u, 64u)
OMLX_M5_AFFINE_MIVFP4_SLICE_LINEAR(omlx_m5_affine_nax_mivfp4_e2m1_g64_bm64_bn64_bns16_slice_sk1, 4u, 64u, 16u)
OMLX_M5_AFFINE_MIVFP4_SLICE_LINEAR(omlx_m5_affine_nax_mivfp4_e2m1_g64_bm64_bn64_bns32_slice_sk1, 4u, 64u, 32u)
OMLX_M5_AFFINE_MIVFP4_OUT64_SWIGLU(omlx_m5_affine_nax_mivfp4_gauss_g64_swiglu_bm64_bn64_out64_sk1, 5u, 64u)
OMLX_M5_AFFINE_MIVFP4_SLICE_LINEAR(omlx_m5_affine_nax_mivfp4_gauss_g64_bm64_bn64_bns16_slice_sk1, 5u, 64u, 16u)
OMLX_M5_AFFINE_MIVFP4_SLICE_LINEAR(omlx_m5_affine_nax_mivfp4_gauss_g64_bm64_bn64_bns32_slice_sk1, 5u, 64u, 32u)

// ============================================================================
// v0.8.0-m5rt.13 Narrow/Verify Q5-Only BM=16, BN=32, BK=64 Zero-As bfloat
// 16x32x16 NAX + 1-bit q5_high1 + sb_tiled + Zero-uitofp XOR-Ws:
// - Proven on live M5 Ultra cold-DRAM micro-probe: 840.3 GB/s (+24.7%) on
//   SwiGLU [8, 5120, 17408] and 667.4 GB/s (+15.9%) on Down [8, 17408, 5120].
// - Reads 1-bit q5_high1 (-50% high-plane DRAM) + contiguous sb_tiled with
//   0 xsum dispatches and strict 0-ULP row-independence across T = 1..48.
// ============================================================================

inline void affine_unpack_q5_h1_32_xor(
    uint4 raw_c,
    uint raw_h1,
    uint sb_u,
    uint w_row,
    uint half_k,
    threadgroup bfloat4 *ws_sg4) {
  const float sc = as_type<float>((sb_u & 0xFFFFu) << 16u);
  const float bi_adj = as_type<float>(sb_u & 0xFFFF0000u) - 1024.0f * sc;
  const uint xor_mask = (w_row & 3u) << 2u;
  const uint base_c4 = half_k * 8u;
  #pragma clang loop unroll(full)
  for (uint w = 0u; w < 4u; ++w) {
    const uint v = raw_c[w];
    const uint hb = (raw_h1 >> (w * 8u)) & 0xFFu;
    bfloat4 lo4, hi4;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const uint q0 = ((v >> (j * 4u)) & 0x0fu) | (((hb >> j) & 1u) << 4u);
      const uint q1 = ((v >> (16u + j * 4u)) & 0x0fu) | (((hb >> (4u + j)) & 1u) << 4u);
      lo4[j] = bfloat(fma(sc, float(as_type<half>(ushort(0x6400u | q0))), bi_adj));
      hi4[j] = bfloat(fma(sc, float(as_type<half>(ushort(0x6400u | q1))), bi_adj));
    }
    ws_sg4[w_row * 16u + (omlx_m5_pi16(base_c4 + w * 2u + 0u) ^ xor_mask)] = lo4;
    ws_sg4[w_row * 16u + (omlx_m5_pi16(base_c4 + w * 2u + 1u) ^ xor_mask)] = hi4;
  }
}

inline bfloat affine_ws_read_xor(const threadgroup bfloat4 *ws_sg4, uint w_row, uint k_col) {
  const uint c4 = (k_col >> 2u) ^ ((w_row & 3u) << 2u);
  return ws_sg4[w_row * 16u + c4][k_col & 3u];
}

template <uint BN_STORED, uint SK>
inline void affine_nax_q5_h1_bm16_linear_apple9(
    device const bfloat *x,
    device const uchar *codes,
    device const uchar *high1,
    device const uint *sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 16u;
  const uint n0_sg = tg.x * 32u;
  if (rb >= p.rows || n0_sg >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 16u; ++i) ct_c[i] = 0.0f;

  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    uint4 raw_c[2];
    uint raw_h[2], sb_u[2];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      const uint wr = idx32 >> 1u;
      const uint hk = idx32 & 1u;
      const uint col = n0_sg + wr;
      if (col < p.n) {
        const uint tile_n = col / BN_STORED;
        const uint rn = col % BN_STORED;
        const ulong idx = ulong(tile_n) * ulong(groups) + ulong(g);
        raw_c[f] = reinterpret_cast<device const uint4 *>(
            codes + idx * (ulong(BN_STORED) * 32ul) + ulong(rn) * 32ul)[hk];
        raw_h[f] = reinterpret_cast<device const uint *>(
            high1 + idx * (ulong(BN_STORED) * 8ul) + ulong(rn) * 8ul)[hk];
        sb_u[f] = sb_tiled[idx * ulong(BN_STORED) + rn];
      } else {
        raw_c[f] = uint4(0u); raw_h[f] = 0u; sb_u[f] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      affine_unpack_q5_h1_32_xor(raw_c[f], raw_h[f], sb_u[f], idx32 >> 1u, idx32 & 1u, ws_sg4);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint kk = 0u; kk < kBK; kk += 16u) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        const auto ib = ct_b.get_multidimensional_index(i);
        ct_b[i] = affine_ws_read_xor(ws_sg4, uint(ib[1]), kk + uint(ib[0]));
      }
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 8u; ++i) {
        const auto ia = ct_a.get_multidimensional_index(i);
        const uint r0 = rb + uint(ia[1]);
        ct_a[i] = (r0 < p.rows) ? x[ulong(r0) * p.k + k0 + kk + uint(ia[0])] : bfloat(0.0f);
      }
      gemm_op.run(ct_a, ct_b, ct_c);
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) parts[((sg - 1u) * 16u + i) * 32u + lane] = ct_c[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) ct_c[i] += parts[((s - 1u) * 16u + i) * 32u + lane];
      }
    }
  }
  if (sg == 0u) {
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) {
      const auto ic = ct_c.get_multidimensional_index(i);
      const uint col = n0_sg + uint(ic[0]);
      const uint row = rb + uint(ic[1]);
      if (row < p.rows && col < p.n) y[ulong(row) * p.n + col] = bfloat(ct_c[i]);
    }
  }
}

template <uint BN_STORED, uint SK>
inline void affine_nax_q5_h1_bm16_linear_impl(
    device const bfloat *x,
    device const uchar *codes,
    device const uchar *high1,
    device const uint *sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg) {
  if (!affine_has_apple10_nax_layout()) {
    affine_nax_q5_h1_bm16_linear_apple9<BN_STORED, SK>(
        x, codes, high1, sb_tiled, y, p, ws_all4, lane, sg, tg);
    return;
  }
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 16u;
  const uint n0_sg = tg.x * 32u;
  if (rb >= p.rows || n0_sg >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  const uint c4_lo = fn >> 2u;

  vec<float, 8> D0(0.0f), D1(0.0f);
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  device const uchar *wc_ptr[2];
  device const uchar *wh_ptr[2];
  device const uint *wsb_ptr[2];
  uint w_row_f[2], half_k_f[2];
  #pragma clang loop unroll(full)
  for (uint f = 0u; f < 2u; ++f) {
    const uint idx32 = lane + f * 32u;
    const uint wr = idx32 >> 1u;
    const uint hk = idx32 & 1u;
    const uint col = n0_sg + wr;
    const uint tile_n = col / BN_STORED;
    const uint rn = col % BN_STORED;
    const ulong tbase = ulong(tile_n) * ulong(groups);
    wc_ptr[f] = (col < p.n) ? (codes + tbase * (ulong(BN_STORED) * 32ul) + ulong(rn) * 32ul) : nullptr;
    wh_ptr[f] = (col < p.n) ? (high1 + tbase * (ulong(BN_STORED) * 8ul) + ulong(rn) * 8ul) : nullptr;
    wsb_ptr[f] = (col < p.n) ? (sb_tiled + tbase * ulong(BN_STORED) + rn) : nullptr;
    w_row_f[f] = wr;
    half_k_f[f] = hk;
  }

  const uint row0 = rb + fm;
  const uint row1 = rb + fm + 8u;
  const bool has_r0 = (row0 < p.rows);
  const bool has_r1 = (row1 < p.rows);
  device const bfloat *x_r0 = x + ulong(row0) * p.k + fn;
  device const bfloat *x_r1 = x + ulong(row1) * p.k + fn;

  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    uint4 raw_c[2];
    uint raw_h[2], sb_u[2];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      if (wc_ptr[f] != nullptr) {
        raw_c[f] = reinterpret_cast<device const uint4 *>(wc_ptr[f] + ulong(g) * (ulong(BN_STORED) * 32ul))[half_k_f[f]];
        raw_h[f] = reinterpret_cast<device const uint *>(wh_ptr[f] + ulong(g) * (ulong(BN_STORED) * 8ul))[half_k_f[f]];
        sb_u[f] = wsb_ptr[f][ulong(g) * ulong(BN_STORED)];
      } else {
        raw_c[f] = uint4(0u); raw_h[f] = 0u; sb_u[f] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      affine_unpack_q5_h1_32_xor(raw_c[f], raw_h[f], sb_u[f], w_row_f[f], half_k_f[f], ws_sg4);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint xor_m = (fm & 3u) << 2u;
    #pragma clang loop unroll(full)
    for (uint kk4 = 0u; kk4 < 16u; kk4 += 8u) {
      const uint k_cur = k0 + kk4 * 4u;
      vec<bfloat, 8> a0, a1, b00, b01, b10, b11;
      const bfloat4 va00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 0u) : bfloat4(0.0bf);
      const bfloat4 va01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 16u) : bfloat4(0.0bf);
      const bfloat4 va10 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + k_cur + 0u) : bfloat4(0.0bf);
      const bfloat4 va11 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + k_cur + 16u) : bfloat4(0.0bf);
      #pragma clang loop unroll(full)
      for (uint c = 0u; c < 4u; ++c) {
        a0[c] = va00[c]; a0[4u + c] = va10[c];
        a1[c] = va01[c]; a1[4u + c] = va11[c];
      }
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 2u; ++r) {
        const uint r0 = fm + r * 8u;
        const uint r1 = 16u + fm + r * 8u;
        const bfloat4 vb0 = ws_sg4[r0 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb1 = ws_sg4[r0 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        const bfloat4 vb2 = ws_sg4[r1 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb3 = ws_sg4[r1 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
          b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
        }
      }
      affine_mma_16x32x16_bf16(D0, D1, a0, b00, b10);
      affine_mma_16x32x16_bf16(D0, D1, a1, b01, b11);
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        parts[((sg - 1u) * 16u + i) * 32u + lane] = D0[i];
        parts[((sg - 1u) * 16u + 8u + i) * 32u + lane] = D1[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          D0[i] += parts[((s - 1u) * 16u + i) * 32u + lane];
          D1[i] += parts[((s - 1u) * 16u + 8u + i) * 32u + lane];
        }
      }
    }
  }

  if (sg == 0u) {
    const bool aligned_n = ((p.n & 3u) == 0u);
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint row = rb + fm + h * 8u;
      if (row < p.rows) {
        const uint e = h * 4u;
        const uint col0 = n0_sg + fn;
        if (col0 < p.n) {
          const bfloat4 out0 = bfloat4(bfloat(D0[e+0]), bfloat(D0[e+1]), bfloat(D0[e+2]), bfloat(D0[e+3]));
          if (aligned_n && col0 + 4u <= p.n) {
            *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col0) = out0;
          } else {
            for (uint j = 0u; j < 4u; ++j) {
              if (col0 + j < p.n) y[ulong(row) * p.n + col0 + j] = out0[j];
            }
          }
        }
        const uint col1 = n0_sg + 16u + fn;
        if (col1 < p.n) {
          const bfloat4 out1 = bfloat4(bfloat(D1[e+0]), bfloat(D1[e+1]), bfloat(D1[e+2]), bfloat(D1[e+3]));
          if (aligned_n && col1 + 4u <= p.n) {
            *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col1) = out1;
          } else {
            for (uint j = 0u; j < 4u; ++j) {
              if (col1 + j < p.n) y[ulong(row) * p.n + col1 + j] = out1[j];
            }
          }
        }
      }
    }
  }
}

template <uint SK>
inline void affine_nax_q5_h1_bm16_swiglu_apple9(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high1,
    device const uint *g_sb_tiled,
    device const uchar *u_codes,
    device const uchar *u_high1,
    device const uint *u_sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 16u;
  const uint tile_n = tg.x;
  const uint n0_sg = tile_n * 16u;
  if (rb >= p.rows || n0_sg >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 16u; ++i) ct_c[i] = 0.0f;

  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    const ulong idx = ulong(tile_n) * ulong(groups) + ulong(g);
    uint4 raw_c[2];
    uint raw_h[2], sb_u[2];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      const uint wr = idx32 >> 1u;
      const uint hk = idx32 & 1u;
      const bool is_up = (wr >= 16u);
      const uint rn = wr & 15u;
      if (n0_sg + rn < p.n) {
        raw_c[f] = reinterpret_cast<device const uint4 *>(
            (is_up ? u_codes : g_codes) + idx * 512ul + ulong(rn) * 32ul)[hk];
        raw_h[f] = reinterpret_cast<device const uint *>(
            (is_up ? u_high1 : g_high1) + idx * 128ul + ulong(rn) * 8ul)[hk];
        sb_u[f] = (is_up ? u_sb_tiled : g_sb_tiled)[idx * 16ul + rn];
      } else {
        raw_c[f] = uint4(0u); raw_h[f] = 0u; sb_u[f] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      affine_unpack_q5_h1_32_xor(raw_c[f], raw_h[f], sb_u[f], idx32 >> 1u, idx32 & 1u, ws_sg4);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint kk = 0u; kk < kBK; kk += 16u) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        const auto ib = ct_b.get_multidimensional_index(i);
        ct_b[i] = affine_ws_read_xor(ws_sg4, uint(ib[1]), kk + uint(ib[0]));
      }
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 8u; ++i) {
        const auto ia = ct_a.get_multidimensional_index(i);
        const uint r0 = rb + uint(ia[1]);
        ct_a[i] = (r0 < p.rows) ? x[ulong(r0) * p.k + k0 + kk + uint(ia[0])] : bfloat(0.0f);
      }
      gemm_op.run(ct_a, ct_b, ct_c);
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) parts[((sg - 1u) * 16u + i) * 32u + lane] = ct_c[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) ct_c[i] += parts[((s - 1u) * 16u + i) * 32u + lane];
      }
    }
  }
  if (sg == 0u) {
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) {
      const auto ig = ct_c.get_multidimensional_index(i);
      const uint cg = uint(ig[0]);
      const uint rg = uint(ig[1]);
      if (cg < 16u) {
        const uint col = n0_sg + cg;
        const uint row = rb + rg;
        if (row < p.rows && col < p.n) {
          float gv = ct_c[i];
          float uv = 0.0f;
          #pragma clang loop unroll(full)
          for (ushort j = 0u; j < 16u; ++j) {
            const auto iu = ct_c.get_multidimensional_index(j);
            if (uint(iu[0]) == cg + 16u && uint(iu[1]) == rg) uv = ct_c[j];
          }
          gv = float(bfloat(gv));
          uv = float(bfloat(uv));
          y[ulong(row) * p.n + col] = bfloat(nax_silu_f32(gv) * uv);
        }
      }
    }
  }
}

template <uint SK>
inline void affine_nax_q5_h1_bm16_swiglu_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high1,
    device const uint *g_sb_tiled,
    device const uchar *u_codes,
    device const uchar *u_high1,
    device const uint *u_sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg) {
  if (!affine_has_apple10_nax_layout()) {
    affine_nax_q5_h1_bm16_swiglu_apple9<SK>(
        x, g_codes, g_high1, g_sb_tiled, u_codes, u_high1, u_sb_tiled, y, p, ws_all4, lane, sg, tg);
    return;
  }
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 16u;
  const uint tile_n = tg.x;
  const uint n0_sg = tile_n * 16u;
  if (rb >= p.rows || n0_sg >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  const uint c4_lo = fn >> 2u;

  vec<float, 8> Dg(0.0f), Du(0.0f);
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  device const uchar *wc_ptr[2];
  device const uchar *wh_ptr[2];
  device const uint *wsb_ptr[2];
  uint w_row_f[2], half_k_f[2];
  const ulong tbase = ulong(tile_n) * ulong(groups);
  #pragma clang loop unroll(full)
  for (uint f = 0u; f < 2u; ++f) {
    const uint idx32 = lane + f * 32u;
    const uint wr = idx32 >> 1u;
    const uint hk = idx32 & 1u;
    const bool is_up = (wr >= 16u);
    const uint rn = wr & 15u;
    const uint col = n0_sg + rn;
    wc_ptr[f] = (col < p.n) ? ((is_up ? u_codes : g_codes) + tbase * 512ul + ulong(rn) * 32ul) : nullptr;
    wh_ptr[f] = (col < p.n) ? ((is_up ? u_high1 : g_high1) + tbase * 128ul + ulong(rn) * 8ul) : nullptr;
    wsb_ptr[f] = (col < p.n) ? ((is_up ? u_sb_tiled : g_sb_tiled) + tbase * 16ul + rn) : nullptr;
    w_row_f[f] = wr;
    half_k_f[f] = hk;
  }

  const uint row0 = rb + fm;
  const uint row1 = rb + fm + 8u;
  const bool has_r0 = (row0 < p.rows);
  const bool has_r1 = (row1 < p.rows);
  device const bfloat *x_r0 = x + ulong(row0) * p.k + fn;
  device const bfloat *x_r1 = x + ulong(row1) * p.k + fn;

  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    uint4 raw_c[2];
    uint raw_h[2], sb_u[2];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      if (wc_ptr[f] != nullptr) {
        raw_c[f] = reinterpret_cast<device const uint4 *>(wc_ptr[f] + ulong(g) * 512ul)[half_k_f[f]];
        raw_h[f] = reinterpret_cast<device const uint *>(wh_ptr[f] + ulong(g) * 128ul)[half_k_f[f]];
        sb_u[f] = wsb_ptr[f][ulong(g) * 16ul];
      } else {
        raw_c[f] = uint4(0u); raw_h[f] = 0u; sb_u[f] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      affine_unpack_q5_h1_32_xor(raw_c[f], raw_h[f], sb_u[f], w_row_f[f], half_k_f[f], ws_sg4);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint xor_m = (fm & 3u) << 2u;
    #pragma clang loop unroll(full)
    for (uint kk4 = 0u; kk4 < 16u; kk4 += 8u) {
      const uint k_cur = k0 + kk4 * 4u;
      vec<bfloat, 8> a0, a1, b00, b01, b10, b11;
      const bfloat4 va00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 0u) : bfloat4(0.0bf);
      const bfloat4 va01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 16u) : bfloat4(0.0bf);
      const bfloat4 va10 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + k_cur + 0u) : bfloat4(0.0bf);
      const bfloat4 va11 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + k_cur + 16u) : bfloat4(0.0bf);
      #pragma clang loop unroll(full)
      for (uint c = 0u; c < 4u; ++c) {
        a0[c] = va00[c]; a0[4u + c] = va10[c];
        a1[c] = va01[c]; a1[4u + c] = va11[c];
      }
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 2u; ++r) {
        const uint r0 = fm + r * 8u;
        const uint r1 = 16u + fm + r * 8u;
        const bfloat4 vb0 = ws_sg4[r0 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb1 = ws_sg4[r0 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        const bfloat4 vb2 = ws_sg4[r1 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb3 = ws_sg4[r1 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
          b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
        }
      }
      affine_mma_16x32x16_bf16(Dg, Du, a0, b00, b10);
      affine_mma_16x32x16_bf16(Dg, Du, a1, b01, b11);
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        parts[((sg - 1u) * 16u + i) * 32u + lane] = Dg[i];
        parts[((sg - 1u) * 16u + 8u + i) * 32u + lane] = Du[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          Dg[i] += parts[((s - 1u) * 16u + i) * 32u + lane];
          Du[i] += parts[((s - 1u) * 16u + 8u + i) * 32u + lane];
        }
      }
    }
  }

  if (sg == 0u) {
    const bool aligned_n = ((p.n & 3u) == 0u);
    const uint col = n0_sg + fn;
    if (col < p.n) {
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 2u; ++h) {
        const uint row = rb + fm + h * 8u;
        if (row < p.rows) {
          const uint e = h * 4u;
          bfloat4 out_b;
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 4u; ++j) {
            const float gv = float(bfloat(Dg[e + j]));
            const float uv = float(bfloat(Du[e + j]));
            out_b[j] = bfloat(nax_silu_f32(gv) * uv);
          }
          if (aligned_n && col + 4u <= p.n) {
            *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col) = out_b;
          } else {
            for (uint j = 0u; j < 4u; ++j) {
              if (col + j < p.n) y[ulong(row) * p.n + col + j] = out_b[j];
            }
          }
        }
      }
    }
  }
}

#define OMLX_M5_AFFINE_Q5_H1_BM16_LINEAR(NAME, BNS, SK)                         \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uchar *high1 [[buffer(2)]],                                  \
      device const uint *sb_tiled [[buffer(3)]],                                \
      device bfloat *y [[buffer(4)]],                                           \
      constant AffineNaxParams &p [[buffer(5)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat4 ws[(SK) * 512u];                            \
    affine_nax_q5_h1_bm16_linear_impl<BNS, SK>(                                 \
        x, codes, high1, sb_tiled, y, p, ws, lane, sg, tg);                     \
  }

#define OMLX_M5_AFFINE_Q5_H1_BM16_SWIGLU(NAME, SK)                              \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *g_codes [[buffer(1)]],                                \
      device const uchar *g_high1 [[buffer(2)]],                                \
      device const uint *g_sb_tiled [[buffer(3)]],                              \
      device const uchar *u_codes [[buffer(4)]],                                \
      device const uchar *u_high1 [[buffer(5)]],                                \
      device const uint *u_sb_tiled [[buffer(6)]],                              \
      device bfloat *y [[buffer(7)]],                                           \
      constant AffineNaxParams &p [[buffer(8)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat4 ws[(SK) * 512u];                            \
    affine_nax_q5_h1_bm16_swiglu_impl<SK>(                                      \
        x, g_codes, g_high1, g_sb_tiled, u_codes, u_high1, u_sb_tiled, y, p,    \
        ws, lane, sg, tg);                                                      \
  }

OMLX_M5_AFFINE_Q5_H1_BM16_LINEAR(omlx_m5_affine_nax_q5_h1_bm16_bns16_sk2, 16u, 2u)
OMLX_M5_AFFINE_Q5_H1_BM16_LINEAR(omlx_m5_affine_nax_q5_h1_bm16_bns16_sk4, 16u, 4u)
OMLX_M5_AFFINE_Q5_H1_BM16_LINEAR(omlx_m5_affine_nax_q5_h1_bm16_bns32_sk2, 32u, 2u)
OMLX_M5_AFFINE_Q5_H1_BM16_LINEAR(omlx_m5_affine_nax_q5_h1_bm16_bns32_sk4, 32u, 4u)
OMLX_M5_AFFINE_Q5_H1_BM16_SWIGLU(omlx_m5_affine_nax_q5_h1_swiglu_bm16_sk2, 2u)
OMLX_M5_AFFINE_Q5_H1_BM16_SWIGLU(omlx_m5_affine_nax_q5_h1_swiglu_bm16_sk4, 4u)

// ============================================================================
// v0.8.0-m5rt.14 Q5-Only BM=32, BN=32, BK=64 Sibling (0-ULP vs Q5 BM=16!)
// Halves Q5 weight DRAM reads for M=17..32 (B=4 DFlash2/MTP verify), reusing
// the exact same ws_sg4 unpack + 16x32x16 NAX MMA across two 16-row slices and
// reducing both halves inside ws_all4 ((SK-1)*4096 B < SK*4096 B) in 1 pass!
// ============================================================================

template <uint BN_STORED, uint SK>
inline void affine_nax_q5_h1_bm32_linear_apple9(
    device const bfloat *x,
    device const uchar *codes,
    device const uchar *high1,
    device const uint *sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 32u;
  const uint n0_sg = tg.x * 32u;
  if (rb >= p.rows || n0_sg >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
#pragma clang loop unroll(full)
  for (ushort i = 0u; i < 16u; ++i) {
    ct_c0[i] = 0.0f;
    ct_c1[i] = 0.0f;
  }

  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    uint4 raw_c[2];
    uint raw_h[2], sb_u[2];
#pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      const uint wr = idx32 >> 1u;
      const uint hk = idx32 & 1u;
      const uint col = n0_sg + wr;
      if (col < p.n) {
        const uint tile_n = col / BN_STORED;
        const uint rn = col % BN_STORED;
        const ulong idx = ulong(tile_n) * ulong(groups) + ulong(g);
        raw_c[f] = reinterpret_cast<device const uint4 *>(
            codes + idx * (ulong(BN_STORED) * 32ul) + ulong(rn) * 32ul)[hk];
        raw_h[f] = reinterpret_cast<device const uint *>(
            high1 + idx * (ulong(BN_STORED) * 8ul) + ulong(rn) * 8ul)[hk];
        sb_u[f] = sb_tiled[idx * ulong(BN_STORED) + rn];
      } else {
        raw_c[f] = uint4(0u); raw_h[f] = 0u; sb_u[f] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      affine_unpack_q5_h1_32_xor(raw_c[f], raw_h[f], sb_u[f], idx32 >> 1u, idx32 & 1u, ws_sg4);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const bool has_hi = (rb + 16u < p.rows);
#pragma clang loop unroll(full)
    for (uint kk = 0u; kk < kBK; kk += 16u) {
#pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        const auto ib = ct_b.get_multidimensional_index(i);
        ct_b[i] = affine_ws_read_xor(ws_sg4, uint(ib[1]), kk + uint(ib[0]));
      }
#pragma clang loop unroll(full)
      for (ushort i = 0u; i < 8u; ++i) {
        const auto ia = ct_a.get_multidimensional_index(i);
        const uint r0 = rb + uint(ia[1]);
        ct_a[i] = (r0 < p.rows) ? x[ulong(r0) * p.k + k0 + kk + uint(ia[0])] : bfloat(0.0f);
      }
      gemm_op.run(ct_a, ct_b, ct_c0);
      if (has_hi) {
#pragma clang loop unroll(full)
        for (ushort i = 0u; i < 8u; ++i) {
          const auto ia = ct_a.get_multidimensional_index(i);
          const uint r1 = rb + 16u + uint(ia[1]);
          ct_a[i] = (r1 < p.rows) ? x[ulong(r1) * p.k + k0 + kk + uint(ia[0])] : bfloat(0.0f);
        }
        gemm_op.run(ct_a, ct_b, ct_c1);
      }
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if (sg > 0u) {
#pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        parts[((sg - 1u) * 32u + i) * 32u + lane] = ct_c0[i];
        parts[((sg - 1u) * 32u + 16u + i) * 32u + lane] = ct_c1[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
#pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          ct_c0[i] += parts[((s - 1u) * 32u + i) * 32u + lane];
          ct_c1[i] += parts[((s - 1u) * 32u + 16u + i) * 32u + lane];
        }
      }
    }
  }
  if (sg == 0u) {
#pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) {
      const auto ic = ct_c0.get_multidimensional_index(i);
      const uint col = n0_sg + uint(ic[0]);
      const uint r0 = rb + uint(ic[1]);
      if (r0 < p.rows && col < p.n) y[ulong(r0) * p.n + col] = bfloat(ct_c0[i]);
      const uint r1 = r0 + 16u;
      if (r1 < p.rows && col < p.n) y[ulong(r1) * p.n + col] = bfloat(ct_c1[i]);
    }
  }
}

template <uint BN_STORED, uint SK>
inline void affine_nax_q5_h1_bm32_linear_impl(
    device const bfloat *x,
    device const uchar *codes,
    device const uchar *high1,
    device const uint *sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg) {
  if (!affine_has_apple10_nax_layout()) {
    affine_nax_q5_h1_bm32_linear_apple9<BN_STORED, SK>(
        x, codes, high1, sb_tiled, y, p, ws_all4, lane, sg, tg);
    return;
  }
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 32u;
  const uint n0_sg = tg.x * 32u;
  if (rb >= p.rows || n0_sg >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  const uint c4_lo = fn >> 2u;

  vec<float, 8> D00(0.0f), D01(0.0f), D10(0.0f), D11(0.0f);
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  device const uchar *wc_ptr[2];
  device const uchar *wh_ptr[2];
  device const uint *wsb_ptr[2];
  uint w_row_f[2], half_k_f[2];
#pragma clang loop unroll(full)
  for (uint f = 0u; f < 2u; ++f) {
    const uint idx32 = lane + f * 32u;
    const uint wr = idx32 >> 1u;
    const uint hk = idx32 & 1u;
    const uint col = n0_sg + wr;
    const uint tile_n = col / BN_STORED;
    const uint rn = col % BN_STORED;
    const ulong tbase = ulong(tile_n) * ulong(groups);
    wc_ptr[f] = (col < p.n) ? (codes + tbase * (ulong(BN_STORED) * 32ul) + ulong(rn) * 32ul) : nullptr;
    wh_ptr[f] = (col < p.n) ? (high1 + tbase * (ulong(BN_STORED) * 8ul) + ulong(rn) * 8ul) : nullptr;
    wsb_ptr[f] = (col < p.n) ? (sb_tiled + tbase * ulong(BN_STORED) + rn) : nullptr;
    w_row_f[f] = wr;
    half_k_f[f] = hk;
  }

  const uint row0 = rb + fm;
  const uint row1 = rb + fm + 8u;
  const uint row2 = rb + fm + 16u;
  const uint row3 = rb + fm + 24u;
  const bool has_r0 = (row0 < p.rows);
  const bool has_r1 = (row1 < p.rows);
  const bool has_r2 = (row2 < p.rows);
  const bool has_r3 = (row3 < p.rows);
  const bool has_hi = (rb + 16u < p.rows);
  device const bfloat *x_r0 = x + ulong(row0) * p.k + fn;
  device const bfloat *x_r1 = x + ulong(row1) * p.k + fn;
  device const bfloat *x_r2 = x + ulong(row2) * p.k + fn;
  device const bfloat *x_r3 = x + ulong(row3) * p.k + fn;

  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    uint4 raw_c[2];
    uint raw_h[2], sb_u[2];
#pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      if (wc_ptr[f] != nullptr) {
        raw_c[f] = reinterpret_cast<device const uint4 *>(wc_ptr[f] + ulong(g) * (ulong(BN_STORED) * 32ul))[half_k_f[f]];
        raw_h[f] = reinterpret_cast<device const uint *>(wh_ptr[f] + ulong(g) * (ulong(BN_STORED) * 8ul))[half_k_f[f]];
        sb_u[f] = wsb_ptr[f][ulong(g) * ulong(BN_STORED)];
      } else {
        raw_c[f] = uint4(0u); raw_h[f] = 0u; sb_u[f] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      affine_unpack_q5_h1_32_xor(raw_c[f], raw_h[f], sb_u[f], w_row_f[f], half_k_f[f], ws_sg4);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint xor_m = (fm & 3u) << 2u;
#pragma clang loop unroll(full)
    for (uint kk4 = 0u; kk4 < 16u; kk4 += 8u) {
      const uint k_cur = k0 + kk4 * 4u;
      vec<bfloat, 8> b00, b01, b10, b11;
#pragma clang loop unroll(full)
      for (uint r = 0u; r < 2u; ++r) {
        const uint r0 = fm + r * 8u;
        const uint r1 = 16u + fm + r * 8u;
        const bfloat4 vb0 = ws_sg4[r0 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb1 = ws_sg4[r0 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        const bfloat4 vb2 = ws_sg4[r1 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb3 = ws_sg4[r1 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
#pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
          b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
        }
      }
      {
        vec<bfloat, 8> a0, a1;
        const bfloat4 va00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 0u) : bfloat4(0.0bf);
        const bfloat4 va01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 16u) : bfloat4(0.0bf);
        const bfloat4 va10 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + k_cur + 0u) : bfloat4(0.0bf);
        const bfloat4 va11 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + k_cur + 16u) : bfloat4(0.0bf);
#pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          a0[c] = va00[c]; a0[4u + c] = va10[c];
          a1[c] = va01[c]; a1[4u + c] = va11[c];
        }
        affine_mma_16x32x16_bf16(D00, D01, a0, b00, b10);
        affine_mma_16x32x16_bf16(D00, D01, a1, b01, b11);
      }
      if (has_hi) {
        vec<bfloat, 8> a2, a3;
        const bfloat4 va20 = has_r2 ? *reinterpret_cast<device const bfloat4 *>(x_r2 + k_cur + 0u) : bfloat4(0.0bf);
        const bfloat4 va21 = has_r2 ? *reinterpret_cast<device const bfloat4 *>(x_r2 + k_cur + 16u) : bfloat4(0.0bf);
        const bfloat4 va30 = has_r3 ? *reinterpret_cast<device const bfloat4 *>(x_r3 + k_cur + 0u) : bfloat4(0.0bf);
        const bfloat4 va31 = has_r3 ? *reinterpret_cast<device const bfloat4 *>(x_r3 + k_cur + 16u) : bfloat4(0.0bf);
#pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          a2[c] = va20[c]; a2[4u + c] = va30[c];
          a3[c] = va21[c]; a3[4u + c] = va31[c];
        }
        affine_mma_16x32x16_bf16(D10, D11, a2, b00, b10);
        affine_mma_16x32x16_bf16(D10, D11, a3, b01, b11);
      }
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if (sg > 0u) {
#pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        parts[((sg - 1u) * 32u + i) * 32u + lane] = D00[i];
        parts[((sg - 1u) * 32u + 8u + i) * 32u + lane] = D01[i];
        parts[((sg - 1u) * 32u + 16u + i) * 32u + lane] = D10[i];
        parts[((sg - 1u) * 32u + 24u + i) * 32u + lane] = D11[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          D00[i] += parts[((s - 1u) * 32u + i) * 32u + lane];
          D01[i] += parts[((s - 1u) * 32u + 8u + i) * 32u + lane];
          D10[i] += parts[((s - 1u) * 32u + 16u + i) * 32u + lane];
          D11[i] += parts[((s - 1u) * 32u + 24u + i) * 32u + lane];
        }
      }
    }
  }

  if (sg == 0u) {
    const bool aligned_n = ((p.n & 3u) == 0u);
    const uint col0 = n0_sg + fn;
    const uint col1 = n0_sg + 16u + fn;
#pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
      const uint row = rb + fm + h * 8u;
      if (row < p.rows) {
        const uint e = h * 4u;
        if (col0 < p.n) {
          const bfloat4 out0 = bfloat4(bfloat(D00[e+0]), bfloat(D00[e+1]), bfloat(D00[e+2]), bfloat(D00[e+3]));
          if (aligned_n && col0 + 4u <= p.n) {
            *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col0) = out0;
          } else {
            for (uint j = 0u; j < 4u; ++j) {
              if (col0 + j < p.n) y[ulong(row) * p.n + col0 + j] = out0[j];
            }
          }
        }
        if (col1 < p.n) {
          const bfloat4 out1 = bfloat4(bfloat(D01[e+0]), bfloat(D01[e+1]), bfloat(D01[e+2]), bfloat(D01[e+3]));
          if (aligned_n && col1 + 4u <= p.n) {
            *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col1) = out1;
          } else {
            for (uint j = 0u; j < 4u; ++j) {
              if (col1 + j < p.n) y[ulong(row) * p.n + col1 + j] = out1[j];
            }
          }
        }
      }
    }
    if (has_hi) {
#pragma clang loop unroll(full)
      for (uint h = 0u; h < 2u; ++h) {
        const uint row = rb + 16u + fm + h * 8u;
        if (row < p.rows) {
          const uint e = h * 4u;
          if (col0 < p.n) {
            const bfloat4 out0 = bfloat4(bfloat(D10[e+0]), bfloat(D10[e+1]), bfloat(D10[e+2]), bfloat(D10[e+3]));
            if (aligned_n && col0 + 4u <= p.n) {
              *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col0) = out0;
            } else {
              for (uint j = 0u; j < 4u; ++j) {
                if (col0 + j < p.n) y[ulong(row) * p.n + col0 + j] = out0[j];
              }
            }
          }
          if (col1 < p.n) {
            const bfloat4 out1 = bfloat4(bfloat(D11[e+0]), bfloat(D11[e+1]), bfloat(D11[e+2]), bfloat(D11[e+3]));
            if (aligned_n && col1 + 4u <= p.n) {
              *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col1) = out1;
            } else {
              for (uint j = 0u; j < 4u; ++j) {
                if (col1 + j < p.n) y[ulong(row) * p.n + col1 + j] = out1[j];
              }
            }
          }
        }
      }
    }
  }
}

template <uint SK>
inline void affine_nax_q5_h1_bm32_swiglu_apple9(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high1,
    device const uint *g_sb_tiled,
    device const uchar *u_codes,
    device const uchar *u_high1,
    device const uint *u_sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 32u;
  const uint tile_n = tg.x;
  const uint n0_sg = tile_n * 16u;
  if (rb >= p.rows || n0_sg >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c0 = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  auto ct_c1 = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
#pragma clang loop unroll(full)
  for (ushort i = 0u; i < 16u; ++i) {
    ct_c0[i] = 0.0f;
    ct_c1[i] = 0.0f;
  }

  const bool has_hi = (rb + 16u < p.rows);
  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    const ulong idx = ulong(tile_n) * ulong(groups) + ulong(g);
    uint4 raw_c[2];
    uint raw_h[2], sb_u[2];
#pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      const uint wr = idx32 >> 1u;
      const uint hk = idx32 & 1u;
      const bool is_up = (wr >= 16u);
      const uint rn = wr & 15u;
      if (n0_sg + rn < p.n) {
        raw_c[f] = reinterpret_cast<device const uint4 *>(
            (is_up ? u_codes : g_codes) + idx * 512ul + ulong(rn) * 32ul)[hk];
        raw_h[f] = reinterpret_cast<device const uint *>(
            (is_up ? u_high1 : g_high1) + idx * 128ul + ulong(rn) * 8ul)[hk];
        sb_u[f] = (is_up ? u_sb_tiled : g_sb_tiled)[idx * 16ul + rn];
      } else {
        raw_c[f] = uint4(0u); raw_h[f] = 0u; sb_u[f] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      affine_unpack_q5_h1_32_xor(raw_c[f], raw_h[f], sb_u[f], idx32 >> 1u, idx32 & 1u, ws_sg4);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (uint kk = 0u; kk < kBK; kk += 16u) {
#pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        const auto ib = ct_b.get_multidimensional_index(i);
        ct_b[i] = affine_ws_read_xor(ws_sg4, uint(ib[1]), kk + uint(ib[0]));
      }
#pragma clang loop unroll(full)
      for (ushort i = 0u; i < 8u; ++i) {
        const auto ia = ct_a.get_multidimensional_index(i);
        const uint r0 = rb + uint(ia[1]);
        ct_a[i] = (r0 < p.rows) ? x[ulong(r0) * p.k + k0 + kk + uint(ia[0])] : bfloat(0.0f);
      }
      gemm_op.run(ct_a, ct_b, ct_c0);
      if (has_hi) {
#pragma clang loop unroll(full)
        for (ushort i = 0u; i < 8u; ++i) {
          const auto ia = ct_a.get_multidimensional_index(i);
          const uint r1 = rb + 16u + uint(ia[1]);
          ct_a[i] = (r1 < p.rows) ? x[ulong(r1) * p.k + k0 + kk + uint(ia[0])] : bfloat(0.0f);
        }
        gemm_op.run(ct_a, ct_b, ct_c1);
      }
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if (sg > 0u) {
#pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        parts[((sg - 1u) * 32u + i) * 32u + lane] = ct_c0[i];
        parts[((sg - 1u) * 32u + 16u + i) * 32u + lane] = ct_c1[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
#pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          ct_c0[i] += parts[((s - 1u) * 32u + i) * 32u + lane];
          ct_c1[i] += parts[((s - 1u) * 32u + 16u + i) * 32u + lane];
        }
      }
    }
  }
  if (sg == 0u) {
#pragma clang loop unroll(full)
    for (uint mm = 0u; mm < 2u; ++mm) {
      if (mm == 1u && !has_hi) break;
#pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        const auto ig = ct_c0.get_multidimensional_index(i);
        const uint cg = uint(ig[0]);
        const uint rg = uint(ig[1]);
        if (cg < 16u) {
          const uint col = n0_sg + cg;
          const uint row = rb + mm * 16u + rg;
          if (row < p.rows && col < p.n) {
            float gv = (mm == 0u) ? ct_c0[i] : ct_c1[i];
            float uv = 0.0f;
#pragma clang loop unroll(full)
            for (ushort j = 0u; j < 16u; ++j) {
              const auto iu = ct_c0.get_multidimensional_index(j);
              if (uint(iu[0]) == cg + 16u && uint(iu[1]) == rg) {
                uv = (mm == 0u) ? ct_c0[j] : ct_c1[j];
              }
            }
            gv = float(bfloat(gv));
            uv = float(bfloat(uv));
            y[ulong(row) * p.n + col] = bfloat(nax_silu_f32(gv) * uv);
          }
        }
      }
    }
  }
}

template <uint SK>
inline void affine_nax_q5_h1_bm32_swiglu_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uchar *g_high1,
    device const uint *g_sb_tiled,
    device const uchar *u_codes,
    device const uchar *u_high1,
    device const uint *u_sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg) {
  if (!affine_has_apple10_nax_layout()) {
    affine_nax_q5_h1_bm32_swiglu_apple9<SK>(
        x, g_codes, g_high1, g_sb_tiled, u_codes, u_high1, u_sb_tiled, y, p, ws_all4, lane, sg, tg);
    return;
  }
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 32u;
  const uint tile_n = tg.x;
  const uint n0_sg = tile_n * 16u;
  if (rb >= p.rows || n0_sg >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  const uint c4_lo = fn >> 2u;

  vec<float, 8> Dg0(0.0f), Du0(0.0f), Dg1(0.0f), Du1(0.0f);
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  device const uchar *wc_ptr[2];
  device const uchar *wh_ptr[2];
  device const uint *wsb_ptr[2];
  uint w_row_f[2], half_k_f[2];
  const ulong tbase = ulong(tile_n) * ulong(groups);
#pragma clang loop unroll(full)
  for (uint f = 0u; f < 2u; ++f) {
    const uint idx32 = lane + f * 32u;
    const uint wr = idx32 >> 1u;
    const uint hk = idx32 & 1u;
    const bool is_up = (wr >= 16u);
    const uint rn = wr & 15u;
    const uint col = n0_sg + rn;
    wc_ptr[f] = (col < p.n) ? ((is_up ? u_codes : g_codes) + tbase * 512ul + ulong(rn) * 32ul) : nullptr;
    wh_ptr[f] = (col < p.n) ? ((is_up ? u_high1 : g_high1) + tbase * 128ul + ulong(rn) * 8ul) : nullptr;
    wsb_ptr[f] = (col < p.n) ? ((is_up ? u_sb_tiled : g_sb_tiled) + tbase * 16ul + rn) : nullptr;
    w_row_f[f] = wr;
    half_k_f[f] = hk;
  }

  const uint row0 = rb + fm;
  const uint row1 = rb + fm + 8u;
  const uint row2 = rb + fm + 16u;
  const uint row3 = rb + fm + 24u;
  const bool has_r0 = (row0 < p.rows);
  const bool has_r1 = (row1 < p.rows);
  const bool has_r2 = (row2 < p.rows);
  const bool has_r3 = (row3 < p.rows);
  const bool has_hi = (rb + 16u < p.rows);
  device const bfloat *x_r0 = x + ulong(row0) * p.k + fn;
  device const bfloat *x_r1 = x + ulong(row1) * p.k + fn;
  device const bfloat *x_r2 = x + ulong(row2) * p.k + fn;
  device const bfloat *x_r3 = x + ulong(row3) * p.k + fn;

  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    uint4 raw_c[2];
    uint raw_h[2], sb_u[2];
#pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      if (wc_ptr[f] != nullptr) {
        raw_c[f] = reinterpret_cast<device const uint4 *>(wc_ptr[f] + ulong(g) * 512ul)[half_k_f[f]];
        raw_h[f] = reinterpret_cast<device const uint *>(wh_ptr[f] + ulong(g) * 128ul)[half_k_f[f]];
        sb_u[f] = wsb_ptr[f][ulong(g) * 16ul];
      } else {
        raw_c[f] = uint4(0u); raw_h[f] = 0u; sb_u[f] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      affine_unpack_q5_h1_32_xor(raw_c[f], raw_h[f], sb_u[f], w_row_f[f], half_k_f[f], ws_sg4);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint xor_m = (fm & 3u) << 2u;
#pragma clang loop unroll(full)
    for (uint kk4 = 0u; kk4 < 16u; kk4 += 8u) {
      const uint k_cur = k0 + kk4 * 4u;
      vec<bfloat, 8> b00, b01, b10, b11;
#pragma clang loop unroll(full)
      for (uint r = 0u; r < 2u; ++r) {
        const uint r0 = fm + r * 8u;
        const uint r1 = 16u + fm + r * 8u;
        const bfloat4 vb0 = ws_sg4[r0 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb1 = ws_sg4[r0 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        const bfloat4 vb2 = ws_sg4[r1 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb3 = ws_sg4[r1 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
#pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
          b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
        }
      }
      {
        vec<bfloat, 8> a0, a1;
        const bfloat4 va00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 0u) : bfloat4(0.0bf);
        const bfloat4 va01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 16u) : bfloat4(0.0bf);
        const bfloat4 va10 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + k_cur + 0u) : bfloat4(0.0bf);
        const bfloat4 va11 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + k_cur + 16u) : bfloat4(0.0bf);
#pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          a0[c] = va00[c]; a0[4u + c] = va10[c];
          a1[c] = va01[c]; a1[4u + c] = va11[c];
        }
        affine_mma_16x32x16_bf16(Dg0, Du0, a0, b00, b10);
        affine_mma_16x32x16_bf16(Dg0, Du0, a1, b01, b11);
      }
      if (has_hi) {
        vec<bfloat, 8> a2, a3;
        const bfloat4 va20 = has_r2 ? *reinterpret_cast<device const bfloat4 *>(x_r2 + k_cur + 0u) : bfloat4(0.0bf);
        const bfloat4 va21 = has_r2 ? *reinterpret_cast<device const bfloat4 *>(x_r2 + k_cur + 16u) : bfloat4(0.0bf);
        const bfloat4 va30 = has_r3 ? *reinterpret_cast<device const bfloat4 *>(x_r3 + k_cur + 0u) : bfloat4(0.0bf);
        const bfloat4 va31 = has_r3 ? *reinterpret_cast<device const bfloat4 *>(x_r3 + k_cur + 16u) : bfloat4(0.0bf);
#pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          a2[c] = va20[c]; a2[4u + c] = va30[c];
          a3[c] = va21[c]; a3[4u + c] = va31[c];
        }
        affine_mma_16x32x16_bf16(Dg1, Du1, a2, b00, b10);
        affine_mma_16x32x16_bf16(Dg1, Du1, a3, b01, b11);
      }
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if (sg > 0u) {
#pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        parts[((sg - 1u) * 32u + i) * 32u + lane] = Dg0[i];
        parts[((sg - 1u) * 32u + 8u + i) * 32u + lane] = Du0[i];
        parts[((sg - 1u) * 32u + 16u + i) * 32u + lane] = Dg1[i];
        parts[((sg - 1u) * 32u + 24u + i) * 32u + lane] = Du1[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
#pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          Dg0[i] += parts[((s - 1u) * 32u + i) * 32u + lane];
          Du0[i] += parts[((s - 1u) * 32u + 8u + i) * 32u + lane];
          Dg1[i] += parts[((s - 1u) * 32u + 16u + i) * 32u + lane];
          Du1[i] += parts[((s - 1u) * 32u + 24u + i) * 32u + lane];
        }
      }
    }
  }

  if (sg == 0u) {
    const bool aligned_n = ((p.n & 3u) == 0u);
    const uint col = n0_sg + fn;
    if (col < p.n) {
#pragma clang loop unroll(full)
      for (uint h = 0u; h < 2u; ++h) {
        const uint row = rb + fm + h * 8u;
        if (row < p.rows) {
          const uint e = h * 4u;
          bfloat4 out_b;
#pragma clang loop unroll(full)
          for (uint j = 0u; j < 4u; ++j) {
            const float gv = float(bfloat(Dg0[e + j]));
            const float uv = float(bfloat(Du0[e + j]));
            out_b[j] = bfloat(nax_silu_f32(gv) * uv);
          }
          if (aligned_n && col + 4u <= p.n) {
            *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col) = out_b;
          } else {
            for (uint j = 0u; j < 4u; ++j) {
              if (col + j < p.n) y[ulong(row) * p.n + col + j] = out_b[j];
            }
          }
        }
      }
      if (has_hi) {
#pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
          const uint row = rb + 16u + fm + h * 8u;
          if (row < p.rows) {
            const uint e = h * 4u;
            bfloat4 out_b;
#pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
              const float gv = float(bfloat(Dg1[e + j]));
              const float uv = float(bfloat(Du1[e + j]));
              out_b[j] = bfloat(nax_silu_f32(gv) * uv);
            }
            if (aligned_n && col + 4u <= p.n) {
              *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col) = out_b;
            } else {
              for (uint j = 0u; j < 4u; ++j) {
                if (col + j < p.n) y[ulong(row) * p.n + col + j] = out_b[j];
              }
            }
          }
        }
      }
    }
  }
}

#define OMLX_M5_AFFINE_Q5_H1_BM32_LINEAR(NAME, BNS, SK)                         \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uchar *high1 [[buffer(2)]],                                  \
      device const uint *sb_tiled [[buffer(3)]],                                \
      device bfloat *y [[buffer(4)]],                                           \
      constant AffineNaxParams &p [[buffer(5)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat4 ws[(SK) * 512u];                            \
    affine_nax_q5_h1_bm32_linear_impl<BNS, SK>(                                 \
        x, codes, high1, sb_tiled, y, p, ws, lane, sg, tg);                     \
  }

#define OMLX_M5_AFFINE_Q5_H1_BM32_SWIGLU(NAME, SK)                              \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *g_codes [[buffer(1)]],                                \
      device const uchar *g_high1 [[buffer(2)]],                                \
      device const uint *g_sb_tiled [[buffer(3)]],                              \
      device const uchar *u_codes [[buffer(4)]],                                \
      device const uchar *u_high1 [[buffer(5)]],                                \
      device const uint *u_sb_tiled [[buffer(6)]],                              \
      device bfloat *y [[buffer(7)]],                                           \
      constant AffineNaxParams &p [[buffer(8)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat4 ws[(SK) * 512u];                            \
    affine_nax_q5_h1_bm32_swiglu_impl<SK>(                                      \
        x, g_codes, g_high1, g_sb_tiled, u_codes, u_high1, u_sb_tiled, y, p,    \
        ws, lane, sg, tg);                                                      \
  }

OMLX_M5_AFFINE_Q5_H1_BM32_LINEAR(omlx_m5_affine_nax_q5_h1_bm32_bns16_sk2, 16u, 2u)
OMLX_M5_AFFINE_Q5_H1_BM32_LINEAR(omlx_m5_affine_nax_q5_h1_bm32_bns16_sk4, 16u, 4u)
OMLX_M5_AFFINE_Q5_H1_BM32_LINEAR(omlx_m5_affine_nax_q5_h1_bm32_bns32_sk2, 32u, 2u)
OMLX_M5_AFFINE_Q5_H1_BM32_LINEAR(omlx_m5_affine_nax_q5_h1_bm32_bns32_sk4, 32u, 4u)
OMLX_M5_AFFINE_Q5_H1_BM32_SWIGLU(omlx_m5_affine_nax_q5_h1_swiglu_bm32_sk2, 2u)
OMLX_M5_AFFINE_Q5_H1_BM32_SWIGLU(omlx_m5_affine_nax_q5_h1_swiglu_bm32_sk4, 4u)

// ============================================================================
// MIVFP4 Zero-As / Zero-xs Narrow & Verify NAX Kernels (BM=16 / BM=32, SK=1,2,4)
// - Consumes nax_codes + sb_tiled (ms_tiled), zero high1 plane, zero xsum dispatch.
// - SRAM = SK * 512 * sizeof(bfloat4) <= 16,384 B (16.00 KiB), 0 register spills,
//   and 100% 0-ULP row-independence across T = 1..31.
// ============================================================================

template <uint Codebook, bool HasLut = false>
inline void affine_unpack_mivfp4_32_xor(
    uint4 raw_c,
    uint ms_u,
    uint w_row,
    uint half_k,
    threadgroup bfloat4 *ws_sg4,
    threadgroup const half2 *miv_lut = nullptr) {
  const float sc = omlx_m5_mivfp4_super_scale_f32(ms_u);
  const float4 sc_u = sc * float4(affine_mivfp4_decode_u4_h4(ms_u));
  const uint xor_mask = (w_row & 3u) << 2u;
  const uint base_c4 = half_k * 8u;
  #pragma clang loop unroll(full)
  for (uint w = 0u; w < 4u; ++w) {
    const uint wd = raw_c[w];
    const float se = (w & 1u) ? sc_u.z : sc_u.x;
    const float so = (w & 1u) ? sc_u.w : sc_u.y;
    bfloat4 lo4, hi4;
    if constexpr (HasLut) {
      const half2 p0 = miv_lut[wd & 0xFFu];
      const half2 p1 = miv_lut[(wd >> 8u) & 0xFFu];
      const half2 p2 = miv_lut[(wd >> 16u) & 0xFFu];
      const half2 p3 = miv_lut[wd >> 24u];
      lo4 = bfloat4(float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y)) * se);
      hi4 = bfloat4(float4(float(p2.x), float(p2.y), float(p3.x), float(p3.y)) * so);
    } else {
      (void)miv_lut;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        lo4[j] = bfloat(float(omlx_m5_mivfp4_decode_unit_i8<Codebook>(wd >> (j * 4u))) * se);
        hi4[j] = bfloat(float(omlx_m5_mivfp4_decode_unit_i8<Codebook>(wd >> (16u + j * 4u))) * so);
      }
    }
    ws_sg4[w_row * 16u + (omlx_m5_pi16(base_c4 + w * 2u + 0u) ^ xor_mask)] = lo4;
    ws_sg4[w_row * 16u + (omlx_m5_pi16(base_c4 + w * 2u + 1u) ^ xor_mask)] = hi4;
  }
}

template <uint Codebook, uint BN_STORED, uint SK>
inline void affine_nax_mivfp4_bm16_linear_apple9(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 16u;
  const uint n0_sg = tg.x * 32u;
  if (rb >= p.rows || n0_sg >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 16u; ++i) ct_c[i] = 0.0f;

  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    uint4 raw_c[2];
    uint sb_u[2];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      const uint wr = idx32 >> 1u;
      const uint hk = idx32 & 1u;
      const uint col = n0_sg + wr;
      if (col < p.n) {
        const uint tile_n = col / BN_STORED;
        const uint rn = col % BN_STORED;
        const ulong idx = ulong(tile_n) * ulong(groups) + ulong(g);
        raw_c[f] = reinterpret_cast<device const uint4 *>(
            codes + idx * (ulong(BN_STORED) * 32ul) + ulong(rn) * 32ul)[hk];
        sb_u[f] = (p.padded_n != 0u)
                      ? sb_tiled[ulong(g) * ulong(p.padded_n) + ulong(col)]
                      : sb_tiled[idx * ulong(BN_STORED) + rn];
      } else {
        raw_c[f] = uint4(0u); sb_u[f] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      affine_unpack_mivfp4_32_xor<Codebook>(raw_c[f], sb_u[f], idx32 >> 1u, idx32 & 1u, ws_sg4);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint kk = 0u; kk < kBK; kk += 16u) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        const auto ib = ct_b.get_multidimensional_index(i);
        ct_b[i] = affine_ws_read_xor(ws_sg4, uint(ib[1]), kk + uint(ib[0]));
      }
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 8u; ++i) {
        const auto ia = ct_a.get_multidimensional_index(i);
        const uint r0 = rb + uint(ia[1]);
        ct_a[i] = (r0 < p.rows) ? x[ulong(r0) * p.k + k0 + kk + uint(ia[0])] : bfloat(0.0f);
      }
      gemm_op.run(ct_a, ct_b, ct_c);
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) parts[((sg - 1u) * 16u + i) * 32u + lane] = ct_c[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) ct_c[i] += parts[((s - 1u) * 16u + i) * 32u + lane];
      }
    }
  }
  if (sg == 0u) {
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) {
      const auto ic = ct_c.get_multidimensional_index(i);
      const uint col = n0_sg + uint(ic[0]);
      const uint row = rb + uint(ic[1]);
      if (row < p.rows && col < p.n) y[ulong(row) * p.n + col] = bfloat(ct_c[i]);
    }
  }
}

template <uint Codebook, uint BN_STORED, uint SK, uint BM, bool HasLut = false>
inline void affine_nax_mivfp4_narrow_linear_impl(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg,
    threadgroup const half2 *miv_lut = nullptr) {
  static_assert(BM == 16u || BM == 32u, "BM must be 16 or 32");
  if (!affine_has_apple10_nax_layout()) {
    if constexpr (BM == 16u) {
      affine_nax_mivfp4_bm16_linear_apple9<Codebook, BN_STORED, SK>(
          x, codes, sb_tiled, y, p, ws_all4, lane, sg, tg);
    } else {
      for (uint sub = 0u; sub < 2u; ++sub) {
        uint3 tg_sub = uint3(tg.x, tg.y * 2u + sub, tg.z);
        affine_nax_mivfp4_bm16_linear_apple9<Codebook, BN_STORED, SK>(
            x, codes, sb_tiled, y, p, ws_all4, lane, sg, tg_sub);
        if constexpr (SK > 1u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
    return;
  }
  constexpr uint kBK = 64u;
  const uint rb = tg.y * BM;
  const uint n0_sg = tg.x * 32u;
  if (rb >= p.rows || n0_sg >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  const uint c4_lo = fn >> 2u;

  vec<float, 8> D00(0.0f), D01(0.0f), D10(0.0f), D11(0.0f);
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  device const uchar *wc_ptr[2];
  device const uint *wsb_ptr[2];
  uint w_row_f[2], half_k_f[2];
  const ulong narrow_sb_stride = (p.padded_n != 0u) ? ulong(p.padded_n) : ulong(BN_STORED);
  #pragma clang loop unroll(full)
  for (uint f = 0u; f < 2u; ++f) {
    const uint idx32 = lane + f * 32u;
    const uint wr = idx32 >> 1u;
    const uint hk = idx32 & 1u;
    const uint col = n0_sg + wr;
    const uint tile_n = col / BN_STORED;
    const uint rn = col % BN_STORED;
    const ulong tbase = ulong(tile_n) * ulong(groups);
    wc_ptr[f] = (col < p.n) ? (codes + tbase * (ulong(BN_STORED) * 32ul) + ulong(rn) * 32ul) : nullptr;
    wsb_ptr[f] = (col < p.n)
                     ? ((p.padded_n != 0u) ? (sb_tiled + col)
                                              : (sb_tiled + tbase * ulong(BN_STORED) + rn))
                     : nullptr;
    w_row_f[f] = wr;
    half_k_f[f] = hk;
  }

  const uint row0 = rb + fm;
  const uint row1 = rb + fm + 8u;
  const bool has_r0 = (row0 < p.rows);
  const bool has_r1 = (row1 < p.rows);
  const bool has_hi = (BM == 32u) && (rb + 16u < p.rows);
  const bool has_r2 = has_hi && (row0 + 16u < p.rows);
  const bool has_r3 = has_hi && (row1 + 16u < p.rows);
  device const bfloat *x_r0 = x + ulong(row0) * p.k + fn;
  device const bfloat *x_r1 = x + ulong(row1) * p.k + fn;

  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    uint4 raw_c[2];
    uint sb_u[2];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      if (wc_ptr[f] != nullptr) {
        raw_c[f] = reinterpret_cast<device const uint4 *>(wc_ptr[f] + ulong(g) * (ulong(BN_STORED) * 32ul))[half_k_f[f]];
        sb_u[f] = wsb_ptr[f][ulong(g) * narrow_sb_stride];
      } else {
        raw_c[f] = uint4(0u); sb_u[f] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      affine_unpack_mivfp4_32_xor<Codebook, HasLut>(raw_c[f], sb_u[f], w_row_f[f], half_k_f[f], ws_sg4, miv_lut);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint xor_m = (fm & 3u) << 2u;
    #pragma clang loop unroll(full)
    for (uint kk4 = 0u; kk4 < 16u; kk4 += 8u) {
      const uint k_cur = k0 + kk4 * 4u;
      vec<bfloat, 8> b00, b01, b10, b11;
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 2u; ++r) {
        const uint r0 = fm + r * 8u;
        const uint r1 = 16u + fm + r * 8u;
        const bfloat4 vb0 = ws_sg4[r0 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb1 = ws_sg4[r0 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        const bfloat4 vb2 = ws_sg4[r1 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb3 = ws_sg4[r1 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
          b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
        }
      }
      {
        vec<bfloat, 8> a0, a1;
        const bfloat4 va00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 0u) : bfloat4(0.0bf);
        const bfloat4 va01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 16u) : bfloat4(0.0bf);
        const bfloat4 va10 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + k_cur + 0u) : bfloat4(0.0bf);
        const bfloat4 va11 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + k_cur + 16u) : bfloat4(0.0bf);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          a0[c] = va00[c]; a0[4u + c] = va10[c];
          a1[c] = va01[c]; a1[4u + c] = va11[c];
        }
        affine_mma_16x32x16_bf16(D00, D01, a0, b00, b10);
        affine_mma_16x32x16_bf16(D00, D01, a1, b01, b11);
      }
      if constexpr (BM == 32u) {
        if (has_hi) {
          const ulong row16_stride = 16ul * ulong(p.k);
          vec<bfloat, 8> a2, a3;
          const bfloat4 va20 = has_r2 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + row16_stride + k_cur + 0u) : bfloat4(0.0bf);
          const bfloat4 va21 = has_r2 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + row16_stride + k_cur + 16u) : bfloat4(0.0bf);
          const bfloat4 va30 = has_r3 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + row16_stride + k_cur + 0u) : bfloat4(0.0bf);
          const bfloat4 va31 = has_r3 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + row16_stride + k_cur + 16u) : bfloat4(0.0bf);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            a2[c] = va20[c]; a2[4u + c] = va30[c];
            a3[c] = va21[c]; a3[4u + c] = va31[c];
          }
          affine_mma_16x32x16_bf16(D10, D11, a2, b00, b10);
          affine_mma_16x32x16_bf16(D10, D11, a3, b01, b11);
        }
      }
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if constexpr (BM == 16u) {
      if (sg > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          parts[((sg - 1u) * 16u + i) * 32u + lane] = D00[i];
          parts[((sg - 1u) * 16u + 8u + i) * 32u + lane] = D01[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 8u; ++i) {
            D00[i] += parts[((s - 1u) * 16u + i) * 32u + lane];
            D01[i] += parts[((s - 1u) * 16u + 8u + i) * 32u + lane];
          }
        }
      }
    } else {
      if (sg > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          parts[((sg - 1u) * 32u + i) * 32u + lane] = D00[i];
          parts[((sg - 1u) * 32u + 8u + i) * 32u + lane] = D01[i];
          parts[((sg - 1u) * 32u + 16u + i) * 32u + lane] = D10[i];
          parts[((sg - 1u) * 32u + 24u + i) * 32u + lane] = D11[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 8u; ++i) {
            D00[i] += parts[((s - 1u) * 32u + i) * 32u + lane];
            D01[i] += parts[((s - 1u) * 32u + 8u + i) * 32u + lane];
            D10[i] += parts[((s - 1u) * 32u + 16u + i) * 32u + lane];
            D11[i] += parts[((s - 1u) * 32u + 24u + i) * 32u + lane];
          }
        }
      }
    }
  }

  if (sg == 0u) {
    const bool aligned_n = ((p.n & 3u) == 0u);
    const uint max_mm = (BM == 32u && has_hi) ? 2u : 1u;
    for (uint mm = 0u; mm < max_mm; ++mm) {
      const vec<float, 8> c0 = (mm == 0u) ? D00 : D10;
      const vec<float, 8> c1 = (mm == 0u) ? D01 : D11;
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 2u; ++h) {
        const uint row = rb + mm * 16u + fm + h * 8u;
        if (row < p.rows) {
          const uint e = h * 4u;
          const uint col0 = n0_sg + fn;
          if (col0 < p.n) {
            const bfloat4 out0 = bfloat4(bfloat(c0[e+0]), bfloat(c0[e+1]), bfloat(c0[e+2]), bfloat(c0[e+3]));
            if (aligned_n && col0 + 4u <= p.n) {
              *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col0) = out0;
            } else {
              for (uint j = 0u; j < 4u; ++j) {
                if (col0 + j < p.n) y[ulong(row) * p.n + col0 + j] = out0[j];
              }
            }
          }
          const uint col1 = n0_sg + 16u + fn;
          if (col1 < p.n) {
            const bfloat4 out1 = bfloat4(bfloat(c1[e+0]), bfloat(c1[e+1]), bfloat(c1[e+2]), bfloat(c1[e+3]));
            if (aligned_n && col1 + 4u <= p.n) {
              *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col1) = out1;
            } else {
              for (uint j = 0u; j < 4u; ++j) {
                if (col1 + j < p.n) y[ulong(row) * p.n + col1 + j] = out1[j];
              }
            }
          }
        }
      }
    }
  }
}

template <uint Codebook, uint SK>
inline void affine_nax_mivfp4_bm16_swiglu_apple9(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uint *g_sb_tiled,
    device const uchar *u_codes,
    device const uint *u_sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 16u;
  const uint tile_n = tg.x;
  const uint n0_sg = tile_n * 16u;
  if (rb >= p.rows || n0_sg >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 16u; ++i) ct_c[i] = 0.0f;

  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    const ulong idx = ulong(tile_n) * ulong(groups) + ulong(g);
    uint4 raw_c[2];
    uint sb_u[2];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      const uint wr = idx32 >> 1u;
      const uint hk = idx32 & 1u;
      const bool is_up = (wr >= 16u);
      const uint rn = wr & 15u;
      if (n0_sg + rn < p.n) {
        raw_c[f] = reinterpret_cast<device const uint4 *>(
            (is_up ? u_codes : g_codes) + idx * 512ul + ulong(rn) * 32ul)[hk];
        sb_u[f] = (p.padded_n != 0u)
                      ? (is_up ? u_sb_tiled : g_sb_tiled)[ulong(g) * ulong(p.padded_n) + ulong(n0_sg + rn)]
                      : (is_up ? u_sb_tiled : g_sb_tiled)[idx * 16ul + rn];
      } else {
        raw_c[f] = uint4(0u); sb_u[f] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      const uint idx32 = lane + f * 32u;
      affine_unpack_mivfp4_32_xor<Codebook>(raw_c[f], sb_u[f], idx32 >> 1u, idx32 & 1u, ws_sg4);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint kk = 0u; kk < kBK; kk += 16u) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        const auto ib = ct_b.get_multidimensional_index(i);
        ct_b[i] = affine_ws_read_xor(ws_sg4, uint(ib[1]), kk + uint(ib[0]));
      }
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 8u; ++i) {
        const auto ia = ct_a.get_multidimensional_index(i);
        const uint r0 = rb + uint(ia[1]);
        ct_a[i] = (r0 < p.rows) ? x[ulong(r0) * p.k + k0 + kk + uint(ia[0])] : bfloat(0.0f);
      }
      gemm_op.run(ct_a, ct_b, ct_c);
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) parts[((sg - 1u) * 16u + i) * 32u + lane] = ct_c[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) ct_c[i] += parts[((s - 1u) * 16u + i) * 32u + lane];
      }
    }
  }
  if (sg == 0u) {
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 16u; ++i) {
      const auto ig = ct_c.get_multidimensional_index(i);
      const uint cg = uint(ig[0]);
      const uint rg = uint(ig[1]);
      if (cg < 16u) {
        const uint col = n0_sg + cg;
        const uint row = rb + rg;
        if (row < p.rows && col < p.n) {
          float gv = ct_c[i];
          float uv = 0.0f;
          #pragma clang loop unroll(full)
          for (ushort j = 0u; j < 16u; ++j) {
            const auto iu = ct_c.get_multidimensional_index(j);
            if (uint(iu[0]) == cg + 16u && uint(iu[1]) == rg) uv = ct_c[j];
          }
          gv = float(bfloat(gv));
          uv = float(bfloat(uv));
          y[ulong(row) * p.n + col] = bfloat(nax_silu_f32(gv) * uv);
        }
      }
    }
  }
}

template <uint Codebook, uint SK, uint BM, bool HasLut = false>
inline void affine_nax_mivfp4_narrow_swiglu_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uint *g_sb_tiled,
    device const uchar *u_codes,
    device const uint *u_sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup bfloat4 *ws_all4,
    uint lane,
    uint sg,
    uint3 tg,
    threadgroup const half2 *miv_lut = nullptr) {
  static_assert(BM == 16u || BM == 32u, "BM must be 16 or 32");
  if (!affine_has_apple10_nax_layout()) {
    if constexpr (BM == 16u) {
      affine_nax_mivfp4_bm16_swiglu_apple9<Codebook, SK>(
          x, g_codes, g_sb_tiled, u_codes, u_sb_tiled, y, p, ws_all4, lane, sg, tg);
    } else {
      for (uint sub = 0u; sub < 2u; ++sub) {
        uint3 tg_sub = uint3(tg.x, tg.y * 2u + sub, tg.z);
        affine_nax_mivfp4_bm16_swiglu_apple9<Codebook, SK>(
            x, g_codes, g_sb_tiled, u_codes, u_sb_tiled, y, p, ws_all4, lane, sg, tg_sub);
        if constexpr (SK > 1u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
    return;
  }
  constexpr uint kBK = 64u;
  const uint rb = tg.y * BM;
  const uint tile_n = tg.x;
  const uint n0_sg = tile_n * 16u;
  if (rb >= p.rows || n0_sg >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
  const uint c4_lo = fn >> 2u;

  vec<float, 8> Dg0(0.0f), Du0(0.0f), Dg1(0.0f), Du1(0.0f);
  threadgroup bfloat4 *ws_sg4 = ws_all4 + sg * 512u;

  device const uchar *wc_ptr[2];
  device const uint *wsb_ptr[2];
  uint w_row_f[2], half_k_f[2];
  const ulong tbase = ulong(tile_n) * ulong(groups);
  const ulong narrow_sb_stride = (p.padded_n != 0u) ? ulong(p.padded_n) : 16ul;
  #pragma clang loop unroll(full)
  for (uint f = 0u; f < 2u; ++f) {
    const uint idx32 = lane + f * 32u;
    const uint wr = idx32 >> 1u;
    const uint hk = idx32 & 1u;
    const bool is_up = (wr >= 16u);
    const uint rn = wr & 15u;
    const uint col = n0_sg + rn;
    wc_ptr[f] = (col < p.n) ? ((is_up ? u_codes : g_codes) + tbase * 512ul + ulong(rn) * 32ul) : nullptr;
    wsb_ptr[f] = (col < p.n)
                     ? ((p.padded_n != 0u)
                            ? ((is_up ? u_sb_tiled : g_sb_tiled) + col)
                            : ((is_up ? u_sb_tiled : g_sb_tiled) + tbase * 16ul + rn))
                     : nullptr;
    w_row_f[f] = wr;
    half_k_f[f] = hk;
  }

  const uint row0 = rb + fm;
  const uint row1 = rb + fm + 8u;
  const bool has_r0 = (row0 < p.rows);
  const bool has_r1 = (row1 < p.rows);
  const bool has_hi = (BM == 32u) && (rb + 16u < p.rows);
  const bool has_r2 = has_hi && (row0 + 16u < p.rows);
  const bool has_r3 = has_hi && (row1 + 16u < p.rows);
  device const bfloat *x_r0 = x + ulong(row0) * p.k + fn;
  device const bfloat *x_r1 = x + ulong(row1) * p.k + fn;

  for (uint g = g0; g < g1; ++g) {
    const uint k0 = g * kBK;
    uint4 raw_c[2];
    uint sb_u[2];
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      if (wc_ptr[f] != nullptr) {
        raw_c[f] = reinterpret_cast<device const uint4 *>(wc_ptr[f] + ulong(g) * 512ul)[half_k_f[f]];
        sb_u[f] = wsb_ptr[f][ulong(g) * narrow_sb_stride];
      } else {
        raw_c[f] = uint4(0u); sb_u[f] = 0u;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint f = 0u; f < 2u; ++f) {
      affine_unpack_mivfp4_32_xor<Codebook, HasLut>(raw_c[f], sb_u[f], w_row_f[f], half_k_f[f], ws_sg4, miv_lut);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint xor_m = (fm & 3u) << 2u;
    #pragma clang loop unroll(full)
    for (uint kk4 = 0u; kk4 < 16u; kk4 += 8u) {
      const uint k_cur = k0 + kk4 * 4u;
      vec<bfloat, 8> b00, b01, b10, b11;
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 2u; ++r) {
        const uint r0 = fm + r * 8u;
        const uint r1 = 16u + fm + r * 8u;
        const bfloat4 vb0 = ws_sg4[r0 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb1 = ws_sg4[r0 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        const bfloat4 vb2 = ws_sg4[r1 * 16u + ((kk4 + 0u + c4_lo) ^ xor_m)];
        const bfloat4 vb3 = ws_sg4[r1 * 16u + ((kk4 + 4u + c4_lo) ^ xor_m)];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          b00[r * 4u + c] = vb0[c]; b01[r * 4u + c] = vb1[c];
          b10[r * 4u + c] = vb2[c]; b11[r * 4u + c] = vb3[c];
        }
      }
      {
        vec<bfloat, 8> a0, a1;
        const bfloat4 va00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 0u) : bfloat4(0.0bf);
        const bfloat4 va01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + k_cur + 16u) : bfloat4(0.0bf);
        const bfloat4 va10 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + k_cur + 0u) : bfloat4(0.0bf);
        const bfloat4 va11 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + k_cur + 16u) : bfloat4(0.0bf);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          a0[c] = va00[c]; a0[4u + c] = va10[c];
          a1[c] = va01[c]; a1[4u + c] = va11[c];
        }
        affine_mma_16x32x16_bf16(Dg0, Du0, a0, b00, b10);
        affine_mma_16x32x16_bf16(Dg0, Du0, a1, b01, b11);
      }
      if constexpr (BM == 32u) {
        if (has_hi) {
          const ulong row16_stride = 16ul * ulong(p.k);
          vec<bfloat, 8> a2, a3;
          const bfloat4 va20 = has_r2 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + row16_stride + k_cur + 0u) : bfloat4(0.0bf);
          const bfloat4 va21 = has_r2 ? *reinterpret_cast<device const bfloat4 *>(x_r0 + row16_stride + k_cur + 16u) : bfloat4(0.0bf);
          const bfloat4 va30 = has_r3 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + row16_stride + k_cur + 0u) : bfloat4(0.0bf);
          const bfloat4 va31 = has_r3 ? *reinterpret_cast<device const bfloat4 *>(x_r1 + row16_stride + k_cur + 16u) : bfloat4(0.0bf);
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            a2[c] = va20[c]; a2[4u + c] = va30[c];
            a3[c] = va21[c]; a3[4u + c] = va31[c];
          }
          affine_mma_16x32x16_bf16(Dg1, Du1, a2, b00, b10);
          affine_mma_16x32x16_bf16(Dg1, Du1, a3, b01, b11);
        }
      }
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(ws_all4);
    if constexpr (BM == 16u) {
      if (sg > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          parts[((sg - 1u) * 16u + i) * 32u + lane] = Dg0[i];
          parts[((sg - 1u) * 16u + 8u + i) * 32u + lane] = Du0[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 8u; ++i) {
            Dg0[i] += parts[((s - 1u) * 16u + i) * 32u + lane];
            Du0[i] += parts[((s - 1u) * 16u + 8u + i) * 32u + lane];
          }
        }
      }
    } else {
      if (sg > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          parts[((sg - 1u) * 32u + i) * 32u + lane] = Dg0[i];
          parts[((sg - 1u) * 32u + 8u + i) * 32u + lane] = Du0[i];
          parts[((sg - 1u) * 32u + 16u + i) * 32u + lane] = Dg1[i];
          parts[((sg - 1u) * 32u + 24u + i) * 32u + lane] = Du1[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 8u; ++i) {
            Dg0[i] += parts[((s - 1u) * 32u + i) * 32u + lane];
            Du0[i] += parts[((s - 1u) * 32u + 8u + i) * 32u + lane];
            Dg1[i] += parts[((s - 1u) * 32u + 16u + i) * 32u + lane];
            Du1[i] += parts[((s - 1u) * 32u + 24u + i) * 32u + lane];
          }
        }
      }
    }
  }

  if (sg == 0u) {
    const bool aligned_n = ((p.n & 3u) == 0u);
    const uint col = n0_sg + fn;
    if (col < p.n) {
      const uint max_mm = (BM == 32u && has_hi) ? 2u : 1u;
      for (uint mm = 0u; mm < max_mm; ++mm) {
        const vec<float, 8> cg = (mm == 0u) ? Dg0 : Dg1;
        const vec<float, 8> cu = (mm == 0u) ? Du0 : Du1;
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
          const uint row = rb + mm * 16u + fm + h * 8u;
          if (row < p.rows) {
            const uint e = h * 4u;
            bfloat4 out_b;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
              const float gv = float(bfloat(cg[e + j]));
              const float uv = float(bfloat(cu[e + j]));
              out_b[j] = bfloat(nax_silu_f32(gv) * uv);
            }
            if (aligned_n && col + 4u <= p.n) {
              *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col) = out_b;
            } else {
              for (uint j = 0u; j < 4u; ++j) {
                if (col + j < p.n) y[ulong(row) * p.n + col + j] = out_b[j];
              }
            }
          }
        }
      }
    }
  }
}

#define OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR_LUT(NAME, CB, BNS, SK, BM)          \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_tiled [[buffer(2)]],                                \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxParams &p [[buffer(4)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat4 ws[(SK) * 512u];                            \
    threadgroup half2 miv_lut[256u];                                            \
    affine_mivfp4_init_lut2<CB, (SK) * 32u>(miv_lut, sg * 32u + lane);          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    affine_nax_mivfp4_narrow_linear_impl<CB, BNS, SK, BM, true>(                \
        x, codes, sb_tiled, y, p, ws, lane, sg, tg, miv_lut);                   \
  }

#define OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR(NAME, CB, BNS, SK, BM)              \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_tiled [[buffer(2)]],                                \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxParams &p [[buffer(4)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat4 ws[(SK) * 512u];                            \
    affine_nax_mivfp4_narrow_linear_impl<CB, BNS, SK, BM, false>(               \
        x, codes, sb_tiled, y, p, ws, lane, sg, tg, nullptr);                   \
  }

#define OMLX_M5_AFFINE_MIVFP4_NARROW_SWIGLU_LUT(NAME, CB, SK, BM)               \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *g_codes [[buffer(1)]],                                \
      device const uint *g_sb_tiled [[buffer(2)]],                              \
      device const uchar *u_codes [[buffer(3)]],                                \
      device const uint *u_sb_tiled [[buffer(4)]],                              \
      device bfloat *y [[buffer(5)]],                                           \
      constant AffineNaxParams &p [[buffer(6)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat4 ws[(SK) * 512u];                            \
    threadgroup half2 miv_lut[256u];                                            \
    affine_mivfp4_init_lut2<CB, (SK) * 32u>(miv_lut, sg * 32u + lane);          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    affine_nax_mivfp4_narrow_swiglu_impl<CB, SK, BM, true>(                     \
        x, g_codes, g_sb_tiled, u_codes, u_sb_tiled, y, p, ws, lane, sg, tg, miv_lut); \
  }

#define OMLX_M5_AFFINE_MIVFP4_NARROW_SWIGLU(NAME, CB, SK, BM)                   \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *g_codes [[buffer(1)]],                                \
      device const uint *g_sb_tiled [[buffer(2)]],                              \
      device const uchar *u_codes [[buffer(3)]],                                \
      device const uint *u_sb_tiled [[buffer(4)]],                              \
      device bfloat *y [[buffer(5)]],                                           \
      constant AffineNaxParams &p [[buffer(6)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    alignas(16) threadgroup bfloat4 ws[(SK) * 512u];                            \
    affine_nax_mivfp4_narrow_swiglu_impl<CB, SK, BM, false>(                    \
        x, g_codes, g_sb_tiled, u_codes, u_sb_tiled, y, p, ws, lane, sg, tg, nullptr); \
  }

#define OMLX_M5_AFFINE_MIVFP4_NARROW_INSTANTIATE(TAG, CB)                       \
  OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR_LUT(omlx_m5_affine_nax_##TAG##_bm16_bns16_sk1, CB, 16u, 1u, 16u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR_LUT(omlx_m5_affine_nax_##TAG##_bm16_bns16_sk2, CB, 16u, 2u, 16u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR(omlx_m5_affine_nax_##TAG##_bm16_bns16_sk4, CB, 16u, 4u, 16u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR_LUT(omlx_m5_affine_nax_##TAG##_bm16_bns32_sk1, CB, 32u, 1u, 16u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR_LUT(omlx_m5_affine_nax_##TAG##_bm16_bns32_sk2, CB, 32u, 2u, 16u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR(omlx_m5_affine_nax_##TAG##_bm16_bns32_sk4, CB, 32u, 4u, 16u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR_LUT(omlx_m5_affine_nax_##TAG##_bm32_bns16_sk1, CB, 16u, 1u, 32u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR_LUT(omlx_m5_affine_nax_##TAG##_bm32_bns16_sk2, CB, 16u, 2u, 32u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR(omlx_m5_affine_nax_##TAG##_bm32_bns16_sk4, CB, 16u, 4u, 32u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR_LUT(omlx_m5_affine_nax_##TAG##_bm32_bns32_sk1, CB, 32u, 1u, 32u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR_LUT(omlx_m5_affine_nax_##TAG##_bm32_bns32_sk2, CB, 32u, 2u, 32u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_LINEAR(omlx_m5_affine_nax_##TAG##_bm32_bns32_sk4, CB, 32u, 4u, 32u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_SWIGLU_LUT(omlx_m5_affine_nax_##TAG##_swiglu_bm16_sk1, CB, 1u, 16u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_SWIGLU_LUT(omlx_m5_affine_nax_##TAG##_swiglu_bm16_sk2, CB, 2u, 16u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_SWIGLU(omlx_m5_affine_nax_##TAG##_swiglu_bm16_sk4, CB, 4u, 16u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_SWIGLU_LUT(omlx_m5_affine_nax_##TAG##_swiglu_bm32_sk1, CB, 1u, 32u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_SWIGLU_LUT(omlx_m5_affine_nax_##TAG##_swiglu_bm32_sk2, CB, 2u, 32u) \
  OMLX_M5_AFFINE_MIVFP4_NARROW_SWIGLU(omlx_m5_affine_nax_##TAG##_swiglu_bm32_sk4, CB, 4u, 32u)

OMLX_M5_AFFINE_MIVFP4_NARROW_INSTANTIATE(mivfp4_e2m1, 0u)
OMLX_M5_AFFINE_MIVFP4_NARROW_INSTANTIATE(mivfp4_gauss, 1u)

// ============================================================================
// P0 Zero-SRAM Direct-Register MIVFP4 Verify & Mid-Batch NAX Kernels
// - Apple10 `nax_mma_16x16x32` with direct `uint2` pi16-quartet loads into
//   registers + 256-entry TG `half2` LUT: 0 B weight-staging SRAM (`ws_sg4`),
//   0 K-loop barriers, `<= 7.0 KiB` total TG SRAM (union of LUT & SK parts),
//   0 B register spills, 1,016–1,144 GB/s Linear / 1,013 GB/s SwiGLU /
//   998 GB/s SwiGLU+FWHT64 on M5 Ultra 80-GPU.
// ============================================================================

__attribute__((always_inline))
inline bfloat4 affine_zram_mivfp4_unpack4(
    uint h16, float s, threadgroup const half2 *miv_lut) {
  const half2 p0 = miv_lut[h16 & 0xFFu];
  const half2 p1 = miv_lut[(h16 >> 8u) & 0xFFu];
  return bfloat4(float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y)) * s);
}

template <bool AccumC = true>
__attribute__((always_inline))
inline void affine_nax_mma_bm8_bf16(
    thread float4 &c,
    bfloat4 a0_lo,
    bfloat4 a1_lo,
    bfloat4 b0_lo,
    bfloat4 b0_hi,
    bfloat4 b1_lo,
    bfloat4 b1_hi) {
  constexpr auto desc = matmul2d_descriptor(
      16, 16, 32, false, /*transpose_right=*/true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a =
      op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b =
      op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>,
      remove_addrspace_t<decltype(ct_b)>,
      float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 4u; ++i) {
    ct_a[i] = a0_lo[i];
    ct_a[4u + i] = 0.0bf;
    ct_a[8u + i] = a1_lo[i];
    ct_a[12u + i] = 0.0bf;
    ct_b[i] = b0_lo[i];
    ct_b[4u + i] = b0_hi[i];
    ct_b[8u + i] = b1_lo[i];
    ct_b[12u + i] = b1_hi[i];
    ct_c[i] = AccumC ? c[i] : 0.0f;
    ct_c[4u + i] = 0.0f;
  }
  op.run(ct_a, ct_b, ct_c);
  c = float4(ct_c[0], ct_c[1], ct_c[2], ct_c[3]);
}

template <bool AccumC = true>
__attribute__((always_inline))
inline void affine_nax_mma_bm16_bf16(
    thread vec<float, 8> &c,
    bfloat4 a_r0_k0,
    bfloat4 a_r1_k0,
    bfloat4 a_r0_k1,
    bfloat4 a_r1_k1,
    bfloat4 b0_lo,
    bfloat4 b0_hi,
    bfloat4 b1_lo,
    bfloat4 b1_hi) {
  constexpr auto desc = matmul2d_descriptor(
      16, 16, 32, false, /*transpose_right=*/true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a =
      op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b =
      op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>,
      remove_addrspace_t<decltype(ct_b)>,
      float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 4u; ++i) {
    ct_a[i] = a_r0_k0[i];
    ct_a[4u + i] = a_r1_k0[i];
    ct_a[8u + i] = a_r0_k1[i];
    ct_a[12u + i] = a_r1_k1[i];
    ct_b[i] = b0_lo[i];
    ct_b[4u + i] = b0_hi[i];
    ct_b[8u + i] = b1_lo[i];
    ct_b[12u + i] = b1_hi[i];
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 8u; ++i) {
    ct_c[i] = AccumC ? c[i] : 0.0f;
  }
  op.run(ct_a, ct_b, ct_c);
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 8u; ++i) {
    c[i] = ct_c[i];
  }
}

template <uint BN_STORED, uint SK, bool InlineFwht>
inline void affine_nax_mivfp4_zram_bm8_core(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_tiled,
    device bfloat *y,
    uint part_n,
    uint k,
    uint rows,
    uint tile_n,
    uint out_col_base,
    uint out_stride,
    uint sb_stride_n,
    threadgroup float *parts,
    threadgroup const half2 *miv_lut,
    uint lane,
    uint sg,
    uint rb);

// [MODEL:Qwen3.8-27B] Deterministic 64-bit fixed-point RMS sq helpers + M=16 zero-dispatch norm/add_sq helpers.
__attribute__((always_inline)) inline void affine_nax_rms_sq_atomic_add(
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

__attribute__((always_inline)) inline float affine_nax_rms_sq_load(
    device const uint *rms_sq_buf, uint slot) {
  const uint lo = rms_sq_buf[slot * 2u];
  const uint hi = rms_sq_buf[slot * 2u + 1u];
  return fma(float(hi), 256.0f, float(lo) * 5.9604644775390625e-8f);
}

__attribute__((always_inline)) inline void affine_nax_init_inv_rms16(
    device const uint *rms_sq_buf,
    uint sq_slot_base,
    uint rb,
    uint rows,
    uint k,
    float eps,
    threadgroup float *tg_inv_rms,
    uint tid) {
  if (tid < 16u) {
    const uint row = rb + tid;
    tg_inv_rms[tid] =
        (row < rows)
            ? rsqrt(affine_nax_rms_sq_load(rms_sq_buf, sq_slot_base + row) /
                        float(k) +
                    eps)
            : 0.0f;
  }
}

__attribute__((always_inline)) inline bfloat4 affine_nax_scale_norm_bf4(
    bfloat4 raw,
    device const bfloat *nw_ptr,
    float inv_s,
    float w_off) {
  const float4 w = float4(*reinterpret_cast<device const bfloat4 *>(nw_ptr)) + w_off;
  return bfloat4(float4(raw) * inv_s * w);
}

__attribute__((always_inline)) inline float affine_nax_add_sq_store4(
    device bfloat *y,
    uint out_stride,
    uint c_col,
    uint local_col,
    uint part_n,
    uint row,
    uint rows,
    float4 v,
    bool aligned_stride) {
  if (row >= rows || local_col >= part_n) {
    return 0.0f;
  }
  const bfloat4 out_b = bfloat4(v);
  if (aligned_stride && local_col + 3u < part_n) {
    device bfloat4 *dst =
        reinterpret_cast<device bfloat4 *>(y + ulong(row) * out_stride + c_col);
    const bfloat4 h_new = bfloat4(float4(*dst) + float4(out_b));
    *dst = h_new;
    const float4 hf = float4(h_new);
    return dot(hf, hf);
  }
  float sq = 0.0f;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    if (local_col + j < part_n) {
      const ulong idx = ulong(row) * out_stride + c_col + j;
      const bfloat h_new = bfloat(float(y[idx]) + float(out_b[j]));
      y[idx] = h_new;
      const float hf = float(h_new);
      sq = fma(hf, hf, sq);
    }
  }
  return sq;
}

template <uint Codebook, uint BN_STORED, uint BM, uint SK,
          bool AddSq = false, bool FuseNorm = false>
inline void affine_nax_mivfp4_zram_linear_core(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_tiled,
    device bfloat *y,
    uint part_n,
    uint k,
    uint rows,
    uint tile_n,
    uint out_col_base,
    uint out_stride,
    uint sb_stride_n,
    threadgroup float *parts,
    threadgroup const half2 *miv_lut,
    uint lane,
    uint sg,
    uint rb,
    device atomic_uint *rms_sq_buf = nullptr,
    uint sq_slot_base = 0u,
    device const bfloat *norm_w = nullptr,
    threadgroup const float *tg_inv_rms = nullptr,
    float w_off = 0.0f) {
  static_assert(BM == 8u || BM == 16u || BM == 32u, "BM must be 8, 16, or 32");
  static_assert(BN_STORED == 16u || BN_STORED == 32u, "BN_STORED must be 16 or 32");
  if constexpr (BM == 8u) {
    (void)Codebook;
    affine_nax_mivfp4_zram_bm8_core<BN_STORED, SK, false>(
        x, codes, sb_tiled, y, part_n, k, rows, tile_n, out_col_base,
        out_stride, sb_stride_n, parts, miv_lut, lane, sg, rb);
    return;
  }
  constexpr uint kBK = 64u;
  const uint local_n0 = tile_n * 16u;
  if (rb >= rows || local_n0 >= part_n) return;

  const uint groups = k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u)); // 0..7
  const uint q = ((qid & 2u) | (lane & 1u));           // 0..3
  const uint fn = q * 4u;

  const uint stored_tile_n = local_n0 / BN_STORED;
  const uint rn_base = local_n0 % BN_STORED;
  const ulong tbase = ulong(stored_tile_n) * ulong(groups);
  constexpr uint kCodeUStride = BN_STORED * 8u;
  const uint sb_step = (sb_stride_n != 0u) ? sb_stride_n : BN_STORED;

  const uint rn0 = rn_base + fm;
  const uint row0 = rb + fm;
  const bool has_hi = (BM == 32u) && (rb + 16u < rows);
  const uint mask =
      ((local_n0 + fm < part_n) ? 1u : 0u) |
      ((local_n0 + fm + 8u < part_n) ? 2u : 0u) |
      ((row0 < rows) ? 4u : 0u) |
      ((row0 + 8u < rows) ? 8u : 0u) |
      (has_hi ? 16u : 0u) |
      ((has_hi && (row0 + 16u < rows)) ? 32u : 0u) |
      ((has_hi && (row0 + 24u < rows)) ? 64u : 0u);

  device const uint *wc0_u =
      reinterpret_cast<device const uint *>(
          codes + tbase * (ulong(BN_STORED) * 32ul) + ulong(rn0) * 32ul) +
      ulong(q) * 2ul + ulong(g0) * ulong(kCodeUStride);
  device const uint *wsb0_p =
      ((sb_stride_n != 0u) ? (sb_tiled + local_n0 + fm)
                           : (sb_tiled + tbase * ulong(BN_STORED) + rn0)) +
      ulong(g0) * ulong(sb_step);
  device const bfloat *x_p = x + ulong(row0) * k + ulong(g0) * kBK + fn;
  device const bfloat *nw_p = FuseNorm ? (norm_w + ulong(g0) * kBK + fn) : nullptr;
  const float norm_s0 = FuseNorm && ((mask & 4u) != 0u) ? tg_inv_rms[fm] : 0.0f;
  const float norm_s1 = FuseNorm && ((mask & 8u) != 0u) ? tg_inv_rms[fm + 8u] : 0.0f;
  const uint x_r8 = 8u * k;

  vec<float, 8> D0(0.0f), D1(0.0f);

  // Split K-group into two sequential half-K scopes with compact uint strides.
  #pragma clang loop unroll(disable)
  for (uint rem = g1 - g0; rem > 0u;
       --rem, x_p += kBK, wc0_u += kCodeUStride, wsb0_p += sb_step) {
    const uint ms0 = ((mask & 1u) != 0u) ? wsb0_p[0ul] : 0u;
    const uint ms1 = ((mask & 2u) != 0u) ? wsb0_p[8ul] : 0u;
    const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
    const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
    {
      const uint u0_x = ((mask & 1u) != 0u) ? wc0_u[0ul] : 0u;
      const uint u1_x = ((mask & 2u) != 0u) ? wc0_u[64ul] : 0u;
      const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), miv_lut);
      const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), miv_lut);
      const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), miv_lut);
      const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), miv_lut);
      const bfloat4 r00 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
      const bfloat4 r01 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
      const bfloat4 r10 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 0u) : bfloat4(0.0bf);
      const bfloat4 r11 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 16u) : bfloat4(0.0bf);
      const bfloat4 a00 = FuseNorm ? affine_nax_scale_norm_bf4(r00, nw_p + 0u, norm_s0, w_off) : r00;
      const bfloat4 a01 = FuseNorm ? affine_nax_scale_norm_bf4(r01, nw_p + 16u, norm_s0, w_off) : r01;
      const bfloat4 a10 = FuseNorm ? affine_nax_scale_norm_bf4(r10, nw_p + 0u, norm_s1, w_off) : r10;
      const bfloat4 a11 = FuseNorm ? affine_nax_scale_norm_bf4(r11, nw_p + 16u, norm_s1, w_off) : r11;
      affine_nax_mma_bm16_bf16<true>(D0, a00, a10, a01, a11, b0_lo, b0_hi, b1_lo, b1_hi);
      if constexpr (BM == 32u) {
        if ((mask & 16u) != 0u) {
          device const bfloat *x_p2 = x_p + 2ul * x_r8;
          const bfloat4 c00 = ((mask & 32u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + 0u) : bfloat4(0.0bf);
          const bfloat4 c01 = ((mask & 32u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + 16u) : bfloat4(0.0bf);
          const bfloat4 c10 = ((mask & 64u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + x_r8 + 0u) : bfloat4(0.0bf);
          const bfloat4 c11 = ((mask & 64u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + x_r8 + 16u) : bfloat4(0.0bf);
          affine_nax_mma_bm16_bf16<true>(D1, c00, c10, c01, c11, b0_lo, b0_hi, b1_lo, b1_hi);
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_none);
    {
      const uint u0_y = ((mask & 1u) != 0u) ? wc0_u[1ul] : 0u;
      const uint u1_y = ((mask & 2u) != 0u) ? wc0_u[65ul] : 0u;
      const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), miv_lut);
      const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), miv_lut);
      const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), miv_lut);
      const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), miv_lut);
      const bfloat4 r02 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
      const bfloat4 r03 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
      const bfloat4 r12 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 32u) : bfloat4(0.0bf);
      const bfloat4 r13 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 48u) : bfloat4(0.0bf);
      const bfloat4 a02 = FuseNorm ? affine_nax_scale_norm_bf4(r02, nw_p + 32u, norm_s0, w_off) : r02;
      const bfloat4 a03 = FuseNorm ? affine_nax_scale_norm_bf4(r03, nw_p + 48u, norm_s0, w_off) : r03;
      const bfloat4 a12 = FuseNorm ? affine_nax_scale_norm_bf4(r12, nw_p + 32u, norm_s1, w_off) : r12;
      const bfloat4 a13 = FuseNorm ? affine_nax_scale_norm_bf4(r13, nw_p + 48u, norm_s1, w_off) : r13;
      affine_nax_mma_bm16_bf16<true>(D0, a02, a12, a03, a13, b2_lo, b2_hi, b3_lo, b3_hi);
      if constexpr (BM == 32u) {
        if ((mask & 16u) != 0u) {
          device const bfloat *x_p2 = x_p + 2ul * x_r8;
          const bfloat4 c02 = ((mask & 32u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + 32u) : bfloat4(0.0bf);
          const bfloat4 c03 = ((mask & 32u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + 48u) : bfloat4(0.0bf);
          const bfloat4 c12 = ((mask & 64u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + x_r8 + 32u) : bfloat4(0.0bf);
          const bfloat4 c13 = ((mask & 64u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + x_r8 + 48u) : bfloat4(0.0bf);
          affine_nax_mma_bm16_bf16<true>(D1, c02, c12, c03, c13, b2_lo, b2_hi, b3_lo, b3_hi);
        }
      }
    }
    if constexpr (FuseNorm) {
      nw_p += kBK;
    }
  }

  constexpr uint kRed = (BM == 8u) ? 4u : 8u;
  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < kRed; ++i) {
        parts[((sg - 1u) * kRed + i) * 32u + lane] = D0[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < kRed; ++i) {
          D0[i] += parts[((s - 1u) * kRed + i) * 32u + lane];
        }
      }
    }
    if constexpr (BM == 32u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          parts[((sg - 1u) * 8u + i) * 32u + lane] = D1[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 8u; ++i) {
            D1[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
          }
        }
      }
    }
  }

  if (sg == 0u) {
    const uint post_qid = lane >> 2u;
    const uint post_fm = ((post_qid & 4u) | ((lane >> 1u) & 3u));
    const uint post_fn = (((post_qid & 2u) | (lane & 1u)) * 4u);
    const uint local_col = tile_n * 16u + post_fn;
    const uint c_col = out_col_base + post_fn;
    const uint r_lo = rb + post_fm;
    const bool aligned_stride = ((out_stride & 3u) == 0u) && ((out_col_base & 3u) == 0u);
    auto store4 = [&](uint row, float v0, float v1, float v2, float v3) {
      if (row >= rows) return;
      const bfloat4 out_b = bfloat4(float4(v0, v1, v2, v3));
      if (aligned_stride && local_col + 3u < part_n) {
        *reinterpret_cast<device bfloat4 *>(y + ulong(row) * out_stride + c_col) = out_b;
      } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          if (local_col + j < part_n) y[ulong(row) * out_stride + c_col + j] = out_b[j];
        }
      }
    };
    if constexpr (AddSq) {
      float sq0 = affine_nax_add_sq_store4(
          y, out_stride, c_col, local_col, part_n, r_lo, rows,
          float4(D0[0], D0[1], D0[2], D0[3]), aligned_stride);
      float sq1 = 0.0f;
      if constexpr (BM >= 16u) {
        sq1 = affine_nax_add_sq_store4(
            y, out_stride, c_col, local_col, part_n, r_lo + 8u, rows,
            float4(D0[4], D0[5], D0[6], D0[7]), aligned_stride);
      }
      sq0 += simd_shuffle_xor(sq0, ushort(1u));
      sq0 += simd_shuffle_xor(sq0, ushort(8u));
      sq1 += simd_shuffle_xor(sq1, ushort(1u));
      sq1 += simd_shuffle_xor(sq1, ushort(8u));
      if ((lane & 9u) == 0u) {
        if (r_lo < rows) {
          affine_nax_rms_sq_atomic_add(rms_sq_buf, sq_slot_base + r_lo, sq0);
        }
        if constexpr (BM >= 16u) {
          if (r_lo + 8u < rows) {
            affine_nax_rms_sq_atomic_add(rms_sq_buf, sq_slot_base + r_lo + 8u,
                                         sq1);
          }
        }
      }
    } else {
      store4(r_lo, D0[0], D0[1], D0[2], D0[3]);
      if constexpr (BM >= 16u) {
        store4(r_lo + 8u, D0[4], D0[5], D0[6], D0[7]);
      }
      if constexpr (BM == 32u) {
        if (has_hi) {
          store4(r_lo + 16u, D1[0], D1[1], D1[2], D1[3]);
          store4(r_lo + 24u, D1[4], D1[5], D1[6], D1[7]);
        }
      }
    }
  }
}

struct AffineNaxAddSqParams {
  AffineNaxParams base;
  uint sq_slot_base;
};

struct AffineNaxNormParams {
  AffineNaxParams base;
  uint sq_slot_base;
  float eps;
  float w_off;
};

// In-register Apple10 BM=8 FWHT-64 across the 4 lanes (q = 0..3) sharing the
// same row fm = (qid & 4) | ((lane >> 1) & 3):
// - Input:  a00..a03 hold x[row0, k0 + {0,16,32,48} + q*4 + 0..3]
// - Output: a00..a03 hold bfloat4((x @ H_64)[row0, k0 + {0,16,32,48} + q*4 + 0..3])
// Uses ONLY compile-time constant simd_shuffle_xor(1u / 8u), 0 B TG SRAM, 0 barriers.
__attribute__((always_inline))
inline float affine_nax_fwht4_comp_dyn(bfloat4 a, uint c) {
  const float x = float(a.x), y = float(a.y), z = float(a.z), w = float(a.w);
  const float xy = ((c & 1u) == 0u) ? (x + y) : (x - y);
  const float zw = ((c & 1u) == 0u) ? (z + w) : (z - w);
  return ((c & 2u) == 0u) ? (xy + zw) : (xy - zw);
}

template <ushort Xor2 = 8u>
__attribute__((always_inline))
inline void affine_nax_fwht64_bm8_inreg(
    thread bfloat4 &a00,
    thread bfloat4 &a01,
    thread bfloat4 &a02,
    thread bfloat4 &a03,
    uint lane) {
  // [MODEL:Qwen4-35B-A3B] Unroll-disabled 4-slice H_64 = H_16 (x) H_4 with static
  // lane-component writes (0 dynamic vector indexing) + simdgroup memory fence:
  // compresses both MIVFP4 and Q8 BM=8 FWHT-64 from 94-100 GPR -> <=60 GPR (0 B spill).
  const float sb2 = ((lane & 1u) == 0u) ? 1.0f : -1.0f;
  const float sb3 = ((lane & uint(Xor2)) == 0u) ? 1.0f : -1.0f;
  bfloat4 r0(0.0bf), r1(0.0bf), r2(0.0bf), r3(0.0bf);
  #pragma clang loop unroll(disable)
  for (uint c = 0u; c < 4u; ++c) {
    float4 p(affine_nax_fwht4_comp_dyn(a00, c),
             affine_nax_fwht4_comp_dyn(a01, c),
             affine_nax_fwht4_comp_dyn(a02, c),
             affine_nax_fwht4_comp_dyn(a03, c));
    p = float4(p.x + p.y, p.x - p.y, p.z + p.w, p.z - p.w);
    p = float4(p.xy + p.zw, p.xy - p.zw);
    p = fma(sb2, p, simd_shuffle_xor(p, ushort(1u)));
    p = fma(sb3, p, simd_shuffle_xor(p, Xor2));
    const bfloat4 pb = bfloat4(p * 0.125f);
    if (c == 0u) {
      r0.x = pb.x; r1.x = pb.y; r2.x = pb.z; r3.x = pb.w;
    } else if (c == 1u) {
      r0.y = pb.x; r1.y = pb.y; r2.y = pb.z; r3.y = pb.w;
    } else if (c == 2u) {
      r0.z = pb.x; r1.z = pb.y; r2.z = pb.z; r3.z = pb.w;
    } else {
      r0.w = pb.x; r1.w = pb.y; r2.w = pb.z; r3.w = pb.w;
    }
  }
  a00 = r0;
  a01 = r1;
  a02 = r2;
  a03 = r3;
  simdgroup_barrier(mem_flags::mem_none);
}

// [MODEL:Qwen3.8-27B] BN=32 (2x BN_STORED=16) M=16 ZRAM Compute-Tile Kernel:
// Loads 557 KB M=16 activation matrix ONCE across 2 adjacent 16-col tiles
// (halving activation traffic & TG launches on mlp_down/gdn_out/attn_o, 7 KiB SRAM).
template <uint Codebook, uint SK, bool AddSq = false, bool InlineFwht = false>
inline void affine_nax_mivfp4_zram_bm16_bn32_bns16_impl(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup float *parts,
    threadgroup const half2 *miv_lut,
    uint lane,
    uint sg,
    uint3 tg,
    device atomic_uint *rms_sq_buf = nullptr,
    uint sq_slot_base = 0u) {
  constexpr uint kBK = 64u;
  constexpr uint kBN_STORED = 16u;
  const uint rb = tg.y * 16u;
  const uint tile_n0 = tg.x * 2u;
  const uint local_n0 = tile_n0 * 16u;
  if (rb >= p.rows || local_n0 >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u)); // 0..7
  const uint q = ((qid & 2u) | (lane & 1u));           // 0..3
  const uint fn = q * 4u;

  const ulong tbase0 = ulong(tile_n0) * ulong(groups);
  constexpr uint kCodeUStride = kBN_STORED * 8u;
  const uint sb_step = (p.padded_n != 0u) ? p.padded_n : kBN_STORED;

  const uint row0 = rb + fm;
  const uint mask =
      ((local_n0 + fm < p.n) ? 1u : 0u) |
      ((local_n0 + fm + 8u < p.n) ? 2u : 0u) |
      ((row0 < p.rows) ? 4u : 0u) |
      ((row0 + 8u < p.rows) ? 8u : 0u) |
      ((local_n0 + 16u + fm < p.n) ? 16u : 0u) |
      ((local_n0 + 16u + fm + 8u < p.n) ? 32u : 0u);

  device const uint *wc0_u =
      reinterpret_cast<device const uint *>(
          codes + tbase0 * (ulong(kBN_STORED) * 32ul) + ulong(fm) * 32ul) +
      ulong(q) * 2ul + ulong(g0) * ulong(kCodeUStride);
  device const uint *wc1_u = wc0_u + ulong(groups) * ulong(kCodeUStride);
  device const uint *wsb0_p =
      ((p.padded_n != 0u) ? (sb_tiled + local_n0 + fm)
                          : (sb_tiled + tbase0 * ulong(kBN_STORED) + fm)) +
      ulong(g0) * ulong(sb_step);
  device const uint *wsb1_p =
      wsb0_p + ((p.padded_n != 0u) ? 16ul : (ulong(groups) * ulong(kBN_STORED)));
  device const bfloat *x_p = x + ulong(row0) * p.k + ulong(g0) * kBK + fn;
  const ulong x_r8 = ulong(8u) * ulong(p.k);

  vec<float, 8> D0(0.0f), D1(0.0f);

  #pragma clang loop unroll(disable)
  for (uint rem = g1 - g0; rem > 0u;
       --rem, x_p += kBK, wc0_u += kCodeUStride, wc1_u += kCodeUStride,
       wsb0_p += sb_step, wsb1_p += sb_step) {
    bfloat4 fw00 = bfloat4(0.0bf), fw01 = bfloat4(0.0bf),
            fw02 = bfloat4(0.0bf), fw03 = bfloat4(0.0bf);
    bfloat4 fw10 = bfloat4(0.0bf), fw11 = bfloat4(0.0bf),
            fw12 = bfloat4(0.0bf), fw13 = bfloat4(0.0bf);
    if constexpr (InlineFwht) {
      fw00 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
      fw01 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
      fw02 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
      fw03 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
      affine_nax_fwht64_bm8_inreg(fw00, fw01, fw02, fw03, lane);
      fw10 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 0u) : bfloat4(0.0bf);
      fw11 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 16u) : bfloat4(0.0bf);
      fw12 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 32u) : bfloat4(0.0bf);
      fw13 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 48u) : bfloat4(0.0bf);
      affine_nax_fwht64_bm8_inreg(fw10, fw11, fw12, fw13, lane);
    }
    {
      const bfloat4 a00 = InlineFwht ? fw00 : (((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf));
      const bfloat4 a01 = InlineFwht ? fw01 : (((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf));
      const bfloat4 a10 = InlineFwht ? fw10 : (((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 0u) : bfloat4(0.0bf));
      const bfloat4 a11 = InlineFwht ? fw11 : (((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 16u) : bfloat4(0.0bf));
      {
        const uint ms0 = ((mask & 1u) != 0u) ? wsb0_p[0ul] : 0u;
        const uint ms1 = ((mask & 2u) != 0u) ? wsb0_p[8ul] : 0u;
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        const uint u0 = ((mask & 1u) != 0u) ? wc0_u[0ul] : 0u;
        const uint u1 = ((mask & 2u) != 0u) ? wc0_u[64ul] : 0u;
        const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(u0, ss0 * float(half((ms0 >> 16u) & 0xFu)), miv_lut);
        const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(u1, ss1 * float(half((ms1 >> 16u) & 0xFu)), miv_lut);
        const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(u0 >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), miv_lut);
        const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(u1 >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), miv_lut);
        affine_nax_mma_bm16_bf16<true>(D0, a00, a10, a01, a11, b0_lo, b0_hi, b1_lo, b1_hi);
      }
      if ((mask & 16u) != 0u) {
        const uint ms0 = wsb1_p[0ul];
        const uint ms1 = ((mask & 32u) != 0u) ? wsb1_p[8ul] : 0u;
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        const uint u0 = wc1_u[0ul];
        const uint u1 = ((mask & 32u) != 0u) ? wc1_u[64ul] : 0u;
        const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(u0, ss0 * float(half((ms0 >> 16u) & 0xFu)), miv_lut);
        const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(u1, ss1 * float(half((ms1 >> 16u) & 0xFu)), miv_lut);
        const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(u0 >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), miv_lut);
        const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(u1 >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), miv_lut);
        affine_nax_mma_bm16_bf16<true>(D1, a00, a10, a01, a11, b0_lo, b0_hi, b1_lo, b1_hi);
      }
    }
    simdgroup_barrier(mem_flags::mem_none);
    {
      const bfloat4 a02 = InlineFwht ? fw02 : (((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf));
      const bfloat4 a03 = InlineFwht ? fw03 : (((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf));
      const bfloat4 a12 = InlineFwht ? fw12 : (((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 32u) : bfloat4(0.0bf));
      const bfloat4 a13 = InlineFwht ? fw13 : (((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 48u) : bfloat4(0.0bf));
      {
        const uint ms0 = ((mask & 1u) != 0u) ? wsb0_p[0ul] : 0u;
        const uint ms1 = ((mask & 2u) != 0u) ? wsb0_p[8ul] : 0u;
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        const uint u0 = ((mask & 1u) != 0u) ? wc0_u[1ul] : 0u;
        const uint u1 = ((mask & 2u) != 0u) ? wc0_u[65ul] : 0u;
        const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(u0, ss0 * float(half((ms0 >> 24u) & 0xFu)), miv_lut);
        const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(u1, ss1 * float(half((ms1 >> 24u) & 0xFu)), miv_lut);
        const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(u0 >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), miv_lut);
        const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(u1 >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), miv_lut);
        affine_nax_mma_bm16_bf16<true>(D0, a02, a12, a03, a13, b2_lo, b2_hi, b3_lo, b3_hi);
      }
      if ((mask & 16u) != 0u) {
        const uint ms0 = wsb1_p[0ul];
        const uint ms1 = ((mask & 32u) != 0u) ? wsb1_p[8ul] : 0u;
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        const uint u0 = wc1_u[1ul];
        const uint u1 = ((mask & 32u) != 0u) ? wc1_u[65ul] : 0u;
        const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(u0, ss0 * float(half((ms0 >> 24u) & 0xFu)), miv_lut);
        const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(u1, ss1 * float(half((ms1 >> 24u) & 0xFu)), miv_lut);
        const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(u0 >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), miv_lut);
        const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(u1 >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), miv_lut);
        affine_nax_mma_bm16_bf16<true>(D1, a02, a12, a03, a13, b2_lo, b2_hi, b3_lo, b3_hi);
      }
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        parts[((sg - 1u) * 8u + i) * 32u + lane] = D0[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          D0[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        parts[((sg - 1u) * 8u + i) * 32u + lane] = D1[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          D1[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
        }
      }
    }
  }

  if (sg == 0u) {
    const uint post_qid = lane >> 2u;
    const uint post_fm = ((post_qid & 4u) | ((lane >> 1u) & 3u));
    const uint post_fn = (((post_qid & 2u) | (lane & 1u)) * 4u);
    const uint r_lo = rb + post_fm;
    const bool aligned_n = ((p.n & 3u) == 0u);
    auto store4_col = [&](uint row, uint c_col, float v0, float v1, float v2, float v3) {
      if (row >= p.rows || c_col >= p.n) return;
      const bfloat4 out_b = bfloat4(float4(v0, v1, v2, v3));
      if (aligned_n && c_col + 3u < p.n) {
        *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + c_col) = out_b;
      } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          if (c_col + j < p.n) y[ulong(row) * p.n + c_col + j] = out_b[j];
        }
      }
    };
    const uint c0 = local_n0 + post_fn;
    const uint c1 = local_n0 + 16u + post_fn;
    if constexpr (AddSq) {
      float sq0 = affine_nax_add_sq_store4(
          y, p.n, c0, c0, p.n, r_lo, p.rows,
          float4(D0[0], D0[1], D0[2], D0[3]), aligned_n);
      sq0 += affine_nax_add_sq_store4(
          y, p.n, c1, c1, p.n, r_lo, p.rows,
          float4(D1[0], D1[1], D1[2], D1[3]), aligned_n);
      float sq1 = affine_nax_add_sq_store4(
          y, p.n, c0, c0, p.n, r_lo + 8u, p.rows,
          float4(D0[4], D0[5], D0[6], D0[7]), aligned_n);
      sq1 += affine_nax_add_sq_store4(
          y, p.n, c1, c1, p.n, r_lo + 8u, p.rows,
          float4(D1[4], D1[5], D1[6], D1[7]), aligned_n);
      sq0 += simd_shuffle_xor(sq0, ushort(1u));
      sq0 += simd_shuffle_xor(sq0, ushort(8u));
      sq1 += simd_shuffle_xor(sq1, ushort(1u));
      sq1 += simd_shuffle_xor(sq1, ushort(8u));
      if ((lane & 9u) == 0u) {
        if (r_lo < p.rows) {
          affine_nax_rms_sq_atomic_add(rms_sq_buf, sq_slot_base + r_lo, sq0);
        }
        if (r_lo + 8u < p.rows) {
          affine_nax_rms_sq_atomic_add(rms_sq_buf, sq_slot_base + r_lo + 8u, sq1);
        }
      }
    } else {
      store4_col(r_lo, c0, D0[0], D0[1], D0[2], D0[3]);
      store4_col(r_lo + 8u, c0, D0[4], D0[5], D0[6], D0[7]);
      store4_col(r_lo, c1, D1[0], D1[1], D1[2], D1[3]);
      store4_col(r_lo + 8u, c1, D1[4], D1[5], D1[6], D1[7]);
    }
  }
}

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_BM16_BN32_ADD_SQ(NAME, CB, SK, BUF_FLOATS) \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_tiled [[buffer(2)]],                                \
      device bfloat *y [[buffer(3)]],                                           \
      device atomic_uint *rms_sq_buf [[buffer(4)]],                             \
      constant AffineNaxAddSqParams &p [[buffer(5)]],                           \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float parts[BUF_FLOATS]; half2 lut[256u]; } smem;       \
    affine_mivfp4_init_lut2<CB, (SK) * 32u>(smem.lut, sg * 32u + lane);         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    affine_nax_mivfp4_zram_bm16_bn32_bns16_impl<CB, SK, true>(                  \
        x, codes, sb_tiled, y, p.base, smem.parts, smem.lut, lane, sg, tg,      \
        rms_sq_buf, p.sq_slot_base);                                            \
  }

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_BM16_BN32_FWHT_ADD_SQ(NAME, CB, SK, BUF_FLOATS) \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                                \
  kernel void NAME(                                                                \
      device const bfloat *x [[buffer(0)]],                                        \
      device const uchar *codes [[buffer(1)]],                                     \
      device const uint *sb_tiled [[buffer(2)]],                                   \
      device bfloat *y [[buffer(3)]],                                              \
      device atomic_uint *rms_sq_buf [[buffer(4)]],                                \
      constant AffineNaxAddSqParams &p [[buffer(5)]],                              \
      uint lane [[thread_index_in_simdgroup]],                                     \
      uint sg [[simdgroup_index_in_threadgroup]],                                  \
      uint3 tg [[threadgroup_position_in_grid]]) {                                 \
    threadgroup union { float parts[BUF_FLOATS]; half2 lut[256u]; } smem;          \
    affine_mivfp4_init_lut2<CB, (SK) * 32u>(smem.lut, sg * 32u + lane);            \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    affine_nax_mivfp4_zram_bm16_bn32_bns16_impl<CB, SK, true, true>(               \
        x, codes, sb_tiled, y, p.base, smem.parts, smem.lut, lane, sg, tg,         \
        rms_sq_buf, p.sq_slot_base);                                               \
  }

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_BM16_BN32(NAME, CB, SK, BUF_FLOATS)         \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_tiled [[buffer(2)]],                                \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxParams &p [[buffer(4)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float parts[BUF_FLOATS]; half2 lut[256u]; } smem;       \
    affine_mivfp4_init_lut2<CB, (SK) * 32u>(smem.lut, sg * 32u + lane);         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    affine_nax_mivfp4_zram_bm16_bn32_bns16_impl<CB, SK>(                        \
        x, codes, sb_tiled, y, p, smem.parts, smem.lut, lane, sg, tg);          \
  }

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_BM16_BN32_FWHT(NAME, CB, SK, BUF_FLOATS)    \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_tiled [[buffer(2)]],                                \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxParams &p [[buffer(4)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float parts[BUF_FLOATS]; half2 lut[256u]; } smem;       \
    affine_mivfp4_init_lut2<CB, (SK) * 32u>(smem.lut, sg * 32u + lane);         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    affine_nax_mivfp4_zram_bm16_bn32_bns16_impl<CB, SK, false, true>(           \
        x, codes, sb_tiled, y, p, smem.parts, smem.lut, lane, sg, tg);          \
  }

template <uint Codebook, uint BN_STORED, uint BM, uint SK>
inline void affine_nax_mivfp4_zram_linear_impl(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup float *parts,
    threadgroup const half2 *miv_lut,
    uint lane,
    uint sg,
    uint3 tg) {
  affine_nax_mivfp4_zram_linear_core<Codebook, BN_STORED, BM, SK>(
      x, codes, sb_tiled, y, p.n, p.k, p.rows, tg.x, tg.x * 16u, p.n,
      p.padded_n, parts, miv_lut, lane, sg, tg.y * BM);
}

struct AffineNaxZramConcat4Params {
  uint n0;
  uint n1;
  uint n2;
  uint n3;
  uint k;
  uint mp;
  uint rows;
  uint total_n;
};

template <uint Codebook, uint BM, uint SK>
inline void affine_nax_mivfp4_zram_concat4_impl(
    device const bfloat *x,
    device const uchar *c0,
    device const uint *sb0,
    device const uchar *c1,
    device const uint *sb1,
    device const uchar *c2,
    device const uint *sb2,
    device const uchar *c3,
    device const uint *sb3,
    device bfloat *y,
    constant AffineNaxZramConcat4Params &p,
    threadgroup float *parts,
    threadgroup const half2 *miv_lut,
    uint lane,
    uint sg,
    uint3 tg) {
  const uint t0 = (p.n0 + 15u) >> 4u;
  const uint t1 = (p.n1 + 15u) >> 4u;
  const uint t2 = (p.n2 + 15u) >> 4u;
  device const uchar *codes = c0;
  device const uint *sb = sb0;
  uint local_tile = tg.x;
  uint part_n = p.n0;
  uint out_col_base = tg.x << 4u;
  if (tg.x < t0) {
    // part 0 (default)
  } else if (tg.x < t0 + t1) {
    codes = c1; sb = sb1;
    local_tile = tg.x - t0;
    part_n = p.n1;
    out_col_base = p.n0 + (local_tile << 4u);
  } else if (tg.x < t0 + t1 + t2) {
    codes = c2; sb = sb2;
    local_tile = tg.x - t0 - t1;
    part_n = p.n2;
    out_col_base = p.n0 + p.n1 + (local_tile << 4u);
  } else {
    codes = c3; sb = sb3;
    local_tile = tg.x - t0 - t1 - t2;
    part_n = p.n3;
    out_col_base = p.n0 + p.n1 + p.n2 + (local_tile << 4u);
  }
  const uint sb_stride_n =
      ((p.mp & 0x80000000u) != 0u) ? ((part_n + 15u) & ~15u) : 0u;
  affine_nax_mivfp4_zram_linear_core<Codebook, 16u, BM, SK>(
      x, codes, sb, y, part_n, p.k, p.rows, local_tile, out_col_base, p.total_n,
      sb_stride_n, parts, miv_lut, lane, sg, tg.y * BM);
}

template <uint Codebook, uint BM, uint SK>
inline void affine_nax_mivfp4_zram_swiglu_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uint *g_sb_tiled,
    device const uchar *u_codes,
    device const uint *u_sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup float *parts,
    threadgroup const half2 *miv_lut,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(BM == 8u || BM == 16u || BM == 32u, "BM must be 8, 16, or 32");
  constexpr uint kBK = 64u;
  const uint rb = tg.y * BM;
  const uint tile_n = tg.x;
  const uint n0 = tile_n * 16u;
  if (rb >= p.rows || n0 >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint q = ((qid & 2u) | (lane & 1u));
  const uint fn = q * 4u;

  const ulong tbase = ulong(tile_n) * ulong(groups);
  const ulong swi_sb_stride = (p.padded_n != 0u) ? ulong(p.padded_n) : 16ul;
  ulong code_u2_off =
      tbase * 64ul + ulong(fm) * 4ul + ulong(q) + ulong(g0) * 64ul;
  ulong sb_off =
      ((p.padded_n != 0u) ? ulong(n0 + fm) : (tbase * 16ul + ulong(fm))) +
      ulong(g0) * swi_sb_stride;

  const uint row0 = rb + fm;
  const bool has_w0 = (n0 + fm < p.n);
  const bool has_w1 = (n0 + fm + 8u < p.n);
  const bool has_r0 = (row0 < p.rows);
  const bool has_r1 = (BM >= 16u) && (row0 + 8u < p.rows);
  const bool has_hi = (BM == 32u) && (rb + 16u < p.rows);
  const bool has_r2 = has_hi && (row0 + 16u < p.rows);
  const bool has_r3 = has_hi && (row0 + 24u < p.rows);
  device const bfloat *x_p = x + ulong(row0) * p.k + ulong(g0) * kBK + fn;

  auto store_swi4 = [&](uint row, float4 dg_v, float4 du_v) {
    if (row >= p.rows) return;
    float4 out_f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      out_f[i] = nax_silu_f32(float(bfloat(dg_v[i]))) * float(bfloat(du_v[i]));
    }
    const bfloat4 out_b = bfloat4(out_f);
    const uint c_col = n0 + fn;
    const bool aligned_n = ((p.n & 3u) == 0u);
    if (aligned_n && c_col + 3u < p.n) {
      *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + c_col) = out_b;
    } else {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        if (c_col + j < p.n) y[ulong(row) * p.n + c_col + j] = out_b[j];
      }
    }
  };

  if constexpr (BM == 8u) {
    device const uint *gc_p =
        reinterpret_cast<device const uint *>(g_codes) + code_u2_off * 2ul;
    device const uint *uc_p =
        reinterpret_cast<device const uint *>(u_codes) + code_u2_off * 2ul;
    device const uint *gs_p = g_sb_tiled + sb_off;
    device const uint *us_p = u_sb_tiled + sb_off;
    const uint swi_sb_step = uint(swi_sb_stride);
    float4 Dg(0.0f), Du(0.0f);
    #pragma clang loop unroll(disable)
    for (uint rem = g1 - g0; rem > 0u;
         --rem, x_p += kBK, gc_p += 128u, uc_p += 128u,
         gs_p += swi_sb_step, us_p += swi_sb_step) {
      {
        const bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
        const bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
        {
          const uint ms0 = has_w0 ? gs_p[0u] : 0u;
          const uint ms1 = has_w1 ? gs_p[8u] : 0u;
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          const uint u0 = has_w0 ? gc_p[0u] : 0u;
          const uint u1 = has_w1 ? gc_p[64u] : 0u;
          const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(u0, ss0 * float(half((ms0 >> 16u) & 0xFu)), miv_lut);
          const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(u1, ss1 * float(half((ms1 >> 16u) & 0xFu)), miv_lut);
          const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(u0 >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), miv_lut);
          const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(u1 >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), miv_lut);
          affine_nax_mma_bm8_bf16<true>(Dg, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
        }
        {
          const uint ms0 = has_w0 ? us_p[0u] : 0u;
          const uint ms1 = has_w1 ? us_p[8u] : 0u;
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          const uint u0 = has_w0 ? uc_p[0u] : 0u;
          const uint u1 = has_w1 ? uc_p[64u] : 0u;
          const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(u0, ss0 * float(half((ms0 >> 16u) & 0xFu)), miv_lut);
          const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(u1, ss1 * float(half((ms1 >> 16u) & 0xFu)), miv_lut);
          const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(u0 >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), miv_lut);
          const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(u1 >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), miv_lut);
          affine_nax_mma_bm8_bf16<true>(Du, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
        }
      }
      simdgroup_barrier(mem_flags::mem_none);
      {
        const bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
        const bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
        {
          const uint ms0 = has_w0 ? gs_p[0u] : 0u;
          const uint ms1 = has_w1 ? gs_p[8u] : 0u;
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          const uint u0 = has_w0 ? gc_p[1u] : 0u;
          const uint u1 = has_w1 ? gc_p[65u] : 0u;
          const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(u0, ss0 * float(half((ms0 >> 24u) & 0xFu)), miv_lut);
          const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(u1, ss1 * float(half((ms1 >> 24u) & 0xFu)), miv_lut);
          const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(u0 >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), miv_lut);
          const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(u1 >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), miv_lut);
          affine_nax_mma_bm8_bf16<true>(Dg, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
        }
        {
          const uint ms0 = has_w0 ? us_p[0u] : 0u;
          const uint ms1 = has_w1 ? us_p[8u] : 0u;
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          const uint u0 = has_w0 ? uc_p[1u] : 0u;
          const uint u1 = has_w1 ? uc_p[65u] : 0u;
          const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(u0, ss0 * float(half((ms0 >> 24u) & 0xFu)), miv_lut);
          const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(u1, ss1 * float(half((ms1 >> 24u) & 0xFu)), miv_lut);
          const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(u0 >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), miv_lut);
          const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(u1 >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), miv_lut);
          affine_nax_mma_bm8_bf16<true>(Du, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
        }
      }
    }
    if constexpr (SK > 1u) {
      constexpr uint kDuBase = (SK - 1u) * 4u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          parts[((sg - 1u) * 4u + i) * 32u + lane] = Dg[i];
          parts[(kDuBase + (sg - 1u) * 4u + i) * 32u + lane] = Du[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 4u; ++i) {
            Dg[i] += parts[((s - 1u) * 4u + i) * 32u + lane];
            Du[i] += parts[(kDuBase + (s - 1u) * 4u + i) * 32u + lane];
          }
        }
      }
    }
    if (sg == 0u) {
      store_swi4(row0, Dg, Du);
    }
  } else if constexpr (BM == 16u) {
    const uint x_r8 = 8u * p.k;
    device const uint *gc_p =
        reinterpret_cast<device const uint *>(g_codes) + code_u2_off * 2ul;
    device const uint *uc_p =
        reinterpret_cast<device const uint *>(u_codes) + code_u2_off * 2ul;
    device const uint *gs_p = g_sb_tiled + sb_off;
    device const uint *us_p = u_sb_tiled + sb_off;
    const uint swi_sb_step = uint(swi_sb_stride);
    vec<float, 8> Dg(0.0f), Du(0.0f);
    #pragma clang loop unroll(disable)
    for (uint rem = g1 - g0; rem > 0u;
         --rem, x_p += kBK, gc_p += 128u, uc_p += 128u,
         gs_p += swi_sb_step, us_p += swi_sb_step) {
      {
        const bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
        const bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
        const bfloat4 a10 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 0u) : bfloat4(0.0bf);
        const bfloat4 a11 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 16u) : bfloat4(0.0bf);
        {
          const uint ms0 = has_w0 ? gs_p[0u] : 0u;
          const uint ms1 = has_w1 ? gs_p[8u] : 0u;
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          const uint u0 = has_w0 ? gc_p[0u] : 0u;
          const uint u1 = has_w1 ? gc_p[64u] : 0u;
          const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(u0, ss0 * float(half((ms0 >> 16u) & 0xFu)), miv_lut);
          const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(u1, ss1 * float(half((ms1 >> 16u) & 0xFu)), miv_lut);
          const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(u0 >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), miv_lut);
          const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(u1 >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), miv_lut);
          affine_nax_mma_bm16_bf16<true>(Dg, a00, a10, a01, a11, b0_lo, b0_hi, b1_lo, b1_hi);
        }
        {
          const uint ms0 = has_w0 ? us_p[0u] : 0u;
          const uint ms1 = has_w1 ? us_p[8u] : 0u;
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          const uint u0 = has_w0 ? uc_p[0u] : 0u;
          const uint u1 = has_w1 ? uc_p[64u] : 0u;
          const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(u0, ss0 * float(half((ms0 >> 16u) & 0xFu)), miv_lut);
          const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(u1, ss1 * float(half((ms1 >> 16u) & 0xFu)), miv_lut);
          const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(u0 >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), miv_lut);
          const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(u1 >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), miv_lut);
          affine_nax_mma_bm16_bf16<true>(Du, a00, a10, a01, a11, b0_lo, b0_hi, b1_lo, b1_hi);
        }
      }
      simdgroup_barrier(mem_flags::mem_none);
      {
        const bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
        const bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
        const bfloat4 a12 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 32u) : bfloat4(0.0bf);
        const bfloat4 a13 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 48u) : bfloat4(0.0bf);
        {
          const uint ms0 = has_w0 ? gs_p[0u] : 0u;
          const uint ms1 = has_w1 ? gs_p[8u] : 0u;
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          const uint u0 = has_w0 ? gc_p[1u] : 0u;
          const uint u1 = has_w1 ? gc_p[65u] : 0u;
          const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(u0, ss0 * float(half((ms0 >> 24u) & 0xFu)), miv_lut);
          const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(u1, ss1 * float(half((ms1 >> 24u) & 0xFu)), miv_lut);
          const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(u0 >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), miv_lut);
          const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(u1 >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), miv_lut);
          affine_nax_mma_bm16_bf16<true>(Dg, a02, a12, a03, a13, b2_lo, b2_hi, b3_lo, b3_hi);
        }
        {
          const uint ms0 = has_w0 ? us_p[0u] : 0u;
          const uint ms1 = has_w1 ? us_p[8u] : 0u;
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          const uint u0 = has_w0 ? uc_p[1u] : 0u;
          const uint u1 = has_w1 ? uc_p[65u] : 0u;
          const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(u0, ss0 * float(half((ms0 >> 24u) & 0xFu)), miv_lut);
          const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(u1, ss1 * float(half((ms1 >> 24u) & 0xFu)), miv_lut);
          const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(u0 >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), miv_lut);
          const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(u1 >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), miv_lut);
          affine_nax_mma_bm16_bf16<true>(Du, a02, a12, a03, a13, b2_lo, b2_hi, b3_lo, b3_hi);
        }
      }
    }
    if constexpr (SK > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          parts[((sg - 1u) * 8u + i) * 32u + lane] = Dg[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 8u; ++i) {
            Dg[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          parts[((sg - 1u) * 8u + i) * 32u + lane] = Du[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 8u; ++i) {
            Du[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
          }
        }
      }
    }
    if (sg == 0u) {
      store_swi4(row0, float4(Dg[0], Dg[1], Dg[2], Dg[3]), float4(Du[0], Du[1], Du[2], Du[3]));
      store_swi4(row0 + 8u, float4(Dg[4], Dg[5], Dg[6], Dg[7]), float4(Du[4], Du[5], Du[6], Du[7]));
    }
  } else {
    // BM == 32: parallel uint2 weight loads reused across rows 0..15 and 16..31.
    const ulong x_r8 = ulong(8u) * ulong(p.k);
    vec<float, 8> Dg0(0.0f), Du0(0.0f), Dg1(0.0f), Du1(0.0f);
    #pragma clang loop unroll(disable)
    for (uint rem = g1 - g0; rem > 0u;
         --rem, x_p += kBK, code_u2_off += 64ul, sb_off += swi_sb_stride) {
      auto do_half_bm32 = [&](device const uchar *codes_base,
                              device const uint *sb_base,
                              thread vec<float, 8> &D0,
                              thread vec<float, 8> &D1) {
        device const uint2 *c0p = reinterpret_cast<device const uint2 *>(codes_base) + code_u2_off;
        device const uint *s0p = sb_base + sb_off;
        const uint2 u0 = has_w0 ? c0p[0ul] : uint2(0u);
        const uint2 u1 = has_w1 ? c0p[32ul] : uint2(0u);
        const uint ms0 = has_w0 ? s0p[0ul] : 0u;
        const uint ms1 = has_w1 ? s0p[8ul] : 0u;
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        {
          const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(u0.x, ss0 * float(half((ms0 >> 16u) & 0xFu)), miv_lut);
          const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(u1.x, ss1 * float(half((ms1 >> 16u) & 0xFu)), miv_lut);
          const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(u0.x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), miv_lut);
          const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(u1.x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), miv_lut);
          const bfloat4 a0 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
          const bfloat4 a1 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
          const bfloat4 a2 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 0u) : bfloat4(0.0bf);
          const bfloat4 a3 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 16u) : bfloat4(0.0bf);
          affine_nax_mma_bm16_bf16<true>(D0, a0, a2, a1, a3, b0_lo, b0_hi, b1_lo, b1_hi);
          if (has_hi) {
            device const bfloat *x_p2 = x_p + 2ul * x_r8;
            const bfloat4 c0 = has_r2 ? *reinterpret_cast<device const bfloat4 *>(x_p2 + 0u) : bfloat4(0.0bf);
            const bfloat4 c1 = has_r2 ? *reinterpret_cast<device const bfloat4 *>(x_p2 + 16u) : bfloat4(0.0bf);
            const bfloat4 c2 = has_r3 ? *reinterpret_cast<device const bfloat4 *>(x_p2 + x_r8 + 0u) : bfloat4(0.0bf);
            const bfloat4 c3 = has_r3 ? *reinterpret_cast<device const bfloat4 *>(x_p2 + x_r8 + 16u) : bfloat4(0.0bf);
            affine_nax_mma_bm16_bf16<true>(D1, c0, c2, c1, c3, b0_lo, b0_hi, b1_lo, b1_hi);
          }
        }
        {
          const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(u0.y, ss0 * float(half((ms0 >> 24u) & 0xFu)), miv_lut);
          const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(u1.y, ss1 * float(half((ms1 >> 24u) & 0xFu)), miv_lut);
          const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(u0.y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), miv_lut);
          const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(u1.y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), miv_lut);
          const bfloat4 a0 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
          const bfloat4 a1 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
          const bfloat4 a2 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 32u) : bfloat4(0.0bf);
          const bfloat4 a3 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 48u) : bfloat4(0.0bf);
          affine_nax_mma_bm16_bf16<true>(D0, a0, a2, a1, a3, b2_lo, b2_hi, b3_lo, b3_hi);
          if (has_hi) {
            device const bfloat *x_p2 = x_p + 2ul * x_r8;
            const bfloat4 c0 = has_r2 ? *reinterpret_cast<device const bfloat4 *>(x_p2 + 32u) : bfloat4(0.0bf);
            const bfloat4 c1 = has_r2 ? *reinterpret_cast<device const bfloat4 *>(x_p2 + 48u) : bfloat4(0.0bf);
            const bfloat4 c2 = has_r3 ? *reinterpret_cast<device const bfloat4 *>(x_p2 + x_r8 + 32u) : bfloat4(0.0bf);
            const bfloat4 c3 = has_r3 ? *reinterpret_cast<device const bfloat4 *>(x_p2 + x_r8 + 48u) : bfloat4(0.0bf);
            affine_nax_mma_bm16_bf16<true>(D1, c0, c2, c1, c3, b2_lo, b2_hi, b3_lo, b3_hi);
          }
        }
      };
      do_half_bm32(g_codes, g_sb_tiled, Dg0, Dg1);
      do_half_bm32(u_codes, u_sb_tiled, Du0, Du1);
    }
    if constexpr (SK > 1u) {
      auto reduce8 = [&](thread vec<float, 8> &V) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg > 0u) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 8u; ++i) parts[((sg - 1u) * 8u + i) * 32u + lane] = V[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
          for (uint s = 1u; s < SK; ++s) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) V[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
          }
        }
      };
      reduce8(Dg0);
      reduce8(Du0);
      if (has_hi) {
        reduce8(Dg1);
        reduce8(Du1);
      }
    }
    if (sg == 0u) {
      store_swi4(row0, float4(Dg0[0], Dg0[1], Dg0[2], Dg0[3]), float4(Du0[0], Du0[1], Du0[2], Du0[3]));
      store_swi4(row0 + 8u, float4(Dg0[4], Dg0[5], Dg0[6], Dg0[7]), float4(Du0[4], Du0[5], Du0[6], Du0[7]));
      if (has_hi) {
        store_swi4(row0 + 16u, float4(Dg1[0], Dg1[1], Dg1[2], Dg1[3]), float4(Du1[0], Du1[1], Du1[2], Du1[3]));
        store_swi4(row0 + 24u, float4(Dg1[4], Dg1[5], Dg1[6], Dg1[7]), float4(Du1[4], Du1[5], Du1[6], Du1[7]));
      }
    }
  }
}

template <uint Codebook, uint BM, uint SK, bool FuseNorm = false>
inline void affine_nax_mivfp4_zram_swiglu64_fwht_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uint *g_sb_tiled,
    device const uchar *u_codes,
    device const uint *u_sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup float *smem_f,
    threadgroup const half2 *miv_lut,
    uint lane,
    uint sg,
    uint3 tg,
    device const bfloat *norm_w = nullptr,
    device const uint *rms_sq_buf = nullptr,
    threadgroup float *tg_inv_rms = nullptr,
    uint sq_slot_base = 0u,
    float eps = 1e-6f,
    float w_off = 0.0f) {
  static_assert(BM == 8u || BM == 16u, "BM must be 8 or 16");
  constexpr uint kBK = 64u;
  const uint rb = tg.y * BM;
  const uint sg_n = sg & 3u;
  const uint sg_k = sg >> 2u;
  const uint tile_n = tg.x * 4u + sg_n;
  const uint n0 = tile_n * 16u;
  if (rb >= p.rows || tg.x * 64u >= p.n) return;
  if constexpr (FuseNorm) {
    affine_nax_init_inv_rms16(rms_sq_buf, sq_slot_base, rb, p.rows, p.k, eps,
                              tg_inv_rms, sg * 32u + lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint groups = p.k / kBK;
  const uint g0 = (sg_k * groups) / SK;
  const uint g1 = ((sg_k + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint q = ((qid & 2u) | (lane & 1u));
  const uint fn = q * 4u;

  const ulong tbase = ulong(tile_n) * ulong(groups);
  const bool has_w0 = (n0 + fm < p.n);
  const bool has_w1 = (n0 + fm + 8u < p.n);
  const ulong gc_base_u2 = tbase * 64ul + ulong(fm) * 4ul + ulong(q) + ulong(g0) * 64ul;
  device const uint2 *gc = reinterpret_cast<device const uint2 *>(g_codes) + gc_base_u2;
  device const uint2 *uc = reinterpret_cast<device const uint2 *>(u_codes) + gc_base_u2;
  const ulong swi_sb_stride = (p.padded_n != 0u) ? ulong(p.padded_n) : 16ul;
  const ulong sb_init_off =
      ((p.padded_n != 0u) ? ulong(n0 + fm) : (tbase * 16ul + ulong(fm))) +
      ulong(g0) * swi_sb_stride;
  device const uint *gsb = g_sb_tiled + sb_init_off;
  device const uint *usb = u_sb_tiled + sb_init_off;

  const uint row0 = rb + fm;
  const bool has_r0 = (row0 < p.rows);
  const bool has_r1 = (BM >= 16u) && (row0 + 8u < p.rows);
  device const bfloat *x_p = x + ulong(row0) * p.k + ulong(g0) * kBK + fn;

  if constexpr (BM == 8u) {
    float4 Dg(0.0f), Du(0.0f);
    #pragma clang loop unroll(disable)
    for (uint rem = g1 - g0; rem > 0u;
         --rem, x_p += kBK, gc += 64ul, uc += 64ul, gsb += swi_sb_stride, usb += swi_sb_stride) {
      const bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
      const bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
      const bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
      const bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
      auto do_half_bm8 = [&](device const uint2 *c0p, device const uint *s0p,
                             thread float4 &D) {
        const uint2 u0 = has_w0 ? c0p[0ul] : uint2(0u);
        const uint2 u1 = has_w1 ? c0p[32ul] : uint2(0u);
        const uint ms0 = has_w0 ? s0p[0ul] : 0u;
        const uint ms1 = has_w1 ? s0p[8ul] : 0u;
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(u0.x, ss0 * float(half((ms0 >> 16u) & 0xFu)), miv_lut);
        const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(u1.x, ss1 * float(half((ms1 >> 16u) & 0xFu)), miv_lut);
        const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(u0.x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), miv_lut);
        const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(u1.x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), miv_lut);
        affine_nax_mma_bm8_bf16<true>(D, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
        const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(u0.y, ss0 * float(half((ms0 >> 24u) & 0xFu)), miv_lut);
        const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(u1.y, ss1 * float(half((ms1 >> 24u) & 0xFu)), miv_lut);
        const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(u0.y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), miv_lut);
        const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(u1.y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), miv_lut);
        affine_nax_mma_bm8_bf16<true>(D, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
      };
      do_half_bm8(gc, gsb, Dg);
      do_half_bm8(uc, usb, Du);
    }

    if constexpr (SK > 1u) {
      auto reduce_vec4 = [&](thread float4 &V) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k > 0u) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 4u; ++i)
            smem_f[((sg_n * (SK - 1u) + (sg_k - 1u)) * 4u + i) * 32u + lane] = V[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u) {
          for (uint s = 1u; s < SK; ++s) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
              V[i] += smem_f[((sg_n * (SK - 1u) + (s - 1u)) * 4u + i) * 32u + lane];
          }
        }
      };
      reduce_vec4(Dg);
      reduce_vec4(Du);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_k == 0u) {
      const uint c_local = sg_n * 16u + fn;
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        smem_f[fm * 64u + c_local + i] =
            float(bfloat(nax_silu_f32(float(bfloat(Dg[i]))) * float(bfloat(Du[i]))));
      }
    }
  } else {
    const ulong x_r8 = ulong(8u) * ulong(p.k);
    device const bfloat *nw_p = FuseNorm ? (norm_w + ulong(g0) * kBK + fn) : nullptr;
    const float norm_s0 = FuseNorm && has_r0 ? tg_inv_rms[fm] : 0.0f;
    const float norm_s1 = FuseNorm && has_r1 ? tg_inv_rms[fm + 8u] : 0.0f;
    vec<float, 8> Dg(0.0f), Du(0.0f);
    #pragma clang loop unroll(disable)
    for (uint rem = g1 - g0; rem > 0u;
         --rem, x_p += kBK, gc += 64ul, uc += 64ul, gsb += swi_sb_stride, usb += swi_sb_stride) {
      const bfloat4 r00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
      const bfloat4 r01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
      const bfloat4 r02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
      const bfloat4 r03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
      const bfloat4 r10 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 0u) : bfloat4(0.0bf);
      const bfloat4 r11 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 16u) : bfloat4(0.0bf);
      const bfloat4 r12 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 32u) : bfloat4(0.0bf);
      const bfloat4 r13 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 48u) : bfloat4(0.0bf);
      const bfloat4 a00 = FuseNorm ? affine_nax_scale_norm_bf4(r00, nw_p + 0u, norm_s0, w_off) : r00;
      const bfloat4 a01 = FuseNorm ? affine_nax_scale_norm_bf4(r01, nw_p + 16u, norm_s0, w_off) : r01;
      const bfloat4 a02 = FuseNorm ? affine_nax_scale_norm_bf4(r02, nw_p + 32u, norm_s0, w_off) : r02;
      const bfloat4 a03 = FuseNorm ? affine_nax_scale_norm_bf4(r03, nw_p + 48u, norm_s0, w_off) : r03;
      const bfloat4 a10 = FuseNorm ? affine_nax_scale_norm_bf4(r10, nw_p + 0u, norm_s1, w_off) : r10;
      const bfloat4 a11 = FuseNorm ? affine_nax_scale_norm_bf4(r11, nw_p + 16u, norm_s1, w_off) : r11;
      const bfloat4 a12 = FuseNorm ? affine_nax_scale_norm_bf4(r12, nw_p + 32u, norm_s1, w_off) : r12;
      const bfloat4 a13 = FuseNorm ? affine_nax_scale_norm_bf4(r13, nw_p + 48u, norm_s1, w_off) : r13;
      if constexpr (FuseNorm) {
        nw_p += kBK;
      }
      auto do_half_bm16 = [&](device const uint2 *c0p, device const uint *s0p,
                              thread vec<float, 8> &D) {
        const uint2 u0 = has_w0 ? c0p[0ul] : uint2(0u);
        const uint2 u1 = has_w1 ? c0p[32ul] : uint2(0u);
        const uint ms0 = has_w0 ? s0p[0ul] : 0u;
        const uint ms1 = has_w1 ? s0p[8ul] : 0u;
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(u0.x, ss0 * float(half((ms0 >> 16u) & 0xFu)), miv_lut);
        const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(u1.x, ss1 * float(half((ms1 >> 16u) & 0xFu)), miv_lut);
        const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(u0.x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), miv_lut);
        const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(u1.x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), miv_lut);
        affine_nax_mma_bm16_bf16<true>(D, a00, a10, a01, a11, b0_lo, b0_hi, b1_lo, b1_hi);
        const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(u0.y, ss0 * float(half((ms0 >> 24u) & 0xFu)), miv_lut);
        const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(u1.y, ss1 * float(half((ms1 >> 24u) & 0xFu)), miv_lut);
        const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(u0.y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), miv_lut);
        const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(u1.y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), miv_lut);
        affine_nax_mma_bm16_bf16<true>(D, a02, a12, a03, a13, b2_lo, b2_hi, b3_lo, b3_hi);
      };
      do_half_bm16(gc, gsb, Dg);
      do_half_bm16(uc, usb, Du);
    }

    if constexpr (SK > 1u) {
      auto reduce_vec8 = [&](thread vec<float, 8> &V) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k > 0u) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 8u; ++i)
            smem_f[((sg_n * (SK - 1u) + (sg_k - 1u)) * 8u + i) * 32u + lane] = V[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k == 0u) {
          for (uint s = 1u; s < SK; ++s) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i)
              V[i] += smem_f[((sg_n * (SK - 1u) + (s - 1u)) * 8u + i) * 32u + lane];
          }
        }
      };
      reduce_vec8(Dg);
      reduce_vec8(Du);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_k == 0u) {
      const uint c_local = sg_n * 16u + fn;
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        smem_f[fm * 64u + c_local + i] =
            float(bfloat(nax_silu_f32(float(bfloat(Dg[i]))) * float(bfloat(Du[i]))));
        smem_f[(fm + 8u) * 64u + c_local + i] =
            float(bfloat(nax_silu_f32(float(bfloat(Dg[4u + i]))) * float(bfloat(Du[4u + i]))));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rows_this = min(BM, p.rows - rb);
  constexpr uint kTotalSgs = 4u * SK;
  for (uint r = sg; r < rows_this; r += kTotalSgs) {
    float v0 = smem_f[r * 64u + lane * 2u];
    float v1 = smem_f[r * 64u + lane * 2u + 1u];
    omlx_m5_fwht64_sg32(v0, v1, lane);
    device bfloat *dst = y + ulong(rb + r) * p.n + tg.x * 64u;
    dst[lane * 2u] = bfloat(v0);
    dst[lane * 2u + 1u] = bfloat(v1);
  }
}

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(NAME, CB, BNS, SK, BM, BUF_FLOATS)    \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_tiled [[buffer(2)]],                                \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxParams &p [[buffer(4)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float parts[BUF_FLOATS]; half2 lut[256u]; } smem;       \
    affine_mivfp4_init_lut2<CB, (SK) * 32u>(smem.lut, sg * 32u + lane);         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    affine_nax_mivfp4_zram_linear_impl<CB, BNS, BM, SK>(                        \
        x, codes, sb_tiled, y, p, smem.parts, smem.lut, lane, sg, tg);          \
  }

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(NAME, CB, SK, BM, BUF_FLOATS)         \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *g_codes [[buffer(1)]],                                \
      device const uint *g_sb_tiled [[buffer(2)]],                              \
      device const uchar *u_codes [[buffer(3)]],                                \
      device const uint *u_sb_tiled [[buffer(4)]],                              \
      device bfloat *y [[buffer(5)]],                                           \
      constant AffineNaxParams &p [[buffer(6)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float parts[BUF_FLOATS]; half2 lut[256u]; } smem;       \
    affine_mivfp4_init_lut2<CB, (SK) * 32u>(smem.lut, sg * 32u + lane);         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    affine_nax_mivfp4_zram_swiglu_impl<CB, BM, SK>(                             \
        x, g_codes, g_sb_tiled, u_codes, u_sb_tiled, y, p, smem.parts,          \
        smem.lut, lane, sg, tg);                                                \
  }

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU64_FWHT(NAME, CB, SK, BM, BUF_FLOATS)  \
  [[max_total_threads_per_threadgroup(4u * (SK) * 32u)]]                        \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *g_codes [[buffer(1)]],                                \
      device const uint *g_sb_tiled [[buffer(2)]],                              \
      device const uchar *u_codes [[buffer(3)]],                                \
      device const uint *u_sb_tiled [[buffer(4)]],                              \
      device bfloat *y [[buffer(5)]],                                           \
      constant AffineNaxParams &p [[buffer(6)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float buf[BUF_FLOATS]; half2 lut[256u]; } smem;         \
    affine_mivfp4_init_lut2<CB, 4u * (SK) * 32u>(smem.lut, sg * 32u + lane);    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    affine_nax_mivfp4_zram_swiglu64_fwht_impl<CB, BM, SK>(                      \
        x, g_codes, g_sb_tiled, u_codes, u_sb_tiled, y, p, smem.buf, smem.lut,  \
        lane, sg, tg);                                                          \
  }

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU64_FWHT_NORM(NAME, CB, SK, BM, BUF_FLOATS) \
  [[max_total_threads_per_threadgroup(4u * (SK) * 32u)]]                        \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const bfloat *norm_w [[buffer(1)]],                                \
      device const uint *rms_sq_buf [[buffer(2)]],                              \
      device const uchar *g_codes [[buffer(3)]],                                \
      device const uint *g_sb_tiled [[buffer(4)]],                              \
      device const uchar *u_codes [[buffer(5)]],                                \
      device const uint *u_sb_tiled [[buffer(6)]],                              \
      device bfloat *y [[buffer(7)]],                                           \
      constant AffineNaxNormParams &p [[buffer(8)]],                            \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float buf[BUF_FLOATS]; half2 lut[256u]; } smem;         \
    threadgroup float tg_inv_rms[16u];                                          \
    affine_mivfp4_init_lut2<CB, 4u * (SK) * 32u>(smem.lut, sg * 32u + lane);    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    affine_nax_mivfp4_zram_swiglu64_fwht_impl<CB, BM, SK, true>(                \
        x, g_codes, g_sb_tiled, u_codes, u_sb_tiled, y, p.base, smem.buf,       \
        smem.lut, lane, sg, tg, norm_w, rms_sq_buf, tg_inv_rms, p.sq_slot_base, \
        p.eps, p.w_off);                                                        \
  }

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR_ADD_SQ(NAME, CB, BNS, SK, BM, BUF_FLOATS) \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_tiled [[buffer(2)]],                                \
      device bfloat *y [[buffer(3)]],                                           \
      device atomic_uint *rms_sq_buf [[buffer(4)]],                             \
      constant AffineNaxAddSqParams &p [[buffer(5)]],                           \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float parts[BUF_FLOATS]; half2 lut[256u]; } smem;       \
    affine_mivfp4_init_lut2<CB, (SK) * 32u>(smem.lut, sg * 32u + lane);         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    affine_nax_mivfp4_zram_linear_core<CB, BNS, BM, SK, true, false>(           \
        x, codes, sb_tiled, y, p.base.n, p.base.k, p.base.rows, tg.x,           \
        tg.x * 16u, p.base.n, p.base.padded_n, smem.parts, smem.lut, lane, sg,  \
        tg.y * BM, rms_sq_buf, p.sq_slot_base);                                 \
  }

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_INSTANTIATE(TAG, CB)                         \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm8_bns16_sk1, CB, 16u, 1u, 8u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm8_bns16_sk2, CB, 16u, 2u, 8u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm8_bns16_sk4, CB, 16u, 4u, 8u, 384u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm8_bns16_sk8, CB, 16u, 8u, 8u, 896u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm8_bns32_sk1, CB, 32u, 1u, 8u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm8_bns32_sk2, CB, 32u, 2u, 8u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm8_bns32_sk4, CB, 32u, 4u, 8u, 384u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm8_bns32_sk8, CB, 32u, 8u, 8u, 896u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm16_bns16_sk1, CB, 16u, 1u, 16u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm16_bns16_sk2, CB, 16u, 2u, 16u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm16_bns16_sk4, CB, 16u, 4u, 16u, 768u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm16_bns16_sk8, CB, 16u, 8u, 16u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm16_bns32_sk1, CB, 32u, 1u, 16u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm16_bns32_sk2, CB, 32u, 2u, 16u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm16_bns32_sk4, CB, 32u, 4u, 16u, 768u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm16_bns32_sk8, CB, 32u, 8u, 16u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm32_bns16_sk1, CB, 16u, 1u, 32u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm32_bns16_sk2, CB, 16u, 2u, 32u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm32_bns16_sk4, CB, 16u, 4u, 32u, 768u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm32_bns16_sk8, CB, 16u, 8u, 32u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm32_bns32_sk1, CB, 32u, 1u, 32u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm32_bns32_sk2, CB, 32u, 2u, 32u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm32_bns32_sk4, CB, 32u, 4u, 32u, 768u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR(omlx_m5_affine_nax_##TAG##_zram_bm32_bns32_sk8, CB, 32u, 8u, 32u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(omlx_m5_affine_nax_##TAG##_zram_swiglu_bm8_sk1, CB, 1u, 8u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(omlx_m5_affine_nax_##TAG##_zram_swiglu_bm8_sk2, CB, 2u, 8u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(omlx_m5_affine_nax_##TAG##_zram_swiglu_bm8_sk4, CB, 4u, 8u, 768u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(omlx_m5_affine_nax_##TAG##_zram_swiglu_bm8_sk8, CB, 8u, 8u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(omlx_m5_affine_nax_##TAG##_zram_swiglu_bm16_sk1, CB, 1u, 16u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(omlx_m5_affine_nax_##TAG##_zram_swiglu_bm16_sk2, CB, 2u, 16u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(omlx_m5_affine_nax_##TAG##_zram_swiglu_bm16_sk4, CB, 4u, 16u, 768u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(omlx_m5_affine_nax_##TAG##_zram_swiglu_bm16_sk8, CB, 8u, 16u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM16_BN32(omlx_m5_affine_nax_##TAG##_zram_bm16_bn32_bns16_sk4, CB, 4u, 768u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM16_BN32(omlx_m5_affine_nax_##TAG##_zram_bm16_bn32_bns16_sk8, CB, 8u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(omlx_m5_affine_nax_##TAG##_zram_swiglu_bm32_sk1, CB, 1u, 32u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(omlx_m5_affine_nax_##TAG##_zram_swiglu_bm32_sk2, CB, 2u, 32u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(omlx_m5_affine_nax_##TAG##_zram_swiglu_bm32_sk4, CB, 4u, 32u, 768u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU(omlx_m5_affine_nax_##TAG##_zram_swiglu_bm32_sk8, CB, 8u, 32u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU64_FWHT(omlx_m5_affine_nax_##TAG##_zram_swiglu64_bm8_sk1_fwht64, CB, 1u, 8u, 512u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU64_FWHT(omlx_m5_affine_nax_##TAG##_zram_swiglu64_bm8_sk2_fwht64, CB, 2u, 8u, 512u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU64_FWHT(omlx_m5_affine_nax_##TAG##_zram_swiglu64_bm16_sk1_fwht64, CB, 1u, 16u, 1024u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU64_FWHT(omlx_m5_affine_nax_##TAG##_zram_swiglu64_bm16_sk2_fwht64, CB, 2u, 16u, 1024u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM16_BN32_ADD_SQ(omlx_m5_affine_nax_##TAG##_zram_bm16_bn32_bns16_sk8_add_sq, CB, 8u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM16_BN32_FWHT(omlx_m5_affine_nax_##TAG##_zram_bm16_bn32_bns16_sk8_fwht64, CB, 8u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM16_BN32_FWHT_ADD_SQ(omlx_m5_affine_nax_##TAG##_zram_bm16_bn32_bns16_sk8_fwht64_add_sq, CB, 8u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_LINEAR_ADD_SQ(omlx_m5_affine_nax_##TAG##_zram_bm16_bns16_sk8_add_sq, CB, 16u, 8u, 16u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU64_FWHT_NORM(omlx_m5_affine_nax_##TAG##_zram_swiglu64_bm16_sk1_fwht64_norm, CB, 1u, 16u, 1024u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_SWIGLU64_FWHT_NORM(omlx_m5_affine_nax_##TAG##_zram_swiglu64_bm16_sk2_fwht64_norm, CB, 2u, 16u, 1024u)

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(NAME, CB, SK, BM, BUF_FLOATS)        \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c0 [[buffer(1)]],                                     \
      device const uint *sb0 [[buffer(2)]],                                     \
      device const uchar *c1 [[buffer(3)]],                                     \
      device const uint *sb1 [[buffer(4)]],                                     \
      device const uchar *c2 [[buffer(5)]],                                     \
      device const uint *sb2 [[buffer(6)]],                                     \
      device const uchar *c3 [[buffer(7)]],                                     \
      device const uint *sb3 [[buffer(8)]],                                     \
      device bfloat *y [[buffer(9)]],                                           \
      constant AffineNaxZramConcat4Params &p [[buffer(10)]],                    \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float parts[BUF_FLOATS]; half2 lut[256u]; } smem;       \
    affine_mivfp4_init_lut2<CB, (SK) * 32u>(smem.lut, sg * 32u + lane);         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    affine_nax_mivfp4_zram_concat4_impl<CB, BM, SK>(                            \
        x, c0, sb0, c1, sb1, c2, sb2, c3, sb3, y, p, smem.parts, smem.lut,      \
        lane, sg, tg);                                                          \
  }

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4_INSTANTIATE(TAG, CB)                 \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(omlx_m5_affine_nax_##TAG##_zram_concat4_bm8_sk1, CB, 1u, 8u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(omlx_m5_affine_nax_##TAG##_zram_concat4_bm8_sk2, CB, 2u, 8u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(omlx_m5_affine_nax_##TAG##_zram_concat4_bm8_sk4, CB, 4u, 8u, 384u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(omlx_m5_affine_nax_##TAG##_zram_concat4_bm8_sk8, CB, 8u, 8u, 896u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(omlx_m5_affine_nax_##TAG##_zram_concat4_bm16_sk1, CB, 1u, 16u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(omlx_m5_affine_nax_##TAG##_zram_concat4_bm16_sk2, CB, 2u, 16u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(omlx_m5_affine_nax_##TAG##_zram_concat4_bm16_sk4, CB, 4u, 16u, 768u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(omlx_m5_affine_nax_##TAG##_zram_concat4_bm16_sk8, CB, 8u, 16u, 1792u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(omlx_m5_affine_nax_##TAG##_zram_concat4_bm32_sk1, CB, 1u, 32u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(omlx_m5_affine_nax_##TAG##_zram_concat4_bm32_sk2, CB, 2u, 32u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(omlx_m5_affine_nax_##TAG##_zram_concat4_bm32_sk4, CB, 4u, 32u, 768u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4(omlx_m5_affine_nax_##TAG##_zram_concat4_bm32_sk8, CB, 8u, 32u, 1792u)

OMLX_M5_AFFINE_MIVFP4_ZRAM_INSTANTIATE(mivfp4_e2m1, 0u)
OMLX_M5_AFFINE_MIVFP4_ZRAM_INSTANTIATE(mivfp4_gauss, 1u)
OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4_INSTANTIATE(mivfp4_e2m1, 0u)
OMLX_M5_AFFINE_MIVFP4_ZRAM_CONCAT4_INSTANTIATE(mivfp4_gauss, 1u)

// ============================================================================
// Stage-4 P5b: BM=8 Hybrid 4-Output Direct-Dest NAX GEMM + Inline FWHT-64 &
// Inline Q8 xsum (0 B extra SRAM, 0 dynamic shuffles, 0 AIR allocas, 0 B spill)
// ============================================================================

__attribute__((always_inline))
inline bfloat4 affine_zram_q8_unpack4(uint w32) {
  const uchar4 bytes = as_type<uchar4>(w32);
  return bfloat4(bfloat(bytes.x), bfloat(bytes.y), bfloat(bytes.z), bfloat(bytes.w));
}

// Compile-time dead-code-eliminated Apple9 fallback for BM=8 ZRAM MIVFP4/Q8 kernels
// (allows OMLX_M5_FORCE_NAX_APPLE10=1 & w4a8_nax_tests verification on Apple9 M4
// with 0 extra SRAM, 0 dynamic shuffles, 0 AIR allocas, 0 extra barriers, direct
// read-only codebook decode on SK > 1 to avoid parts/lut aliasing, and 0 overhead on Apple10).
inline bfloat4 affine_zram_mivfp4_unpack4_direct(
    uint h16, float s, uint cb_gauss) {
  float4 v;
  #pragma clang loop unroll(disable)
  for (uint j = 0u; j < 4u; ++j) {
    const uint nib = (h16 >> (j * 4u)) & 0xFu;
    const uint m = nib & 7u;
    const uint mag = cb_gauss ? (m + ((0xB7532100u >> (m * 4u)) & 0xFu))
                              : ((0xC8643210u >> (m * 4u)) & 0xFu);
    const half h = as_type<half>(ushort(0x6400u | mag)) - 1024.0h;
    v[j] = float(as_type<half>(ushort(as_type<ushort>(h) | ((nib & 8u) << 12u))));
  }
  return bfloat4(v * s);
}
template <uint BN_STORED, uint SK, bool IsQ8, bool InlineFwht>
inline void affine_nax_bm8_apple9_fallback(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_buf,
    device bfloat *y,
    uint part_n,
    uint k,
    uint rows,
    uint tile_n,
    uint out_col_base,
    uint out_stride,
    uint sb_stride_n,
    threadgroup float *parts,
    threadgroup const half2 *miv_lut,
    uint lane,
    uint sg,
    uint rb) {
  // [MODEL:Qwen4-35B-A3B] Keep Apple9 fallback <= ~38 GPR (unroll-disabled per-row loop)
  // so its presence in the unified Metal 4 PSO never inflates Apple10 AGX GPR allocation.
  constexpr uint kBK = 64u;
  const uint local_n0 = tile_n * 16u;
  if (rb >= rows || local_n0 >= part_n) return;

  const uint groups = k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint q = lane & 3u;
  const uint c8 = lane >> 2u; // 0..7
  const uint stored_tile_n = local_n0 / BN_STORED;
  const uint rn_base = local_n0 % BN_STORED;
  const ulong tbase = ulong(stored_tile_n) * ulong(groups);
  const ulong g_sb_stride =
      (sb_stride_n != 0u) ? ulong(sb_stride_n) : ulong(BN_STORED);

  // Detect MIVFP4 codebook once before SK > 1 writes clobber the aliased
  // smem.lut union (e2m1 unit(7)=12.0h vs gauss unit(7)=18.0h; miv_lut stays read-only).
  uint cb_gauss = 0u;
  if constexpr (!IsQ8 && SK > 1u) {
    cb_gauss = (miv_lut[7u].x != half(12.0h)) ? 1u : 0u;
  }

  #pragma clang loop unroll(disable)
  for (uint rr = 0u; rr < 8u; ++rr) {
    const uint row = rb + rr;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (row < rows) {
      #pragma clang loop unroll(disable)
      for (uint g = g0; g < g1; ++g) {
        device const bfloat *xr = x + ulong(row) * k + g * kBK + q * 4u;
        bfloat4 bx0 = *reinterpret_cast<device const bfloat4 *>(xr + 0u);
        bfloat4 bx1 = *reinterpret_cast<device const bfloat4 *>(xr + 16u);
        bfloat4 bx2 = *reinterpret_cast<device const bfloat4 *>(xr + 32u);
        bfloat4 bx3 = *reinterpret_cast<device const bfloat4 *>(xr + 48u);
        if constexpr (InlineFwht) {
          affine_nax_fwht64_bm8_inreg<2u>(bx0, bx1, bx2, bx3, lane);
        }
        float xr_sum = 0.0f;
        if constexpr (IsQ8) {
          const float4 sx = float4(bx0) + float4(bx1) + float4(bx2) + float4(bx3);
          xr_sum = (sx.x + sx.y) + (sx.z + sx.w);
          xr_sum += simd_shuffle_xor(xr_sum, ushort(1u));
          xr_sum += simd_shuffle_xor(xr_sum, ushort(2u));
        }
        #pragma clang loop unroll(disable)
        for (uint hc = 0u; hc < 2u; ++hc) {
          const uint col_off = c8 + hc * 8u;
          const uint rn = rn_base + col_off;
          const bool has_w = (local_n0 + col_off < part_n);
          const ulong sb_idx =
              (sb_stride_n != 0u)
                  ? (ulong(g) * g_sb_stride + local_n0 + col_off)
                  : ((tbase + ulong(g)) * ulong(BN_STORED) + rn);
          float p_dot = 0.0f;
          float c_val = 0.0f;
          if constexpr (IsQ8) {
            const uint4 u =
                has_w ? reinterpret_cast<device const uint4 *>(
                            codes + (tbase + ulong(g)) * (ulong(BN_STORED) * 64ul) +
                            ulong(rn) * 64ul)[q]
                      : uint4(0u);
            p_dot = dot(float4(bx0), float4(affine_zram_q8_unpack4(u.x))) +
                    dot(float4(bx1), float4(affine_zram_q8_unpack4(u.y))) +
                    dot(float4(bx2), float4(affine_zram_q8_unpack4(u.z))) +
                    dot(float4(bx3), float4(affine_zram_q8_unpack4(u.w)));
            p_dot += simd_shuffle_xor(p_dot, ushort(1u));
            p_dot += simd_shuffle_xor(p_dot, ushort(2u));
            const uint sb_u = has_w ? sb_buf[sb_idx] : 0u;
            const vec<bfloat, 2> sp = as_type<vec<bfloat, 2>>(sb_u);
            c_val = fma(float(sp[0]), p_dot, float(sp[1]) * xr_sum);
          } else {
            const uint2 u =
                has_w ? reinterpret_cast<device const uint2 *>(
                            codes + (tbase + ulong(g)) * (ulong(BN_STORED) * 32ul) +
                            ulong(rn) * 32ul)[q]
                      : uint2(0u);
            const uint ms = has_w ? sb_buf[sb_idx] : 0u;
            const float ss = omlx_m5_mivfp4_super_scale_f32(ms);
            if constexpr (SK > 1u) {
              p_dot = dot(float4(bx0), float4(affine_zram_mivfp4_unpack4_direct(u.x, ss * float(half((ms >> 16u) & 0xFu)), cb_gauss)));
              p_dot += dot(float4(bx1), float4(affine_zram_mivfp4_unpack4_direct(u.x >> 16u, ss * float(half((ms >> 20u) & 0xFu)), cb_gauss)));
              p_dot += dot(float4(bx2), float4(affine_zram_mivfp4_unpack4_direct(u.y, ss * float(half((ms >> 24u) & 0xFu)), cb_gauss)));
              p_dot += dot(float4(bx3), float4(affine_zram_mivfp4_unpack4_direct(u.y >> 16u, ss * float(half((ms >> 28u) & 0xFu)), cb_gauss)));
            } else {
              p_dot = dot(float4(bx0), float4(affine_zram_mivfp4_unpack4(u.x, ss * float(half((ms >> 16u) & 0xFu)), miv_lut)));
              p_dot += dot(float4(bx1), float4(affine_zram_mivfp4_unpack4(u.x >> 16u, ss * float(half((ms >> 20u) & 0xFu)), miv_lut)));
              p_dot += dot(float4(bx2), float4(affine_zram_mivfp4_unpack4(u.y, ss * float(half((ms >> 24u) & 0xFu)), miv_lut)));
              p_dot += dot(float4(bx3), float4(affine_zram_mivfp4_unpack4(u.y >> 16u, ss * float(half((ms >> 28u) & 0xFu)), miv_lut)));
            }
            p_dot += simd_shuffle_xor(p_dot, ushort(1u));
            p_dot += simd_shuffle_xor(p_dot, ushort(2u));
            c_val = p_dot;
          }
          if (hc == 0u) acc0 += c_val;
          else acc1 += c_val;
        }
      }
    }
    if constexpr (SK > 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg > 0u) {
        parts[((sg - 1u) * 2u + 0u) * 32u + lane] = acc0;
        parts[((sg - 1u) * 2u + 1u) * 32u + lane] = acc1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          acc0 += parts[((s - 1u) * 2u + 0u) * 32u + lane];
          acc1 += parts[((s - 1u) * 2u + 1u) * 32u + lane];
        }
      }
    }
    if (sg == 0u && q == 0u && row < rows) {
      if (local_n0 + c8 < part_n) {
        y[ulong(row) * out_stride + out_col_base + c8] = bfloat(acc0);
      }
      if (local_n0 + c8 + 8u < part_n) {
        y[ulong(row) * out_stride + out_col_base + c8 + 8u] = bfloat(acc1);
      }
    }
  }
}

// BM=8 MIVFP4 ZRAM core (codebook-agnostic once miv_lut is initialized) with
// optional in-register FWHT-64 + zero-overhead Apple9 fallback.
template <uint BN_STORED, uint SK, bool InlineFwht>
inline void affine_nax_mivfp4_zram_bm8_core(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_tiled,
    device bfloat *y,
    uint part_n,
    uint k,
    uint rows,
    uint tile_n,
    uint out_col_base,
    uint out_stride,
    uint sb_stride_n,
    threadgroup float *parts,
    threadgroup const half2 *miv_lut,
    uint lane,
    uint sg,
    uint rb) {
  static_assert(BN_STORED == 16u || BN_STORED == 32u, "BN_STORED must be 16 or 32");
  if (!affine_has_apple10_nax_layout()) {
    affine_nax_bm8_apple9_fallback<BN_STORED, SK, false, InlineFwht>(
        x, codes, sb_tiled, y, part_n, k, rows, tile_n, out_col_base,
        out_stride, sb_stride_n, parts, miv_lut, lane, sg, rb);
    return;
  }
  constexpr uint kBK = 64u;
  const uint local_n0 = tile_n * 16u;
  if (rb >= rows || local_n0 >= part_n) return;

  const uint groups = k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u)); // 0..7
  const uint q = ((qid & 2u) | (lane & 1u));           // 0..3
  const uint fn = q * 4u;

  const uint stored_tile_n = local_n0 / BN_STORED;
  const uint rn_base = local_n0 % BN_STORED;
  const ulong tbase = ulong(stored_tile_n) * ulong(groups);
  const ulong g_code_u_stride = ulong(BN_STORED) * 8ul;
  const ulong g_sb_stride =
      (sb_stride_n != 0u) ? ulong(sb_stride_n) : ulong(BN_STORED);

  const uint rn0 = rn_base + fm;
  const bool has_w0 = (local_n0 + fm < part_n);
  const bool has_w1 = (local_n0 + fm + 8u < part_n);
  device const uint *wc0_u =
      reinterpret_cast<device const uint *>(
          codes + tbase * (ulong(BN_STORED) * 32ul) + ulong(rn0) * 32ul) +
      ulong(q) * 2ul + ulong(g0) * g_code_u_stride;
  device const uint *wsb0_p =
      ((sb_stride_n != 0u) ? (sb_tiled + local_n0 + fm)
                           : (sb_tiled + tbase * ulong(BN_STORED) + rn0)) +
      ulong(g0) * g_sb_stride;

  const uint row0 = rb + fm;
  const bool has_r0 = (row0 < rows);
  device const bfloat *x_p = x + ulong(row0) * k + ulong(g0) * kBK + fn;

  // [MODEL:Qwen4-35B-A3B] Use 4-lane float4 D0 + affine_nax_mma_bm8_bf16 + split uint
  // sub-MMA code loads to compress MIVFP4 BM=8 (+FWHT-64) below 62 GPR.
  float4 D0(0.0f);

  for (uint g = g0; g < g1;
       ++g, x_p += kBK, wc0_u += g_code_u_stride, wsb0_p += g_sb_stride) {
    bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
    bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
    bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
    bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
    if constexpr (InlineFwht) {
      affine_nax_fwht64_bm8_inreg(a00, a01, a02, a03, lane);
    }

    const uint ms0 = has_w0 ? wsb0_p[0ul] : 0u;
    const uint ms1 = has_w1 ? wsb0_p[8ul] : 0u;
    const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
    const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
    {
      const uint u0_x = has_w0 ? wc0_u[0ul] : 0u;
      const uint u1_x = has_w1 ? wc0_u[64ul] : 0u;
      const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), miv_lut);
      const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), miv_lut);
      const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), miv_lut);
      const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), miv_lut);
      affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
    }
    simdgroup_barrier(mem_flags::mem_none);
    {
      const uint u0_y = has_w0 ? wc0_u[1ul] : 0u;
      const uint u1_y = has_w1 ? wc0_u[65ul] : 0u;
      const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), miv_lut);
      const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), miv_lut);
      const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), miv_lut);
      const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), miv_lut);
      affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        parts[((sg - 1u) * 4u + i) * 32u + lane] = D0[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          D0[i] += parts[((s - 1u) * 4u + i) * 32u + lane];
        }
      }
    }
  }

  if (sg == 0u) {
    const uint local_col = local_n0 + fn;
    const uint c_col = out_col_base + fn;
    const uint r_lo = rb + fm;
    if (r_lo < rows) {
      const bfloat4 out_b = bfloat4(D0);
      const bool aligned_stride =
          ((out_stride & 3u) == 0u) && ((out_col_base & 3u) == 0u);
      if (aligned_stride && local_col + 3u < part_n) {
        *reinterpret_cast<device bfloat4 *>(y + ulong(r_lo) * out_stride + c_col) = out_b;
      } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          if (local_col + j < part_n) {
            y[ulong(r_lo) * out_stride + c_col + j] = out_b[j];
          }
        }
      }
    }
  }
}

// BM=8 Q8 ZRAM core: bit-exact uchar4->bfloat4 NAX MMA + 2-op xor(1,8) inline
// xsum (0 standalone xsum_g64 dispatch!) + optional in-register FWHT-64!
template <uint BN_STORED, uint SK, bool InlineFwht>
inline void affine_nax_q8_zram_bm8_core(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_buf,
    device bfloat *y,
    uint part_n,
    uint k,
    uint rows,
    uint tile_n,
    uint out_col_base,
    uint out_stride,
    uint sb_stride_n,
    threadgroup float *parts,
    uint lane,
    uint sg,
    uint rb) {
  static_assert(BN_STORED == 16u || BN_STORED == 32u, "BN_STORED must be 16 or 32");
  if (!affine_has_apple10_nax_layout()) {
    affine_nax_bm8_apple9_fallback<BN_STORED, SK, true, InlineFwht>(
        x, codes, sb_buf, y, part_n, k, rows, tile_n, out_col_base,
        out_stride, sb_stride_n, parts, nullptr, lane, sg, rb);
    return;
  }
  constexpr uint kBK = 64u;
  const uint local_n0 = tile_n * 16u;
  if (rb >= rows || local_n0 >= part_n) return;

  const uint groups = k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u)); // 0..7
  const uint q = ((qid & 2u) | (lane & 1u));           // 0..3
  const uint fn = q * 4u;

  const uint stored_tile_n = local_n0 / BN_STORED;
  const uint rn_base = local_n0 % BN_STORED;
  const ulong tbase = ulong(stored_tile_n) * ulong(groups);
  const ulong g_code_u2_stride = ulong(BN_STORED) * 8ul; // BN_STORED * 64 B / 8 B
  const ulong g_sb_stride =
      (sb_stride_n != 0u) ? ulong(sb_stride_n) : ulong(BN_STORED);

  const uint rn0 = rn_base + fm;
  const bool has_w0 = (local_n0 + fm < part_n);
  const bool has_w1 = (local_n0 + fm + 8u < part_n);
  device const uint2 *wc0_u2 =
      reinterpret_cast<device const uint2 *>(
          codes + tbase * (ulong(BN_STORED) * 64ul) + ulong(rn0) * 64ul) +
      ulong(q) * 2ul + ulong(g0) * g_code_u2_stride;
  device const uint *wsb_p =
      ((sb_stride_n != 0u) ? (sb_buf + local_n0 + fn)
                           : (sb_buf + tbase * ulong(BN_STORED) + rn_base + fn)) +
      ulong(g0) * g_sb_stride;

  const uint row0 = rb + fm;
  const bool has_r0 = (row0 < rows);
  device const bfloat *x_p = x + ulong(row0) * k + ulong(g0) * kBK + fn;

  // [MODEL:Qwen4-35B-A3B] Compress Q8 BM=8 (+FWHT-64) from 89-100 GPR -> <=62 GPR:
  // 4-lane float4 D0 & P (eliminating 8 dead upper C lanes), split uint2 sub-MMA
  // loads (killing u0.zw/u1.zw live range across sub-MMA 0), and derived wc0_u2[64].
  float4 D0(0.0f);

  for (uint g = g0; g < g1;
       ++g, x_p += kBK, wc0_u2 += g_code_u2_stride, wsb_p += g_sb_stride) {
    bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
    bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
    bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
    bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
    if constexpr (InlineFwht) {
      affine_nax_fwht64_bm8_inreg(a00, a01, a02, a03, lane);
    }

    const float4 sx = float4(a00) + float4(a01) + float4(a02) + float4(a03);
    float xsum_r = (sx.x + sx.y) + (sx.z + sx.w);
    xsum_r += simd_shuffle_xor(xsum_r, ushort(1u));
    xsum_r += simd_shuffle_xor(xsum_r, ushort(8u));

    float4 P(0.0f);
    {
      const uint2 u0_lo = has_w0 ? wc0_u2[0ul] : uint2(0u);
      const uint2 u1_lo = has_w1 ? wc0_u2[64ul] : uint2(0u);
      affine_nax_mma_bm8_bf16<false>(
          P, a00, a01,
          affine_zram_q8_unpack4(u0_lo.x),
          affine_zram_q8_unpack4(u1_lo.x),
          affine_zram_q8_unpack4(u0_lo.y),
          affine_zram_q8_unpack4(u1_lo.y));
    }
    {
      const uint2 u0_hi = has_w0 ? wc0_u2[1ul] : uint2(0u);
      const uint2 u1_hi = has_w1 ? wc0_u2[65ul] : uint2(0u);
      affine_nax_mma_bm8_bf16<true>(
          P, a02, a03,
          affine_zram_q8_unpack4(u0_hi.x),
          affine_zram_q8_unpack4(u1_hi.x),
          affine_zram_q8_unpack4(u0_hi.y),
          affine_zram_q8_unpack4(u1_hi.y));
    }

    const uint4 sb4 = *reinterpret_cast<device const uint4 *>(wsb_p);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const vec<bfloat, 2> sb_p = as_type<vec<bfloat, 2>>(sb4[j]);
      D0[j] = fma(float(sb_p[0]), P[j], fma(float(sb_p[1]), xsum_r, D0[j]));
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        parts[((sg - 1u) * 4u + i) * 32u + lane] = D0[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          D0[i] += parts[((s - 1u) * 4u + i) * 32u + lane];
        }
      }
    }
  }

  if (sg == 0u) {
    const uint local_col = local_n0 + fn;
    const uint c_col = out_col_base + fn;
    const uint r_lo = rb + fm;
    if (r_lo < rows) {
      const bfloat4 out_b = bfloat4(D0);
      const bool aligned_stride =
          ((out_stride & 3u) == 0u) && ((out_col_base & 3u) == 0u);
      if (aligned_stride && local_col + 3u < part_n) {
        *reinterpret_cast<device bfloat4 *>(y + ulong(r_lo) * out_stride + c_col) = out_b;
      } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          if (local_col + j < part_n) {
            y[ulong(r_lo) * out_stride + c_col + j] = out_b[j];
          }
        }
      }
    }
  }
}

// [MODEL:Qwen3.8-27B] BM=8/16/32 Q8 ZRAM linear core (Apple10 NAX + L1-hot single-P reuse for BM=32 + optional inline FWHT-64 for BM=16).
template <uint BN_STORED, uint BM, uint SK,
          bool InlineFwht = false, bool AddSq = false, bool FuseNorm = false>
inline void affine_nax_q8_zram_linear_core(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_buf,
    device bfloat *y,
    uint part_n,
    uint k,
    uint rows,
    uint tile_n,
    uint out_col_base,
    uint out_stride,
    uint sb_stride_n,
    threadgroup float *parts,
    uint lane,
    uint sg,
    uint rb,
    device atomic_uint *rms_sq_buf = nullptr,
    uint sq_slot_base = 0u,
    device const bfloat *norm_w = nullptr,
    threadgroup const float *tg_inv_rms = nullptr,
    float w_off = 0.0f) {
  static_assert(BM == 8u || BM == 16u || BM == 32u, "BM must be 8, 16, or 32");
  static_assert(BN_STORED == 16u || BN_STORED == 32u, "BN_STORED must be 16 or 32");
  if constexpr (BM == 8u) {
    affine_nax_q8_zram_bm8_core<BN_STORED, SK, false>(
        x, codes, sb_buf, y, part_n, k, rows, tile_n, out_col_base,
        out_stride, sb_stride_n, parts, lane, sg, rb);
    return;
  }
  if (!affine_has_apple10_nax_layout()) {
    for (uint sub = 0u; sub < BM; sub += 8u) {
      affine_nax_bm8_apple9_fallback<BN_STORED, SK, true, false>(
          x, codes, sb_buf, y, part_n, k, rows, tile_n, out_col_base,
          out_stride, sb_stride_n, parts, nullptr, lane, sg, rb + sub);
      if constexpr (SK > 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    return;
  }
  constexpr uint kBK = 64u;
  const uint local_n0 = tile_n * 16u;
  if (rb >= rows || local_n0 >= part_n) return;

  const uint groups = k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u)); // 0..7
  const uint q = ((qid & 2u) | (lane & 1u));           // 0..3
  const uint fn = q * 4u;

  const uint stored_tile_n = local_n0 / BN_STORED;
  const uint rn_base = local_n0 % BN_STORED;
  const ulong tbase = ulong(stored_tile_n) * ulong(groups);
  const ulong g_code_u2_stride = ulong(BN_STORED) * 8ul;
  const ulong g_sb_stride =
      (sb_stride_n != 0u) ? ulong(sb_stride_n) : ulong(BN_STORED);

  const uint rn0 = rn_base + fm;
  const uint row0 = rb + fm;
  const bool has_hi = (BM == 32u) && (rb + 16u < rows);
  const uint mask =
      ((local_n0 + fm < part_n) ? 1u : 0u) |
      ((local_n0 + fm + 8u < part_n) ? 2u : 0u) |
      ((row0 < rows) ? 4u : 0u) |
      ((row0 + 8u < rows) ? 8u : 0u) |
      (has_hi ? 16u : 0u) |
      ((has_hi && (row0 + 16u < rows)) ? 32u : 0u) |
      ((has_hi && (row0 + 24u < rows)) ? 64u : 0u);

  device const uint2 *wc0_u2 =
      reinterpret_cast<device const uint2 *>(
          codes + tbase * (ulong(BN_STORED) * 64ul) + ulong(rn0) * 64ul) +
      ulong(q) * 2ul + ulong(g0) * g_code_u2_stride;
  device const uint *wsb_p =
      ((sb_stride_n != 0u) ? (sb_buf + local_n0 + fn)
                           : (sb_buf + tbase * ulong(BN_STORED) + rn_base + fn)) +
      ulong(g0) * g_sb_stride;
  device const bfloat *x_p = x + ulong(row0) * k + ulong(g0) * kBK + fn;
  device const bfloat *nw_p = FuseNorm ? (norm_w + ulong(g0) * kBK + fn) : nullptr;
  const float norm_s0 = FuseNorm && ((mask & 4u) != 0u) ? tg_inv_rms[fm] : 0.0f;
  const float norm_s1 = FuseNorm && ((mask & 8u) != 0u) ? tg_inv_rms[fm + 8u] : 0.0f;
  const ulong x_r8 = ulong(8u) * ulong(k);

  vec<float, 8> D0(0.0f), D1(0.0f);

  #pragma clang loop unroll(disable)
  for (uint rem = g1 - g0; rem > 0u;
       --rem, x_p += kBK, wc0_u2 += g_code_u2_stride, wsb_p += g_sb_stride) {
    const uint4 sb4 = *reinterpret_cast<device const uint4 *>(wsb_p);
    {
      vec<float, 8> P(0.0f);
      float xsum0 = 0.0f, xsum1 = 0.0f;
      bfloat4 fw00 = bfloat4(0.0bf), fw01 = bfloat4(0.0bf),
              fw02 = bfloat4(0.0bf), fw03 = bfloat4(0.0bf);
      bfloat4 fw10 = bfloat4(0.0bf), fw11 = bfloat4(0.0bf),
              fw12 = bfloat4(0.0bf), fw13 = bfloat4(0.0bf);
      if constexpr (InlineFwht) {
        fw00 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
        fw01 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
        fw02 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
        fw03 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
        affine_nax_fwht64_bm8_inreg(fw00, fw01, fw02, fw03, lane);
        fw10 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 0u) : bfloat4(0.0bf);
        fw11 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 16u) : bfloat4(0.0bf);
        fw12 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 32u) : bfloat4(0.0bf);
        fw13 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 48u) : bfloat4(0.0bf);
        affine_nax_fwht64_bm8_inreg(fw10, fw11, fw12, fw13, lane);
      }
      {
        const uint2 u0_lo = ((mask & 1u) != 0u) ? wc0_u2[0ul] : uint2(0u);
        const uint2 u1_lo = ((mask & 2u) != 0u) ? wc0_u2[64ul] : uint2(0u);
        const bfloat4 r00 = InlineFwht ? fw00 : (((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf));
        const bfloat4 r01 = InlineFwht ? fw01 : (((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf));
        const bfloat4 r10 = InlineFwht ? fw10 : (((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 0u) : bfloat4(0.0bf));
        const bfloat4 r11 = InlineFwht ? fw11 : (((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 16u) : bfloat4(0.0bf));
        const bfloat4 a00 = FuseNorm ? affine_nax_scale_norm_bf4(r00, nw_p + 0u, norm_s0, w_off) : r00;
        const bfloat4 a01 = FuseNorm ? affine_nax_scale_norm_bf4(r01, nw_p + 16u, norm_s0, w_off) : r01;
        const bfloat4 a10 = FuseNorm ? affine_nax_scale_norm_bf4(r10, nw_p + 0u, norm_s1, w_off) : r10;
        const bfloat4 a11 = FuseNorm ? affine_nax_scale_norm_bf4(r11, nw_p + 16u, norm_s1, w_off) : r11;
        const float4 s0 = float4(a00) + float4(a01);
        const float4 s1 = float4(a10) + float4(a11);
        xsum0 = (s0.x + s0.y) + (s0.z + s0.w);
        xsum1 = (s1.x + s1.y) + (s1.z + s1.w);
        affine_nax_mma_bm16_bf16<false>(
            P, a00, a10, a01, a11,
            affine_zram_q8_unpack4(u0_lo.x),
            affine_zram_q8_unpack4(u1_lo.x),
            affine_zram_q8_unpack4(u0_lo.y),
            affine_zram_q8_unpack4(u1_lo.y));
      }
      simdgroup_barrier(mem_flags::mem_none);
      {
        const uint2 u0_hi = ((mask & 1u) != 0u) ? wc0_u2[1ul] : uint2(0u);
        const uint2 u1_hi = ((mask & 2u) != 0u) ? wc0_u2[65ul] : uint2(0u);
        const bfloat4 r02 = InlineFwht ? fw02 : (((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf));
        const bfloat4 r03 = InlineFwht ? fw03 : (((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf));
        const bfloat4 r12 = InlineFwht ? fw12 : (((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 32u) : bfloat4(0.0bf));
        const bfloat4 r13 = InlineFwht ? fw13 : (((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 48u) : bfloat4(0.0bf));
        const bfloat4 a02 = FuseNorm ? affine_nax_scale_norm_bf4(r02, nw_p + 32u, norm_s0, w_off) : r02;
        const bfloat4 a03 = FuseNorm ? affine_nax_scale_norm_bf4(r03, nw_p + 48u, norm_s0, w_off) : r03;
        const bfloat4 a12 = FuseNorm ? affine_nax_scale_norm_bf4(r12, nw_p + 32u, norm_s1, w_off) : r12;
        const bfloat4 a13 = FuseNorm ? affine_nax_scale_norm_bf4(r13, nw_p + 48u, norm_s1, w_off) : r13;
        const float4 s0 = float4(a02) + float4(a03);
        const float4 s1 = float4(a12) + float4(a13);
        xsum0 += (s0.x + s0.y) + (s0.z + s0.w);
        xsum1 += (s1.x + s1.y) + (s1.z + s1.w);
        xsum0 += simd_shuffle_xor(xsum0, ushort(1u));
        xsum0 += simd_shuffle_xor(xsum0, ushort(8u));
        xsum1 += simd_shuffle_xor(xsum1, ushort(1u));
        xsum1 += simd_shuffle_xor(xsum1, ushort(8u));
        affine_nax_mma_bm16_bf16<true>(
            P, a02, a12, a03, a13,
            affine_zram_q8_unpack4(u0_hi.x),
            affine_zram_q8_unpack4(u1_hi.x),
            affine_zram_q8_unpack4(u0_hi.y),
            affine_zram_q8_unpack4(u1_hi.y));
      }
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const vec<bfloat, 2> sb_p = as_type<vec<bfloat, 2>>(sb4[j]);
        D0[j] = fma(float(sb_p[0]), P[j], fma(float(sb_p[1]), xsum0, D0[j]));
        D0[4u + j] = fma(float(sb_p[0]), P[4u + j], fma(float(sb_p[1]), xsum1, D0[4u + j]));
      }
    }
    if constexpr (FuseNorm) {
      nw_p += kBK;
    }

    if constexpr (BM == 32u) {
      if ((mask & 16u) != 0u) {
        device const bfloat *x_p2 = x_p + 2ul * x_r8;
        vec<float, 8> P(0.0f);
        float xsum0 = 0.0f, xsum1 = 0.0f;
        {
          const uint2 u0_lo = ((mask & 1u) != 0u) ? wc0_u2[0ul] : uint2(0u);
          const uint2 u1_lo = ((mask & 2u) != 0u) ? wc0_u2[64ul] : uint2(0u);
          const bfloat4 c00 = ((mask & 32u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + 0u) : bfloat4(0.0bf);
          const bfloat4 c01 = ((mask & 32u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + 16u) : bfloat4(0.0bf);
          const bfloat4 c10 = ((mask & 64u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + x_r8 + 0u) : bfloat4(0.0bf);
          const bfloat4 c11 = ((mask & 64u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + x_r8 + 16u) : bfloat4(0.0bf);
          const float4 s0 = float4(c00) + float4(c01);
          const float4 s1 = float4(c10) + float4(c11);
          xsum0 = (s0.x + s0.y) + (s0.z + s0.w);
          xsum1 = (s1.x + s1.y) + (s1.z + s1.w);
          affine_nax_mma_bm16_bf16<false>(
              P, c00, c10, c01, c11,
              affine_zram_q8_unpack4(u0_lo.x),
              affine_zram_q8_unpack4(u1_lo.x),
              affine_zram_q8_unpack4(u0_lo.y),
              affine_zram_q8_unpack4(u1_lo.y));
        }
        simdgroup_barrier(mem_flags::mem_none);
        {
          const uint2 u0_hi = ((mask & 1u) != 0u) ? wc0_u2[1ul] : uint2(0u);
          const uint2 u1_hi = ((mask & 2u) != 0u) ? wc0_u2[65ul] : uint2(0u);
          const bfloat4 c02 = ((mask & 32u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + 32u) : bfloat4(0.0bf);
          const bfloat4 c03 = ((mask & 32u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + 48u) : bfloat4(0.0bf);
          const bfloat4 c12 = ((mask & 64u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + x_r8 + 32u) : bfloat4(0.0bf);
          const bfloat4 c13 = ((mask & 64u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p2 + x_r8 + 48u) : bfloat4(0.0bf);
          const float4 s0 = float4(c02) + float4(c03);
          const float4 s1 = float4(c12) + float4(c13);
          xsum0 += (s0.x + s0.y) + (s0.z + s0.w);
          xsum1 += (s1.x + s1.y) + (s1.z + s1.w);
          xsum0 += simd_shuffle_xor(xsum0, ushort(1u));
          xsum0 += simd_shuffle_xor(xsum0, ushort(8u));
          xsum1 += simd_shuffle_xor(xsum1, ushort(1u));
          xsum1 += simd_shuffle_xor(xsum1, ushort(8u));
          affine_nax_mma_bm16_bf16<true>(
              P, c02, c12, c03, c13,
              affine_zram_q8_unpack4(u0_hi.x),
              affine_zram_q8_unpack4(u1_hi.x),
              affine_zram_q8_unpack4(u0_hi.y),
              affine_zram_q8_unpack4(u1_hi.y));
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          const vec<bfloat, 2> sb_p = as_type<vec<bfloat, 2>>(sb4[j]);
          D1[j] = fma(float(sb_p[0]), P[j], fma(float(sb_p[1]), xsum0, D1[j]));
          D1[4u + j] = fma(float(sb_p[0]), P[4u + j], fma(float(sb_p[1]), xsum1, D1[4u + j]));
        }
      }
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        parts[((sg - 1u) * 8u + i) * 32u + lane] = D0[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          D0[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
        }
      }
    }
    if constexpr (BM == 32u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          parts[((sg - 1u) * 8u + i) * 32u + lane] = D1[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 8u; ++i) {
            D1[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
          }
        }
      }
    }
  }

  if (sg == 0u) {
    const uint local_col = local_n0 + fn;
    const uint c_col = out_col_base + fn;
    const uint r_lo = rb + fm;
    const bool aligned_stride =
        ((out_stride & 3u) == 0u) && ((out_col_base & 3u) == 0u);
    auto store4 = [&](uint row, float v0, float v1, float v2, float v3) {
      if (row >= rows) return;
      const bfloat4 out_b = bfloat4(float4(v0, v1, v2, v3));
      if (aligned_stride && local_col + 3u < part_n) {
        *reinterpret_cast<device bfloat4 *>(y + ulong(row) * out_stride + c_col) = out_b;
      } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          if (local_col + j < part_n) y[ulong(row) * out_stride + c_col + j] = out_b[j];
        }
      }
    };
    if constexpr (AddSq) {
      float sq0 = affine_nax_add_sq_store4(
          y, out_stride, c_col, local_col, part_n, r_lo, rows,
          float4(D0[0], D0[1], D0[2], D0[3]), aligned_stride);
      float sq1 = affine_nax_add_sq_store4(
          y, out_stride, c_col, local_col, part_n, r_lo + 8u, rows,
          float4(D0[4], D0[5], D0[6], D0[7]), aligned_stride);
      sq0 += simd_shuffle_xor(sq0, ushort(1u));
      sq0 += simd_shuffle_xor(sq0, ushort(8u));
      sq1 += simd_shuffle_xor(sq1, ushort(1u));
      sq1 += simd_shuffle_xor(sq1, ushort(8u));
      if ((lane & 9u) == 0u) {
        if (r_lo < rows) {
          affine_nax_rms_sq_atomic_add(rms_sq_buf, sq_slot_base + r_lo, sq0);
        }
        if (r_lo + 8u < rows) {
          affine_nax_rms_sq_atomic_add(rms_sq_buf, sq_slot_base + r_lo + 8u,
                                       sq1);
        }
      }
    } else {
      store4(r_lo, D0[0], D0[1], D0[2], D0[3]);
      store4(r_lo + 8u, D0[4], D0[5], D0[6], D0[7]);
      if constexpr (BM == 32u) {
        if (has_hi) {
          store4(r_lo + 16u, D1[0], D1[1], D1[2], D1[3]);
          store4(r_lo + 24u, D1[4], D1[5], D1[6], D1[7]);
        }
      }
    }
  }
}

template <uint SK>
inline void affine_nax_q8_zram_swiglu_bm8_apple9_fallback(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uint *u_sb,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup float *parts,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 8u;
  const uint local_n0 = tg.x * 16u;
  if (rb >= p.rows || local_n0 >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;
  const uint c8 = lane >> 2u; // 0..7
  const uint q = lane & 3u;   // 0..3
  const ulong tbase = ulong(tg.x) * ulong(groups);
  const ulong g_sb_stride = (p.padded_n != 0u) ? ulong(p.padded_n) : 16ul;

  #pragma clang loop unroll(disable)
  for (uint r = 0u; r < 8u; ++r) {
    const uint row = rb + r;
    float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f;
    if (row < p.rows) {
      #pragma clang loop unroll(disable)
      for (uint g = g0; g < g1; ++g) {
        device const bfloat *xr = x + ulong(row) * p.k + g * kBK + q * 4u;
        const bfloat4 bx0 = *reinterpret_cast<device const bfloat4 *>(xr + 0u);
        const bfloat4 bx1 = *reinterpret_cast<device const bfloat4 *>(xr + 16u);
        const bfloat4 bx2 = *reinterpret_cast<device const bfloat4 *>(xr + 32u);
        const bfloat4 bx3 = *reinterpret_cast<device const bfloat4 *>(xr + 48u);
        const float4 sx = float4(bx0) + float4(bx1) + float4(bx2) + float4(bx3);
        float xr_sum = (sx.x + sx.y) + (sx.z + sx.w);
        xr_sum += simd_shuffle_xor(xr_sum, ushort(1u));
        xr_sum += simd_shuffle_xor(xr_sum, ushort(2u));

        #pragma clang loop unroll(disable)
        for (uint hc = 0u; hc < 2u; ++hc) {
          const uint col_off = c8 + hc * 8u;
          const bool has_w = (local_n0 + col_off < p.n);
          const ulong c_off = (tbase + ulong(g)) * (16ul * 64ul) + ulong(col_off) * 64ul;
          const ulong sb_idx = (p.padded_n != 0u)
                                   ? (ulong(g) * g_sb_stride + local_n0 + col_off)
                                   : ((tbase + ulong(g)) * 16ul + col_off);
          const uint4 gu = has_w ? reinterpret_cast<device const uint4 *>(g_codes + c_off)[q] : uint4(0u);
          float gd = dot(float4(bx0), float4(affine_zram_q8_unpack4(gu.x))) +
                     dot(float4(bx1), float4(affine_zram_q8_unpack4(gu.y))) +
                     dot(float4(bx2), float4(affine_zram_q8_unpack4(gu.z))) +
                     dot(float4(bx3), float4(affine_zram_q8_unpack4(gu.w)));
          gd += simd_shuffle_xor(gd, ushort(1u));
          gd += simd_shuffle_xor(gd, ushort(2u));
          const vec<bfloat, 2> gsp = as_type<vec<bfloat, 2>>(has_w ? g_sb[sb_idx] : 0u);
          const float gv = fma(float(gsp[0]), gd, float(gsp[1]) * xr_sum);

          const uint4 uu = has_w ? reinterpret_cast<device const uint4 *>(u_codes + c_off)[q] : uint4(0u);
          float ud = dot(float4(bx0), float4(affine_zram_q8_unpack4(uu.x))) +
                     dot(float4(bx1), float4(affine_zram_q8_unpack4(uu.y))) +
                     dot(float4(bx2), float4(affine_zram_q8_unpack4(uu.z))) +
                     dot(float4(bx3), float4(affine_zram_q8_unpack4(uu.w)));
          ud += simd_shuffle_xor(ud, ushort(1u));
          ud += simd_shuffle_xor(ud, ushort(2u));
          const vec<bfloat, 2> usp = as_type<vec<bfloat, 2>>(has_w ? u_sb[sb_idx] : 0u);
          const float uv = fma(float(usp[0]), ud, float(usp[1]) * xr_sum);

          if (hc == 0u) { dg0 += gv; du0 += uv; }
          else          { dg1 += gv; du1 += uv; }
        }
      }
    }
    if constexpr (SK > 1u) {
      if (sg > 0u) {
        parts[((sg - 1u) * 4u + 0u) * 32u + lane] = dg0;
        parts[((sg - 1u) * 4u + 1u) * 32u + lane] = dg1;
        parts[((sg - 1u) * 4u + 2u) * 32u + lane] = du0;
        parts[((sg - 1u) * 4u + 3u) * 32u + lane] = du1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          dg0 += parts[((s - 1u) * 4u + 0u) * 32u + lane];
          dg1 += parts[((s - 1u) * 4u + 1u) * 32u + lane];
          du0 += parts[((s - 1u) * 4u + 2u) * 32u + lane];
          du1 += parts[((s - 1u) * 4u + 3u) * 32u + lane];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0u && q == 0u && row < p.rows) {
      if (local_n0 + c8 < p.n) {
        y[ulong(row) * p.n + local_n0 + c8] =
            bfloat(nax_silu_f32(float(bfloat(dg0))) * float(bfloat(du0)));
      }
      if (local_n0 + c8 + 8u < p.n) {
        y[ulong(row) * p.n + local_n0 + c8 + 8u] =
            bfloat(nax_silu_f32(float(bfloat(dg1))) * float(bfloat(du1)));
      }
    }
  }
}

// BM=8 Q8 ZRAM SwiGLU (BN_STORED=16): loads activations a00..a03 and inline
// 2-op xor(1,8) xsum ONCE per group g for both gate & up (0 xsum_g64 dispatch),
// reuses scoped float4 P and a single parts[BUF_FLOATS] buffer sequentially.
template <uint SK, uint BUF_FLOATS>
inline void affine_nax_q8_zram_swiglu_bm8_impl(
    device const bfloat *x,
    device const uchar *g_codes,
    device const uint *g_sb,
    device const uchar *u_codes,
    device const uint *u_sb,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup float *parts,
    uint lane,
    uint sg,
    uint3 tg) {
  (void)BUF_FLOATS;
  if (!affine_has_apple10_nax_layout()) {
    affine_nax_q8_zram_swiglu_bm8_apple9_fallback<SK>(
        x, g_codes, g_sb, u_codes, u_sb, y, p, parts, lane, sg, tg);
    return;
  }
  constexpr uint kBK = 64u;
  constexpr ulong kCodeU2Stride = 16ul * 8ul; // BN_STORED(16) * 64 B / 8 B
  const uint rb = tg.y * 8u;
  const uint local_n0 = tg.x * 16u;
  if (rb >= p.rows || local_n0 >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u)); // 0..7
  const uint q = ((qid & 2u) | (lane & 1u));           // 0..3
  const uint fn = q * 4u;

  const ulong tbase = ulong(tg.x) * ulong(groups);
  const uint mask =
      ((rb + fm < p.rows) ? 1u : 0u) |
      ((local_n0 + fm < p.n) ? 2u : 0u) |
      ((local_n0 + fm + 8u < p.n) ? 4u : 0u);
  ulong code_u2_off =
      tbase * (16ul * 8ul) + ulong(fm) * 8ul + ulong(q) * 2ul +
      ulong(g0) * kCodeU2Stride;
  ulong sb_off =
      ((p.padded_n != 0u) ? ulong(local_n0 + fn) : (tbase * 16ul + ulong(fn))) +
      ulong(g0) * ulong((p.padded_n != 0u) ? p.padded_n : 16u);
  device const bfloat *x_p = x + ulong(rb + fm) * p.k + ulong(g0) * kBK + fn;

  float4 Dg(0.0f);
  float4 Du(0.0f);

  #pragma clang loop unroll(disable)
  for (uint rem = g1 - g0; rem > 0u;
       --rem, x_p += kBK, code_u2_off += kCodeU2Stride,
       sb_off += ulong((p.padded_n != 0u) ? p.padded_n : 16u)) {
    const bool has_r0 = (mask & 1u) != 0u;
    const bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
    const bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
    const bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
    const bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);

    const float4 sx = float4(a00) + float4(a01) + float4(a02) + float4(a03);
    float xsum_r = (sx.x + sx.y) + (sx.z + sx.w);
    xsum_r += simd_shuffle_xor(xsum_r, ushort(1u));
    xsum_r += simd_shuffle_xor(xsum_r, ushort(8u));

    #pragma clang loop unroll(disable)
    for (uint side = 0u; side < 2u; ++side) {
      device const uint2 *wc0_u2 =
          reinterpret_cast<device const uint2 *>(side == 0u ? g_codes : u_codes) +
          code_u2_off;
      device const uint *wsb_p = (side == 0u ? g_sb : u_sb) + sb_off;
      float4 P(0.0f);
      {
        const uint2 u0_lo = ((mask & 2u) != 0u) ? wc0_u2[0ul] : uint2(0u);
        const uint2 u1_lo = ((mask & 4u) != 0u) ? wc0_u2[64ul] : uint2(0u);
        affine_nax_mma_bm8_bf16<false>(
            P, a00, a01,
            affine_zram_q8_unpack4(u0_lo.x),
            affine_zram_q8_unpack4(u1_lo.x),
            affine_zram_q8_unpack4(u0_lo.y),
            affine_zram_q8_unpack4(u1_lo.y));
      }
      {
        const uint2 u0_hi = ((mask & 2u) != 0u) ? wc0_u2[1ul] : uint2(0u);
        const uint2 u1_hi = ((mask & 4u) != 0u) ? wc0_u2[65ul] : uint2(0u);
        affine_nax_mma_bm8_bf16<true>(
            P, a02, a03,
            affine_zram_q8_unpack4(u0_hi.x),
            affine_zram_q8_unpack4(u1_hi.x),
            affine_zram_q8_unpack4(u0_hi.y),
            affine_zram_q8_unpack4(u1_hi.y));
      }
      const uint4 sb4 = *reinterpret_cast<device const uint4 *>(wsb_p);
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const vec<bfloat, 2> sb_p = as_type<vec<bfloat, 2>>(sb4[j]);
        const float term = fma(float(sb_p[0]), P[j], float(sb_p[1]) * xsum_r);
        if (side == 0u) {
          Dg[j] += term;
        } else {
          Du[j] += term;
        }
      }
    }
  }

  if constexpr (SK > 1u) {
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        parts[((sg - 1u) * 4u + i) * 32u + lane] = Dg[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          Dg[i] += parts[((s - 1u) * 4u + i) * 32u + lane];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        parts[((sg - 1u) * 4u + i) * 32u + lane] = Du[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          Du[i] += parts[((s - 1u) * 4u + i) * 32u + lane];
        }
      }
    }
  }

  if (sg == 0u) {
    const uint c_col = local_n0 + fn;
    const uint r_lo = rb + fm;
    if (r_lo < p.rows) {
      bfloat4 out_b;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        out_b[j] = bfloat(nax_silu_f32(float(bfloat(Dg[j]))) * float(bfloat(Du[j])));
      }
      const bool aligned_n = ((p.n & 3u) == 0u);
      if (aligned_n && c_col + 3u < p.n) {
        *reinterpret_cast<device bfloat4 *>(y + ulong(r_lo) * p.n + c_col) = out_b;
      } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          if (c_col + j < p.n) {
            y[ulong(r_lo) * p.n + c_col + j] = out_b[j];
          }
        }
      }
    }
  }
}

struct AffineNaxHybridConcat4Params {
  uint n0;
  uint n1;
  uint n2;
  uint n3;
  uint k;
  uint rows;            // word 5 -> dynamic token patch!
  uint packed_bits;     // b0 | (b1 << 8) | (b2 << 16) | (b3 << 24), each in {40, 41, 8}
  uint sb_layout_mask;  // bit i == 1 => row-major sb [groups, padded_n_i]; 0 => sb_tiled
};

struct AffineNaxHybridConcat4NormParams {
  AffineNaxHybridConcat4Params base;
  uint sq_slot_base;
  float eps;
  float w_off;
};

template <uint BM, uint SK, uint BUF_FLOATS, bool FuseNorm = false>
inline void affine_nax_hybrid_concat4_impl(
    device const bfloat *x,
    device const uchar *c0,
    device const uint *sb0,
    device const uchar *c1,
    device const uint *sb1,
    device const uchar *c2,
    device const uint *sb2,
    device const uchar *c3,
    device const uint *sb3,
    device bfloat *out0,
    device bfloat *out1,
    device bfloat *out2,
    device bfloat *out3,
    constant AffineNaxHybridConcat4Params &p,
    threadgroup float *parts,
    threadgroup half2 *miv_lut,
    uint lane,
    uint sg,
    uint3 tg,
    device const bfloat *norm_w = nullptr,
    device const uint *rms_sq_buf = nullptr,
    threadgroup float *tg_inv_rms = nullptr,
    uint sq_slot_base = 0u,
    float eps = 1e-6f,
    float w_off = 0.0f) {
  static_assert(BM == 8u || BM == 16u || BM == 32u, "BM must be 8, 16, or 32");
  (void)BUF_FLOATS;
  const uint t0 = (p.n0 + 15u) >> 4u;
  const uint t1 = (p.n1 + 15u) >> 4u;
  const uint t2 = (p.n2 + 15u) >> 4u;
  device const uchar *codes = c0;
  device const uint *sb = sb0;
  device bfloat *out_y = out0;
  uint local_tile = tg.x;
  uint part_n = p.n0;
  uint part_idx = 0u;
  if (tg.x < t0) {
    // part 0
  } else if (tg.x < t0 + t1) {
    codes = c1; sb = sb1; out_y = out1;
    local_tile = tg.x - t0;
    part_n = p.n1;
    part_idx = 1u;
  } else if (tg.x < t0 + t1 + t2) {
    codes = c2; sb = sb2; out_y = out2;
    local_tile = tg.x - t0 - t1;
    part_n = p.n2;
    part_idx = 2u;
  } else {
    codes = c3; sb = sb3; out_y = out3;
    local_tile = tg.x - t0 - t1 - t2;
    part_n = p.n3;
    part_idx = 3u;
  }
  const uint rb = tg.y * BM;
  if (rb >= p.rows || local_tile * 16u >= part_n) return;

  const uint part_bits = (p.packed_bits >> (part_idx * 8u)) & 0xFFu;
  const uint sb_stride_n =
      (((p.sb_layout_mask >> part_idx) & 1u) != 0u) ? ((part_n + 15u) & ~15u) : 0u;

  const uint tid = sg * 32u + lane;
  if constexpr (FuseNorm) {
    affine_nax_init_inv_rms16(rms_sq_buf, sq_slot_base, rb, p.rows, p.k, eps,
                              tg_inv_rms, tid);
  }
  if (part_bits == 8u) {
    if constexpr (FuseNorm) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    affine_nax_q8_zram_linear_core<16u, BM, SK, false, false, FuseNorm>(
        x, codes, sb, out_y, part_n, p.k, p.rows, local_tile,
        local_tile * 16u, part_n, sb_stride_n, parts, lane, sg, rb,
        nullptr, 0u, norm_w, tg_inv_rms, w_off);
  } else {
    if (part_bits == 40u) {
      affine_mivfp4_init_lut2<0u, SK * 32u>(miv_lut, tid);
    } else {
      affine_mivfp4_init_lut2<1u, SK * 32u>(miv_lut, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    affine_nax_mivfp4_zram_linear_core<0u, 16u, BM, SK, false, FuseNorm>(
        x, codes, sb, out_y, part_n, p.k, p.rows, local_tile,
        local_tile * 16u, part_n, sb_stride_n, parts, miv_lut, lane, sg, rb,
        nullptr, 0u, norm_w, tg_inv_rms, w_off);
  }
}

#define OMLX_M5_AFFINE_HYBRID_CONCAT4_BM(NAME, BM, SK, BUF_FLOATS)              \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *c0 [[buffer(1)]],                                     \
      device const uint *sb0 [[buffer(2)]],                                     \
      device const uchar *c1 [[buffer(3)]],                                     \
      device const uint *sb1 [[buffer(4)]],                                     \
      device const uchar *c2 [[buffer(5)]],                                     \
      device const uint *sb2 [[buffer(6)]],                                     \
      device const uchar *c3 [[buffer(7)]],                                     \
      device const uint *sb3 [[buffer(8)]],                                     \
      device bfloat *out0 [[buffer(9)]],                                        \
      device bfloat *out1 [[buffer(10)]],                                       \
      device bfloat *out2 [[buffer(11)]],                                       \
      device bfloat *out3 [[buffer(12)]],                                       \
      constant AffineNaxHybridConcat4Params &p [[buffer(13)]],                  \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float parts[BUF_FLOATS]; half2 lut[256u]; } smem;       \
    affine_nax_hybrid_concat4_impl<BM, SK, BUF_FLOATS>(                         \
        x, c0, sb0, c1, sb1, c2, sb2, c3, sb3, out0, out1, out2, out3, p,       \
        smem.parts, smem.lut, lane, sg, tg);                                    \
  }

OMLX_M5_AFFINE_HYBRID_CONCAT4_BM(omlx_m5_affine_nax_hybrid_concat4_bm8_bns16_sk4, 8u, 4u, 384u)
OMLX_M5_AFFINE_HYBRID_CONCAT4_BM(omlx_m5_affine_nax_hybrid_concat4_bm8_bns16_sk8, 8u, 8u, 896u)
OMLX_M5_AFFINE_HYBRID_CONCAT4_BM(omlx_m5_affine_nax_hybrid_concat4_bm16_bns16_sk4, 16u, 4u, 768u)
OMLX_M5_AFFINE_HYBRID_CONCAT4_BM(omlx_m5_affine_nax_hybrid_concat4_bm16_bns16_sk8, 16u, 8u, 1792u)
OMLX_M5_AFFINE_HYBRID_CONCAT4_BM(omlx_m5_affine_nax_hybrid_concat4_bm32_bns16_sk4, 32u, 4u, 768u)
OMLX_M5_AFFINE_HYBRID_CONCAT4_BM(omlx_m5_affine_nax_hybrid_concat4_bm32_bns16_sk8, 32u, 8u, 1792u)
#undef OMLX_M5_AFFINE_HYBRID_CONCAT4_BM

#define OMLX_M5_AFFINE_HYBRID_CONCAT4_BM16_NORM(NAME, SK, BUF_FLOATS)           \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const bfloat *norm_w [[buffer(1)]],                                \
      device const uint *rms_sq_buf [[buffer(2)]],                              \
      device const uchar *c0 [[buffer(3)]],                                     \
      device const uint *sb0 [[buffer(4)]],                                     \
      device const uchar *c1 [[buffer(5)]],                                     \
      device const uint *sb1 [[buffer(6)]],                                     \
      device const uchar *c2 [[buffer(7)]],                                     \
      device const uint *sb2 [[buffer(8)]],                                     \
      device const uchar *c3 [[buffer(9)]],                                     \
      device const uint *sb3 [[buffer(10)]],                                    \
      device bfloat *out0 [[buffer(11)]],                                       \
      device bfloat *out1 [[buffer(12)]],                                       \
      device bfloat *out2 [[buffer(13)]],                                       \
      device bfloat *out3 [[buffer(14)]],                                       \
      constant AffineNaxHybridConcat4NormParams &p [[buffer(15)]],              \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float parts[BUF_FLOATS]; half2 lut[256u]; } smem;       \
    threadgroup float tg_inv_rms[16u];                                          \
    affine_nax_hybrid_concat4_impl<16u, SK, BUF_FLOATS, true>(                  \
        x, c0, sb0, c1, sb1, c2, sb2, c3, sb3, out0, out1, out2, out3, p.base,  \
        smem.parts, smem.lut, lane, sg, tg, norm_w, rms_sq_buf, tg_inv_rms,     \
        p.sq_slot_base, p.eps, p.w_off);                                        \
  }

OMLX_M5_AFFINE_HYBRID_CONCAT4_BM16_NORM(omlx_m5_affine_nax_hybrid_concat4_bm16_bns16_sk2_norm, 2u, 256u)
OMLX_M5_AFFINE_HYBRID_CONCAT4_BM16_NORM(omlx_m5_affine_nax_hybrid_concat4_bm16_bns16_sk8_norm, 8u, 1792u)
#undef OMLX_M5_AFFINE_HYBRID_CONCAT4_BM16_NORM

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_BM8_FWHT(NAME, CB, BNS, SK, BUF_FLOATS)      \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_tiled [[buffer(2)]],                                \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxParams &p [[buffer(4)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float parts[BUF_FLOATS]; half2 lut[256u]; } smem;       \
    affine_mivfp4_init_lut2<CB, (SK) * 32u>(smem.lut, sg * 32u + lane);         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    affine_nax_mivfp4_zram_bm8_core<BNS, SK, true>(                             \
        x, codes, sb_tiled, y, p.n, p.k, p.rows, tg.x, tg.x * 16u, p.n,         \
        p.padded_n, smem.parts, smem.lut, lane, sg, tg.y * 8u);                 \
  }

#define OMLX_M5_AFFINE_MIVFP4_ZRAM_BM8_FWHT_INST(TAG, CB)                       \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM8_FWHT(omlx_m5_affine_nax_##TAG##_zram_bm8_bns16_sk1_fwht64, CB, 16u, 1u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM8_FWHT(omlx_m5_affine_nax_##TAG##_zram_bm8_bns16_sk2_fwht64, CB, 16u, 2u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM8_FWHT(omlx_m5_affine_nax_##TAG##_zram_bm8_bns16_sk4_fwht64, CB, 16u, 4u, 384u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM8_FWHT(omlx_m5_affine_nax_##TAG##_zram_bm8_bns16_sk8_fwht64, CB, 16u, 8u, 896u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM8_FWHT(omlx_m5_affine_nax_##TAG##_zram_bm8_bns32_sk1_fwht64, CB, 32u, 1u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM8_FWHT(omlx_m5_affine_nax_##TAG##_zram_bm8_bns32_sk2_fwht64, CB, 32u, 2u, 256u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM8_FWHT(omlx_m5_affine_nax_##TAG##_zram_bm8_bns32_sk4_fwht64, CB, 32u, 4u, 384u) \
  OMLX_M5_AFFINE_MIVFP4_ZRAM_BM8_FWHT(omlx_m5_affine_nax_##TAG##_zram_bm8_bns32_sk8_fwht64, CB, 32u, 8u, 896u)

OMLX_M5_AFFINE_MIVFP4_ZRAM_BM8_FWHT_INST(mivfp4_e2m1, 0u)
OMLX_M5_AFFINE_MIVFP4_ZRAM_BM8_FWHT_INST(mivfp4_gauss, 1u)

#define OMLX_M5_AFFINE_Q8_ZRAM_BM8(NAME, BNS, SK, FWHT, BUF_FLOATS)             \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_buf [[buffer(2)]],                                  \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxParams &p [[buffer(4)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float parts[BUF_FLOATS];                                        \
    affine_nax_q8_zram_bm8_core<BNS, SK, FWHT>(                                 \
        x, codes, sb_buf, y, p.n, p.k, p.rows, tg.x, tg.x * 16u, p.n,           \
        p.padded_n, parts, lane, sg, tg.y * 8u);                                \
  }

OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns16_sk1, 16u, 1u, false, 1u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns16_sk2, 16u, 2u, false, 128u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns16_sk4, 16u, 4u, false, 384u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns16_sk8, 16u, 8u, false, 896u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns32_sk1, 32u, 1u, false, 1u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns32_sk2, 32u, 2u, false, 128u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns32_sk4, 32u, 4u, false, 384u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns32_sk8, 32u, 8u, false, 896u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns16_sk1_fwht64, 16u, 1u, true, 1u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns16_sk2_fwht64, 16u, 2u, true, 128u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns16_sk4_fwht64, 16u, 4u, true, 384u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns16_sk8_fwht64, 16u, 8u, true, 896u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns32_sk1_fwht64, 32u, 1u, true, 1u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns32_sk2_fwht64, 32u, 2u, true, 128u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns32_sk4_fwht64, 32u, 4u, true, 384u)
OMLX_M5_AFFINE_Q8_ZRAM_BM8(omlx_m5_affine_nax_q8_zram_bm8_bns32_sk8_fwht64, 32u, 8u, true, 896u)

#define OMLX_M5_AFFINE_Q8_ZRAM_BM16(NAME, BNS, SK, FWHT, BUF_FLOATS)            \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_buf [[buffer(2)]],                                  \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxParams &p [[buffer(4)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float parts[BUF_FLOATS];                                        \
    affine_nax_q8_zram_linear_core<BNS, 16u, SK, FWHT>(                         \
        x, codes, sb_buf, y, p.n, p.k, p.rows, tg.x, tg.x * 16u, p.n,           \
        p.padded_n, parts, lane, sg, tg.y * 16u);                               \
  }

OMLX_M5_AFFINE_Q8_ZRAM_BM16(omlx_m5_affine_nax_q8_zram_bm16_bns16_sk2, 16u, 2u, false, 256u)
OMLX_M5_AFFINE_Q8_ZRAM_BM16(omlx_m5_affine_nax_q8_zram_bm16_bns16_sk4, 16u, 4u, false, 768u)
OMLX_M5_AFFINE_Q8_ZRAM_BM16(omlx_m5_affine_nax_q8_zram_bm16_bns16_sk8, 16u, 8u, false, 1792u)
OMLX_M5_AFFINE_Q8_ZRAM_BM16(omlx_m5_affine_nax_q8_zram_bm16_bns32_sk2, 32u, 2u, false, 256u)
OMLX_M5_AFFINE_Q8_ZRAM_BM16(omlx_m5_affine_nax_q8_zram_bm16_bns32_sk4, 32u, 4u, false, 768u)
OMLX_M5_AFFINE_Q8_ZRAM_BM16(omlx_m5_affine_nax_q8_zram_bm16_bns32_sk8, 32u, 8u, false, 1792u)
OMLX_M5_AFFINE_Q8_ZRAM_BM16(omlx_m5_affine_nax_q8_zram_bm16_bns16_sk2_fwht64, 16u, 2u, true, 256u)
OMLX_M5_AFFINE_Q8_ZRAM_BM16(omlx_m5_affine_nax_q8_zram_bm16_bns16_sk4_fwht64, 16u, 4u, true, 768u)
OMLX_M5_AFFINE_Q8_ZRAM_BM16(omlx_m5_affine_nax_q8_zram_bm16_bns16_sk8_fwht64, 16u, 8u, true, 1792u)
OMLX_M5_AFFINE_Q8_ZRAM_BM16(omlx_m5_affine_nax_q8_zram_bm16_bns32_sk2_fwht64, 32u, 2u, true, 256u)
OMLX_M5_AFFINE_Q8_ZRAM_BM16(omlx_m5_affine_nax_q8_zram_bm16_bns32_sk4_fwht64, 32u, 4u, true, 768u)
OMLX_M5_AFFINE_Q8_ZRAM_BM16(omlx_m5_affine_nax_q8_zram_bm16_bns32_sk8_fwht64, 32u, 8u, true, 1792u)
#undef OMLX_M5_AFFINE_Q8_ZRAM_BM16

#define OMLX_M5_AFFINE_Q8_ZRAM_BM16_ADD_SQ(NAME, BNS, SK, FWHT, BUF_FLOATS)     \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_buf [[buffer(2)]],                                  \
      device bfloat *y [[buffer(3)]],                                           \
      device atomic_uint *rms_sq_buf [[buffer(4)]],                             \
      constant AffineNaxAddSqParams &p [[buffer(5)]],                           \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float parts[BUF_FLOATS];                                        \
    affine_nax_q8_zram_linear_core<BNS, 16u, SK, FWHT, true, false>(            \
        x, codes, sb_buf, y, p.base.n, p.base.k, p.base.rows, tg.x,             \
        tg.x * 16u, p.base.n, p.base.padded_n, parts, lane, sg, tg.y * 16u,     \
        rms_sq_buf, p.sq_slot_base);                                            \
  }

OMLX_M5_AFFINE_Q8_ZRAM_BM16_ADD_SQ(omlx_m5_affine_nax_q8_zram_bm16_bns16_sk8_add_sq, 16u, 8u, false, 1792u)
OMLX_M5_AFFINE_Q8_ZRAM_BM16_ADD_SQ(omlx_m5_affine_nax_q8_zram_bm16_bns16_sk8_fwht64_add_sq, 16u, 8u, true, 1792u)
#undef OMLX_M5_AFFINE_Q8_ZRAM_BM16_ADD_SQ

// [MODEL:Qwen3.8-27B] Zero-SRAM BN=32 Q4 NAX core (no xsum dispatch, no tg_a, no inner barriers).
__attribute__((always_inline))
inline bfloat4 affine_zram_q4_unpack4(uint w16) {
  return bfloat4(float4(float(w16 & 0xFu),
                        float((w16 >> 4u) & 0xFu),
                        float((w16 >> 8u) & 0xFu),
                        float((w16 >> 12u) & 0xFu)));
}

template <uint SK>
inline void affine_nax_q4_zram_bm8_n32_core_ex(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_buf,
    device bfloat *y,
    uint k,
    uint rows,
    uint sb_stride_n,
    uint out_n,
    uint full_n,
    uint src_tile,
    uint out_n0,
    threadgroup float *parts,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 8u;
  const uint src_n0 = src_tile * 32u;
  if (rb >= rows || out_n0 >= out_n) return;

  const uint groups = k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u)); // 0..7
  const uint q = ((qid & 2u) | (lane & 1u));           // 0..3
  const uint fn = q * 4u;                              // 0, 4, 8, 12

  const ulong tbase = ulong(src_tile) * ulong(groups);
  const ulong g_sb_stride = (sb_stride_n != 0u) ? ulong(sb_stride_n) : 32ul;
  const bool has_w0 = (src_n0 + fm < full_n);
  const bool has_w1 = (src_n0 + fm + 8u < full_n);
  const bool has_w2 = (src_n0 + fm + 16u < full_n);
  const bool has_w3 = (src_n0 + fm + 24u < full_n);

  device const uint2 *wc0_u2 =
      reinterpret_cast<device const uint2 *>(codes + tbase * 1024ul) +
      ulong(fm) * 4ul + ulong(q) + ulong(g0) * 128ul;
  device const uint *wsb_p =
      ((sb_stride_n != 0u) ? (sb_buf + ulong(src_n0) + ulong(fn))
                           : (sb_buf + tbase * 32ul + ulong(fn))) +
      ulong(g0) * g_sb_stride;

  const uint row0 = rb + fm;
  const bool has_r0 = (row0 < rows);
  device const bfloat *x_p = x + ulong(row0) * k + ulong(g0) * kBK + fn;

  float4 D0(0.0f), D1(0.0f);
  #pragma clang loop unroll(disable)
  for (uint rem = g1 - g0; rem > 0u;
       --rem, x_p += kBK, wc0_u2 += 128ul, wsb_p += g_sb_stride) {
    const bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
    const bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
    const bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
    const bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);

    const float4 sx = float4(a00) + float4(a01) + float4(a02) + float4(a03);
    float xsum_r = (sx.x + sx.y) + (sx.z + sx.w);
    xsum_r += simd_shuffle_xor(xsum_r, ushort(1u));
    xsum_r += simd_shuffle_xor(xsum_r, ushort(8u));

    {
      float4 P0(0.0f);
      const uint2 u0 = has_w0 ? wc0_u2[0ul] : uint2(0u);
      const uint2 u1 = has_w1 ? wc0_u2[32ul] : uint2(0u);
      affine_nax_mma_bm8_bf16<false>(
          P0, a00, a01,
          affine_zram_q4_unpack4(u0.x),
          affine_zram_q4_unpack4(u1.x),
          affine_zram_q4_unpack4(u0.x >> 16u),
          affine_zram_q4_unpack4(u1.x >> 16u));
      affine_nax_mma_bm8_bf16<true>(
          P0, a02, a03,
          affine_zram_q4_unpack4(u0.y),
          affine_zram_q4_unpack4(u1.y),
          affine_zram_q4_unpack4(u0.y >> 16u),
          affine_zram_q4_unpack4(u1.y >> 16u));
      const uint4 sb0 = *reinterpret_cast<device const uint4 *>(wsb_p);
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const vec<bfloat, 2> sbp = as_type<vec<bfloat, 2>>(sb0[j]);
        D0[j] = fma(float(sbp[0]), P0[j], fma(float(sbp[1]), xsum_r, D0[j]));
      }
    }
    {
      float4 P1(0.0f);
      const uint2 u0 = has_w2 ? wc0_u2[64ul] : uint2(0u);
      const uint2 u1 = has_w3 ? wc0_u2[96ul] : uint2(0u);
      affine_nax_mma_bm8_bf16<false>(
          P1, a00, a01,
          affine_zram_q4_unpack4(u0.x),
          affine_zram_q4_unpack4(u1.x),
          affine_zram_q4_unpack4(u0.x >> 16u),
          affine_zram_q4_unpack4(u1.x >> 16u));
      affine_nax_mma_bm8_bf16<true>(
          P1, a02, a03,
          affine_zram_q4_unpack4(u0.y),
          affine_zram_q4_unpack4(u1.y),
          affine_zram_q4_unpack4(u0.y >> 16u),
          affine_zram_q4_unpack4(u1.y >> 16u));
      const uint4 sb1 = *reinterpret_cast<device const uint4 *>(wsb_p + 16u);
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const vec<bfloat, 2> sbp = as_type<vec<bfloat, 2>>(sb1[j]);
        D1[j] = fma(float(sbp[0]), P1[j], fma(float(sbp[1]), xsum_r, D1[j]));
      }
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        parts[((sg - 1u) * 8u + i) * 32u + lane] = D0[i];
        parts[((sg - 1u) * 8u + 4u + i) * 32u + lane] = D1[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          D0[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
          D1[i] += parts[((s - 1u) * 8u + 4u + i) * 32u + lane];
        }
      }
    }
  }

  if (sg == 0u && has_r0) {
    auto store4 = [&](uint col_off, float4 vals) {
      const uint col = out_n0 + col_off + fn;
      const bfloat4 out_b = bfloat4(vals);
      if (((out_n & 3u) == 0u) && col + 3u < out_n) {
        *reinterpret_cast<device bfloat4 *>(y + ulong(row0) * out_n + col) = out_b;
      } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          if (col + j < out_n) {
            y[ulong(row0) * out_n + col + j] = out_b[j];
          }
        }
      }
    };
    store4(0u, D0);
    store4(16u, D1);
  }
}

template <uint SK>
inline void affine_nax_q4_zram_bm8_n32_core(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_buf,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup float *parts,
    uint lane,
    uint sg,
    uint3 tg) {
  affine_nax_q4_zram_bm8_n32_core_ex<SK>(
      x, codes, sb_buf, y, p.k, p.rows, p.padded_n, p.n, p.n,
      tg.x, tg.x * 32u, parts, lane, sg, tg);
}

#define OMLX_M5_AFFINE_Q4_ZRAM_BM8_N32(NAME, SK, BUF_FLOATS)                   \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_buf [[buffer(2)]],                                  \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxParams &p [[buffer(4)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float parts[BUF_FLOATS];                                        \
    affine_nax_q4_zram_bm8_n32_core<SK>(                                        \
        x, codes, sb_buf, y, p, parts, lane, sg, tg);                           \
  }

#define OMLX_M5_AFFINE_Q4_ZRAM_BM8_N32_TWOSPAN(NAME, SK, BUF_FLOATS)           \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_buf [[buffer(2)]],                                  \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxTwoSpanParams &p [[buffer(4)]],                         \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float parts[BUF_FLOATS];                                        \
    const uint src_tile = (tg.x < p.prefix_tiles)                               \
                              ? tg.x                                            \
                              : (p.tail_start_tile + (tg.x - p.prefix_tiles));  \
    affine_nax_q4_zram_bm8_n32_core_ex<SK>(                                     \
        x, codes, sb_buf, y, p.k, p.rows, p.sb_stride_n, p.active_n, p.full_n,  \
        src_tile, tg.x * 32u, parts, lane, sg, tg);                             \
  }

OMLX_M5_AFFINE_Q4_ZRAM_BM8_N32(omlx_m5_affine_nax_q4_zram_bm8_n32_sk2, 2u, 256u)
OMLX_M5_AFFINE_Q4_ZRAM_BM8_N32(omlx_m5_affine_nax_q4_zram_bm8_n32_sk4, 4u, 768u)
OMLX_M5_AFFINE_Q4_ZRAM_BM8_N32_TWOSPAN(omlx_m5_affine_nax_q4_zram_bm8_n32_sk2_twospan, 2u, 256u)
OMLX_M5_AFFINE_Q4_ZRAM_BM8_N32_TWOSPAN(omlx_m5_affine_nax_q4_zram_bm8_n32_sk4_twospan, 4u, 768u)
#undef OMLX_M5_AFFINE_Q4_ZRAM_BM8_N32_TWOSPAN

template <uint SK>
inline void affine_nax_q4_zram_bm16_n32_core_ex(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_buf,
    device bfloat *y,
    uint k,
    uint rows,
    uint sb_stride_n,
    uint out_n,
    uint full_n,
    uint src_tile,
    uint out_n0,
    threadgroup float *parts,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kBK = 64u;
  const uint rb = tg.y * 16u;
  const uint src_n0 = src_tile * 32u;
  if (rb >= rows || out_n0 >= out_n) return;

  const uint groups = k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u)); // 0..7
  const uint q = ((qid & 2u) | (lane & 1u));           // 0..3
  const uint fn = q * 4u;                              // 0, 4, 8, 12

  const ulong tbase = ulong(src_tile) * ulong(groups);
  const ulong g_sb_stride = (sb_stride_n != 0u) ? ulong(sb_stride_n) : 32ul;
  const bool has_w0 = (src_n0 + fm < full_n);
  const bool has_w1 = (src_n0 + fm + 8u < full_n);
  const bool has_w2 = (src_n0 + fm + 16u < full_n);
  const bool has_w3 = (src_n0 + fm + 24u < full_n);

  device const uint2 *wc0_u2 =
      reinterpret_cast<device const uint2 *>(codes + tbase * 1024ul) +
      ulong(fm) * 4ul + ulong(q) + ulong(g0) * 128ul;
  device const uint *wsb_p =
      ((sb_stride_n != 0u) ? (sb_buf + ulong(src_n0) + ulong(fn))
                           : (sb_buf + tbase * 32ul + ulong(fn))) +
      ulong(g0) * g_sb_stride;

  const uint row0 = rb + fm;
  const bool has_r0 = (row0 < rows);
  const bool has_r1 = (row0 + 8u < rows);
  device const bfloat *x_p = x + ulong(row0) * k + ulong(g0) * kBK + fn;
  const ulong x_r8 = ulong(8u) * ulong(k);

  vec<float, 8> D0(0.0f), D1(0.0f);
  #pragma clang loop unroll(disable)
  for (uint rem = g1 - g0; rem > 0u;
       --rem, x_p += kBK, wc0_u2 += 128ul, wsb_p += g_sb_stride) {
    const bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
    const bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
    const bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
    const bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
    const bfloat4 a10 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 0u) : bfloat4(0.0bf);
    const bfloat4 a11 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 16u) : bfloat4(0.0bf);
    const bfloat4 a12 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 32u) : bfloat4(0.0bf);
    const bfloat4 a13 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 48u) : bfloat4(0.0bf);

    const float4 sx0 = float4(a00) + float4(a01) + float4(a02) + float4(a03);
    float xsum0 = (sx0.x + sx0.y) + (sx0.z + sx0.w);
    xsum0 += simd_shuffle_xor(xsum0, ushort(1u));
    xsum0 += simd_shuffle_xor(xsum0, ushort(8u));

    const float4 sx1 = float4(a10) + float4(a11) + float4(a12) + float4(a13);
    float xsum1 = (sx1.x + sx1.y) + (sx1.z + sx1.w);
    xsum1 += simd_shuffle_xor(xsum1, ushort(1u));
    xsum1 += simd_shuffle_xor(xsum1, ushort(8u));

    {
      vec<float, 8> P0(0.0f);
      const uint2 u0 = has_w0 ? wc0_u2[0ul] : uint2(0u);
      const uint2 u1 = has_w1 ? wc0_u2[32ul] : uint2(0u);
      affine_nax_mma_bm16_bf16<false>(
          P0, a00, a10, a01, a11,
          affine_zram_q4_unpack4(u0.x),
          affine_zram_q4_unpack4(u1.x),
          affine_zram_q4_unpack4(u0.x >> 16u),
          affine_zram_q4_unpack4(u1.x >> 16u));
      affine_nax_mma_bm16_bf16<true>(
          P0, a02, a12, a03, a13,
          affine_zram_q4_unpack4(u0.y),
          affine_zram_q4_unpack4(u1.y),
          affine_zram_q4_unpack4(u0.y >> 16u),
          affine_zram_q4_unpack4(u1.y >> 16u));
      const uint4 sb0 = *reinterpret_cast<device const uint4 *>(wsb_p);
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const vec<bfloat, 2> sbp = as_type<vec<bfloat, 2>>(sb0[j]);
        D0[j] = fma(float(sbp[0]), P0[j], fma(float(sbp[1]), xsum0, D0[j]));
        D0[4u + j] = fma(float(sbp[0]), P0[4u + j], fma(float(sbp[1]), xsum1, D0[4u + j]));
      }
    }
    simdgroup_barrier(mem_flags::mem_none);
    {
      vec<float, 8> P1(0.0f);
      const uint2 u0 = has_w2 ? wc0_u2[64ul] : uint2(0u);
      const uint2 u1 = has_w3 ? wc0_u2[96ul] : uint2(0u);
      affine_nax_mma_bm16_bf16<false>(
          P1, a00, a10, a01, a11,
          affine_zram_q4_unpack4(u0.x),
          affine_zram_q4_unpack4(u1.x),
          affine_zram_q4_unpack4(u0.x >> 16u),
          affine_zram_q4_unpack4(u1.x >> 16u));
      affine_nax_mma_bm16_bf16<true>(
          P1, a02, a12, a03, a13,
          affine_zram_q4_unpack4(u0.y),
          affine_zram_q4_unpack4(u1.y),
          affine_zram_q4_unpack4(u0.y >> 16u),
          affine_zram_q4_unpack4(u1.y >> 16u));
      const uint4 sb1 = *reinterpret_cast<device const uint4 *>(wsb_p + 16u);
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const vec<bfloat, 2> sbp = as_type<vec<bfloat, 2>>(sb1[j]);
        D1[j] = fma(float(sbp[0]), P1[j], fma(float(sbp[1]), xsum0, D1[j]));
        D1[4u + j] = fma(float(sbp[0]), P1[4u + j], fma(float(sbp[1]), xsum1, D1[4u + j]));
      }
    }
  }

  if constexpr (SK > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        parts[((sg - 1u) * 16u + i) * 32u + lane] = D0[i];
        parts[((sg - 1u) * 16u + 8u + i) * 32u + lane] = D1[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint s = 1u; s < SK; ++s) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          D0[i] += parts[((s - 1u) * 16u + i) * 32u + lane];
          D1[i] += parts[((s - 1u) * 16u + 8u + i) * 32u + lane];
        }
      }
    }
  }

  if (sg == 0u) {
    auto store4 = [&](uint row, uint col_off, float v0, float v1, float v2, float v3) {
      const uint col = out_n0 + col_off + fn;
      const bfloat4 out_b = bfloat4(float4(v0, v1, v2, v3));
      if (((out_n & 3u) == 0u) && col + 3u < out_n) {
        *reinterpret_cast<device bfloat4 *>(y + ulong(row) * out_n + col) = out_b;
      } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          if (col + j < out_n) {
            y[ulong(row) * out_n + col + j] = out_b[j];
          }
        }
      }
    };
    if (has_r0) {
      store4(row0, 0u, D0[0], D0[1], D0[2], D0[3]);
      store4(row0, 16u, D1[0], D1[1], D1[2], D1[3]);
    }
    if (has_r1) {
      store4(row0 + 8u, 0u, D0[4], D0[5], D0[6], D0[7]);
      store4(row0 + 8u, 16u, D1[4], D1[5], D1[6], D1[7]);
    }
  }
}

template <uint SK>
inline void affine_nax_q4_zram_bm16_n32_core(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_buf,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup float *parts,
    uint lane,
    uint sg,
    uint3 tg) {
  affine_nax_q4_zram_bm16_n32_core_ex<SK>(
      x, codes, sb_buf, y, p.k, p.rows, p.padded_n, p.n, p.n,
      tg.x, tg.x * 32u, parts, lane, sg, tg);
}

#define OMLX_M5_AFFINE_Q4_ZRAM_BM16_N32(NAME, SK, BUF_FLOATS)                  \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_buf [[buffer(2)]],                                  \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxParams &p [[buffer(4)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float parts[BUF_FLOATS];                                        \
    affine_nax_q4_zram_bm16_n32_core<SK>(                                       \
        x, codes, sb_buf, y, p, parts, lane, sg, tg);                           \
  }

#define OMLX_M5_AFFINE_Q4_ZRAM_BM16_N32_TWOSPAN(NAME, SK, BUF_FLOATS)          \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_buf [[buffer(2)]],                                  \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxTwoSpanParams &p [[buffer(4)]],                         \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float parts[BUF_FLOATS];                                        \
    const uint src_tile = (tg.x < p.prefix_tiles)                               \
                              ? tg.x                                            \
                              : (p.tail_start_tile + (tg.x - p.prefix_tiles));  \
    affine_nax_q4_zram_bm16_n32_core_ex<SK>(                                    \
        x, codes, sb_buf, y, p.k, p.rows, p.sb_stride_n, p.active_n, p.full_n,  \
        src_tile, tg.x * 32u, parts, lane, sg, tg);                             \
  }

OMLX_M5_AFFINE_Q4_ZRAM_BM16_N32(omlx_m5_affine_nax_q4_zram_bm16_n32_sk2, 2u, 512u)
OMLX_M5_AFFINE_Q4_ZRAM_BM16_N32(omlx_m5_affine_nax_q4_zram_bm16_n32_sk4, 4u, 1536u)
OMLX_M5_AFFINE_Q4_ZRAM_BM16_N32_TWOSPAN(omlx_m5_affine_nax_q4_zram_bm16_n32_sk2_twospan, 2u, 512u)
OMLX_M5_AFFINE_Q4_ZRAM_BM16_N32_TWOSPAN(omlx_m5_affine_nax_q4_zram_bm16_n32_sk4_twospan, 4u, 1536u)
#undef OMLX_M5_AFFINE_Q4_ZRAM_BM16_N32_TWOSPAN
#undef OMLX_M5_AFFINE_Q4_ZRAM_BM16_N32

#define OMLX_M5_AFFINE_Q8_ZRAM_SWIGLU_BM8(NAME, SK, BUF_FLOATS)                 \
  [[max_total_threads_per_threadgroup((SK) * 32u)]]                             \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *g_codes [[buffer(1)]],                                \
      device const uint *g_sb [[buffer(2)]],                                    \
      device const uchar *u_codes [[buffer(3)]],                                \
      device const uint *u_sb [[buffer(4)]],                                    \
      device bfloat *y [[buffer(5)]],                                           \
      constant AffineNaxParams &p [[buffer(6)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float parts[BUF_FLOATS];                                        \
    affine_nax_q8_zram_swiglu_bm8_impl<SK, BUF_FLOATS>(                         \
        x, g_codes, g_sb, u_codes, u_sb, y, p, parts, lane, sg, tg);            \
  }

OMLX_M5_AFFINE_Q8_ZRAM_SWIGLU_BM8(omlx_m5_affine_nax_q8_zram_swiglu_bm8_bns16_sk1, 1u, 1u)
OMLX_M5_AFFINE_Q8_ZRAM_SWIGLU_BM8(omlx_m5_affine_nax_q8_zram_swiglu_bm8_bns16_sk2, 2u, 128u)
OMLX_M5_AFFINE_Q8_ZRAM_SWIGLU_BM8(omlx_m5_affine_nax_q8_zram_swiglu_bm8_bns16_sk4, 4u, 384u)
OMLX_M5_AFFINE_Q8_ZRAM_SWIGLU_BM8(omlx_m5_affine_nax_q8_zram_swiglu_bm8_bns16_sk8, 8u, 896u)

// ============================================================================
// [MODEL:Qwen3.8-Flash-Next] Stage 5C Phase B.3 Apple10 NAX BM=8 1-Dispatch HC Mega-Kernel
// H=2560, HC=4, K=10240, R=320, MIVFP4e+FWHT64 down/up, T=2..8
// ============================================================================

struct HcNaxAllParams {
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

union HcNaxBm8Smem {
  struct {
    float p1a_ss[8];
    float parts[7u * 4u * 32u];
  } p1;
  struct {
    bfloat act_bf[8][320];
    bfloat mix_sh[8][4][32];
  } p2;
};

template <bool AllSgsWrote = false>
inline __attribute__((always_inline)) void hc_nax_grid_barrier(
    device atomic_uint *sync_buf,
    uint sync_slot,
    uint num_tgs,
    uint sgi,
    uint lane) {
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

inline __attribute__((always_inline)) half4 hc_nax_unpack_q8_h4(uint w) {
  return as_type<half4>(ushort4(
             0x6400u | (w & 0xFFu),
             0x6400u | ((w >> 8u) & 0xFFu),
             0x6400u | ((w >> 16u) & 0xFFu),
             0x6400u | (w >> 24u))) -
         half4(1024.0h);
}

inline __attribute__((always_inline)) bfloat2 hc_nax_p1a_load_add(
    device const bfloat2 *src2,
    device const bfloat2 *del2,
    device bfloat2 *dst2,
    uint idx,
    bool deferred,
    float gate,
    thread float &ss) {
  bfloat2 mv = src2[idx];
  if (deferred) {
    const float2 dv = float2(del2[idx]);
    const float2 sv = float2(mv);
    mv = bfloat2(bfloat(sv.x + float(bfloat(gate * dv.x))),
                 bfloat(sv.y + float(bfloat(gate * dv.y))));
    dst2[idx] = mv;
  }
  const float2 fv = float2(mv);
  ss = fma(fv.x, fv.x, ss);
  ss = fma(fv.y, fv.y, ss);
  return mv;
}

inline __attribute__((always_inline)) bfloat2 hc_nax_p1a_load_add_coh(
    device const bfloat2 *src2,
    device const bfloat2 *del2,
    device coherent(device) bfloat2 *dst2,
    uint idx,
    bool deferred,
    float gate,
    thread float &ss) {
  bfloat2 mv = src2[idx];
  if (deferred) {
    const float2 dv = float2(del2[idx]);
    const float2 sv = float2(mv);
    mv = bfloat2(bfloat(sv.x + float(bfloat(gate * dv.x))),
                 bfloat(sv.y + float(bfloat(gate * dv.y))));
    dst2[idx] = mv;
  }
  const float2 fv = float2(mv);
  ss = fma(fv.x, fv.x, ss);
  ss = fma(fv.y, fv.y, ss);
  return mv;
}

inline __attribute__((always_inline)) void hc_nax_p1a_norm_fwht(
    device const bfloat2 *nw2,
    device coherent(device) bfloat2 *norm2,
    device coherent(device) bfloat2 *fwht2,
    uint idx2,
    uint lane,
    bfloat2 mv,
    float inv) {
  const float2 wv = float2(nw2[idx2]);
  bfloat2 yv;
  {
#pragma clang fp contract(off)
    yv = bfloat2(bfloat((1.0f + wv.x) * (float(mv.x) * inv)),
                 bfloat((1.0f + wv.y) * (float(mv.y) * inv)));
  }
  norm2[idx2] = yv;
  float v0 = float(yv.x);
  float v1 = float(yv.y);
  omlx_m5_fwht64_sg32(v0, v1, lane);
  fwht2[idx2] = bfloat2(bfloat(v0), bfloat(v1));
}

template <bool MeanTap>
inline __attribute__((always_inline)) void hc_nax_all_mivfp4_fwht_bm8_t256_impl(
    device const bfloat *hc_src,
    device const bfloat *delta,
    device const bfloat *nw,
    device bfloat *hc_dst,
    device coherent(device) bfloat *hc_dst_coh,
    device const uchar *down_w,
    device const bfloat *down_s,
    device const uchar *inject_w,
    device const bfloat *inject_s,
    device const bfloat *inject_b,
    device const uchar *up_w,
    device const bfloat *up_s,
    device atomic_uint *act_u32,
    device bfloat *inj_buf,
    device bfloat *mixed,
    device atomic_uint *sync_buf,
    device coherent(device) bfloat *hc_normed,
    device coherent(device) bfloat *hc_fwht,
    device bfloat *tap_features,
    constant HcNaxAllParams &p,
    threadgroup HcNaxBm8Smem &smem,
    threadgroup half2 *lut2,
    uint3 group,
    uint lane,
    uint sgi) {
  if (!affine_has_apple10_nax_layout()) {
    return;
  }
  constexpr uint H = 2560u, HC = 4u, K = 10240u, R = 320u;
  constexpr uint GROUPS = K / 64u;   // 160
  constexpr uint GROUPS_R = R / 64u; // 5

  const uint tg = group.y;
  const uint num_tgs = p.num_tgs;
  const uint rows = p.rows;
  if (rows == 0u || rows > 8u || num_tgs == 0u || tg >= num_tgs) {
    return;
  }

  const uint tid = sgi * 32u + lane;
  const bool deferred = (p.deferred != 0u);
  affine_mivfp4_init_lut2<1u, 256u>(lut2, tid);

  // Phase 1a: Optional deferred add (hc_dst), RMSNorm (hc_normed), FWHT-64 (hc_fwht)
  const uint total_sr = rows * HC;
  for (uint sr = tg; sr < total_sr; sr += num_tgs) {
    const uint r = sr >> 2u;
    const uint st = sr & 3u;
    const ulong st_off = ulong(r) * K + ulong(st) * H;
    const ulong nw_off = ulong(st) * H;
    device const bfloat2 *src2 = reinterpret_cast<device const bfloat2 *>(hc_src + st_off);
    device const bfloat2 *del2 = reinterpret_cast<device const bfloat2 *>(delta + ulong(r) * H);
    device const bfloat2 *nw2 = reinterpret_cast<device const bfloat2 *>(nw + nw_off);
    device coherent(device) bfloat2 *norm2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_normed + st_off);
    device coherent(device) bfloat2 *fwht2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_fwht + st_off);
    const float gate =
        deferred ? float(inj_buf[p.inj_in_off + ulong(r) * HC + st]) : 0.0f;

    const uint i0 = 0u * 256u + tid;
    const uint i1 = 1u * 256u + tid;
    const uint i2 = 2u * 256u + tid;
    const uint i3 = 3u * 256u + tid;
    const uint i4 = 4u * 256u + tid;
    float ss = 0.0f;
    bfloat2 mv0, mv1, mv2, mv3, mv4;
    if constexpr (MeanTap) {
      device coherent(device) bfloat2 *dst2_coh =
          reinterpret_cast<device coherent(device) bfloat2 *>(hc_dst_coh + st_off);
      mv0 = hc_nax_p1a_load_add_coh(src2, del2, dst2_coh, i0, deferred, gate, ss);
      mv1 = hc_nax_p1a_load_add_coh(src2, del2, dst2_coh, i1, deferred, gate, ss);
      mv2 = hc_nax_p1a_load_add_coh(src2, del2, dst2_coh, i2, deferred, gate, ss);
      mv3 = hc_nax_p1a_load_add_coh(src2, del2, dst2_coh, i3, deferred, gate, ss);
      mv4 = hc_nax_p1a_load_add_coh(src2, del2, dst2_coh, i4, deferred, gate, ss);
    } else {
      device bfloat2 *dst2 = reinterpret_cast<device bfloat2 *>(hc_dst + st_off);
      mv0 = hc_nax_p1a_load_add(src2, del2, dst2, i0, deferred, gate, ss);
      mv1 = hc_nax_p1a_load_add(src2, del2, dst2, i1, deferred, gate, ss);
      mv2 = hc_nax_p1a_load_add(src2, del2, dst2, i2, deferred, gate, ss);
      mv3 = hc_nax_p1a_load_add(src2, del2, dst2, i3, deferred, gate, ss);
      mv4 = hc_nax_p1a_load_add(src2, del2, dst2, i4, deferred, gate, ss);
    }
    const float ss_sg = simd_sum(ss);
    if (lane == 0u) {
      smem.p1.p1a_ss[sgi] = ss_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s_sum0 =
        (smem.p1.p1a_ss[0] + smem.p1.p1a_ss[1]) +
        (smem.p1.p1a_ss[2] + smem.p1.p1a_ss[3]);
    const float s_sum1 =
        (smem.p1.p1a_ss[4] + smem.p1.p1a_ss[5]) +
        (smem.p1.p1a_ss[6] + smem.p1.p1a_ss[7]);
    const float inv = precise::rsqrt((s_sum0 + s_sum1) / float(H) + p.eps);

    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i0, lane, mv0, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i1, lane, mv1, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i2, lane, mv2, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i3, lane, mv3, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i4, lane, mv4, inv);
    if (sr + num_tgs < total_sr) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  hc_nax_grid_barrier<true>(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  device coherent(device) float *down_partials =
      reinterpret_cast<device coherent(device) float *>(
          reinterpret_cast<device coherent(device) uchar *>(hc_fwht) + 163840ul);
  device coherent(device) float *inj_partials =
      reinterpret_cast<device coherent(device) float *>(
          reinterpret_cast<device coherent(device) uchar *>(hc_fwht) + 204800ul);

  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u); // 0..7
  const uint q = (qid & 2u) | (lane & 1u);           // 0..3
  const uint fn = q * 4u;                            // 0, 4, 8, 12
  const bool has_r0 = (fm < rows);

  // Phase 1b-A: Apple10 NAX BM=8 down_w [320, 10240] (20 tiles x 4 K-splits = 80 blks)
  {
    device const uint *down_sb = reinterpret_cast<device const uint *>(down_s);
    for (uint blk = tg; blk < 80u; blk += num_tgs) {
      const uint tile_n = blk >> 2u;
      const uint k_split = blk & 3u;
      const uint g0 = k_split * 40u + sgi * 5u;
      const uint g1 = g0 + 5u;
      float4 D0(0.0f);

      for (uint g = g0; g < g1; ++g) {
        device coherent(device) const bfloat *xp =
            hc_fwht + ulong(fm) * K + ulong(g) * 64ul + fn;
        const bfloat4 a00 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp + 0u) : bfloat4(0.0bf);
        const bfloat4 a01 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp + 16u) : bfloat4(0.0bf);
        const bfloat4 a02 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp + 32u) : bfloat4(0.0bf);
        const bfloat4 a03 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp + 48u) : bfloat4(0.0bf);

        const uint ms0 = down_sb[ulong(g) * R + tile_n * 16u + fm];
        const uint ms1 = down_sb[ulong(g) * R + tile_n * 16u + fm + 8u];
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        device const uint *wc0_u =
            reinterpret_cast<device const uint *>(
                down_w + (ulong(tile_n) * GROUPS + ulong(g)) * 512ul +
                ulong(fm) * 32ul) +
            ulong(q) * 2ul;
        {
          const uint u0_x = wc0_u[0ul];
          const uint u1_x = wc0_u[64ul];
          const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(
              u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), lut2);
          const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(
              u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), lut2);
          const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(
              u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), lut2);
          const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(
              u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), lut2);
          affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
        }
        simdgroup_barrier(mem_flags::mem_none);
        {
          const uint u0_y = wc0_u[1ul];
          const uint u1_y = wc0_u[65ul];
          const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(
              u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), lut2);
          const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(
              u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), lut2);
          const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(
              u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), lut2);
          const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(
              u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), lut2);
          affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          smem.p1.parts[((sgi - 1u) * 4u + i) * 32u + lane] = D0[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi == 0u && has_r0) {
        for (uint s = 1u; s < 8u; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 4u; ++i) {
            D0[i] += smem.p1.parts[((s - 1u) * 4u + i) * 32u + lane];
          }
        }
        const ulong dp_off =
            (ulong(k_split) * 8ul + fm) * R + tile_n * 16u + fn;
        down_partials[dp_off + 0ul] = D0.x;
        down_partials[dp_off + 1ul] = D0.y;
        down_partials[dp_off + 2ul] = D0.z;
        down_partials[dp_off + 3ul] = D0.w;
      }
      if (blk + num_tgs < 80u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Phase 1b-B: 80-way parallel Q8 inject_w [4, 10240] (reuse smem.p1.parts safely)
  if (p.inject != 0u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool inj_nax_v2 = (p.flags & 2u) != 0u;
    device const uint *inj_sb = reinterpret_cast<device const uint *>(inject_s);
    const uint dr = lane >> 2u;
    const uint k_l = lane & 3u;
    for (uint blk = tg; blk < 80u; blk += num_tgs) {
      const uint inj_row = blk / 20u;
      const uint k_sp = blk - inj_row * 20u;
      const uint g = k_sp * 8u + sgi;
      const ulong g_off = ulong(g) * 64ul;

      half4 iw_h4 = half4(0.0h);
      float sci = 0.0f;
      float bii = 0.0f;
      if (lane < 16u) {
        uint iw_u;
        if (inj_nax_v2) {
          device const uchar *ci = inject_w + ulong(g) * 1024ul;
          iw_u = reinterpret_cast<device const uint *>(
              ci + ulong(inj_row) * 64ul)[k_l * 4u + dr];
          const uint sbi = inj_sb[ulong(g) * 16ul + inj_row];
          sci = as_type<float>((sbi & 0xFFFFu) << 16u);
          bii = as_type<float>(sbi & 0xFFFF0000u);
        } else {
          const ulong si_idx = ulong(inj_row) * GROUPS + ulong(g);
          sci = float(inject_s[si_idx]);
          bii = float(inject_b[si_idx]);
          device const uint *wu = reinterpret_cast<device const uint *>(
              inject_w + ulong(inj_row) * K + g_off);
          iw_u = wu[lane];
        }
        iw_h4 = hc_nax_unpack_q8_h4(iw_u);
      }

      for (uint r = 0u; r < rows; ++r) {
        float ir = 0.0f;
        if (lane < 16u) {
          const float4 xf = float4(
              reinterpret_cast<device coherent(device) const bfloat4 *>(
                  hc_normed + ulong(r) * K + g_off)[lane]);
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const float dt =
              dot(float4(float(iw_h4.x), float(iw_h4.y), float(iw_h4.z),
                         float(iw_h4.w)),
                  xf);
          ir = fma(sci, dt, bii * lsum);
        }
        const float iv = simd_sum(ir);
        if (lane == 0u) {
          smem.p1.parts[r * 8u + sgi] = iv;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi == 0u && lane < rows) {
        const uint r = lane;
        const float sum_v =
            ((smem.p1.parts[r * 8u + 0u] + smem.p1.parts[r * 8u + 1u]) +
             (smem.p1.parts[r * 8u + 2u] + smem.p1.parts[r * 8u + 3u])) +
            ((smem.p1.parts[r * 8u + 4u] + smem.p1.parts[r * 8u + 5u]) +
             (smem.p1.parts[r * 8u + 6u] + smem.p1.parts[r * 8u + 7u]));
        inj_partials[ulong(blk) * 8ul + r] = sum_v;
      }
      if (blk + num_tgs < 80u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  hc_nax_grid_barrier<false>(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  // Phase 2-A: Finalize inject + sum 4 K-splits of down_partials -> SiLU + FWHT-64 in smem.p2.act_bf
  if (p.inject != 0u && sgi == 0u) {
    for (uint inj_row = tg; inj_row < HC; inj_row += num_tgs) {
      for (uint r = 0u; r < rows; ++r) {
        const float part =
            (lane < 20u) ? inj_partials[ulong(inj_row * 20u + lane) * 8ul + r] : 0.0f;
        const float iv = simd_sum(part);
        if (lane == 0u) {
          float v = float(bfloat(iv));
          v = float(bfloat(v * 0.25f));
          inj_buf[p.inj_out_off + ulong(r) * HC + inj_row] =
              bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
        }
      }
    }
  }
  {
    const uint total_g = rows * GROUPS_R;
    for (uint rg = sgi; rg < total_g; rg += 8u) {
      const uint r_st = (rg * 13u) >> 6u;
      const uint g_st = rg - r_st * GROUPS_R;
      const uint col0 = g_st * 64u + lane * 2u;
      const ulong b0 = ulong(r_st) * R + col0;
      const ulong b1 = b0 + 8ul * R;
      const ulong b2 = b0 + 16ul * R;
      const ulong b3 = b0 + 24ul * R;
      const float s0 = (down_partials[b0 + 0ul] + down_partials[b1 + 0ul]) +
                       (down_partials[b2 + 0ul] + down_partials[b3 + 0ul]);
      const float s1 = (down_partials[b0 + 1ul] + down_partials[b1 + 1ul]) +
                       (down_partials[b2 + 1ul] + down_partials[b3 + 1ul]);
      float v0 = float(bfloat(s0));
      v0 = float(bfloat(v0 * 0.25f));
      const bfloat ao0 = bfloat(v0 / (1.0f + metal::exp(-v0)));
      float v1 = float(bfloat(s1));
      v1 = float(bfloat(v1 * 0.25f));
      const bfloat ao1 = bfloat(v1 / (1.0f + metal::exp(-v1)));
      if (tg == 0u) {
        const uint pk =
            uint(as_type<ushort>(ao0)) | (uint(as_type<ushort>(ao1)) << 16u);
        atomic_store_explicit(&act_u32[ulong(r_st) * 160ul + g_st * 32u + lane],
                              pk, memory_order_relaxed);
      }
      float f0 = float(ao0);
      float f1 = float(ao1);
      omlx_m5_fwht64_sg32(f0, f1, lane);
      smem.p2.act_bf[r_st][col0 + 0u] = bfloat(f0);
      smem.p2.act_bf[r_st][col0 + 1u] = bfloat(f1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 2-B: Apple10 NAX BM=8 up_w [10240, 320] + sigmoid*hc_normed + 4-stream mix
  {
    device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);
    const uint st = sgi >> 1u; // 0..3
    const uint ht = sgi & 1u;  // 0..1 (16 cols each = 32 cols/blk)
    const uint act_row = has_r0 ? fm : 0u;

    for (uint u_blk = tg; u_blk < 80u; u_blk += num_tgs) {
      const uint tile_n = st * 160u + u_blk * 2u + ht;
      float4 D0(0.0f);

      for (uint g = 0u; g < GROUPS_R; ++g) {
        threadgroup const bfloat *ap = &smem.p2.act_bf[act_row][g * 64u + fn];
        const bfloat4 a00 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 0u) : bfloat4(0.0bf);
        const bfloat4 a01 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 16u) : bfloat4(0.0bf);
        const bfloat4 a02 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 32u) : bfloat4(0.0bf);
        const bfloat4 a03 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 48u) : bfloat4(0.0bf);

        const uint ms0 = up_sb[ulong(g) * K + tile_n * 16u + fm];
        const uint ms1 = up_sb[ulong(g) * K + tile_n * 16u + fm + 8u];
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        device const uint *wc0_u =
            reinterpret_cast<device const uint *>(
                up_w + (ulong(tile_n) * GROUPS_R + ulong(g)) * 512ul +
                ulong(fm) * 32ul) +
            ulong(q) * 2ul;
        {
          const uint u0_x = wc0_u[0ul];
          const uint u1_x = wc0_u[64ul];
          const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(
              u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), lut2);
          const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(
              u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), lut2);
          const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(
              u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), lut2);
          const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(
              u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), lut2);
          affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
        }
        simdgroup_barrier(mem_flags::mem_none);
        {
          const uint u0_y = wc0_u[1ul];
          const uint u1_y = wc0_u[65ul];
          const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(
              u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), lut2);
          const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(
              u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), lut2);
          const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(
              u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), lut2);
          const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(
              u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), lut2);
          affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
        }
      }

      if (has_r0) {
        const uint local_h = ht * 16u + fn;
        const uint out_row = st * H + u_blk * 32u + local_h;
        const bfloat4 yv = *reinterpret_cast<device coherent(device) const bfloat4 *>(
            hc_normed + ulong(fm) * K + out_row);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          const float u = float(bfloat(D0[j]));
          const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
          smem.p2.mix_sh[fm][st][local_h + j] = bfloat(float(g_val) * float(yv[j]));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sgi < rows) {
        const float mix_v =
            ((float(smem.p2.mix_sh[sgi][0][lane]) +
              float(smem.p2.mix_sh[sgi][1][lane])) +
             float(smem.p2.mix_sh[sgi][2][lane])) +
            float(smem.p2.mix_sh[sgi][3][lane]);
        mixed[ulong(sgi) * H + u_blk * 32u + lane] = bfloat(mix_v * 0.25f);
        if constexpr (MeanTap) {
          if ((p.flags & 0x8000u) != 0u) {
            const uint tap_count = (p.flags >> 16u) & 0xFFu;
            const uint tap_idx = (p.flags >> 24u) & 0xFFu;
            const uint col = u_blk * 32u + lane;
            const ulong row_base = ulong(sgi) * ulong(K) + ulong(col);
            float mean_v;
            {
#pragma clang fp contract(off)
              const float s0 = deferred ? float(hc_dst_coh[row_base + 0ul * ulong(H)])
                                        : float(hc_src[row_base + 0ul * ulong(H)]);
              const float s1 = deferred ? float(hc_dst_coh[row_base + 1ul * ulong(H)])
                                        : float(hc_src[row_base + 1ul * ulong(H)]);
              const float s2 = deferred ? float(hc_dst_coh[row_base + 2ul * ulong(H)])
                                        : float(hc_src[row_base + 2ul * ulong(H)]);
              const float s3 = deferred ? float(hc_dst_coh[row_base + 3ul * ulong(H)])
                                        : float(hc_src[row_base + 3ul * ulong(H)]);
              mean_v = (((s0 + s1) + s2) + s3) * 0.25f;
            }
            tap_features[(ulong(sgi) * ulong(tap_count) + ulong(tap_idx)) * ulong(H) +
                         ulong(col)] = bfloat(mean_v);
          }
        }
      }
      if (u_blk + num_tgs < 80u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_fwht_nax_bm8_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    constant HcNaxAllParams &p [[buffer(19)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm8Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_mivfp4_fwht_bm8_t256_impl<false>(
      hc_src, delta, nw, hc_dst, nullptr, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, nullptr, p, smem, lut2, group, lane, sgi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_fwht_mean_tap_nax_bm8_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device coherent(device) bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    device bfloat *tap_features [[buffer(19)]],
    constant HcNaxAllParams &p [[buffer(20)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm8Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_mivfp4_fwht_bm8_t256_impl<true>(
      hc_src, delta, nw, nullptr, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, tap_features, p, smem, lut2, group, lane, sgi);
}

// ============================================================================
// [MODEL:Qwen3.8-Flash-Next] Stage 6 (WI6.8a): Apple10 NAX BM=16 1-Dispatch HC Mega-Kernel
// H=2560, HC=4, K=10240, R=320, MIVFP4e+FWHT64 down/up, T=9..16 (1x weight reads, 0 B spill).
// ============================================================================

union HcNaxBm16Smem {
  struct {
    float p1a_ss[8];
    float parts[7u * 4u * 32u];
  } p1;
  struct {
    bfloat act_bf[16][320];
    bfloat mix_sh[16][4][32];
  } p2;
};

template <bool MeanTap>
inline __attribute__((always_inline)) void hc_nax_all_mivfp4_fwht_bm16_t256_impl(
    device const bfloat *hc_src,
    device const bfloat *delta,
    device const bfloat *nw,
    device bfloat *hc_dst,
    device coherent(device) bfloat *hc_dst_coh,
    device const uchar *down_w,
    device const bfloat *down_s,
    device const uchar *inject_w,
    device const bfloat *inject_s,
    device const bfloat *inject_b,
    device const uchar *up_w,
    device const bfloat *up_s,
    device atomic_uint *act_u32,
    device bfloat *inj_buf,
    device bfloat *mixed,
    device atomic_uint *sync_buf,
    device coherent(device) bfloat *hc_normed,
    device coherent(device) bfloat *hc_fwht,
    device bfloat *tap_features,
    constant HcNaxAllParams &p,
    threadgroup HcNaxBm16Smem &smem,
    threadgroup half2 *lut2,
    uint3 group,
    uint lane,
    uint sgi) {
  if (!affine_has_apple10_nax_layout()) {
    return;
  }
  constexpr uint H = 2560u, HC = 4u, K = 10240u, R = 320u;
  constexpr uint GROUPS = K / 64u;   // 160
  constexpr uint GROUPS_R = R / 64u; // 5

  const uint tg = group.y;
  const uint num_tgs = p.num_tgs;
  const uint rows = p.rows;
  if (rows == 0u || rows > 16u || num_tgs == 0u || tg >= num_tgs) {
    return;
  }

  const uint tid = sgi * 32u + lane;
  const bool deferred = (p.deferred != 0u);
  affine_mivfp4_init_lut2<1u, 256u>(lut2, tid);

  // Phase 1a: Optional deferred add (hc_dst), RMSNorm (hc_normed), FWHT-64 (hc_fwht)
  const uint total_sr = rows * HC;
  for (uint sr = tg; sr < total_sr; sr += num_tgs) {
    const uint r = sr >> 2u;
    const uint st = sr & 3u;
    const ulong st_off = ulong(r) * K + ulong(st) * H;
    const ulong nw_off = ulong(st) * H;
    device const bfloat2 *src2 = reinterpret_cast<device const bfloat2 *>(hc_src + st_off);
    device const bfloat2 *del2 = reinterpret_cast<device const bfloat2 *>(delta + ulong(r) * H);
    device const bfloat2 *nw2 = reinterpret_cast<device const bfloat2 *>(nw + nw_off);
    device coherent(device) bfloat2 *norm2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_normed + st_off);
    device coherent(device) bfloat2 *fwht2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_fwht + st_off);
    const float gate =
        deferred ? float(inj_buf[p.inj_in_off + ulong(r) * HC + st]) : 0.0f;

    const uint i0 = 0u * 256u + tid;
    const uint i1 = 1u * 256u + tid;
    const uint i2 = 2u * 256u + tid;
    const uint i3 = 3u * 256u + tid;
    const uint i4 = 4u * 256u + tid;
    float ss = 0.0f;
    bfloat2 mv0, mv1, mv2, mv3, mv4;
    if constexpr (MeanTap) {
      device coherent(device) bfloat2 *dst2_coh =
          reinterpret_cast<device coherent(device) bfloat2 *>(hc_dst_coh + st_off);
      mv0 = hc_nax_p1a_load_add_coh(src2, del2, dst2_coh, i0, deferred, gate, ss);
      mv1 = hc_nax_p1a_load_add_coh(src2, del2, dst2_coh, i1, deferred, gate, ss);
      mv2 = hc_nax_p1a_load_add_coh(src2, del2, dst2_coh, i2, deferred, gate, ss);
      mv3 = hc_nax_p1a_load_add_coh(src2, del2, dst2_coh, i3, deferred, gate, ss);
      mv4 = hc_nax_p1a_load_add_coh(src2, del2, dst2_coh, i4, deferred, gate, ss);
    } else {
      device bfloat2 *dst2 = reinterpret_cast<device bfloat2 *>(hc_dst + st_off);
      mv0 = hc_nax_p1a_load_add(src2, del2, dst2, i0, deferred, gate, ss);
      mv1 = hc_nax_p1a_load_add(src2, del2, dst2, i1, deferred, gate, ss);
      mv2 = hc_nax_p1a_load_add(src2, del2, dst2, i2, deferred, gate, ss);
      mv3 = hc_nax_p1a_load_add(src2, del2, dst2, i3, deferred, gate, ss);
      mv4 = hc_nax_p1a_load_add(src2, del2, dst2, i4, deferred, gate, ss);
    }
    const float ss_sg = simd_sum(ss);
    if (lane == 0u) {
      smem.p1.p1a_ss[sgi] = ss_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s_sum0 =
        (smem.p1.p1a_ss[0] + smem.p1.p1a_ss[1]) +
        (smem.p1.p1a_ss[2] + smem.p1.p1a_ss[3]);
    const float s_sum1 =
        (smem.p1.p1a_ss[4] + smem.p1.p1a_ss[5]) +
        (smem.p1.p1a_ss[6] + smem.p1.p1a_ss[7]);
    const float inv = precise::rsqrt((s_sum0 + s_sum1) / float(H) + p.eps);

    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i0, lane, mv0, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i1, lane, mv1, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i2, lane, mv2, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i3, lane, mv3, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i4, lane, mv4, inv);
    if (sr + num_tgs < total_sr) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  hc_nax_grid_barrier<true>(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  device coherent(device) float *down_partials =
      reinterpret_cast<device coherent(device) float *>(
          reinterpret_cast<device coherent(device) uchar *>(hc_fwht) + 327680ul);
  device coherent(device) float *inj_partials =
      reinterpret_cast<device coherent(device) float *>(
          reinterpret_cast<device coherent(device) uchar *>(hc_fwht) + 409600ul);

  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u); // 0..7
  const uint q = (qid & 2u) | (lane & 1u);           // 0..3
  const uint fn = q * 4u;                            // 0, 4, 8, 12
  const bool has_r0 = (fm < rows);
  const bool has_r1 = ((fm + 8u) < rows);

  // Phase 1b-A: Apple10 NAX BM=16 down_w [320, 10240] (1x weight load across rows 0..15)
  {
    device const uint *down_sb = reinterpret_cast<device const uint *>(down_s);
    for (uint blk = tg; blk < 80u; blk += num_tgs) {
      const uint tile_n = blk >> 2u;
      const uint k_split = blk & 3u;
      const uint g0 = k_split * 40u + sgi * 5u;
      const uint g1 = g0 + 5u;
      float4 D0(0.0f);
      float4 D1(0.0f);

      for (uint g = g0; g < g1; ++g) {
        const ulong g_off = ulong(g) * 64ul + fn;
        device coherent(device) const bfloat *xp0 =
            hc_fwht + ulong(fm) * K + g_off;
        device coherent(device) const bfloat *xp1 =
            hc_fwht + ulong(fm + 8u) * K + g_off;

        const uint ms0 = down_sb[ulong(g) * R + tile_n * 16u + fm];
        const uint ms1 = down_sb[ulong(g) * R + tile_n * 16u + fm + 8u];
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        device const uint *wc0_u =
            reinterpret_cast<device const uint *>(
                down_w + (ulong(tile_n) * GROUPS + ulong(g)) * 512ul +
                ulong(fm) * 32ul) +
            ulong(q) * 2ul;
        {
          const bfloat4 a00 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp0 + 0u) : bfloat4(0.0bf);
          const bfloat4 a01 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp0 + 16u) : bfloat4(0.0bf);
          const bfloat4 a10 = has_r1 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp1 + 0u) : bfloat4(0.0bf);
          const bfloat4 a11 = has_r1 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp1 + 16u) : bfloat4(0.0bf);
          const uint u0_x = wc0_u[0ul];
          const uint u1_x = wc0_u[64ul];
          const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(
              u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), lut2);
          const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(
              u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), lut2);
          const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(
              u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), lut2);
          const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(
              u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), lut2);
          affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
          affine_nax_mma_bm8_bf16<true>(D1, a10, a11, b0_lo, b0_hi, b1_lo, b1_hi);
        }
        simdgroup_barrier(mem_flags::mem_none);
        {
          const bfloat4 a02 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp0 + 32u) : bfloat4(0.0bf);
          const bfloat4 a03 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp0 + 48u) : bfloat4(0.0bf);
          const bfloat4 a12 = has_r1 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp1 + 32u) : bfloat4(0.0bf);
          const bfloat4 a13 = has_r1 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp1 + 48u) : bfloat4(0.0bf);
          const uint u0_y = wc0_u[1ul];
          const uint u1_y = wc0_u[65ul];
          const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(
              u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), lut2);
          const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(
              u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), lut2);
          const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(
              u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), lut2);
          const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(
              u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), lut2);
          affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
          affine_nax_mma_bm8_bf16<true>(D1, a12, a13, b2_lo, b2_hi, b3_lo, b3_hi);
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          smem.p1.parts[((sgi - 1u) * 4u + i) * 32u + lane] = D0[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi == 0u && has_r0) {
        for (uint s = 1u; s < 8u; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 4u; ++i) {
            D0[i] += smem.p1.parts[((s - 1u) * 4u + i) * 32u + lane];
          }
        }
        const ulong dp_off =
            (ulong(k_split) * 16ul + fm) * R + tile_n * 16u + fn;
        down_partials[dp_off + 0ul] = D0.x;
        down_partials[dp_off + 1ul] = D0.y;
        down_partials[dp_off + 2ul] = D0.z;
        down_partials[dp_off + 3ul] = D0.w;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          smem.p1.parts[((sgi - 1u) * 4u + i) * 32u + lane] = D1[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi == 0u && has_r1) {
        for (uint s = 1u; s < 8u; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 4u; ++i) {
            D1[i] += smem.p1.parts[((s - 1u) * 4u + i) * 32u + lane];
          }
        }
        const ulong dp_off =
            (ulong(k_split) * 16ul + fm + 8ul) * R + tile_n * 16u + fn;
        down_partials[dp_off + 0ul] = D1.x;
        down_partials[dp_off + 1ul] = D1.y;
        down_partials[dp_off + 2ul] = D1.z;
        down_partials[dp_off + 3ul] = D1.w;
      }
      if (blk + num_tgs < 80u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Phase 1b-B: 80-way parallel Q8 inject_w [4, 10240] (reuse smem.p1.parts safely)
  if (p.inject != 0u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool inj_nax_v2 = (p.flags & 2u) != 0u;
    device const uint *inj_sb = reinterpret_cast<device const uint *>(inject_s);
    const uint dr = lane >> 2u;
    const uint k_l = lane & 3u;
    for (uint blk = tg; blk < 80u; blk += num_tgs) {
      const uint inj_row = blk / 20u;
      const uint k_sp = blk - inj_row * 20u;
      const uint g = k_sp * 8u + sgi;
      const ulong g_off = ulong(g) * 64ul;

      half4 iw_h4 = half4(0.0h);
      float sci = 0.0f;
      float bii = 0.0f;
      if (lane < 16u) {
        uint iw_u;
        if (inj_nax_v2) {
          device const uchar *ci = inject_w + ulong(g) * 1024ul;
          iw_u = reinterpret_cast<device const uint *>(
              ci + ulong(inj_row) * 64ul)[k_l * 4u + dr];
          const uint sbi = inj_sb[ulong(g) * 16ul + inj_row];
          sci = as_type<float>((sbi & 0xFFFFu) << 16u);
          bii = as_type<float>(sbi & 0xFFFF0000u);
        } else {
          const ulong si_idx = ulong(inj_row) * GROUPS + ulong(g);
          sci = float(inject_s[si_idx]);
          bii = float(inject_b[si_idx]);
          device const uint *wu = reinterpret_cast<device const uint *>(
              inject_w + ulong(inj_row) * K + g_off);
          iw_u = wu[lane];
        }
        iw_h4 = hc_nax_unpack_q8_h4(iw_u);
      }

      for (uint r = 0u; r < rows; ++r) {
        float ir = 0.0f;
        if (lane < 16u) {
          const float4 xf = float4(
              reinterpret_cast<device coherent(device) const bfloat4 *>(
                  hc_normed + ulong(r) * K + g_off)[lane]);
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const float dt =
              dot(float4(float(iw_h4.x), float(iw_h4.y), float(iw_h4.z),
                         float(iw_h4.w)),
                  xf);
          ir = fma(sci, dt, bii * lsum);
        }
        const float iv = simd_sum(ir);
        if (lane == 0u) {
          smem.p1.parts[r * 8u + sgi] = iv;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi == 0u && lane < rows) {
        const uint r = lane;
        const float sum_v =
            ((smem.p1.parts[r * 8u + 0u] + smem.p1.parts[r * 8u + 1u]) +
             (smem.p1.parts[r * 8u + 2u] + smem.p1.parts[r * 8u + 3u])) +
            ((smem.p1.parts[r * 8u + 4u] + smem.p1.parts[r * 8u + 5u]) +
             (smem.p1.parts[r * 8u + 6u] + smem.p1.parts[r * 8u + 7u]));
        inj_partials[ulong(blk) * 16ul + r] = sum_v;
      }
      if (blk + num_tgs < 80u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  hc_nax_grid_barrier<false>(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  // Phase 2-A: Finalize inject + sum 4 K-splits of down_partials -> SiLU + FWHT-64 in smem.p2.act_bf
  if (p.inject != 0u && sgi == 0u) {
    for (uint inj_row = tg; inj_row < HC; inj_row += num_tgs) {
      for (uint r = 0u; r < rows; ++r) {
        const float part =
            (lane < 20u) ? inj_partials[ulong(inj_row * 20u + lane) * 16ul + r] : 0.0f;
        const float iv = simd_sum(part);
        if (lane == 0u) {
          float v = float(bfloat(iv));
          v = float(bfloat(v * 0.25f));
          inj_buf[p.inj_out_off + ulong(r) * HC + inj_row] =
              bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
        }
      }
    }
  }
  {
    const uint total_g = rows * GROUPS_R;
    for (uint rg = sgi; rg < total_g; rg += 8u) {
      const uint r_st = rg / GROUPS_R;
      const uint g_st = rg - r_st * GROUPS_R;
      const uint col0 = g_st * 64u + lane * 2u;
      const ulong b0 = ulong(r_st) * R + col0;
      const ulong b1 = b0 + 16ul * R;
      const ulong b2 = b0 + 32ul * R;
      const ulong b3 = b0 + 48ul * R;
      const float s0 = (down_partials[b0 + 0ul] + down_partials[b1 + 0ul]) +
                       (down_partials[b2 + 0ul] + down_partials[b3 + 0ul]);
      const float s1 = (down_partials[b0 + 1ul] + down_partials[b1 + 1ul]) +
                       (down_partials[b2 + 1ul] + down_partials[b3 + 1ul]);
      float v0 = float(bfloat(s0));
      v0 = float(bfloat(v0 * 0.25f));
      const bfloat ao0 = bfloat(v0 / (1.0f + metal::exp(-v0)));
      float v1 = float(bfloat(s1));
      v1 = float(bfloat(v1 * 0.25f));
      const bfloat ao1 = bfloat(v1 / (1.0f + metal::exp(-v1)));
      if (tg == 0u) {
        const uint pk =
            uint(as_type<ushort>(ao0)) | (uint(as_type<ushort>(ao1)) << 16u);
        atomic_store_explicit(&act_u32[ulong(r_st) * 160ul + g_st * 32u + lane],
                              pk, memory_order_relaxed);
      }
      float f0 = float(ao0);
      float f1 = float(ao1);
      omlx_m5_fwht64_sg32(f0, f1, lane);
      smem.p2.act_bf[r_st][col0 + 0u] = bfloat(f0);
      smem.p2.act_bf[r_st][col0 + 1u] = bfloat(f1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 2-B: Apple10 NAX BM=16 up_w [10240, 320] + sigmoid*hc_normed + 4-stream mix
  {
    device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);
    const uint st = sgi >> 1u; // 0..3
    const uint ht = sgi & 1u;  // 0..1 (16 cols each = 32 cols/blk)
    const uint act_row0 = has_r0 ? fm : 0u;
    const uint act_row1 = has_r1 ? (fm + 8u) : 0u;

    for (uint u_blk = tg; u_blk < 80u; u_blk += num_tgs) {
      const uint tile_n = st * 160u + u_blk * 2u + ht;
      float4 D0(0.0f);
      float4 D1(0.0f);

      for (uint g = 0u; g < GROUPS_R; ++g) {
        threadgroup const bfloat *ap0 = &smem.p2.act_bf[act_row0][g * 64u + fn];
        threadgroup const bfloat *ap1 = &smem.p2.act_bf[act_row1][g * 64u + fn];

        const uint ms0 = up_sb[ulong(g) * K + tile_n * 16u + fm];
        const uint ms1 = up_sb[ulong(g) * K + tile_n * 16u + fm + 8u];
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        device const uint *wc0_u =
            reinterpret_cast<device const uint *>(
                up_w + (ulong(tile_n) * GROUPS_R + ulong(g)) * 512ul +
                ulong(fm) * 32ul) +
            ulong(q) * 2ul;
        {
          const bfloat4 a00 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 0u) : bfloat4(0.0bf);
          const bfloat4 a01 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 16u) : bfloat4(0.0bf);
          const bfloat4 a10 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 0u) : bfloat4(0.0bf);
          const bfloat4 a11 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 16u) : bfloat4(0.0bf);
          const uint u0_x = wc0_u[0ul];
          const uint u1_x = wc0_u[64ul];
          const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(
              u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), lut2);
          const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(
              u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), lut2);
          const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(
              u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), lut2);
          const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(
              u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), lut2);
          affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
          affine_nax_mma_bm8_bf16<true>(D1, a10, a11, b0_lo, b0_hi, b1_lo, b1_hi);
        }
        simdgroup_barrier(mem_flags::mem_none);
        {
          const bfloat4 a02 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 32u) : bfloat4(0.0bf);
          const bfloat4 a03 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 48u) : bfloat4(0.0bf);
          const bfloat4 a12 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 32u) : bfloat4(0.0bf);
          const bfloat4 a13 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 48u) : bfloat4(0.0bf);
          const uint u0_y = wc0_u[1ul];
          const uint u1_y = wc0_u[65ul];
          const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(
              u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), lut2);
          const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(
              u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), lut2);
          const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(
              u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), lut2);
          const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(
              u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), lut2);
          affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
          affine_nax_mma_bm8_bf16<true>(D1, a12, a13, b2_lo, b2_hi, b3_lo, b3_hi);
        }
      }

      if (has_r0) {
        const uint local_h = ht * 16u + fn;
        const uint out_row = st * H + u_blk * 32u + local_h;
        const bfloat4 yv = *reinterpret_cast<device coherent(device) const bfloat4 *>(
            hc_normed + ulong(fm) * K + out_row);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          const float u = float(bfloat(D0[j]));
          const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
          smem.p2.mix_sh[fm][st][local_h + j] = bfloat(float(g_val) * float(yv[j]));
        }
      }
      if (has_r1) {
        const uint local_h = ht * 16u + fn;
        const uint out_row = st * H + u_blk * 32u + local_h;
        const bfloat4 yv = *reinterpret_cast<device coherent(device) const bfloat4 *>(
            hc_normed + ulong(fm + 8u) * K + out_row);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          const float u = float(bfloat(D1[j]));
          const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
          smem.p2.mix_sh[fm + 8u][st][local_h + j] = bfloat(float(g_val) * float(yv[j]));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint r = sgi; r < rows; r += 8u) {
        const float mix_v =
            ((float(smem.p2.mix_sh[r][0][lane]) +
              float(smem.p2.mix_sh[r][1][lane])) +
             float(smem.p2.mix_sh[r][2][lane])) +
            float(smem.p2.mix_sh[r][3][lane]);
        mixed[ulong(r) * H + u_blk * 32u + lane] = bfloat(mix_v * 0.25f);
        if constexpr (MeanTap) {
          if ((p.flags & 0x8000u) != 0u) {
            const uint tap_count = (p.flags >> 16u) & 0xFFu;
            const uint tap_idx = (p.flags >> 24u) & 0xFFu;
            const uint col = u_blk * 32u + lane;
            const ulong row_base = ulong(r) * ulong(K) + ulong(col);
            float mean_v;
            {
#pragma clang fp contract(off)
              const float s0 = deferred ? float(hc_dst_coh[row_base + 0ul * ulong(H)])
                                        : float(hc_src[row_base + 0ul * ulong(H)]);
              const float s1 = deferred ? float(hc_dst_coh[row_base + 1ul * ulong(H)])
                                        : float(hc_src[row_base + 1ul * ulong(H)]);
              const float s2 = deferred ? float(hc_dst_coh[row_base + 2ul * ulong(H)])
                                        : float(hc_src[row_base + 2ul * ulong(H)]);
              const float s3 = deferred ? float(hc_dst_coh[row_base + 3ul * ulong(H)])
                                        : float(hc_src[row_base + 3ul * ulong(H)]);
              mean_v = (((s0 + s1) + s2) + s3) * 0.25f;
            }
            tap_features[(ulong(r) * ulong(tap_count) + ulong(tap_idx)) * ulong(H) +
                         ulong(col)] = bfloat(mean_v);
          }
        }
      }
      if (u_blk + num_tgs < 80u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_fwht_nax_bm16_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    constant HcNaxAllParams &p [[buffer(19)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm16Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_mivfp4_fwht_bm16_t256_impl<false>(
      hc_src, delta, nw, hc_dst, nullptr, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, nullptr, p, smem, lut2, group, lane, sgi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_fwht_mean_tap_nax_bm16_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device coherent(device) bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    device bfloat *tap_features [[buffer(19)]],
    constant HcNaxAllParams &p [[buffer(20)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm16Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_mivfp4_fwht_bm16_t256_impl<true>(
      hc_src, delta, nw, nullptr, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, tap_features, p, smem, lut2, group, lane, sgi);
}

// ============================================================================
// [MODEL:Qwen4-35B-A3B] Stage 9 (WI9.3a-HC): Apple10 NAX BM=8 1-Dispatch HC Mega-Kernel
// H=2048, HC=4, K=8192, R=256, T=2..8; supports pure MIVFP4e+FWHT64 & mixed MIVFP4e/Q8_v2
// ============================================================================

union HcNaxBm8H2048Smem {
  struct {
    float p1a_ss[8];
    float parts[7u * 4u * 32u];
  } p1;
  struct {
    bfloat act_bf[8][256];
    bfloat mix_sh[8][4][32];
  } p2;
};

template <bool UpQ8, bool EmitTap, bool MultiChunk = false>
inline __attribute__((always_inline)) void hc_nax_all_h2048_r256_bm8_t256_impl(
    device const bfloat *hc_src,
    device const bfloat *delta,
    device const bfloat *nw,
    device bfloat *hc_dst,
    device const uchar *down_w,
    device const bfloat *down_s,
    device const uchar *inject_w,
    device const bfloat *inject_s,
    device const bfloat *inject_b,
    device const uchar *up_w,
    device const bfloat *up_s,
    device atomic_uint *act_u32,
    device bfloat *inj_buf,
    device bfloat *mixed,
    device atomic_uint *sync_buf,
    device coherent(device) bfloat *hc_normed,
    device coherent(device) bfloat *hc_fwht,
    device bfloat *tap_features,
    constant HcNaxAllParams &p,
    threadgroup HcNaxBm8H2048Smem &smem,
    threadgroup half2 *lut2,
    uint3 group,
    uint lane,
    uint sgi) {
  if (!affine_has_apple10_nax_layout()) {
    return;
  }
  constexpr uint H = 2048u, HC = 4u, K = 8192u, R = 256u;
  constexpr uint GROUPS = K / 64u;   // 128
  constexpr uint GROUPS_R = R / 64u; // 4
  constexpr uint kMaxRows = MultiChunk ? 32u : 8u;
  constexpr ulong kPartRowStride = MultiChunk ? 32ul : 8ul;
  constexpr ulong kDownPartOff = MultiChunk ? 524288ul : 131072ul;
  constexpr ulong kInjPartOff = MultiChunk ? 655360ul : 163840ul;

  const uint tg = group.y;
  const uint num_tgs = p.num_tgs;
  const uint rows = p.rows;
  if (rows == 0u || rows > kMaxRows || num_tgs == 0u || tg >= num_tgs) {
    return;
  }

  const uint tid = sgi * 32u + lane;
  const bool deferred = (p.deferred != 0u);
  affine_mivfp4_init_lut2<1u, 256u>(lut2, tid);

  // Phase 1a: Optional deferred add (hc_dst), RMSNorm (hc_normed), FWHT-64 (hc_fwht)
  const uint total_sr = rows * HC;
  for (uint sr = tg; sr < total_sr; sr += num_tgs) {
    const uint r = sr >> 2u;
    const uint st = sr & 3u;
    const ulong st_off = ulong(r) * K + ulong(st) * H;
    const ulong nw_off = ulong(st) * H;
    device const bfloat2 *src2 = reinterpret_cast<device const bfloat2 *>(hc_src + st_off);
    device const bfloat2 *del2 = reinterpret_cast<device const bfloat2 *>(delta + ulong(r) * H);
    device const bfloat2 *nw2 = reinterpret_cast<device const bfloat2 *>(nw + nw_off);
    device bfloat2 *dst2 = reinterpret_cast<device bfloat2 *>(hc_dst + st_off);
    device coherent(device) bfloat2 *norm2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_normed + st_off);
    device coherent(device) bfloat2 *fwht2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_fwht + st_off);
    const float gate =
        deferred ? float(inj_buf[p.inj_in_off + ulong(r) * HC + st]) : 0.0f;

    const uint i0 = 0u * 256u + tid;
    const uint i1 = 1u * 256u + tid;
    const uint i2 = 2u * 256u + tid;
    const uint i3 = 3u * 256u + tid;
    float ss = 0.0f;
    const bfloat2 mv0 = hc_nax_p1a_load_add(src2, del2, dst2, i0, deferred, gate, ss);
    const bfloat2 mv1 = hc_nax_p1a_load_add(src2, del2, dst2, i1, deferred, gate, ss);
    const bfloat2 mv2 = hc_nax_p1a_load_add(src2, del2, dst2, i2, deferred, gate, ss);
    const bfloat2 mv3 = hc_nax_p1a_load_add(src2, del2, dst2, i3, deferred, gate, ss);
    const float ss_sg = simd_sum(ss);
    if (lane == 0u) {
      smem.p1.p1a_ss[sgi] = ss_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s_sum0 =
        (smem.p1.p1a_ss[0] + smem.p1.p1a_ss[1]) +
        (smem.p1.p1a_ss[2] + smem.p1.p1a_ss[3]);
    const float s_sum1 =
        (smem.p1.p1a_ss[4] + smem.p1.p1a_ss[5]) +
        (smem.p1.p1a_ss[6] + smem.p1.p1a_ss[7]);
    const float inv = precise::rsqrt((s_sum0 + s_sum1) / float(H) + p.eps);

    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i0, lane, mv0, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i1, lane, mv1, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i2, lane, mv2, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i3, lane, mv3, inv);
    if (sr + num_tgs < total_sr) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  hc_nax_grid_barrier<true>(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  device coherent(device) float *down_partials =
      reinterpret_cast<device coherent(device) float *>(
          reinterpret_cast<device coherent(device) uchar *>(hc_fwht) + kDownPartOff);
  device coherent(device) float *inj_partials =
      reinterpret_cast<device coherent(device) float *>(
          reinterpret_cast<device coherent(device) uchar *>(hc_fwht) + kInjPartOff);

  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u); // 0..7
  const uint q = (qid & 2u) | (lane & 1u);           // 0..3
  const uint fn = q * 4u;                            // 0, 4, 8, 12

  // Phase 1b-A: Apple10 NAX BM=8 down_w [256, 8192] (16 tiles x 4 K-splits = 64 blks)
  {
    device const uint *down_sb = reinterpret_cast<device const uint *>(down_s);
    for (uint blk = tg; blk < 64u; blk += num_tgs) {
      const uint tile_n = blk >> 2u;
      const uint k_split = blk & 3u;
      const uint g0 = k_split * 32u + sgi * 4u;
      const uint g1 = g0 + 4u;
      for (uint rb = 0u; rb < rows; rb += 8u) {
        const uint c_rows = min(8u, rows - rb);
        const bool has_r0 = (fm < c_rows);
        const uint row_idx = rb + fm;
        float4 D0(0.0f);

        for (uint g = g0; g < g1; ++g) {
          device coherent(device) const bfloat *xp =
              hc_fwht + ulong(row_idx) * K + ulong(g) * 64ul + fn;
          const bfloat4 a00 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp + 0u) : bfloat4(0.0bf);
          const bfloat4 a01 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp + 16u) : bfloat4(0.0bf);
          const bfloat4 a02 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp + 32u) : bfloat4(0.0bf);
          const bfloat4 a03 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp + 48u) : bfloat4(0.0bf);

          const uint ms0 = down_sb[ulong(g) * R + tile_n * 16u + fm];
          const uint ms1 = down_sb[ulong(g) * R + tile_n * 16u + fm + 8u];
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          device const uint *wc0_u =
              reinterpret_cast<device const uint *>(
                  down_w + (ulong(tile_n) * GROUPS + ulong(g)) * 512ul +
                  ulong(fm) * 32ul) +
              ulong(q) * 2ul;
          {
            const uint u0_x = wc0_u[0ul];
            const uint u1_x = wc0_u[64ul];
            const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(
                u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), lut2);
            const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(
                u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), lut2);
            const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(
                u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), lut2);
            const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(
                u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), lut2);
            affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
          }
          simdgroup_barrier(mem_flags::mem_none);
          {
            const uint u0_y = wc0_u[1ul];
            const uint u1_y = wc0_u[65ul];
            const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(
                u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), lut2);
            const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(
                u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), lut2);
            const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(
                u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), lut2);
            const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(
                u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), lut2);
            affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi > 0u) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 4u; ++i) {
            smem.p1.parts[((sgi - 1u) * 4u + i) * 32u + lane] = D0[i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u && has_r0) {
          for (uint s = 1u; s < 8u; ++s) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
              D0[i] += smem.p1.parts[((s - 1u) * 4u + i) * 32u + lane];
            }
          }
          const ulong dp_off =
              (ulong(k_split) * kPartRowStride + ulong(row_idx)) * R +
              tile_n * 16u + fn;
          down_partials[dp_off + 0ul] = D0.x;
          down_partials[dp_off + 1ul] = D0.y;
          down_partials[dp_off + 2ul] = D0.z;
          down_partials[dp_off + 3ul] = D0.w;
        }
        if ((MultiChunk && rb + 8u < rows) || (blk + num_tgs < 64u)) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  }

  // Phase 1b-B: 64-way parallel Q8 inject_w [4, 8192] (4 rows x 16 K-splits = 64 blks)
  if (p.inject != 0u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool inj_nax_v2 = (p.flags & 2u) != 0u;
    device const uint *inj_sb = reinterpret_cast<device const uint *>(inject_s);
    const uint dr = lane >> 2u;
    const uint k_l = lane & 3u;
    for (uint blk = tg; blk < 64u; blk += num_tgs) {
      const uint inj_row = blk >> 4u;
      const uint k_sp = blk & 15u;
      const uint g = k_sp * 8u + sgi;
      const ulong g_off = ulong(g) * 64ul;

      half4 iw_h4 = half4(0.0h);
      float sci = 0.0f;
      float bii = 0.0f;
      if (lane < 16u) {
        uint iw_u;
        if (inj_nax_v2) {
          device const uchar *ci = inject_w + ulong(g) * 1024ul;
          iw_u = reinterpret_cast<device const uint *>(
              ci + ulong(inj_row) * 64ul)[k_l * 4u + dr];
          const uint sbi = inj_sb[ulong(g) * 16ul + inj_row];
          sci = as_type<float>((sbi & 0xFFFFu) << 16u);
          bii = as_type<float>(sbi & 0xFFFF0000u);
        } else {
          const ulong si_idx = ulong(inj_row) * GROUPS + ulong(g);
          sci = float(inject_s[si_idx]);
          bii = float(inject_b[si_idx]);
          device const uint *wu = reinterpret_cast<device const uint *>(
              inject_w + ulong(inj_row) * K + g_off);
          iw_u = wu[lane];
        }
        iw_h4 = hc_nax_unpack_q8_h4(iw_u);
      }

      for (uint r = 0u; r < rows; ++r) {
        float ir = 0.0f;
        if (lane < 16u) {
          const float4 xf = float4(
              reinterpret_cast<device coherent(device) const bfloat4 *>(
                  hc_normed + ulong(r) * K + g_off)[lane]);
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const float dt =
              dot(float4(float(iw_h4.x), float(iw_h4.y), float(iw_h4.z),
                         float(iw_h4.w)),
                  xf);
          ir = fma(sci, dt, bii * lsum);
        }
        const float iv = simd_sum(ir);
        if (lane == 0u) {
          smem.p1.parts[r * 8u + sgi] = iv;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi == 0u && lane < rows) {
        const uint r = lane;
        const float sum_v =
            ((smem.p1.parts[r * 8u + 0u] + smem.p1.parts[r * 8u + 1u]) +
             (smem.p1.parts[r * 8u + 2u] + smem.p1.parts[r * 8u + 3u])) +
            ((smem.p1.parts[r * 8u + 4u] + smem.p1.parts[r * 8u + 5u]) +
             (smem.p1.parts[r * 8u + 6u] + smem.p1.parts[r * 8u + 7u]));
        inj_partials[ulong(blk) * kPartRowStride + r] = sum_v;
      }
      if (blk + num_tgs < 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  hc_nax_grid_barrier<false>(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  // Phase 2-A: Finalize inject + sum 4 K-splits of down_partials -> SiLU (+ FWHT-64 when !UpQ8)
  if (p.inject != 0u && sgi == 0u) {
    for (uint inj_row = tg; inj_row < HC; inj_row += num_tgs) {
      for (uint r = 0u; r < rows; ++r) {
        const float part =
            (lane < 16u) ? inj_partials[ulong(inj_row * 16u + lane) * kPartRowStride + r] : 0.0f;
        const float iv = simd_sum(part);
        if (lane == 0u) {
          float v = float(bfloat(iv));
          v = float(bfloat(v * 0.25f));
          inj_buf[p.inj_out_off + ulong(r) * HC + inj_row] =
              bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
        }
      }
    }
  }
  {
    device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);
    const uint st = sgi >> 1u; // 0..3
    const uint ht = sgi & 1u;  // 0..1 (16 cols each = 32 cols/blk)
    for (uint rb = 0u; rb < rows; rb += 8u) {
      const uint c_rows = min(8u, rows - rb);
      const bool has_r0 = (fm < c_rows);
      {
        const uint total_g = c_rows * GROUPS_R;
        for (uint rg = sgi; rg < total_g; rg += 8u) {
          const uint r_st = rg >> 2u;
          const uint g_st = rg & 3u;
          const uint col0 = g_st * 64u + lane * 2u;
          const ulong b0 = ulong(rb + r_st) * R + col0;
          const ulong b1 = b0 + kPartRowStride * R;
          const ulong b2 = b0 + (2ul * kPartRowStride) * R;
          const ulong b3 = b0 + (3ul * kPartRowStride) * R;
          const float s0 = (down_partials[b0 + 0ul] + down_partials[b1 + 0ul]) +
                           (down_partials[b2 + 0ul] + down_partials[b3 + 0ul]);
          const float s1 = (down_partials[b0 + 1ul] + down_partials[b1 + 1ul]) +
                           (down_partials[b2 + 1ul] + down_partials[b3 + 1ul]);
          float v0 = float(bfloat(s0));
          v0 = float(bfloat(v0 * 0.25f));
          const bfloat ao0 = bfloat(v0 / (1.0f + metal::exp(-v0)));
          float v1 = float(bfloat(s1));
          v1 = float(bfloat(v1 * 0.25f));
          const bfloat ao1 = bfloat(v1 / (1.0f + metal::exp(-v1)));
          if (tg == 0u) {
            const uint pk =
                uint(as_type<ushort>(ao0)) | (uint(as_type<ushort>(ao1)) << 16u);
            atomic_store_explicit(
                &act_u32[ulong(rb + r_st) * 128ul + g_st * 32u + lane], pk,
                memory_order_relaxed);
          }
          if constexpr (!UpQ8) {
            float f0 = float(ao0);
            float f1 = float(ao1);
            omlx_m5_fwht64_sg32(f0, f1, lane);
            smem.p2.act_bf[r_st][col0 + 0u] = bfloat(f0);
            smem.p2.act_bf[r_st][col0 + 1u] = bfloat(f1);
          } else {
            smem.p2.act_bf[r_st][col0 + 0u] = ao0;
            smem.p2.act_bf[r_st][col0 + 1u] = ao1;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      // Phase 2-B: Apple10 NAX BM=8 up_w [8192, 256] + sigmoid*hc_normed + 4-stream mix
      {
        const uint act_row = has_r0 ? fm : 0u;
        for (uint u_blk = tg; u_blk < 64u; u_blk += num_tgs) {
          const uint tile_n = st * 128u + u_blk * 2u + ht;
          float4 D0(0.0f);

          for (uint g = 0u; g < GROUPS_R; ++g) {
            threadgroup const bfloat *ap = &smem.p2.act_bf[act_row][g * 64u + fn];
            const bfloat4 a00 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 0u) : bfloat4(0.0bf);
            const bfloat4 a01 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 16u) : bfloat4(0.0bf);
            const bfloat4 a02 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 32u) : bfloat4(0.0bf);
            const bfloat4 a03 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 48u) : bfloat4(0.0bf);

            if constexpr (!UpQ8) {
              const uint ms0 = up_sb[ulong(g) * K + tile_n * 16u + fm];
              const uint ms1 = up_sb[ulong(g) * K + tile_n * 16u + fm + 8u];
              const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
              const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
              device const uint *wc0_u =
                  reinterpret_cast<device const uint *>(
                      up_w + (ulong(tile_n) * GROUPS_R + ulong(g)) * 512ul +
                      ulong(fm) * 32ul) +
                  ulong(q) * 2ul;
              {
                const uint u0_x = wc0_u[0ul];
                const uint u1_x = wc0_u[64ul];
                const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(
                    u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), lut2);
                const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(
                    u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), lut2);
                const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(
                    u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), lut2);
                const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(
                    u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), lut2);
                affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
              }
              simdgroup_barrier(mem_flags::mem_none);
              {
                const uint u0_y = wc0_u[1ul];
                const uint u1_y = wc0_u[65ul];
                const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(
                    u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), lut2);
                const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(
                    u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), lut2);
                const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(
                    u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), lut2);
                const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(
                    u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), lut2);
                affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
              }
            } else {
              const float4 sx =
                  float4(a00) + float4(a01) + float4(a02) + float4(a03);
              float xsum_r = (sx.x + sx.y) + (sx.z + sx.w);
              xsum_r += simd_shuffle_xor(xsum_r, ushort(1u));
              xsum_r += simd_shuffle_xor(xsum_r, ushort(8u));

              device const uint2 *wc0_u2 =
                  reinterpret_cast<device const uint2 *>(
                      up_w + (ulong(tile_n) * GROUPS_R + ulong(g)) * 1024ul +
                      ulong(fm) * 64ul) +
                  ulong(q) * 2ul;
              float4 P(0.0f);
              {
                const uint2 u0_lo = wc0_u2[0ul];
                const uint2 u1_lo = wc0_u2[64ul];
                affine_nax_mma_bm8_bf16<false>(
                    P, a00, a01,
                    affine_zram_q8_unpack4(u0_lo.x),
                    affine_zram_q8_unpack4(u1_lo.x),
                    affine_zram_q8_unpack4(u0_lo.y),
                    affine_zram_q8_unpack4(u1_lo.y));
              }
              {
                const uint2 u0_hi = wc0_u2[1ul];
                const uint2 u1_hi = wc0_u2[65ul];
                affine_nax_mma_bm8_bf16<true>(
                    P, a02, a03,
                    affine_zram_q8_unpack4(u0_hi.x),
                    affine_zram_q8_unpack4(u1_hi.x),
                    affine_zram_q8_unpack4(u0_hi.y),
                    affine_zram_q8_unpack4(u1_hi.y));
              }
              const uint4 sb4 = *reinterpret_cast<device const uint4 *>(
                  up_sb + ulong(g) * K + ulong(tile_n) * 16u + fn);
              #pragma clang loop unroll(full)
              for (uint j = 0u; j < 4u; ++j) {
                const vec<bfloat, 2> sb_p = as_type<vec<bfloat, 2>>(sb4[j]);
                D0[j] = fma(float(sb_p[0]), P[j], fma(float(sb_p[1]), xsum_r, D0[j]));
              }
            }
          }

          if (has_r0) {
            const uint local_h = ht * 16u + fn;
            const uint out_row = st * H + u_blk * 32u + local_h;
            const bfloat4 yv = *reinterpret_cast<device coherent(device) const bfloat4 *>(
                hc_normed + ulong(rb + fm) * K + out_row);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
              const float u = float(bfloat(D0[j]));
              const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
              smem.p2.mix_sh[fm][st][local_h + j] = bfloat(float(g_val) * float(yv[j]));
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          if (sgi < c_rows) {
            const float mix_v =
                ((float(smem.p2.mix_sh[sgi][0][lane]) +
                  float(smem.p2.mix_sh[sgi][1][lane])) +
                 float(smem.p2.mix_sh[sgi][2][lane])) +
                float(smem.p2.mix_sh[sgi][3][lane]);
            const uint col = u_blk * 32u + lane;
            const bfloat out_bf = bfloat(mix_v * 0.25f);
            mixed[ulong(rb + sgi) * H + col] = out_bf;
            if constexpr (EmitTap) {
              if ((p.flags & 0x8000u) != 0u) {
                const uint num_taps = (p.flags >> 16u) & 0xFFu;
                const uint tap_idx = p.flags >> 24u;
                tap_features[(ulong(rb + sgi) * ulong(num_taps) + ulong(tap_idx)) * ulong(H) +
                             ulong(col)] = out_bf;
              }
            }
          }
          if ((u_blk + num_tgs < 64u) || (MultiChunk && rb + 8u < rows)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_fwht_h2048_r256_nax_bm8_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    constant HcNaxAllParams &p [[buffer(19)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm8H2048Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_h2048_r256_bm8_t256_impl<false, false>(
      hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, nullptr, p, smem, lut2, group, lane, sgi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_fwht_tap_h2048_r256_nax_bm8_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    device bfloat *tap_features [[buffer(19)]],
    constant HcNaxAllParams &p [[buffer(20)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm8H2048Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_h2048_r256_bm8_t256_impl<false, true>(
      hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, tap_features, p, smem, lut2, group, lane, sgi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_h2048_r256_nax_bm8_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    constant HcNaxAllParams &p [[buffer(19)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm8H2048Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_h2048_r256_bm8_t256_impl<true, false>(
      hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, nullptr, p, smem, lut2, group, lane, sgi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_tap_h2048_r256_nax_bm8_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    device bfloat *tap_features [[buffer(19)]],
    constant HcNaxAllParams &p [[buffer(20)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm8H2048Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_h2048_r256_bm8_t256_impl<true, true>(
      hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, tap_features, p, smem, lut2, group, lane, sgi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_fwht_h2048_r256_nax_bm32_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    constant HcNaxAllParams &p [[buffer(19)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm8H2048Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_h2048_r256_bm8_t256_impl<false, false, true>(
      hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, nullptr, p, smem, lut2, group, lane, sgi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_fwht_tap_h2048_r256_nax_bm32_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    device bfloat *tap_features [[buffer(19)]],
    constant HcNaxAllParams &p [[buffer(20)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm8H2048Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_h2048_r256_bm8_t256_impl<false, true, true>(
      hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, tap_features, p, smem, lut2, group, lane, sgi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_h2048_r256_nax_bm32_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    constant HcNaxAllParams &p [[buffer(19)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm8H2048Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_h2048_r256_bm8_t256_impl<true, false, true>(
      hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, nullptr, p, smem, lut2, group, lane, sgi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_tap_h2048_r256_nax_bm32_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    device bfloat *tap_features [[buffer(19)]],
    constant HcNaxAllParams &p [[buffer(20)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm8H2048Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_h2048_r256_bm8_t256_impl<true, true, true>(
      hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, tap_features, p, smem, lut2, group, lane, sgi);
}

// ============================================================================
// [MODEL:Qwen4-35B-A3B] Stage 5.5 (Step 3.3 R3B): True BM=16 1-Dispatch HC
// Mega-Kernel (H=2048, HC=4, K=8192, R=256, T=9..16; 1x weight reads, 0 extra barriers).
// ============================================================================

union HcNaxBm16H2048Smem {
  struct {
    float p1a_ss[8];
    float parts[7u * 4u * 32u];
  } p1;
  struct {
    bfloat act_bf[16][256];
    bfloat mix_sh[16][4][32];
  } p2;
};

template <bool UpQ8, bool EmitTap>
inline __attribute__((always_inline)) void hc_nax_all_h2048_r256_bm16_t256_impl(
    device const bfloat *hc_src,
    device const bfloat *delta,
    device const bfloat *nw,
    device bfloat *hc_dst,
    device const uchar *down_w,
    device const bfloat *down_s,
    device const uchar *inject_w,
    device const bfloat *inject_s,
    device const bfloat *inject_b,
    device const uchar *up_w,
    device const bfloat *up_s,
    device atomic_uint *act_u32,
    device bfloat *inj_buf,
    device bfloat *mixed,
    device atomic_uint *sync_buf,
    device coherent(device) bfloat *hc_normed,
    device coherent(device) bfloat *hc_fwht,
    device bfloat *tap_features,
    constant HcNaxAllParams &p,
    threadgroup HcNaxBm16H2048Smem &smem,
    threadgroup half2 *lut2,
    uint3 group,
    uint lane,
    uint sgi) {
  if (!affine_has_apple10_nax_layout()) {
    return;
  }
  constexpr uint H = 2048u, HC = 4u, K = 8192u, R = 256u;
  constexpr uint GROUPS = K / 64u;   // 128
  constexpr uint GROUPS_R = R / 64u; // 4
  constexpr uint kMaxRows = 16u;
  constexpr ulong kPartRowStride = 16ul;
  constexpr ulong kDownPartOff = 262144ul;
  constexpr ulong kInjPartOff = 327680ul;

  const uint tg = group.y;
  const uint num_tgs = p.num_tgs;
  const uint rows = p.rows;
  if (rows == 0u || rows > kMaxRows || num_tgs == 0u || tg >= num_tgs) {
    return;
  }

  const uint tid = sgi * 32u + lane;
  const bool deferred = (p.deferred != 0u);
  affine_mivfp4_init_lut2<1u, 256u>(lut2, tid);

  // Phase 1a: Optional deferred add (hc_dst), RMSNorm (hc_normed), FWHT-64 (hc_fwht)
  const uint total_sr = rows * HC;
  for (uint sr = tg; sr < total_sr; sr += num_tgs) {
    const uint r = sr >> 2u;
    const uint st = sr & 3u;
    const ulong st_off = ulong(r) * K + ulong(st) * H;
    const ulong nw_off = ulong(st) * H;
    device const bfloat2 *src2 = reinterpret_cast<device const bfloat2 *>(hc_src + st_off);
    device const bfloat2 *del2 = reinterpret_cast<device const bfloat2 *>(delta + ulong(r) * H);
    device const bfloat2 *nw2 = reinterpret_cast<device const bfloat2 *>(nw + nw_off);
    device bfloat2 *dst2 = reinterpret_cast<device bfloat2 *>(hc_dst + st_off);
    device coherent(device) bfloat2 *norm2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_normed + st_off);
    device coherent(device) bfloat2 *fwht2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_fwht + st_off);
    const float gate =
        deferred ? float(inj_buf[p.inj_in_off + ulong(r) * HC + st]) : 0.0f;

    const uint i0 = 0u * 256u + tid;
    const uint i1 = 1u * 256u + tid;
    const uint i2 = 2u * 256u + tid;
    const uint i3 = 3u * 256u + tid;
    float ss = 0.0f;
    const bfloat2 mv0 = hc_nax_p1a_load_add(src2, del2, dst2, i0, deferred, gate, ss);
    const bfloat2 mv1 = hc_nax_p1a_load_add(src2, del2, dst2, i1, deferred, gate, ss);
    const bfloat2 mv2 = hc_nax_p1a_load_add(src2, del2, dst2, i2, deferred, gate, ss);
    const bfloat2 mv3 = hc_nax_p1a_load_add(src2, del2, dst2, i3, deferred, gate, ss);
    const float ss_sg = simd_sum(ss);
    if (lane == 0u) {
      smem.p1.p1a_ss[sgi] = ss_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s_sum0 =
        (smem.p1.p1a_ss[0] + smem.p1.p1a_ss[1]) +
        (smem.p1.p1a_ss[2] + smem.p1.p1a_ss[3]);
    const float s_sum1 =
        (smem.p1.p1a_ss[4] + smem.p1.p1a_ss[5]) +
        (smem.p1.p1a_ss[6] + smem.p1.p1a_ss[7]);
    const float inv = precise::rsqrt((s_sum0 + s_sum1) / float(H) + p.eps);

    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i0, lane, mv0, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i1, lane, mv1, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i2, lane, mv2, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i3, lane, mv3, inv);
    if (sr + num_tgs < total_sr) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  hc_nax_grid_barrier<true>(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  device coherent(device) float *down_partials =
      reinterpret_cast<device coherent(device) float *>(
          reinterpret_cast<device coherent(device) uchar *>(hc_fwht) + kDownPartOff);
  device coherent(device) float *inj_partials =
      reinterpret_cast<device coherent(device) float *>(
          reinterpret_cast<device coherent(device) uchar *>(hc_fwht) + kInjPartOff);

  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u); // 0..7
  const uint q = (qid & 2u) | (lane & 1u);           // 0..3
  const uint fn = q * 4u;                            // 0, 4, 8, 12
  const bool has_r0 = (fm < rows);
  const bool has_r1 = ((fm + 8u) < rows);

  // Phase 1b-A: Apple10 NAX BM=16 down_w [256, 8192] (1x weight load across rows 0..15)
  {
    device const uint *down_sb = reinterpret_cast<device const uint *>(down_s);
    for (uint blk = tg; blk < 64u; blk += num_tgs) {
      const uint tile_n = blk >> 2u;
      const uint k_split = blk & 3u;
      const uint g0 = k_split * 32u + sgi * 4u;
      const uint g1 = g0 + 4u;
      float4 D0(0.0f);
      float4 D1(0.0f);

      for (uint g = g0; g < g1; ++g) {
        const ulong g_off = ulong(g) * 64ul + fn;
        device coherent(device) const bfloat *xp0 =
            hc_fwht + ulong(fm) * K + g_off;
        device coherent(device) const bfloat *xp1 =
            hc_fwht + ulong(fm + 8u) * K + g_off;

        const uint ms0 = down_sb[ulong(g) * R + tile_n * 16u + fm];
        const uint ms1 = down_sb[ulong(g) * R + tile_n * 16u + fm + 8u];
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        device const uint *wc0_u =
            reinterpret_cast<device const uint *>(
                down_w + (ulong(tile_n) * GROUPS + ulong(g)) * 512ul +
                ulong(fm) * 32ul) +
            ulong(q) * 2ul;
        {
          const bfloat4 a00 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp0 + 0u) : bfloat4(0.0bf);
          const bfloat4 a01 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp0 + 16u) : bfloat4(0.0bf);
          const bfloat4 a10 = has_r1 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp1 + 0u) : bfloat4(0.0bf);
          const bfloat4 a11 = has_r1 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp1 + 16u) : bfloat4(0.0bf);
          const uint u0_x = wc0_u[0ul];
          const uint u1_x = wc0_u[64ul];
          const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(
              u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), lut2);
          const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(
              u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), lut2);
          const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(
              u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), lut2);
          const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(
              u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), lut2);
          affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
          affine_nax_mma_bm8_bf16<true>(D1, a10, a11, b0_lo, b0_hi, b1_lo, b1_hi);
        }
        simdgroup_barrier(mem_flags::mem_none);
        {
          const bfloat4 a02 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp0 + 32u) : bfloat4(0.0bf);
          const bfloat4 a03 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp0 + 48u) : bfloat4(0.0bf);
          const bfloat4 a12 = has_r1 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp1 + 32u) : bfloat4(0.0bf);
          const bfloat4 a13 = has_r1 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp1 + 48u) : bfloat4(0.0bf);
          const uint u0_y = wc0_u[1ul];
          const uint u1_y = wc0_u[65ul];
          const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(
              u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), lut2);
          const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(
              u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), lut2);
          const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(
              u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), lut2);
          const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(
              u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), lut2);
          affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
          affine_nax_mma_bm8_bf16<true>(D1, a12, a13, b2_lo, b2_hi, b3_lo, b3_hi);
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          smem.p1.parts[((sgi - 1u) * 4u + i) * 32u + lane] = D0[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi == 0u && has_r0) {
        for (uint s = 1u; s < 8u; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 4u; ++i) {
            D0[i] += smem.p1.parts[((s - 1u) * 4u + i) * 32u + lane];
          }
        }
        const ulong dp_off =
            (ulong(k_split) * kPartRowStride + ulong(fm)) * R + tile_n * 16u + fn;
        down_partials[dp_off + 0ul] = D0.x;
        down_partials[dp_off + 1ul] = D0.y;
        down_partials[dp_off + 2ul] = D0.z;
        down_partials[dp_off + 3ul] = D0.w;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          smem.p1.parts[((sgi - 1u) * 4u + i) * 32u + lane] = D1[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi == 0u && has_r1) {
        for (uint s = 1u; s < 8u; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 4u; ++i) {
            D1[i] += smem.p1.parts[((s - 1u) * 4u + i) * 32u + lane];
          }
        }
        const ulong dp_off =
            (ulong(k_split) * kPartRowStride + ulong(fm + 8u)) * R + tile_n * 16u + fn;
        down_partials[dp_off + 0ul] = D1.x;
        down_partials[dp_off + 1ul] = D1.y;
        down_partials[dp_off + 2ul] = D1.z;
        down_partials[dp_off + 3ul] = D1.w;
      }
      if (blk + num_tgs < 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Phase 1b-B: 64-way parallel Q8 inject_w [4, 8192] (4 rows x 16 K-splits = 64 blks)
  if (p.inject != 0u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool inj_nax_v2 = (p.flags & 2u) != 0u;
    device const uint *inj_sb = reinterpret_cast<device const uint *>(inject_s);
    const uint dr = lane >> 2u;
    const uint k_l = lane & 3u;
    for (uint blk = tg; blk < 64u; blk += num_tgs) {
      const uint inj_row = blk >> 4u;
      const uint k_sp = blk & 15u;
      const uint g = k_sp * 8u + sgi;
      const ulong g_off = ulong(g) * 64ul;

      half4 iw_h4 = half4(0.0h);
      float sci = 0.0f;
      float bii = 0.0f;
      if (lane < 16u) {
        uint iw_u;
        if (inj_nax_v2) {
          device const uchar *ci = inject_w + ulong(g) * 1024ul;
          iw_u = reinterpret_cast<device const uint *>(
              ci + ulong(inj_row) * 64ul)[k_l * 4u + dr];
          const uint sbi = inj_sb[ulong(g) * 16ul + inj_row];
          sci = as_type<float>((sbi & 0xFFFFu) << 16u);
          bii = as_type<float>(sbi & 0xFFFF0000u);
        } else {
          const ulong si_idx = ulong(inj_row) * GROUPS + ulong(g);
          sci = float(inject_s[si_idx]);
          bii = float(inject_b[si_idx]);
          device const uint *wu = reinterpret_cast<device const uint *>(
              inject_w + ulong(inj_row) * K + g_off);
          iw_u = wu[lane];
        }
        iw_h4 = hc_nax_unpack_q8_h4(iw_u);
      }

      for (uint r = 0u; r < rows; ++r) {
        float ir = 0.0f;
        if (lane < 16u) {
          const float4 xf = float4(
              reinterpret_cast<device coherent(device) const bfloat4 *>(
                  hc_normed + ulong(r) * K + g_off)[lane]);
          const float lsum = (xf.x + xf.y) + (xf.z + xf.w);
          const float dt =
              dot(float4(float(iw_h4.x), float(iw_h4.y), float(iw_h4.z),
                         float(iw_h4.w)),
                  xf);
          ir = fma(sci, dt, bii * lsum);
        }
        const float iv = simd_sum(ir);
        if (lane == 0u) {
          smem.p1.parts[r * 8u + sgi] = iv;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgi == 0u && lane < rows) {
        const uint r = lane;
        const float sum_v =
            ((smem.p1.parts[r * 8u + 0u] + smem.p1.parts[r * 8u + 1u]) +
             (smem.p1.parts[r * 8u + 2u] + smem.p1.parts[r * 8u + 3u])) +
            ((smem.p1.parts[r * 8u + 4u] + smem.p1.parts[r * 8u + 5u]) +
             (smem.p1.parts[r * 8u + 6u] + smem.p1.parts[r * 8u + 7u]));
        inj_partials[ulong(blk) * kPartRowStride + r] = sum_v;
      }
      if (blk + num_tgs < 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  hc_nax_grid_barrier<false>(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  // Phase 2-A: Finalize inject + sum 4 K-splits of down_partials -> SiLU (+ FWHT-64 when !UpQ8)
  if (p.inject != 0u && sgi == 0u) {
    for (uint inj_row = tg; inj_row < HC; inj_row += num_tgs) {
      for (uint r = 0u; r < rows; ++r) {
        const float part =
            (lane < 16u) ? inj_partials[ulong(inj_row * 16u + lane) * kPartRowStride + r] : 0.0f;
        const float iv = simd_sum(part);
        if (lane == 0u) {
          float v = float(bfloat(iv));
          v = float(bfloat(v * 0.25f));
          inj_buf[p.inj_out_off + ulong(r) * HC + inj_row] =
              bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
        }
      }
    }
  }
  {
    const uint total_g = rows * GROUPS_R;
    for (uint rg = sgi; rg < total_g; rg += 8u) {
      const uint r_st = rg >> 2u;
      const uint g_st = rg & 3u;
      const uint col0 = g_st * 64u + lane * 2u;
      const ulong b0 = ulong(r_st) * R + col0;
      const ulong b1 = b0 + kPartRowStride * R;
      const ulong b2 = b0 + (2ul * kPartRowStride) * R;
      const ulong b3 = b0 + (3ul * kPartRowStride) * R;
      const float s0 = (down_partials[b0 + 0ul] + down_partials[b1 + 0ul]) +
                       (down_partials[b2 + 0ul] + down_partials[b3 + 0ul]);
      const float s1 = (down_partials[b0 + 1ul] + down_partials[b1 + 1ul]) +
                       (down_partials[b2 + 1ul] + down_partials[b3 + 1ul]);
      float v0 = float(bfloat(s0));
      v0 = float(bfloat(v0 * 0.25f));
      const bfloat ao0 = bfloat(v0 / (1.0f + metal::exp(-v0)));
      float v1 = float(bfloat(s1));
      v1 = float(bfloat(v1 * 0.25f));
      const bfloat ao1 = bfloat(v1 / (1.0f + metal::exp(-v1)));
      if (tg == 0u) {
        const uint pk =
            uint(as_type<ushort>(ao0)) | (uint(as_type<ushort>(ao1)) << 16u);
        atomic_store_explicit(
            &act_u32[ulong(r_st) * 128ul + g_st * 32u + lane], pk,
            memory_order_relaxed);
      }
      if constexpr (!UpQ8) {
        float f0 = float(ao0);
        float f1 = float(ao1);
        omlx_m5_fwht64_sg32(f0, f1, lane);
        smem.p2.act_bf[r_st][col0 + 0u] = bfloat(f0);
        smem.p2.act_bf[r_st][col0 + 1u] = bfloat(f1);
      } else {
        smem.p2.act_bf[r_st][col0 + 0u] = ao0;
        smem.p2.act_bf[r_st][col0 + 1u] = ao1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 2-B: Apple10 NAX BM=16 up_w [8192, 256] (1x weight load across rows 0..15)
  {
    device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);
    const uint st = sgi >> 1u; // 0..3
    const uint ht = sgi & 1u;  // 0..1 (16 cols each = 32 cols/blk)
    const uint act_row0 = has_r0 ? fm : 0u;
    const uint act_row1 = has_r1 ? (fm + 8u) : 0u;

    for (uint u_blk = tg; u_blk < 64u; u_blk += num_tgs) {
      const uint tile_n = st * 128u + u_blk * 2u + ht;
      float4 D0(0.0f);
      float4 D1(0.0f);

      for (uint g = 0u; g < GROUPS_R; ++g) {
        threadgroup const bfloat *ap0 = &smem.p2.act_bf[act_row0][g * 64u + fn];
        threadgroup const bfloat *ap1 = &smem.p2.act_bf[act_row1][g * 64u + fn];

        if constexpr (!UpQ8) {
          const uint ms0 = up_sb[ulong(g) * K + tile_n * 16u + fm];
          const uint ms1 = up_sb[ulong(g) * K + tile_n * 16u + fm + 8u];
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          device const uint *wc0_u =
              reinterpret_cast<device const uint *>(
                  up_w + (ulong(tile_n) * GROUPS_R + ulong(g)) * 512ul +
                  ulong(fm) * 32ul) +
              ulong(q) * 2ul;
          {
            const bfloat4 a00 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 0u) : bfloat4(0.0bf);
            const bfloat4 a01 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 16u) : bfloat4(0.0bf);
            const bfloat4 a10 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 0u) : bfloat4(0.0bf);
            const bfloat4 a11 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 16u) : bfloat4(0.0bf);
            const uint u0_x = wc0_u[0ul];
            const uint u1_x = wc0_u[64ul];
            const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(
                u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), lut2);
            const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(
                u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), lut2);
            const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(
                u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), lut2);
            const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(
                u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), lut2);
            affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
            affine_nax_mma_bm8_bf16<true>(D1, a10, a11, b0_lo, b0_hi, b1_lo, b1_hi);
          }
          simdgroup_barrier(mem_flags::mem_none);
          {
            const bfloat4 a02 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 32u) : bfloat4(0.0bf);
            const bfloat4 a03 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 48u) : bfloat4(0.0bf);
            const bfloat4 a12 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 32u) : bfloat4(0.0bf);
            const bfloat4 a13 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 48u) : bfloat4(0.0bf);
            const uint u0_y = wc0_u[1ul];
            const uint u1_y = wc0_u[65ul];
            const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(
                u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), lut2);
            const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(
                u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), lut2);
            const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(
                u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), lut2);
            const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(
                u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), lut2);
            affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
            affine_nax_mma_bm8_bf16<true>(D1, a12, a13, b2_lo, b2_hi, b3_lo, b3_hi);
          }
        } else {
          device const uint2 *wc0_u2 =
              reinterpret_cast<device const uint2 *>(
                  up_w + (ulong(tile_n) * GROUPS_R + ulong(g)) * 1024ul +
                  ulong(fm) * 64ul) +
              ulong(q) * 2ul;
          float4 P0(0.0f);
          float4 P1(0.0f);
          float xsum_r0 = 0.0f;
          float xsum_r1 = 0.0f;
          {
            const bfloat4 a00 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 0u) : bfloat4(0.0bf);
            const bfloat4 a01 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 16u) : bfloat4(0.0bf);
            const bfloat4 a10 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 0u) : bfloat4(0.0bf);
            const bfloat4 a11 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 16u) : bfloat4(0.0bf);
            const float4 s0 = float4(a00) + float4(a01);
            xsum_r0 = (s0.x + s0.y) + (s0.z + s0.w);
            const float4 s1 = float4(a10) + float4(a11);
            xsum_r1 = (s1.x + s1.y) + (s1.z + s1.w);
            const uint2 u0_lo = wc0_u2[0ul];
            const uint2 u1_lo = wc0_u2[64ul];
            const bfloat4 b0_lo = affine_zram_q8_unpack4(u0_lo.x);
            const bfloat4 b0_hi = affine_zram_q8_unpack4(u1_lo.x);
            const bfloat4 b1_lo = affine_zram_q8_unpack4(u0_lo.y);
            const bfloat4 b1_hi = affine_zram_q8_unpack4(u1_lo.y);
            affine_nax_mma_bm8_bf16<false>(P0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
            affine_nax_mma_bm8_bf16<false>(P1, a10, a11, b0_lo, b0_hi, b1_lo, b1_hi);
          }
          {
            const bfloat4 a02 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 32u) : bfloat4(0.0bf);
            const bfloat4 a03 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 48u) : bfloat4(0.0bf);
            const bfloat4 a12 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 32u) : bfloat4(0.0bf);
            const bfloat4 a13 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 48u) : bfloat4(0.0bf);
            const float4 s0 = float4(a02) + float4(a03);
            xsum_r0 += (s0.x + s0.y) + (s0.z + s0.w);
            xsum_r0 += simd_shuffle_xor(xsum_r0, ushort(1u));
            xsum_r0 += simd_shuffle_xor(xsum_r0, ushort(8u));
            const float4 s1 = float4(a12) + float4(a13);
            xsum_r1 += (s1.x + s1.y) + (s1.z + s1.w);
            xsum_r1 += simd_shuffle_xor(xsum_r1, ushort(1u));
            xsum_r1 += simd_shuffle_xor(xsum_r1, ushort(8u));
            const uint2 u0_hi = wc0_u2[1ul];
            const uint2 u1_hi = wc0_u2[65ul];
            const bfloat4 b2_lo = affine_zram_q8_unpack4(u0_hi.x);
            const bfloat4 b2_hi = affine_zram_q8_unpack4(u1_hi.x);
            const bfloat4 b3_lo = affine_zram_q8_unpack4(u0_hi.y);
            const bfloat4 b3_hi = affine_zram_q8_unpack4(u1_hi.y);
            affine_nax_mma_bm8_bf16<true>(P0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
            affine_nax_mma_bm8_bf16<true>(P1, a12, a13, b2_lo, b2_hi, b3_lo, b3_hi);
          }
          const uint4 sb4 = *reinterpret_cast<device const uint4 *>(
              up_sb + ulong(g) * K + ulong(tile_n) * 16u + fn);
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 4u; ++j) {
            const vec<bfloat, 2> sb_p = as_type<vec<bfloat, 2>>(sb4[j]);
            D0[j] = fma(float(sb_p[0]), P0[j], fma(float(sb_p[1]), xsum_r0, D0[j]));
            D1[j] = fma(float(sb_p[0]), P1[j], fma(float(sb_p[1]), xsum_r1, D1[j]));
          }
        }
      }

      if (has_r0) {
        const uint local_h = ht * 16u + fn;
        const uint out_row = st * H + u_blk * 32u + local_h;
        const bfloat4 yv = *reinterpret_cast<device coherent(device) const bfloat4 *>(
            hc_normed + ulong(fm) * K + out_row);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          const float u = float(bfloat(D0[j]));
          const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
          smem.p2.mix_sh[fm][st][local_h + j] = bfloat(float(g_val) * float(yv[j]));
        }
      }
      if (has_r1) {
        const uint local_h = ht * 16u + fn;
        const uint out_row = st * H + u_blk * 32u + local_h;
        const bfloat4 yv = *reinterpret_cast<device coherent(device) const bfloat4 *>(
            hc_normed + ulong(fm + 8u) * K + out_row);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          const float u = float(bfloat(D1[j]));
          const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
          smem.p2.mix_sh[fm + 8u][st][local_h + j] = bfloat(float(g_val) * float(yv[j]));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint r = sgi; r < rows; r += 8u) {
        const float mix_v =
            ((float(smem.p2.mix_sh[r][0][lane]) +
              float(smem.p2.mix_sh[r][1][lane])) +
             float(smem.p2.mix_sh[r][2][lane])) +
            float(smem.p2.mix_sh[r][3][lane]);
        const uint col = u_blk * 32u + lane;
        const bfloat out_bf = bfloat(mix_v * 0.25f);
        mixed[ulong(r) * H + col] = out_bf;
        if constexpr (EmitTap) {
          if ((p.flags & 0x8000u) != 0u) {
            const uint num_taps = (p.flags >> 16u) & 0xFFu;
            const uint tap_idx = p.flags >> 24u;
            tap_features[(ulong(r) * ulong(num_taps) + ulong(tap_idx)) * ulong(H) +
                         ulong(col)] = out_bf;
          }
        }
      }
      if (u_blk + num_tgs < 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_fwht_h2048_r256_nax_bm16_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    constant HcNaxAllParams &p [[buffer(19)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm16H2048Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_h2048_r256_bm16_t256_impl<false, false>(
      hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, nullptr, p, smem, lut2, group, lane, sgi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_fwht_tap_h2048_r256_nax_bm16_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    device bfloat *tap_features [[buffer(19)]],
    constant HcNaxAllParams &p [[buffer(20)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm16H2048Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_h2048_r256_bm16_t256_impl<false, true>(
      hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, tap_features, p, smem, lut2, group, lane, sgi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_h2048_r256_nax_bm16_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    constant HcNaxAllParams &p [[buffer(19)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm16H2048Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_h2048_r256_bm16_t256_impl<true, false>(
      hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, nullptr, p, smem, lut2, group, lane, sgi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_tap_h2048_r256_nax_bm16_t256(
    device const bfloat *hc_src [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *nw [[buffer(2)]],
    device bfloat *hc_dst [[buffer(3)]],
    device const uchar *down_w [[buffer(4)]],
    device const bfloat *down_s [[buffer(5)]],
    device const bfloat *down_b [[buffer(6)]],
    device const uchar *inject_w [[buffer(7)]],
    device const bfloat *inject_s [[buffer(8)]],
    device const bfloat *inject_b [[buffer(9)]],
    device const uchar *up_w [[buffer(10)]],
    device const bfloat *up_s [[buffer(11)]],
    device const bfloat *up_b [[buffer(12)]],
    device atomic_uint *act_u32 [[buffer(13)]],
    device bfloat *inj_buf [[buffer(14)]],
    device bfloat *mixed [[buffer(15)]],
    device atomic_uint *sync_buf [[buffer(16)]],
    device coherent(device) bfloat *hc_normed [[buffer(17)]],
    device coherent(device) bfloat *hc_fwht [[buffer(18)]],
    device bfloat *tap_features [[buffer(19)]],
    constant HcNaxAllParams &p [[buffer(20)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]) {
  (void)down_b;
  (void)up_b;
  threadgroup HcNaxBm16H2048Smem smem;
  threadgroup half2 lut2[256];
  hc_nax_all_h2048_r256_bm16_t256_impl<true, true>(
      hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,
      inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,
      hc_fwht, tap_features, p, smem, lut2, group, lane, sgi);
}

// ============================================================================
// [MODEL:Qwen4-35B-A3B] Stage 5.5 R6 Target 1B: 80-TG + Lower-GPR 1-Dispatch
// HC Mega-Kernels (`bm8` and `bm16`):
//   - Launches 80 TGs so tg[64..79] execute inject_w [4x8192] in parallel with
//     tg[0..63] down_w [256x8192], reading hc_normed 1x instead of 4x.
//   - Halves bm16 Phase 1b-A reduction barriers (4 -> 2) using parts[7*8*32].
//   - Vectorizes coherent down_partials float4 stores / float2 loads and
//     shortens A/B live ranges to reduce Apple10 GPR count.
// ============================================================================

union HcNaxBm16H2048SmemR6 {
  struct {
    float p1a_ss[8];
    float parts[7u * 8u * 32u];
  } p1;
  struct {
    bfloat act_bf[16][256];
    bfloat mix_sh[16][4][32];
  } p2;
};

template <typename SmemT>
inline __attribute__((always_inline)) void hc_nax_p1b_inject_1x_impl(
    device const uchar *inject_w,
    device const bfloat *inject_s,
    device const bfloat *inject_b,
    device coherent(device) bfloat *hc_normed,
    device coherent(device) float *inj_partials,
    threadgroup SmemT &smem,
    uint k_sp,
    uint rows,
    ulong kPartRowStride,
    uint flags,
    uint sgi,
    uint lane) {
  constexpr uint GROUPS = 128u;
  constexpr uint K = 8192u;
  const uint g = k_sp * 8u + sgi;
  const ulong g_off = ulong(g) * 64ul;
  const bool inj_nax_v2 = (flags & 2u) != 0u;
  device const uint *inj_sb = reinterpret_cast<device const uint *>(inject_s);
  const uint dr = lane >> 2u;
  const uint k_l = lane & 3u;

  half4 iw[4] = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)};
  float4 sci(0.0f);
  float4 bii(0.0f);
  if (lane < 16u) {
    #pragma clang loop unroll(full)
    for (uint ir = 0u; ir < 4u; ++ir) {
      uint iw_u;
      if (inj_nax_v2) {
        device const uchar *ci = inject_w + ulong(g) * 1024ul;
        iw_u = reinterpret_cast<device const uint *>(
            ci + ulong(ir) * 64ul)[k_l * 4u + dr];
        const uint sbi = inj_sb[ulong(g) * 16ul + ir];
        sci[ir] = as_type<float>((sbi & 0xFFFFu) << 16u);
        bii[ir] = as_type<float>(sbi & 0xFFFF0000u);
      } else {
        const ulong si_idx = ulong(ir) * GROUPS + ulong(g);
        sci[ir] = float(inject_s[si_idx]);
        bii[ir] = float(inject_b[si_idx]);
        device const uint *wu = reinterpret_cast<device const uint *>(
            inject_w + ulong(ir) * K + g_off);
        iw_u = wu[lane];
      }
      iw[ir] = hc_nax_unpack_q8_h4(iw_u);
    }
  }

  for (uint r = 0u; r < rows; ++r) {
    float4 xf(0.0f);
    float lsum = 0.0f;
    if (lane < 16u) {
      xf = float4(reinterpret_cast<device coherent(device) const bfloat4 *>(
          hc_normed + ulong(r) * K + g_off)[lane]);
      lsum = (xf.x + xf.y) + (xf.z + xf.w);
    }
    #pragma clang loop unroll(full)
    for (uint ir = 0u; ir < 4u; ++ir) {
      float acc = 0.0f;
      if (lane < 16u) {
        const float dt = dot(
            float4(float(iw[ir].x), float(iw[ir].y), float(iw[ir].z),
                   float(iw[ir].w)),
            xf);
        acc = fma(sci[ir], dt, bii[ir] * lsum);
      }
      const float iv = simd_sum(acc);
      if (lane == 0u) {
        smem.p1.parts[(ir * rows + r) * 8u + sgi] = iv;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgi < 4u && lane < rows) {
    const uint base = (sgi * rows + lane) * 8u;
    const float sum_v =
        ((smem.p1.parts[base + 0u] + smem.p1.parts[base + 1u]) +
         (smem.p1.parts[base + 2u] + smem.p1.parts[base + 3u])) +
        ((smem.p1.parts[base + 4u] + smem.p1.parts[base + 5u]) +
         (smem.p1.parts[base + 6u] + smem.p1.parts[base + 7u]));
    inj_partials[ulong(sgi * 16u + k_sp) * kPartRowStride + lane] = sum_v;
  }
}

template <bool UpQ8, bool EmitTap>
inline __attribute__((always_inline)) void hc_nax_all_h2048_r256_bm8_t256_r6_impl(
    device const bfloat *hc_src,
    device const bfloat *delta,
    device const bfloat *nw,
    device bfloat *hc_dst,
    device const uchar *down_w,
    device const bfloat *down_s,
    device const uchar *inject_w,
    device const bfloat *inject_s,
    device const bfloat *inject_b,
    device const uchar *up_w,
    device const bfloat *up_s,
    device atomic_uint *act_u32,
    device bfloat *inj_buf,
    device bfloat *mixed,
    device atomic_uint *sync_buf,
    device coherent(device) bfloat *hc_normed,
    device coherent(device) bfloat *hc_fwht,
    device bfloat *tap_features,
    constant HcNaxAllParams &p,
    threadgroup HcNaxBm8H2048Smem &smem,
    threadgroup half2 *lut2,
    uint3 group,
    uint lane,
    uint sgi) {
  if (!affine_has_apple10_nax_layout()) {
    return;
  }
  constexpr uint H = 2048u, HC = 4u, K = 8192u, R = 256u;
  constexpr uint GROUPS = K / 64u;   // 128
  constexpr uint GROUPS_R = R / 64u; // 4
  constexpr uint kMaxRows = 8u;
  constexpr ulong kPartRowStride = 8ul;
  constexpr ulong kDownPartOff = 131072ul;
  constexpr ulong kInjPartOff = 163840ul;

  const uint tg = group.y;
  const uint num_tgs = p.num_tgs;
  const uint rows = p.rows;
  if (rows == 0u || rows > kMaxRows || num_tgs == 0u || tg >= num_tgs) {
    return;
  }

  const uint tid = sgi * 32u + lane;
  const bool deferred = (p.deferred != 0u);
  affine_mivfp4_init_lut2<1u, 256u>(lut2, tid);

  const uint total_sr = rows * HC;
  for (uint sr = tg; sr < total_sr; sr += num_tgs) {
    const uint r = sr >> 2u;
    const uint st = sr & 3u;
    const ulong st_off = ulong(r) * K + ulong(st) * H;
    const ulong nw_off = ulong(st) * H;
    device const bfloat2 *src2 = reinterpret_cast<device const bfloat2 *>(hc_src + st_off);
    device const bfloat2 *del2 = reinterpret_cast<device const bfloat2 *>(delta + ulong(r) * H);
    device const bfloat2 *nw2 = reinterpret_cast<device const bfloat2 *>(nw + nw_off);
    device bfloat2 *dst2 = reinterpret_cast<device bfloat2 *>(hc_dst + st_off);
    device coherent(device) bfloat2 *norm2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_normed + st_off);
    device coherent(device) bfloat2 *fwht2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_fwht + st_off);
    const float gate =
        deferred ? float(inj_buf[p.inj_in_off + ulong(r) * HC + st]) : 0.0f;

    const uint i0 = 0u * 256u + tid;
    const uint i1 = 1u * 256u + tid;
    const uint i2 = 2u * 256u + tid;
    const uint i3 = 3u * 256u + tid;
    float ss = 0.0f;
    const bfloat2 mv0 = hc_nax_p1a_load_add(src2, del2, dst2, i0, deferred, gate, ss);
    const bfloat2 mv1 = hc_nax_p1a_load_add(src2, del2, dst2, i1, deferred, gate, ss);
    const bfloat2 mv2 = hc_nax_p1a_load_add(src2, del2, dst2, i2, deferred, gate, ss);
    const bfloat2 mv3 = hc_nax_p1a_load_add(src2, del2, dst2, i3, deferred, gate, ss);
    const float ss_sg = simd_sum(ss);
    if (lane == 0u) {
      smem.p1.p1a_ss[sgi] = ss_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s_sum0 =
        (smem.p1.p1a_ss[0] + smem.p1.p1a_ss[1]) +
        (smem.p1.p1a_ss[2] + smem.p1.p1a_ss[3]);
    const float s_sum1 =
        (smem.p1.p1a_ss[4] + smem.p1.p1a_ss[5]) +
        (smem.p1.p1a_ss[6] + smem.p1.p1a_ss[7]);
    const float inv = precise::rsqrt((s_sum0 + s_sum1) / float(H) + p.eps);

    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i0, lane, mv0, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i1, lane, mv1, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i2, lane, mv2, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i3, lane, mv3, inv);
    if (sr + num_tgs < total_sr) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  hc_nax_grid_barrier<true>(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  device coherent(device) float *down_partials =
      reinterpret_cast<device coherent(device) float *>(
          reinterpret_cast<device coherent(device) uchar *>(hc_fwht) + kDownPartOff);
  device coherent(device) float *inj_partials =
      reinterpret_cast<device coherent(device) float *>(
          reinterpret_cast<device coherent(device) uchar *>(hc_fwht) + kInjPartOff);

  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u); // 0..7
  const uint q = (qid & 2u) | (lane & 1u);           // 0..3
  const uint fn = q * 4u;                            // 0, 4, 8, 12
  const bool has_r0 = (fm < rows);

  // Phase 1b: 80-way parallel down_w (0..63) + inject_w (64..79).
  {
    device const uint *down_sb = reinterpret_cast<device const uint *>(down_s);
    for (uint b = tg; b < 80u; b += num_tgs) {
      if (b < 64u) {
        const uint tile_n = b >> 2u;
        const uint k_split = b & 3u;
        const uint g0 = k_split * 32u + sgi * 4u;
        const uint g1 = g0 + 4u;
        const uint row_idx = fm;
        float4 D0(0.0f);

        for (uint g = g0; g < g1; ++g) {
          device coherent(device) const bfloat *xp =
              hc_fwht + ulong(row_idx) * K + ulong(g) * 64ul + fn;
          const uint ms0 = down_sb[ulong(g) * R + tile_n * 16u + fm];
          const uint ms1 = down_sb[ulong(g) * R + tile_n * 16u + fm + 8u];
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          device const uint *wc0_u =
              reinterpret_cast<device const uint *>(
                  down_w + (ulong(tile_n) * GROUPS + ulong(g)) * 512ul +
                  ulong(fm) * 32ul) +
              ulong(q) * 2ul;
          {
            const bfloat4 a00 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp + 0u) : bfloat4(0.0bf);
            const bfloat4 a01 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp + 16u) : bfloat4(0.0bf);
            const uint u0_x = wc0_u[0ul];
            const uint u1_x = wc0_u[64ul];
            const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(
                u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), lut2);
            const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(
                u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), lut2);
            const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(
                u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), lut2);
            const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(
                u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), lut2);
            affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
          }
          simdgroup_barrier(mem_flags::mem_none);
          {
            const bfloat4 a02 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp + 32u) : bfloat4(0.0bf);
            const bfloat4 a03 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp + 48u) : bfloat4(0.0bf);
            const uint u0_y = wc0_u[1ul];
            const uint u1_y = wc0_u[65ul];
            const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(
                u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), lut2);
            const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(
                u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), lut2);
            const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(
                u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), lut2);
            const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(
                u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), lut2);
            affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi > 0u) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 4u; ++i) {
            smem.p1.parts[((sgi - 1u) * 4u + i) * 32u + lane] = D0[i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u && has_r0) {
          for (uint s = 1u; s < 8u; ++s) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
              D0[i] += smem.p1.parts[((s - 1u) * 4u + i) * 32u + lane];
            }
          }
          const ulong dp_off =
              (ulong(k_split) * kPartRowStride + ulong(row_idx)) * R +
              tile_n * 16u + fn;
          *reinterpret_cast<device coherent(device) float4 *>(
              down_partials + dp_off) = D0;
        }
      } else if (p.inject != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        hc_nax_p1b_inject_1x_impl(inject_w, inject_s, inject_b, hc_normed,
                                  inj_partials, smem, b - 64u, rows,
                                  kPartRowStride, p.flags, sgi, lane);
      }
      if (b + num_tgs < 80u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  hc_nax_grid_barrier<true>(sync_buf, p.sync_slot, num_tgs, sgi, lane);
  if (tg >= 64u) {
    return;
  }

  // Phase 2-A: Finalize inject + sum 4 K-splits of down_partials -> SiLU (+ FWHT-64)
  if (p.inject != 0u && sgi == 0u) {
    for (uint inj_row = tg; inj_row < HC; inj_row += 64u) {
      for (uint r = 0u; r < rows; ++r) {
        const float part =
            (lane < 16u) ? inj_partials[ulong(inj_row * 16u + lane) * kPartRowStride + r] : 0.0f;
        const float iv = simd_sum(part);
        if (lane == 0u) {
          float v = float(bfloat(iv));
          v = float(bfloat(v * 0.25f));
          inj_buf[p.inj_out_off + ulong(r) * HC + inj_row] =
              bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
        }
      }
    }
  }
  {
    device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);
    const uint st = sgi >> 1u;
    const uint ht = sgi & 1u;
    {
      const uint total_g = rows * GROUPS_R;
      for (uint rg = sgi; rg < total_g; rg += 8u) {
        const uint r_st = rg >> 2u;
        const uint g_st = rg & 3u;
        const uint col0 = g_st * 64u + lane * 2u;
        const ulong b0 = ulong(r_st) * R + col0;
        const ulong b1 = b0 + kPartRowStride * R;
        const ulong b2 = b0 + (2ul * kPartRowStride) * R;
        const ulong b3 = b0 + (3ul * kPartRowStride) * R;
        const float2 p0 = *reinterpret_cast<device coherent(device) const float2 *>(down_partials + b0);
        const float2 p1 = *reinterpret_cast<device coherent(device) const float2 *>(down_partials + b1);
        const float2 p2 = *reinterpret_cast<device coherent(device) const float2 *>(down_partials + b2);
        const float2 p3 = *reinterpret_cast<device coherent(device) const float2 *>(down_partials + b3);
        const float2 s_v = (p0 + p1) + (p2 + p3);
        float v0 = float(bfloat(s_v.x));
        v0 = float(bfloat(v0 * 0.25f));
        const bfloat ao0 = bfloat(v0 / (1.0f + metal::exp(-v0)));
        float v1 = float(bfloat(s_v.y));
        v1 = float(bfloat(v1 * 0.25f));
        const bfloat ao1 = bfloat(v1 / (1.0f + metal::exp(-v1)));
        if (tg == 0u) {
          const uint pk =
              uint(as_type<ushort>(ao0)) | (uint(as_type<ushort>(ao1)) << 16u);
          atomic_store_explicit(
              &act_u32[ulong(r_st) * 128ul + g_st * 32u + lane], pk,
              memory_order_relaxed);
        }
        if constexpr (!UpQ8) {
          float f0 = float(ao0);
          float f1 = float(ao1);
          omlx_m5_fwht64_sg32(f0, f1, lane);
          smem.p2.act_bf[r_st][col0 + 0u] = bfloat(f0);
          smem.p2.act_bf[r_st][col0 + 1u] = bfloat(f1);
        } else {
          smem.p2.act_bf[r_st][col0 + 0u] = ao0;
          smem.p2.act_bf[r_st][col0 + 1u] = ao1;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2-B: Apple10 NAX BM=8 up_w [8192, 256]
    {
      const uint act_row = has_r0 ? fm : 0u;
      const uint u_blk = tg;
      const uint tile_n = st * 128u + u_blk * 2u + ht;
      float4 D0(0.0f);

      for (uint g = 0u; g < GROUPS_R; ++g) {
        threadgroup const bfloat *ap = &smem.p2.act_bf[act_row][g * 64u + fn];
        if constexpr (!UpQ8) {
          const uint ms0 = up_sb[ulong(g) * K + tile_n * 16u + fm];
          const uint ms1 = up_sb[ulong(g) * K + tile_n * 16u + fm + 8u];
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          device const uint *wc0_u =
              reinterpret_cast<device const uint *>(
                  up_w + (ulong(tile_n) * GROUPS_R + ulong(g)) * 512ul +
                  ulong(fm) * 32ul) +
              ulong(q) * 2ul;
          {
            const bfloat4 a00 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 0u) : bfloat4(0.0bf);
            const bfloat4 a01 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 16u) : bfloat4(0.0bf);
            const uint u0_x = wc0_u[0ul];
            const uint u1_x = wc0_u[64ul];
            const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(
                u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), lut2);
            const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(
                u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), lut2);
            const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(
                u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), lut2);
            const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(
                u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), lut2);
            affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
          }
          simdgroup_barrier(mem_flags::mem_none);
          {
            const bfloat4 a02 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 32u) : bfloat4(0.0bf);
            const bfloat4 a03 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 48u) : bfloat4(0.0bf);
            const uint u0_y = wc0_u[1ul];
            const uint u1_y = wc0_u[65ul];
            const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(
                u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), lut2);
            const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(
                u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), lut2);
            const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(
                u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), lut2);
            const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(
                u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), lut2);
            affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
          }
        } else {
          device const uint2 *wc0_u2 =
              reinterpret_cast<device const uint2 *>(
                  up_w + (ulong(tile_n) * GROUPS_R + ulong(g)) * 1024ul +
                  ulong(fm) * 64ul) +
              ulong(q) * 2ul;
          float4 P(0.0f);
          float xsum_r = 0.0f;
          {
            const bfloat4 a00 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 0u) : bfloat4(0.0bf);
            const bfloat4 a01 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 16u) : bfloat4(0.0bf);
            const float4 sx = float4(a00) + float4(a01);
            xsum_r = (sx.x + sx.y) + (sx.z + sx.w);
            const uint2 u0_lo = wc0_u2[0ul];
            const uint2 u1_lo = wc0_u2[64ul];
            affine_nax_mma_bm8_bf16<false>(
                P, a00, a01,
                affine_zram_q8_unpack4(u0_lo.x),
                affine_zram_q8_unpack4(u1_lo.x),
                affine_zram_q8_unpack4(u0_lo.y),
                affine_zram_q8_unpack4(u1_lo.y));
          }
          {
            const bfloat4 a02 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 32u) : bfloat4(0.0bf);
            const bfloat4 a03 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap + 48u) : bfloat4(0.0bf);
            const float4 sx = float4(a02) + float4(a03);
            xsum_r += (sx.x + sx.y) + (sx.z + sx.w);
            xsum_r += simd_shuffle_xor(xsum_r, ushort(1u));
            xsum_r += simd_shuffle_xor(xsum_r, ushort(8u));
            const uint2 u0_hi = wc0_u2[1ul];
            const uint2 u1_hi = wc0_u2[65ul];
            affine_nax_mma_bm8_bf16<true>(
                P, a02, a03,
                affine_zram_q8_unpack4(u0_hi.x),
                affine_zram_q8_unpack4(u1_hi.x),
                affine_zram_q8_unpack4(u0_hi.y),
                affine_zram_q8_unpack4(u1_hi.y));
          }
          const uint4 sb4 = *reinterpret_cast<device const uint4 *>(
              up_sb + ulong(g) * K + ulong(tile_n) * 16u + fn);
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 4u; ++j) {
            const vec<bfloat, 2> sb_p = as_type<vec<bfloat, 2>>(sb4[j]);
            D0[j] = fma(float(sb_p[0]), P[j], fma(float(sb_p[1]), xsum_r, D0[j]));
          }
        }
      }

      if (has_r0) {
        const uint local_h = ht * 16u + fn;
        const uint out_row = st * H + u_blk * 32u + local_h;
        const bfloat4 yv = *reinterpret_cast<device coherent(device) const bfloat4 *>(
            hc_normed + ulong(fm) * K + out_row);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          const float u = float(bfloat(D0[j]));
          const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
          smem.p2.mix_sh[fm][st][local_h + j] = bfloat(float(g_val) * float(yv[j]));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sgi < rows) {
        const float mix_v =
            ((float(smem.p2.mix_sh[sgi][0][lane]) +
              float(smem.p2.mix_sh[sgi][1][lane])) +
             float(smem.p2.mix_sh[sgi][2][lane])) +
            float(smem.p2.mix_sh[sgi][3][lane]);
        const uint col = u_blk * 32u + lane;
        const bfloat out_bf = bfloat(mix_v * 0.25f);
        mixed[ulong(sgi) * H + col] = out_bf;
        if constexpr (EmitTap) {
          if ((p.flags & 0x8000u) != 0u) {
            const uint num_taps = (p.flags >> 16u) & 0xFFu;
            const uint tap_idx = p.flags >> 24u;
            tap_features[(ulong(sgi) * ulong(num_taps) + ulong(tap_idx)) * ulong(H) +
                         ulong(col)] = out_bf;
          }
        }
      }
    }
  }
}

template <bool UpQ8, bool EmitTap>
inline __attribute__((always_inline)) void hc_nax_all_h2048_r256_bm16_t256_r6_impl(
    device const bfloat *hc_src,
    device const bfloat *delta,
    device const bfloat *nw,
    device bfloat *hc_dst,
    device const uchar *down_w,
    device const bfloat *down_s,
    device const uchar *inject_w,
    device const bfloat *inject_s,
    device const bfloat *inject_b,
    device const uchar *up_w,
    device const bfloat *up_s,
    device atomic_uint *act_u32,
    device bfloat *inj_buf,
    device bfloat *mixed,
    device atomic_uint *sync_buf,
    device coherent(device) bfloat *hc_normed,
    device coherent(device) bfloat *hc_fwht,
    device bfloat *tap_features,
    constant HcNaxAllParams &p,
    threadgroup HcNaxBm16H2048SmemR6 &smem,
    threadgroup half2 *lut2,
    uint3 group,
    uint lane,
    uint sgi) {
  if (!affine_has_apple10_nax_layout()) {
    return;
  }
  constexpr uint H = 2048u, HC = 4u, K = 8192u, R = 256u;
  constexpr uint GROUPS = K / 64u;   // 128
  constexpr uint GROUPS_R = R / 64u; // 4
  constexpr uint kMaxRows = 16u;
  constexpr ulong kPartRowStride = 16ul;
  constexpr ulong kDownPartOff = 262144ul;
  constexpr ulong kInjPartOff = 327680ul;

  const uint tg = group.y;
  const uint num_tgs = p.num_tgs;
  const uint rows = p.rows;
  if (rows == 0u || rows > kMaxRows || num_tgs == 0u || tg >= num_tgs) {
    return;
  }

  const uint tid = sgi * 32u + lane;
  const bool deferred = (p.deferred != 0u);
  affine_mivfp4_init_lut2<1u, 256u>(lut2, tid);

  const uint total_sr = rows * HC;
  for (uint sr = tg; sr < total_sr; sr += num_tgs) {
    const uint r = sr >> 2u;
    const uint st = sr & 3u;
    const ulong st_off = ulong(r) * K + ulong(st) * H;
    const ulong nw_off = ulong(st) * H;
    device const bfloat2 *src2 = reinterpret_cast<device const bfloat2 *>(hc_src + st_off);
    device const bfloat2 *del2 = reinterpret_cast<device const bfloat2 *>(delta + ulong(r) * H);
    device const bfloat2 *nw2 = reinterpret_cast<device const bfloat2 *>(nw + nw_off);
    device bfloat2 *dst2 = reinterpret_cast<device bfloat2 *>(hc_dst + st_off);
    device coherent(device) bfloat2 *norm2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_normed + st_off);
    device coherent(device) bfloat2 *fwht2 =
        reinterpret_cast<device coherent(device) bfloat2 *>(hc_fwht + st_off);
    const float gate =
        deferred ? float(inj_buf[p.inj_in_off + ulong(r) * HC + st]) : 0.0f;

    const uint i0 = 0u * 256u + tid;
    const uint i1 = 1u * 256u + tid;
    const uint i2 = 2u * 256u + tid;
    const uint i3 = 3u * 256u + tid;
    float ss = 0.0f;
    const bfloat2 mv0 = hc_nax_p1a_load_add(src2, del2, dst2, i0, deferred, gate, ss);
    const bfloat2 mv1 = hc_nax_p1a_load_add(src2, del2, dst2, i1, deferred, gate, ss);
    const bfloat2 mv2 = hc_nax_p1a_load_add(src2, del2, dst2, i2, deferred, gate, ss);
    const bfloat2 mv3 = hc_nax_p1a_load_add(src2, del2, dst2, i3, deferred, gate, ss);
    const float ss_sg = simd_sum(ss);
    if (lane == 0u) {
      smem.p1.p1a_ss[sgi] = ss_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s_sum0 =
        (smem.p1.p1a_ss[0] + smem.p1.p1a_ss[1]) +
        (smem.p1.p1a_ss[2] + smem.p1.p1a_ss[3]);
    const float s_sum1 =
        (smem.p1.p1a_ss[4] + smem.p1.p1a_ss[5]) +
        (smem.p1.p1a_ss[6] + smem.p1.p1a_ss[7]);
    const float inv = precise::rsqrt((s_sum0 + s_sum1) / float(H) + p.eps);

    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i0, lane, mv0, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i1, lane, mv1, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i2, lane, mv2, inv);
    hc_nax_p1a_norm_fwht(nw2, norm2, fwht2, i3, lane, mv3, inv);
    if (sr + num_tgs < total_sr) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  hc_nax_grid_barrier<true>(sync_buf, p.sync_slot, num_tgs, sgi, lane);

  device coherent(device) float *down_partials =
      reinterpret_cast<device coherent(device) float *>(
          reinterpret_cast<device coherent(device) uchar *>(hc_fwht) + kDownPartOff);
  device coherent(device) float *inj_partials =
      reinterpret_cast<device coherent(device) float *>(
          reinterpret_cast<device coherent(device) uchar *>(hc_fwht) + kInjPartOff);

  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u); // 0..7
  const uint q = (qid & 2u) | (lane & 1u);           // 0..3
  const uint fn = q * 4u;                            // 0, 4, 8, 12
  const bool has_r0 = (fm < rows);
  const bool has_r1 = ((fm + 8u) < rows);

  // Phase 1b: 80-way parallel down_w (0..63) + inject_w (64..79), 2 barriers/blk.
  {
    device const uint *down_sb = reinterpret_cast<device const uint *>(down_s);
    for (uint b = tg; b < 80u; b += num_tgs) {
      if (b < 64u) {
        const uint tile_n = b >> 2u;
        const uint k_split = b & 3u;
        const uint g0 = k_split * 32u + sgi * 4u;
        const uint g1 = g0 + 4u;
        float4 D0(0.0f);
        float4 D1(0.0f);

        for (uint g = g0; g < g1; ++g) {
          const ulong g_off = ulong(g) * 64ul + fn;
          device coherent(device) const bfloat *xp0 =
              hc_fwht + ulong(fm) * K + g_off;
          device coherent(device) const bfloat *xp1 =
              hc_fwht + ulong(fm + 8u) * K + g_off;
          const uint ms0 = down_sb[ulong(g) * R + tile_n * 16u + fm];
          const uint ms1 = down_sb[ulong(g) * R + tile_n * 16u + fm + 8u];
          const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
          const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
          device const uint *wc0_u =
              reinterpret_cast<device const uint *>(
                  down_w + (ulong(tile_n) * GROUPS + ulong(g)) * 512ul +
                  ulong(fm) * 32ul) +
              ulong(q) * 2ul;
          {
            const uint u0_x = wc0_u[0ul];
            const uint u1_x = wc0_u[64ul];
            const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(
                u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), lut2);
            const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(
                u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), lut2);
            const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(
                u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), lut2);
            const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(
                u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), lut2);
            {
              const bfloat4 a00 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp0 + 0u) : bfloat4(0.0bf);
              const bfloat4 a01 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp0 + 16u) : bfloat4(0.0bf);
              affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
            }
            {
              const bfloat4 a10 = has_r1 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp1 + 0u) : bfloat4(0.0bf);
              const bfloat4 a11 = has_r1 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp1 + 16u) : bfloat4(0.0bf);
              affine_nax_mma_bm8_bf16<true>(D1, a10, a11, b0_lo, b0_hi, b1_lo, b1_hi);
            }
          }
          simdgroup_barrier(mem_flags::mem_none);
          {
            const uint u0_y = wc0_u[1ul];
            const uint u1_y = wc0_u[65ul];
            const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(
                u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), lut2);
            const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(
                u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), lut2);
            const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(
                u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), lut2);
            const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(
                u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), lut2);
            {
              const bfloat4 a02 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp0 + 32u) : bfloat4(0.0bf);
              const bfloat4 a03 = has_r0 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp0 + 48u) : bfloat4(0.0bf);
              affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
            }
            {
              const bfloat4 a12 = has_r1 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp1 + 32u) : bfloat4(0.0bf);
              const bfloat4 a13 = has_r1 ? *reinterpret_cast<device coherent(device) const bfloat4 *>(xp1 + 48u) : bfloat4(0.0bf);
              affine_nax_mma_bm8_bf16<true>(D1, a12, a13, b2_lo, b2_hi, b3_lo, b3_hi);
            }
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi > 0u) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 4u; ++i) {
            smem.p1.parts[((sgi - 1u) * 4u + i) * 32u + lane] = D0[i];
            smem.p1.parts[896u + ((sgi - 1u) * 4u + i) * 32u + lane] = D1[i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
          if (has_r0) {
            for (uint s = 1u; s < 8u; ++s) {
              #pragma clang loop unroll(full)
              for (uint i = 0u; i < 4u; ++i) {
                D0[i] += smem.p1.parts[((s - 1u) * 4u + i) * 32u + lane];
              }
            }
            const ulong dp_off =
                (ulong(k_split) * kPartRowStride + ulong(fm)) * R +
                tile_n * 16u + fn;
            *reinterpret_cast<device coherent(device) float4 *>(
                down_partials + dp_off) = D0;
          }
          if (has_r1) {
            for (uint s = 1u; s < 8u; ++s) {
              #pragma clang loop unroll(full)
              for (uint i = 0u; i < 4u; ++i) {
                D1[i] += smem.p1.parts[896u + ((s - 1u) * 4u + i) * 32u + lane];
              }
            }
            const ulong dp_off =
                (ulong(k_split) * kPartRowStride + ulong(fm + 8u)) * R +
                tile_n * 16u + fn;
            *reinterpret_cast<device coherent(device) float4 *>(
                down_partials + dp_off) = D1;
          }
        }
      } else if (p.inject != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        hc_nax_p1b_inject_1x_impl(inject_w, inject_s, inject_b, hc_normed,
                                  inj_partials, smem, b - 64u, rows,
                                  kPartRowStride, p.flags, sgi, lane);
      }
      if (b + num_tgs < 80u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  hc_nax_grid_barrier<true>(sync_buf, p.sync_slot, num_tgs, sgi, lane);
  if (tg >= 64u) {
    return;
  }

  // Phase 2-A: Finalize inject + sum 4 K-splits of down_partials -> SiLU (+ FWHT-64)
  if (p.inject != 0u && sgi == 0u) {
    for (uint inj_row = tg; inj_row < HC; inj_row += 64u) {
      for (uint r = 0u; r < rows; ++r) {
        const float part =
            (lane < 16u) ? inj_partials[ulong(inj_row * 16u + lane) * kPartRowStride + r] : 0.0f;
        const float iv = simd_sum(part);
        if (lane == 0u) {
          float v = float(bfloat(iv));
          v = float(bfloat(v * 0.25f));
          inj_buf[p.inj_out_off + ulong(r) * HC + inj_row] =
              bfloat(2.0f * float(bfloat(1.0f / (1.0f + metal::exp(-v)))));
        }
      }
    }
  }
  {
    const uint total_g = rows * GROUPS_R;
    for (uint rg = sgi; rg < total_g; rg += 8u) {
      const uint r_st = rg >> 2u;
      const uint g_st = rg & 3u;
      const uint col0 = g_st * 64u + lane * 2u;
      const ulong b0 = ulong(r_st) * R + col0;
      const ulong b1 = b0 + kPartRowStride * R;
      const ulong b2 = b0 + (2ul * kPartRowStride) * R;
      const ulong b3 = b0 + (3ul * kPartRowStride) * R;
      const float2 p0 = *reinterpret_cast<device coherent(device) const float2 *>(down_partials + b0);
      const float2 p1 = *reinterpret_cast<device coherent(device) const float2 *>(down_partials + b1);
      const float2 p2 = *reinterpret_cast<device coherent(device) const float2 *>(down_partials + b2);
      const float2 p3 = *reinterpret_cast<device coherent(device) const float2 *>(down_partials + b3);
      const float2 s_v = (p0 + p1) + (p2 + p3);
      float v0 = float(bfloat(s_v.x));
      v0 = float(bfloat(v0 * 0.25f));
      const bfloat ao0 = bfloat(v0 / (1.0f + metal::exp(-v0)));
      float v1 = float(bfloat(s_v.y));
      v1 = float(bfloat(v1 * 0.25f));
      const bfloat ao1 = bfloat(v1 / (1.0f + metal::exp(-v1)));
      if (tg == 0u) {
        const uint pk =
            uint(as_type<ushort>(ao0)) | (uint(as_type<ushort>(ao1)) << 16u);
        atomic_store_explicit(
            &act_u32[ulong(r_st) * 128ul + g_st * 32u + lane], pk,
            memory_order_relaxed);
      }
      if constexpr (!UpQ8) {
        float f0 = float(ao0);
        float f1 = float(ao1);
        omlx_m5_fwht64_sg32(f0, f1, lane);
        smem.p2.act_bf[r_st][col0 + 0u] = bfloat(f0);
        smem.p2.act_bf[r_st][col0 + 1u] = bfloat(f1);
      } else {
        smem.p2.act_bf[r_st][col0 + 0u] = ao0;
        smem.p2.act_bf[r_st][col0 + 1u] = ao1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 2-B: Apple10 NAX BM=16 up_w [8192, 256] (low-GPR sequential A staging)
  {
    device const uint *up_sb = reinterpret_cast<device const uint *>(up_s);
    const uint st = sgi >> 1u;
    const uint ht = sgi & 1u;
    const uint act_row0 = has_r0 ? fm : 0u;
    const uint act_row1 = has_r1 ? (fm + 8u) : 0u;

    const uint u_blk = tg;
    const uint tile_n = st * 128u + u_blk * 2u + ht;
    float4 D0(0.0f);
    float4 D1(0.0f);

    for (uint g = 0u; g < GROUPS_R; ++g) {
      threadgroup const bfloat *ap0 = &smem.p2.act_bf[act_row0][g * 64u + fn];
      threadgroup const bfloat *ap1 = &smem.p2.act_bf[act_row1][g * 64u + fn];

      if constexpr (!UpQ8) {
        const uint ms0 = up_sb[ulong(g) * K + tile_n * 16u + fm];
        const uint ms1 = up_sb[ulong(g) * K + tile_n * 16u + fm + 8u];
        const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
        const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
        device const uint *wc0_u =
            reinterpret_cast<device const uint *>(
                up_w + (ulong(tile_n) * GROUPS_R + ulong(g)) * 512ul +
                ulong(fm) * 32ul) +
            ulong(q) * 2ul;
        {
          const uint u0_x = wc0_u[0ul];
          const uint u1_x = wc0_u[64ul];
          const bfloat4 b0_lo = affine_zram_mivfp4_unpack4(
              u0_x, ss0 * float(half((ms0 >> 16u) & 0xFu)), lut2);
          const bfloat4 b0_hi = affine_zram_mivfp4_unpack4(
              u1_x, ss1 * float(half((ms1 >> 16u) & 0xFu)), lut2);
          const bfloat4 b1_lo = affine_zram_mivfp4_unpack4(
              u0_x >> 16u, ss0 * float(half((ms0 >> 20u) & 0xFu)), lut2);
          const bfloat4 b1_hi = affine_zram_mivfp4_unpack4(
              u1_x >> 16u, ss1 * float(half((ms1 >> 20u) & 0xFu)), lut2);
          {
            const bfloat4 a00 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 0u) : bfloat4(0.0bf);
            const bfloat4 a01 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 16u) : bfloat4(0.0bf);
            affine_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
          }
          {
            const bfloat4 a10 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 0u) : bfloat4(0.0bf);
            const bfloat4 a11 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 16u) : bfloat4(0.0bf);
            affine_nax_mma_bm8_bf16<true>(D1, a10, a11, b0_lo, b0_hi, b1_lo, b1_hi);
          }
        }
        simdgroup_barrier(mem_flags::mem_none);
        {
          const uint u0_y = wc0_u[1ul];
          const uint u1_y = wc0_u[65ul];
          const bfloat4 b2_lo = affine_zram_mivfp4_unpack4(
              u0_y, ss0 * float(half((ms0 >> 24u) & 0xFu)), lut2);
          const bfloat4 b2_hi = affine_zram_mivfp4_unpack4(
              u1_y, ss1 * float(half((ms1 >> 24u) & 0xFu)), lut2);
          const bfloat4 b3_lo = affine_zram_mivfp4_unpack4(
              u0_y >> 16u, ss0 * float(half((ms0 >> 28u) & 0xFu)), lut2);
          const bfloat4 b3_hi = affine_zram_mivfp4_unpack4(
              u1_y >> 16u, ss1 * float(half((ms1 >> 28u) & 0xFu)), lut2);
          {
            const bfloat4 a02 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 32u) : bfloat4(0.0bf);
            const bfloat4 a03 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 48u) : bfloat4(0.0bf);
            affine_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
          }
          {
            const bfloat4 a12 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 32u) : bfloat4(0.0bf);
            const bfloat4 a13 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 48u) : bfloat4(0.0bf);
            affine_nax_mma_bm8_bf16<true>(D1, a12, a13, b2_lo, b2_hi, b3_lo, b3_hi);
          }
        }
      } else {
        device const uint2 *wc0_u2 =
            reinterpret_cast<device const uint2 *>(
                up_w + (ulong(tile_n) * GROUPS_R + ulong(g)) * 1024ul +
                ulong(fm) * 64ul) +
            ulong(q) * 2ul;
        float4 P0(0.0f);
        float4 P1(0.0f);
        float xsum_r0 = 0.0f;
        float xsum_r1 = 0.0f;
        {
          const uint2 u0_lo = wc0_u2[0ul];
          const uint2 u1_lo = wc0_u2[64ul];
          const bfloat4 b0_lo = affine_zram_q8_unpack4(u0_lo.x);
          const bfloat4 b0_hi = affine_zram_q8_unpack4(u1_lo.x);
          const bfloat4 b1_lo = affine_zram_q8_unpack4(u0_lo.y);
          const bfloat4 b1_hi = affine_zram_q8_unpack4(u1_lo.y);
          {
            const bfloat4 a00 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 0u) : bfloat4(0.0bf);
            const bfloat4 a01 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 16u) : bfloat4(0.0bf);
            const float4 s0 = float4(a00) + float4(a01);
            xsum_r0 = (s0.x + s0.y) + (s0.z + s0.w);
            affine_nax_mma_bm8_bf16<false>(P0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
          }
          {
            const bfloat4 a10 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 0u) : bfloat4(0.0bf);
            const bfloat4 a11 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 16u) : bfloat4(0.0bf);
            const float4 s1 = float4(a10) + float4(a11);
            xsum_r1 = (s1.x + s1.y) + (s1.z + s1.w);
            affine_nax_mma_bm8_bf16<false>(P1, a10, a11, b0_lo, b0_hi, b1_lo, b1_hi);
          }
        }
        {
          const uint2 u0_hi = wc0_u2[1ul];
          const uint2 u1_hi = wc0_u2[65ul];
          const bfloat4 b2_lo = affine_zram_q8_unpack4(u0_hi.x);
          const bfloat4 b2_hi = affine_zram_q8_unpack4(u1_hi.x);
          const bfloat4 b3_lo = affine_zram_q8_unpack4(u0_hi.y);
          const bfloat4 b3_hi = affine_zram_q8_unpack4(u1_hi.y);
          {
            const bfloat4 a02 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 32u) : bfloat4(0.0bf);
            const bfloat4 a03 = has_r0 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap0 + 48u) : bfloat4(0.0bf);
            const float4 s0 = float4(a02) + float4(a03);
            xsum_r0 += (s0.x + s0.y) + (s0.z + s0.w);
            xsum_r0 += simd_shuffle_xor(xsum_r0, ushort(1u));
            xsum_r0 += simd_shuffle_xor(xsum_r0, ushort(8u));
            affine_nax_mma_bm8_bf16<true>(P0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
          }
          {
            const bfloat4 a12 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 32u) : bfloat4(0.0bf);
            const bfloat4 a13 = has_r1 ? *reinterpret_cast<threadgroup const bfloat4 *>(ap1 + 48u) : bfloat4(0.0bf);
            const float4 s1 = float4(a12) + float4(a13);
            xsum_r1 += (s1.x + s1.y) + (s1.z + s1.w);
            xsum_r1 += simd_shuffle_xor(xsum_r1, ushort(1u));
            xsum_r1 += simd_shuffle_xor(xsum_r1, ushort(8u));
            affine_nax_mma_bm8_bf16<true>(P1, a12, a13, b2_lo, b2_hi, b3_lo, b3_hi);
          }
        }
        const uint4 sb4 = *reinterpret_cast<device const uint4 *>(
            up_sb + ulong(g) * K + ulong(tile_n) * 16u + fn);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          const vec<bfloat, 2> sb_p = as_type<vec<bfloat, 2>>(sb4[j]);
          D0[j] = fma(float(sb_p[0]), P0[j], fma(float(sb_p[1]), xsum_r0, D0[j]));
          D1[j] = fma(float(sb_p[0]), P1[j], fma(float(sb_p[1]), xsum_r1, D1[j]));
        }
      }
    }

    if (has_r0) {
      const uint local_h = ht * 16u + fn;
      const uint out_row = st * H + u_blk * 32u + local_h;
      const bfloat4 yv = *reinterpret_cast<device coherent(device) const bfloat4 *>(
          hc_normed + ulong(fm) * K + out_row);
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const float u = float(bfloat(D0[j]));
        const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
        smem.p2.mix_sh[fm][st][local_h + j] = bfloat(float(g_val) * float(yv[j]));
      }
    }
    if (has_r1) {
      const uint local_h = ht * 16u + fn;
      const uint out_row = st * H + u_blk * 32u + local_h;
      const bfloat4 yv = *reinterpret_cast<device coherent(device) const bfloat4 *>(
          hc_normed + ulong(fm + 8u) * K + out_row);
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const float u = float(bfloat(D1[j]));
        const bfloat g_val = bfloat(1.0f / (1.0f + metal::exp(-u)));
        smem.p2.mix_sh[fm + 8u][st][local_h + j] = bfloat(float(g_val) * float(yv[j]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sgi; r < rows; r += 8u) {
      const float mix_v =
          ((float(smem.p2.mix_sh[r][0][lane]) +
            float(smem.p2.mix_sh[r][1][lane])) +
           float(smem.p2.mix_sh[r][2][lane])) +
          float(smem.p2.mix_sh[r][3][lane]);
      const uint col = u_blk * 32u + lane;
      const bfloat out_bf = bfloat(mix_v * 0.25f);
      mixed[ulong(r) * H + col] = out_bf;
      if constexpr (EmitTap) {
        if ((p.flags & 0x8000u) != 0u) {
          const uint num_taps = (p.flags >> 16u) & 0xFFu;
          const uint tap_idx = p.flags >> 24u;
          tap_features[(ulong(r) * ulong(num_taps) + ulong(tap_idx)) * ulong(H) +
                       ulong(col)] = out_bf;
        }
      }
    }
  }
}

#define DEFINE_HC_NAX_R6_KERNEL(NAME, IMPL_FN, SMEM_T, UP_Q8, EMIT_TAP)       \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *hc_src [[buffer(0)]],                               \
      device const bfloat *delta [[buffer(1)]],                                \
      device const bfloat *nw [[buffer(2)]],                                   \
      device bfloat *hc_dst [[buffer(3)]],                                     \
      device const uchar *down_w [[buffer(4)]],                                \
      device const bfloat *down_s [[buffer(5)]],                               \
      device const bfloat *down_b [[buffer(6)]],                               \
      device const uchar *inject_w [[buffer(7)]],                              \
      device const bfloat *inject_s [[buffer(8)]],                             \
      device const bfloat *inject_b [[buffer(9)]],                             \
      device const uchar *up_w [[buffer(10)]],                                 \
      device const bfloat *up_s [[buffer(11)]],                                \
      device const bfloat *up_b [[buffer(12)]],                                \
      device atomic_uint *act_u32 [[buffer(13)]],                              \
      device bfloat *inj_buf [[buffer(14)]],                                   \
      device bfloat *mixed [[buffer(15)]],                                     \
      device atomic_uint *sync_buf [[buffer(16)]],                             \
      device coherent(device) bfloat *hc_normed [[buffer(17)]],                \
      device coherent(device) bfloat *hc_fwht [[buffer(18)]],                  \
      constant HcNaxAllParams &p [[buffer(19)]],                               \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    (void)down_b;                                                              \
    (void)up_b;                                                                \
    threadgroup SMEM_T smem;                                                   \
    threadgroup half2 lut2[256];                                               \
    IMPL_FN<UP_Q8, EMIT_TAP>(                                                  \
        hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,         \
        inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,    \
        hc_fwht, nullptr, p, smem, lut2, group, lane, sgi);                    \
  }

#define DEFINE_HC_NAX_R6_TAP_KERNEL(NAME, IMPL_FN, SMEM_T, UP_Q8)              \
  [[max_total_threads_per_threadgroup(256)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *hc_src [[buffer(0)]],                               \
      device const bfloat *delta [[buffer(1)]],                                \
      device const bfloat *nw [[buffer(2)]],                                   \
      device bfloat *hc_dst [[buffer(3)]],                                     \
      device const uchar *down_w [[buffer(4)]],                                \
      device const bfloat *down_s [[buffer(5)]],                               \
      device const bfloat *down_b [[buffer(6)]],                               \
      device const uchar *inject_w [[buffer(7)]],                              \
      device const bfloat *inject_s [[buffer(8)]],                             \
      device const bfloat *inject_b [[buffer(9)]],                             \
      device const uchar *up_w [[buffer(10)]],                                 \
      device const bfloat *up_s [[buffer(11)]],                                \
      device const bfloat *up_b [[buffer(12)]],                                \
      device atomic_uint *act_u32 [[buffer(13)]],                              \
      device bfloat *inj_buf [[buffer(14)]],                                   \
      device bfloat *mixed [[buffer(15)]],                                     \
      device atomic_uint *sync_buf [[buffer(16)]],                             \
      device coherent(device) bfloat *hc_normed [[buffer(17)]],                \
      device coherent(device) bfloat *hc_fwht [[buffer(18)]],                  \
      device bfloat *tap_features [[buffer(19)]],                              \
      constant HcNaxAllParams &p [[buffer(20)]],                               \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgi [[simdgroup_index_in_threadgroup]]) {                           \
    (void)down_b;                                                              \
    (void)up_b;                                                                \
    threadgroup SMEM_T smem;                                                   \
    threadgroup half2 lut2[256];                                               \
    IMPL_FN<UP_Q8, true>(                                                      \
        hc_src, delta, nw, hc_dst, down_w, down_s, inject_w, inject_s,         \
        inject_b, up_w, up_s, act_u32, inj_buf, mixed, sync_buf, hc_normed,    \
        hc_fwht, tap_features, p, smem, lut2, group, lane, sgi);               \
  }

DEFINE_HC_NAX_R6_KERNEL(
    omlx_m5_qwen4_hc_all_mivfp4_fwht_h2048_r256_nax_bm8_t256_r6,
    hc_nax_all_h2048_r256_bm8_t256_r6_impl, HcNaxBm8H2048Smem, false, false)
DEFINE_HC_NAX_R6_TAP_KERNEL(
    omlx_m5_qwen4_hc_all_mivfp4_fwht_tap_h2048_r256_nax_bm8_t256_r6,
    hc_nax_all_h2048_r256_bm8_t256_r6_impl, HcNaxBm8H2048Smem, false)
DEFINE_HC_NAX_R6_KERNEL(
    omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_h2048_r256_nax_bm8_t256_r6,
    hc_nax_all_h2048_r256_bm8_t256_r6_impl, HcNaxBm8H2048Smem, true, false)
DEFINE_HC_NAX_R6_TAP_KERNEL(
    omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_tap_h2048_r256_nax_bm8_t256_r6,
    hc_nax_all_h2048_r256_bm8_t256_r6_impl, HcNaxBm8H2048Smem, true)
DEFINE_HC_NAX_R6_KERNEL(
    omlx_m5_qwen4_hc_all_mivfp4_fwht_h2048_r256_nax_bm16_t256_r6,
    hc_nax_all_h2048_r256_bm16_t256_r6_impl, HcNaxBm16H2048SmemR6, false, false)
DEFINE_HC_NAX_R6_TAP_KERNEL(
    omlx_m5_qwen4_hc_all_mivfp4_fwht_tap_h2048_r256_nax_bm16_t256_r6,
    hc_nax_all_h2048_r256_bm16_t256_r6_impl, HcNaxBm16H2048SmemR6, false)
DEFINE_HC_NAX_R6_KERNEL(
    omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_h2048_r256_nax_bm16_t256_r6,
    hc_nax_all_h2048_r256_bm16_t256_r6_impl, HcNaxBm16H2048SmemR6, true, false)
DEFINE_HC_NAX_R6_TAP_KERNEL(
    omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_tap_h2048_r256_nax_bm16_t256_r6,
    hc_nax_all_h2048_r256_bm16_t256_r6_impl, HcNaxBm16H2048SmemR6, true)

#undef DEFINE_HC_NAX_R6_KERNEL
#undef DEFINE_HC_NAX_R6_TAP_KERNEL

// ============================================================================
// [MODEL:Qwen3.8-27B] Stage 9 (WI9.2a / WI9.3a): M=16 MLP Roofline-Squeezed Kernels
// ============================================================================

template <uint Codebook, uint SK, bool FuseNorm>
inline void affine_nax_mivfp4_zram_swiglu64_bm16_fwht_v2_impl(
    device const bfloat *x,
    device const bfloat *norm_w,
    device const uint *rms_sq_buf,
    device const uchar *g_codes,
    device const uint *g_sb_tiled,
    device const uchar *u_codes,
    device const uint *u_sb_tiled,
    device bfloat *y,
    constant AffineNaxParams &p,
    threadgroup float *smem_f,
    threadgroup const half2 *miv_lut,
    uint lane,
    uint sg,
    uint3 tg,
    threadgroup float *tg_inv_rms,
    uint sq_slot_base,
    float eps,
    float w_off) {
  constexpr uint BM = 16u;
  constexpr uint kBK = 64u;
  const uint rb = tg.y * BM;
  const uint sg_n = sg & 3u;
  const uint sg_k = sg >> 2u;
  const uint tile_n = tg.x * 4u + sg_n;
  const uint n0 = tile_n * 16u;
  if (rb >= p.rows || tg.x * 64u >= p.n) return;

  if constexpr (FuseNorm) {
    affine_nax_init_inv_rms16(rms_sq_buf, sq_slot_base, rb, p.rows, p.k, eps,
                              tg_inv_rms, sg * 32u + lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint groups = p.k / kBK;
  const uint g0 = (sg_k * groups) / SK;
  const uint g1 = ((sg_k + 1u) * groups) / SK;
  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint q = ((qid & 2u) | (lane & 1u));
  const uint fn = q * 4u;

  const ulong tbase = ulong(tile_n) * ulong(groups);
  const bool has_w0 = (n0 + fm < p.n);
  const bool has_w1 = (n0 + fm + 8u < p.n);
  const ulong gc_base_u2 = tbase * 64ul + ulong(fm) * 4ul + ulong(q) + ulong(g0) * 64ul;
  device const uint2 *gc = reinterpret_cast<device const uint2 *>(g_codes) + gc_base_u2;
  device const uint2 *uc = reinterpret_cast<device const uint2 *>(u_codes) + gc_base_u2;
  const ulong swi_sb_stride = (p.padded_n != 0u) ? ulong(p.padded_n) : 16ul;
  const ulong sb_init_off =
      ((p.padded_n != 0u) ? ulong(n0 + fm) : (tbase * 16ul + ulong(fm))) +
      ulong(g0) * swi_sb_stride;
  device const uint *gsb = g_sb_tiled + sb_init_off;
  device const uint *usb = u_sb_tiled + sb_init_off;

  const uint row0 = rb + fm;
  const bool has_r0 = (row0 < p.rows);
  const bool has_r1 = (row0 + 8u < p.rows);
  device const bfloat *x_p = x + ulong(row0) * p.k + ulong(g0) * kBK + fn;
  device const bfloat *nw_p = FuseNorm ? (norm_w + ulong(g0) * kBK + fn) : nullptr;
  const float norm_s0 = (FuseNorm && has_r0) ? tg_inv_rms[fm] : 0.0f;
  const float norm_s1 = (FuseNorm && has_r1) ? tg_inv_rms[fm + 8u] : 0.0f;
  const ulong x_r8 = ulong(8u) * ulong(p.k);

  vec<float, 8> Dg(0.0f), Du(0.0f);
  #pragma clang loop unroll(disable)
  for (uint rem = g1 - g0; rem > 0u;
       --rem, x_p += kBK, gc += 64ul, uc += 64ul,
       gsb += swi_sb_stride, usb += swi_sb_stride) {
    const uint2 gu0 = has_w0 ? gc[0ul] : uint2(0u);
    const uint2 gu1 = has_w1 ? gc[32ul] : uint2(0u);
    const uint gms0 = has_w0 ? gsb[0ul] : 0u;
    const uint gms1 = has_w1 ? gsb[8ul] : 0u;
    const float gss0 = omlx_m5_mivfp4_super_scale_f32(gms0);
    const float gss1 = omlx_m5_mivfp4_super_scale_f32(gms1);
    const uint2 uu0 = has_w0 ? uc[0ul] : uint2(0u);
    const uint2 uu1 = has_w1 ? uc[32ul] : uint2(0u);
    const uint ums0 = has_w0 ? usb[0ul] : 0u;
    const uint ums1 = has_w1 ? usb[8ul] : 0u;
    const float uss0 = omlx_m5_mivfp4_super_scale_f32(ums0);
    const float uss1 = omlx_m5_mivfp4_super_scale_f32(ums1);
    {
      const bfloat4 r00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
      const bfloat4 r01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
      const bfloat4 r10 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 0u) : bfloat4(0.0bf);
      const bfloat4 r11 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 16u) : bfloat4(0.0bf);
      bfloat4 a00 = r00, a01 = r01, a10 = r10, a11 = r11;
      if constexpr (FuseNorm) {
        const float4 nw0 = float4(*reinterpret_cast<device const bfloat4 *>(nw_p + 0u)) + w_off;
        const float4 nw1 = float4(*reinterpret_cast<device const bfloat4 *>(nw_p + 16u)) + w_off;
        a00 = bfloat4(float4(r00) * norm_s0 * nw0);
        a01 = bfloat4(float4(r01) * norm_s0 * nw1);
        a10 = bfloat4(float4(r10) * norm_s1 * nw0);
        a11 = bfloat4(float4(r11) * norm_s1 * nw1);
      }
      affine_nax_mma_bm16_bf16<true>(
          Dg, a00, a10, a01, a11,
          affine_zram_mivfp4_unpack4(gu0.x, gss0 * float((gms0 >> 16u) & 0xFu), miv_lut),
          affine_zram_mivfp4_unpack4(gu1.x, gss1 * float((gms1 >> 16u) & 0xFu), miv_lut),
          affine_zram_mivfp4_unpack4(gu0.x >> 16u, gss0 * float((gms0 >> 20u) & 0xFu), miv_lut),
          affine_zram_mivfp4_unpack4(gu1.x >> 16u, gss1 * float((gms1 >> 20u) & 0xFu), miv_lut));
      affine_nax_mma_bm16_bf16<true>(
          Du, a00, a10, a01, a11,
          affine_zram_mivfp4_unpack4(uu0.x, uss0 * float((ums0 >> 16u) & 0xFu), miv_lut),
          affine_zram_mivfp4_unpack4(uu1.x, uss1 * float((ums1 >> 16u) & 0xFu), miv_lut),
          affine_zram_mivfp4_unpack4(uu0.x >> 16u, uss0 * float((ums0 >> 20u) & 0xFu), miv_lut),
          affine_zram_mivfp4_unpack4(uu1.x >> 16u, uss1 * float((ums1 >> 20u) & 0xFu), miv_lut));
    }
    {
      const bfloat4 r02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
      const bfloat4 r03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
      const bfloat4 r12 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 32u) : bfloat4(0.0bf);
      const bfloat4 r13 = has_r1 ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 48u) : bfloat4(0.0bf);
      bfloat4 a02 = r02, a03 = r03, a12 = r12, a13 = r13;
      if constexpr (FuseNorm) {
        const float4 nw2 = float4(*reinterpret_cast<device const bfloat4 *>(nw_p + 32u)) + w_off;
        const float4 nw3 = float4(*reinterpret_cast<device const bfloat4 *>(nw_p + 48u)) + w_off;
        a02 = bfloat4(float4(r02) * norm_s0 * nw2);
        a03 = bfloat4(float4(r03) * norm_s0 * nw3);
        a12 = bfloat4(float4(r12) * norm_s1 * nw2);
        a13 = bfloat4(float4(r13) * norm_s1 * nw3);
      }
      affine_nax_mma_bm16_bf16<true>(
          Dg, a02, a12, a03, a13,
          affine_zram_mivfp4_unpack4(gu0.y, gss0 * float((gms0 >> 24u) & 0xFu), miv_lut),
          affine_zram_mivfp4_unpack4(gu1.y, gss1 * float((gms1 >> 24u) & 0xFu), miv_lut),
          affine_zram_mivfp4_unpack4(gu0.y >> 16u, gss0 * float((gms0 >> 28u) & 0xFu), miv_lut),
          affine_zram_mivfp4_unpack4(gu1.y >> 16u, gss1 * float((gms1 >> 28u) & 0xFu), miv_lut));
      affine_nax_mma_bm16_bf16<true>(
          Du, a02, a12, a03, a13,
          affine_zram_mivfp4_unpack4(uu0.y, uss0 * float((ums0 >> 24u) & 0xFu), miv_lut),
          affine_zram_mivfp4_unpack4(uu1.y, uss1 * float((ums1 >> 24u) & 0xFu), miv_lut),
          affine_zram_mivfp4_unpack4(uu0.y >> 16u, uss0 * float((ums0 >> 28u) & 0xFu), miv_lut),
          affine_zram_mivfp4_unpack4(uu1.y >> 16u, uss1 * float((ums1 >> 28u) & 0xFu), miv_lut));
    }
    if constexpr (FuseNorm) {
      nw_p += kBK;
    }
  }

  if constexpr (SK > 1u) {
    auto reduce_vec8 = [&](thread vec<float, 8> &V) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_k > 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i)
          smem_f[((sg_n * (SK - 1u) + (sg_k - 1u)) * 8u + i) * 32u + lane] = V[i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_k == 0u) {
        for (uint s = 1u; s < SK; ++s) {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 8u; ++i)
            V[i] += smem_f[((sg_n * (SK - 1u) + (s - 1u)) * 8u + i) * 32u + lane];
        }
      }
    };
    reduce_vec8(Dg);
    reduce_vec8(Du);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_k == 0u) {
    const uint c_local = sg_n * 16u + fn;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      smem_f[fm * 64u + c_local + i] =
          float(bfloat(nax_silu_f32(float(bfloat(Dg[i]))) * float(bfloat(Du[i]))));
      smem_f[(fm + 8u) * 64u + c_local + i] =
          float(bfloat(nax_silu_f32(float(bfloat(Dg[4u + i]))) * float(bfloat(Du[4u + i]))));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint rows_this = min(BM, p.rows - rb);
  constexpr uint kTotalSgs = 4u * SK;
  for (uint r = sg; r < rows_this; r += kTotalSgs) {
    float v0 = smem_f[r * 64u + lane * 2u];
    float v1 = smem_f[r * 64u + lane * 2u + 1u];
    omlx_m5_fwht64_sg32(v0, v1, lane);
    device bfloat *dst = y + ulong(rb + r) * p.n + tg.x * 64u;
    dst[lane * 2u] = bfloat(v0);
    dst[lane * 2u + 1u] = bfloat(v1);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_affine_nax_mivfp4_gauss_zram_swiglu64_bm16_sk2_fwht64_norm_v2(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *norm_w [[buffer(1)]],
    device const uint *rms_sq_buf [[buffer(2)]],
    device const uchar *g_codes [[buffer(3)]],
    device const uint *g_sb_tiled [[buffer(4)]],
    device const uchar *u_codes [[buffer(5)]],
    device const uint *u_sb_tiled [[buffer(6)]],
    device bfloat *y [[buffer(7)]],
    constant AffineNaxNormParams &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup union { float buf[1024u]; half2 lut[256u]; } smem;
  threadgroup float tg_inv_rms[16u];
  affine_mivfp4_init_lut2<1u, 256u>(smem.lut, sg * 32u + lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  affine_nax_mivfp4_zram_swiglu64_bm16_fwht_v2_impl<1u, 2u, true>(
      x, norm_w, rms_sq_buf, g_codes, g_sb_tiled, u_codes, u_sb_tiled, y,
      p.base, smem.buf, smem.lut, lane, sg, tg, tg_inv_rms, p.sq_slot_base,
      p.eps, p.w_off);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_affine_nax_mivfp4_gauss_zram_swiglu64_bm16_sk2_fwht64_v2(
    device const bfloat *x [[buffer(0)]],
    device const uchar *g_codes [[buffer(1)]],
    device const uint *g_sb_tiled [[buffer(2)]],
    device const uchar *u_codes [[buffer(3)]],
    device const uint *u_sb_tiled [[buffer(4)]],
    device bfloat *y [[buffer(5)]],
    constant AffineNaxParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup union { float buf[1024u]; half2 lut[256u]; } smem;
  affine_mivfp4_init_lut2<1u, 256u>(smem.lut, sg * 32u + lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  affine_nax_mivfp4_zram_swiglu64_bm16_fwht_v2_impl<1u, 2u, false>(
      x, nullptr, nullptr, g_codes, g_sb_tiled, u_codes, u_sb_tiled, y,
      p, smem.buf, smem.lut, lane, sg, tg, nullptr, 0u, 0.0f, 0.0f);
}

template <bool AddSq>
inline void affine_nax_mivfp4_gauss_zram_bm16_bn32_sk8_v2_impl(
    device const bfloat *x,
    device const uchar *codes,
    device const uint *sb_tiled,
    device bfloat *y,
    device atomic_uint *rms_sq_buf,
    constant AffineNaxParams &p,
    uint sq_slot_base,
    threadgroup float *parts,
    threadgroup half2 *lut,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint SK = 8u;
  constexpr uint kBK = 64u;
  constexpr uint kBN_STORED = 16u;
  const uint rb = tg.y * 16u;
  const uint tile_n0 = tg.x * 2u;
  const uint local_n0 = tile_n0 * 16u;
  if (rb >= p.rows || local_n0 >= p.n) return;

  const uint groups = p.k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;
  const uint qid = lane >> 2u;
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint q = ((qid & 2u) | (lane & 1u));
  const uint fn = q * 4u;

  const ulong tbase0 = ulong(tile_n0) * ulong(groups);
  const uint sb_step = (p.padded_n != 0u) ? p.padded_n : kBN_STORED;
  const uint row0 = rb + fm;
  const uint mask =
      ((local_n0 + fm < p.n) ? 1u : 0u) |
      ((local_n0 + fm + 8u < p.n) ? 2u : 0u) |
      ((row0 < p.rows) ? 4u : 0u) |
      ((row0 + 8u < p.rows) ? 8u : 0u) |
      ((local_n0 + 16u + fm < p.n) ? 16u : 0u) |
      ((local_n0 + 16u + fm + 8u < p.n) ? 32u : 0u);

  device const uint2 *wc0_u2 =
      reinterpret_cast<device const uint2 *>(codes + tbase0 * 512ul + ulong(fm) * 32ul) +
      ulong(q) + ulong(g0) * 64ul;
  device const uint2 *wc1_u2 = wc0_u2 + ulong(groups) * 64ul;
  device const uint *wsb0_p =
      ((p.padded_n != 0u) ? (sb_tiled + local_n0 + fm)
                          : (sb_tiled + tbase0 * 16ul + fm)) +
      ulong(g0) * ulong(sb_step);
  device const uint *wsb1_p =
      wsb0_p + ((p.padded_n != 0u) ? 16ul : (ulong(groups) * 16ul));
  device const bfloat *x_p = x + ulong(row0) * p.k + ulong(g0) * kBK + fn;
  const ulong x_r8 = ulong(8u) * ulong(p.k);

  vec<float, 8> D0(0.0f), D1(0.0f);
  #pragma clang loop unroll(disable)
  for (uint rem = g1 - g0; rem > 0u;
       --rem, x_p += kBK, wc0_u2 += 64ul, wc1_u2 += 64ul,
       wsb0_p += sb_step, wsb1_p += sb_step) {
    const uint ms0 = ((mask & 1u) != 0u) ? wsb0_p[0ul] : 0u;
    const uint ms1 = ((mask & 2u) != 0u) ? wsb0_p[8ul] : 0u;
    const uint ms2 = ((mask & 16u) != 0u) ? wsb1_p[0ul] : 0u;
    const uint ms3 = ((mask & 32u) != 0u) ? wsb1_p[8ul] : 0u;
    const float ss0 = omlx_m5_mivfp4_super_scale_f32(ms0);
    const float ss1 = omlx_m5_mivfp4_super_scale_f32(ms1);
    const float ss2 = omlx_m5_mivfp4_super_scale_f32(ms2);
    const float ss3 = omlx_m5_mivfp4_super_scale_f32(ms3);
    const uint2 u0 = ((mask & 1u) != 0u) ? wc0_u2[0ul] : uint2(0u);
    const uint2 u1 = ((mask & 2u) != 0u) ? wc0_u2[32ul] : uint2(0u);
    const uint2 u2 = ((mask & 16u) != 0u) ? wc1_u2[0ul] : uint2(0u);
    const uint2 u3 = ((mask & 32u) != 0u) ? wc1_u2[32ul] : uint2(0u);
    {
      const bfloat4 a00 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
      const bfloat4 a01 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
      const bfloat4 a10 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 0u) : bfloat4(0.0bf);
      const bfloat4 a11 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 16u) : bfloat4(0.0bf);
      affine_nax_mma_bm16_bf16<true>(
          D0, a00, a10, a01, a11,
          affine_zram_mivfp4_unpack4(u0.x, ss0 * float((ms0 >> 16u) & 0xFu), lut),
          affine_zram_mivfp4_unpack4(u1.x, ss1 * float((ms1 >> 16u) & 0xFu), lut),
          affine_zram_mivfp4_unpack4(u0.x >> 16u, ss0 * float((ms0 >> 20u) & 0xFu), lut),
          affine_zram_mivfp4_unpack4(u1.x >> 16u, ss1 * float((ms1 >> 20u) & 0xFu), lut));
      if ((mask & 16u) != 0u) {
        affine_nax_mma_bm16_bf16<true>(
            D1, a00, a10, a01, a11,
            affine_zram_mivfp4_unpack4(u2.x, ss2 * float((ms2 >> 16u) & 0xFu), lut),
            affine_zram_mivfp4_unpack4(u3.x, ss3 * float((ms3 >> 16u) & 0xFu), lut),
            affine_zram_mivfp4_unpack4(u2.x >> 16u, ss2 * float((ms2 >> 20u) & 0xFu), lut),
            affine_zram_mivfp4_unpack4(u3.x >> 16u, ss3 * float((ms3 >> 20u) & 0xFu), lut));
      }
    }
    {
      const bfloat4 a02 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
      const bfloat4 a03 = ((mask & 4u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);
      const bfloat4 a12 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 32u) : bfloat4(0.0bf);
      const bfloat4 a13 = ((mask & 8u) != 0u) ? *reinterpret_cast<device const bfloat4 *>(x_p + x_r8 + 48u) : bfloat4(0.0bf);
      affine_nax_mma_bm16_bf16<true>(
          D0, a02, a12, a03, a13,
          affine_zram_mivfp4_unpack4(u0.y, ss0 * float((ms0 >> 24u) & 0xFu), lut),
          affine_zram_mivfp4_unpack4(u1.y, ss1 * float((ms1 >> 24u) & 0xFu), lut),
          affine_zram_mivfp4_unpack4(u0.y >> 16u, ss0 * float((ms0 >> 28u) & 0xFu), lut),
          affine_zram_mivfp4_unpack4(u1.y >> 16u, ss1 * float((ms1 >> 28u) & 0xFu), lut));
      if ((mask & 16u) != 0u) {
        affine_nax_mma_bm16_bf16<true>(
            D1, a02, a12, a03, a13,
            affine_zram_mivfp4_unpack4(u2.y, ss2 * float((ms2 >> 24u) & 0xFu), lut),
            affine_zram_mivfp4_unpack4(u3.y, ss3 * float((ms3 >> 24u) & 0xFu), lut),
            affine_zram_mivfp4_unpack4(u2.y >> 16u, ss2 * float((ms2 >> 28u) & 0xFu), lut),
            affine_zram_mivfp4_unpack4(u3.y >> 16u, ss3 * float((ms3 >> 28u) & 0xFu), lut));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg > 0u) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) parts[((sg - 1u) * 8u + i) * 32u + lane] = D0[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    for (uint s = 1u; s < SK; ++s) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) D0[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg > 0u) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) parts[((sg - 1u) * 8u + i) * 32u + lane] = D1[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    for (uint s = 1u; s < SK; ++s) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) D1[i] += parts[((s - 1u) * 8u + i) * 32u + lane];
    }
    const uint post_qid = lane >> 2u;
    const uint post_fm = ((post_qid & 4u) | ((lane >> 1u) & 3u));
    const uint post_fn = (((post_qid & 2u) | (lane & 1u)) * 4u);
    const uint r_lo = rb + post_fm;
    const bool aligned_n = ((p.n & 3u) == 0u);
    const uint c0 = local_n0 + post_fn;
    const uint c1 = local_n0 + 16u + post_fn;
    if constexpr (AddSq) {
      float sq0 = affine_nax_add_sq_store4(y, p.n, c0, c0, p.n, r_lo, p.rows,
                                           float4(D0[0], D0[1], D0[2], D0[3]), aligned_n);
      sq0 += affine_nax_add_sq_store4(y, p.n, c1, c1, p.n, r_lo, p.rows,
                                      float4(D1[0], D1[1], D1[2], D1[3]), aligned_n);
      float sq1 = affine_nax_add_sq_store4(y, p.n, c0, c0, p.n, r_lo + 8u, p.rows,
                                           float4(D0[4], D0[5], D0[6], D0[7]), aligned_n);
      sq1 += affine_nax_add_sq_store4(y, p.n, c1, c1, p.n, r_lo + 8u, p.rows,
                                      float4(D1[4], D1[5], D1[6], D1[7]), aligned_n);
      sq0 += simd_shuffle_xor(sq0, ushort(1u));
      sq0 += simd_shuffle_xor(sq0, ushort(8u));
      sq1 += simd_shuffle_xor(sq1, ushort(1u));
      sq1 += simd_shuffle_xor(sq1, ushort(8u));
      if ((lane & 9u) == 0u) {
        if (r_lo < p.rows) affine_nax_rms_sq_atomic_add(rms_sq_buf, sq_slot_base + r_lo, sq0);
        if (r_lo + 8u < p.rows) affine_nax_rms_sq_atomic_add(rms_sq_buf, sq_slot_base + r_lo + 8u, sq1);
      }
    } else {
      auto store4_direct = [&](uint row, uint col, float v0, float v1, float v2, float v3) {
        if (row >= p.rows || col >= p.n) return;
        const bfloat4 out_b = bfloat4(float4(v0, v1, v2, v3));
        if (aligned_n && col + 3u < p.n) {
          *reinterpret_cast<device bfloat4 *>(y + ulong(row) * p.n + col) = out_b;
        } else {
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 4u; ++j) {
            if (col + j < p.n) y[ulong(row) * p.n + col + j] = out_b[j];
          }
        }
      };
      store4_direct(r_lo, c0, D0[0], D0[1], D0[2], D0[3]);
      store4_direct(r_lo, c1, D1[0], D1[1], D1[2], D1[3]);
      store4_direct(r_lo + 8u, c0, D0[4], D0[5], D0[6], D0[7]);
      store4_direct(r_lo + 8u, c1, D1[4], D1[5], D1[6], D1[7]);
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bn32_bns16_sk8_add_sq_v2(
    device const bfloat *x [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const uint *sb_tiled [[buffer(2)]],
    device bfloat *y [[buffer(3)]],
    device atomic_uint *rms_sq_buf [[buffer(4)]],
    constant AffineNaxAddSqParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup union { float parts[1792u]; half2 lut[256u]; } smem;
  affine_mivfp4_init_lut2<1u, 256u>(smem.lut, sg * 32u + lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  affine_nax_mivfp4_gauss_zram_bm16_bn32_sk8_v2_impl<true>(
      x, codes, sb_tiled, y, rms_sq_buf, p.base, p.sq_slot_base,
      smem.parts, smem.lut, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_affine_nax_mivfp4_gauss_zram_bm16_bn32_bns16_sk8_v2(
    device const bfloat *x [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const uint *sb_tiled [[buffer(2)]],
    device bfloat *y [[buffer(3)]],
    constant AffineNaxParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup union { float parts[1792u]; half2 lut[256u]; } smem;
  affine_mivfp4_init_lut2<1u, 256u>(smem.lut, sg * 32u + lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  affine_nax_mivfp4_gauss_zram_bm16_bn32_sk8_v2_impl<false>(
      x, codes, sb_tiled, y, nullptr, p, 0u,
      smem.parts, smem.lut, lane, sg, tg);
}
