// Standalone Stage 9 Step 9-6a diagnostic kernels for affine_nax BM=8 linear
// occupancy sensitivity (TG SRAM sweep), L2 flush, and dummy barrier baseline.
// NOT linked into omlx_m5_qwen_forward_resources and NEVER loaded by
// ninfer-metal-serve.
#include "common_math.h"
#include "fp4_codec.h"
#include "fwht64.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct AffineNaxParams {
  uint n;
  uint k;
  uint mp;
  uint rows;
  uint padded_n;
  uint sk;
};

struct AffineNaxHybridConcat4Params {
  uint n0;
  uint n1;
  uint n2;
  uint n3;
  uint k;
  uint rows;
  uint packed_bits;
  uint sb_layout_mask;
};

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

template <uint Codebook, uint NumThreads>
inline void affine_mivfp4_init_lut2(threadgroup half2 *lut2, uint tid) {
  #pragma clang loop unroll(full)
  for (uint idx = tid; idx < 256u; idx += NumThreads) {
    lut2[idx] = half2(
        half(omlx_m5_mivfp4_decode_unit_f32<Codebook>(idx & 0xFu)),
        half(omlx_m5_mivfp4_decode_unit_f32<Codebook>(idx >> 4u)));
  }
}

__attribute__((always_inline))
inline bfloat4 affine_zram_mivfp4_unpack4(
    uint h16, float s, threadgroup const half2 *miv_lut) {
  const half2 p0 = miv_lut[h16 & 0xFFu];
  const half2 p1 = miv_lut[(h16 >> 8u) & 0xFFu];
  return bfloat4(float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y)) * s);
}

__attribute__((always_inline))
inline bfloat4 affine_zram_q8_unpack4(uint w32) {
  const uchar4 bytes = as_type<uchar4>(w32);
  return bfloat4(bfloat(bytes.x), bfloat(bytes.y), bfloat(bytes.z), bfloat(bytes.w));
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

template <uint BN_STORED, uint SK, bool IsQ8>
inline void s96a_bm8_apple9_fallback(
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
  constexpr uint kBK = 64u;
  const uint local_n0 = tile_n * 16u;
  if (rb >= rows || local_n0 >= part_n) return;

  const uint groups = k / kBK;
  const uint g0 = (sg * groups) / SK;
  const uint g1 = ((sg + 1u) * groups) / SK;

  const uint q = lane & 3u;
  const uint c8 = lane >> 2u;
  const uint stored_tile_n = local_n0 / BN_STORED;
  const uint rn_base = local_n0 % BN_STORED;
  const ulong tbase = ulong(stored_tile_n) * ulong(groups);
  const ulong g_sb_stride =
      (sb_stride_n != 0u) ? ulong(sb_stride_n) : ulong(BN_STORED);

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
            p_dot = dot(float4(bx0), float4(affine_zram_mivfp4_unpack4(u.x, ss * float(half((ms >> 16u) & 0xFu)), miv_lut)));
            p_dot += dot(float4(bx1), float4(affine_zram_mivfp4_unpack4(u.x >> 16u, ss * float(half((ms >> 20u) & 0xFu)), miv_lut)));
            p_dot += dot(float4(bx2), float4(affine_zram_mivfp4_unpack4(u.y, ss * float(half((ms >> 24u) & 0xFu)), miv_lut)));
            p_dot += dot(float4(bx3), float4(affine_zram_mivfp4_unpack4(u.y >> 16u, ss * float(half((ms >> 28u) & 0xFu)), miv_lut)));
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

template <uint BN_STORED, uint SK>
inline void s96a_mivfp4_zram_bm8_core(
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
  if (!affine_has_apple10_nax_layout()) {
    s96a_bm8_apple9_fallback<BN_STORED, SK, false>(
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
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint q = ((qid & 2u) | (lane & 1u));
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

  float4 D0(0.0f);

  for (uint g = g0; g < g1;
       ++g, x_p += kBK, wc0_u += g_code_u_stride, wsb0_p += g_sb_stride) {
    bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
    bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
    bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
    bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);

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

template <uint BN_STORED, uint SK>
inline void s96a_q8_zram_bm8_core(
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
  if (!affine_has_apple10_nax_layout()) {
    s96a_bm8_apple9_fallback<BN_STORED, SK, true>(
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
  const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
  const uint q = ((qid & 2u) | (lane & 1u));
  const uint fn = q * 4u;

  const uint stored_tile_n = local_n0 / BN_STORED;
  const uint rn_base = local_n0 % BN_STORED;
  const ulong tbase = ulong(stored_tile_n) * ulong(groups);
  const ulong g_code_u2_stride = ulong(BN_STORED) * 8ul;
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

  float4 D0(0.0f);

  for (uint g = g0; g < g1;
       ++g, x_p += kBK, wc0_u2 += g_code_u2_stride, wsb_p += g_sb_stride) {
    bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 0u) : bfloat4(0.0bf);
    bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 16u) : bfloat4(0.0bf);
    bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 32u) : bfloat4(0.0bf);
    bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(x_p + 48u) : bfloat4(0.0bf);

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

#define DEFINE_S96A_HC4(NAME, PAD_WORDS)                                        \
  [[max_total_threads_per_threadgroup(256u)]]                                   \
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
    threadgroup union { float parts[896u]; half2 lut[256u]; } smem;             \
    threadgroup uint tg_pad[(PAD_WORDS) > 0u ? (PAD_WORDS) : 1u];               \
    const uint tid = sg * 32u + lane;                                           \
    if ((PAD_WORDS) > 0u) {                                                     \
      if (tid == 0u) { tg_pad[0] = tg.x; }                                      \
    }                                                                           \
    const uint t0 = (p.n0 + 15u) >> 4u;                                         \
    const uint t1 = (p.n1 + 15u) >> 4u;                                         \
    const uint t2 = (p.n2 + 15u) >> 4u;                                         \
    device const uchar *codes = c0;                                             \
    device const uint *sb = sb0;                                                \
    device bfloat *out_y = out0;                                                \
    uint local_tile = tg.x;                                                     \
    uint part_n = p.n0;                                                         \
    uint part_idx = 0u;                                                         \
    if (tg.x < t0) {                                                            \
    } else if (tg.x < t0 + t1) {                                                \
      codes = c1; sb = sb1; out_y = out1;                                       \
      local_tile = tg.x - t0; part_n = p.n1; part_idx = 1u;                     \
    } else if (tg.x < t0 + t1 + t2) {                                           \
      codes = c2; sb = sb2; out_y = out2;                                       \
      local_tile = tg.x - t0 - t1; part_n = p.n2; part_idx = 2u;                \
    } else {                                                                    \
      codes = c3; sb = sb3; out_y = out3;                                       \
      local_tile = tg.x - t0 - t1 - t2; part_n = p.n3; part_idx = 3u;           \
    }                                                                           \
    const uint rb = tg.y * 8u;                                                  \
    if (rb >= p.rows || local_tile * 16u >= part_n) return;                     \
    const uint part_bits = (p.packed_bits >> (part_idx * 8u)) & 0xFFu;          \
    const uint sb_stride_n =                                                    \
        (((p.sb_layout_mask >> part_idx) & 1u) != 0u) ? ((part_n + 15u) & ~15u) : 0u; \
    if (part_bits == 8u) {                                                      \
      s96a_q8_zram_bm8_core<16u, 8u>(                                           \
          x, codes, sb, out_y, part_n, p.k, p.rows, local_tile,                 \
          local_tile * 16u, part_n, sb_stride_n, smem.parts, lane, sg, rb);     \
    } else {                                                                    \
      if (part_bits == 40u) {                                                   \
        affine_mivfp4_init_lut2<0u, 256u>(smem.lut, tid);                       \
      } else {                                                                  \
        affine_mivfp4_init_lut2<1u, 256u>(smem.lut, tid);                       \
      }                                                                         \
      threadgroup_barrier(mem_flags::mem_threadgroup);                          \
      s96a_mivfp4_zram_bm8_core<16u, 8u>(                                       \
          x, codes, sb, out_y, part_n, p.k, p.rows, local_tile,                 \
          local_tile * 16u, part_n, sb_stride_n, smem.parts, smem.lut,          \
          lane, sg, rb);                                                        \
    }                                                                           \
    if ((PAD_WORDS) > 0u) {                                                     \
      if (p.rows == 0xFFFFFFFFu) {                                              \
        out0[0] = bfloat(float(tg_pad[(PAD_WORDS) - 1u] + tg_pad[tid % (PAD_WORDS)])); \
      }                                                                         \
    }                                                                           \
  }

#define DEFINE_S96A_MIV(NAME, PAD_WORDS)                                        \
  [[max_total_threads_per_threadgroup(256u)]]                                   \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_tiled [[buffer(2)]],                                \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxParams &p [[buffer(4)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup union { float parts[896u]; half2 lut[256u]; } smem;             \
    threadgroup uint tg_pad[(PAD_WORDS) > 0u ? (PAD_WORDS) : 1u];               \
    const uint tid = sg * 32u + lane;                                           \
    if ((PAD_WORDS) > 0u) {                                                     \
      if (tid == 0u) { tg_pad[0] = tg.x; }                                      \
    }                                                                           \
    affine_mivfp4_init_lut2<1u, 256u>(smem.lut, tid);                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    s96a_mivfp4_zram_bm8_core<16u, 8u>(                                         \
        x, codes, sb_tiled, y, p.n, p.k, p.rows, tg.x, tg.x * 16u, p.n,         \
        p.padded_n, smem.parts, smem.lut, lane, sg, tg.y * 8u);                 \
    if ((PAD_WORDS) > 0u) {                                                     \
      if (p.rows == 0xFFFFFFFFu) {                                              \
        y[0] = bfloat(float(tg_pad[(PAD_WORDS) - 1u] + tg_pad[tid % (PAD_WORDS)])); \
      }                                                                         \
    }                                                                           \
  }

#define DEFINE_S96A_Q8(NAME, PAD_WORDS)                                         \
  [[max_total_threads_per_threadgroup(256u)]]                                   \
  kernel void NAME(                                                             \
      device const bfloat *x [[buffer(0)]],                                     \
      device const uchar *codes [[buffer(1)]],                                  \
      device const uint *sb_buf [[buffer(2)]],                                  \
      device bfloat *y [[buffer(3)]],                                           \
      constant AffineNaxParams &p [[buffer(4)]],                                \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint3 tg [[threadgroup_position_in_grid]]) {                              \
    threadgroup float parts[896u];                                              \
    threadgroup uint tg_pad[(PAD_WORDS) > 0u ? (PAD_WORDS) : 1u];               \
    const uint tid = sg * 32u + lane;                                           \
    if ((PAD_WORDS) > 0u) {                                                     \
      if (tid == 0u) { tg_pad[0] = tg.x; }                                      \
    }                                                                           \
    s96a_q8_zram_bm8_core<16u, 8u>(                                             \
        x, codes, sb_buf, y, p.n, p.k, p.rows, tg.x, tg.x * 16u, p.n,           \
        p.padded_n, parts, lane, sg, tg.y * 8u);                                \
    if ((PAD_WORDS) > 0u) {                                                     \
      if (p.rows == 0xFFFFFFFFu) {                                              \
        y[0] = bfloat(float(tg_pad[(PAD_WORDS) - 1u] + tg_pad[tid % (PAD_WORDS)])); \
      }                                                                         \
    }                                                                           \
  }

DEFINE_S96A_HC4(lin_s96a_hc4_prod,     0u)
DEFINE_S96A_HC4(lin_s96a_hc4_sram_8k,  1152u)
DEFINE_S96A_HC4(lin_s96a_hc4_sram_12k, 2176u)
DEFINE_S96A_HC4(lin_s96a_hc4_sram_16k, 3200u)
DEFINE_S96A_HC4(lin_s96a_hc4_sram_20k, 4224u)
DEFINE_S96A_HC4(lin_s96a_hc4_sram_24k, 5248u)
DEFINE_S96A_HC4(lin_s96a_hc4_sram_32k, 7296u)

DEFINE_S96A_MIV(lin_s96a_miv_prod,     0u)
DEFINE_S96A_MIV(lin_s96a_miv_sram_8k,  1152u)
DEFINE_S96A_MIV(lin_s96a_miv_sram_12k, 2176u)
DEFINE_S96A_MIV(lin_s96a_miv_sram_16k, 3200u)
DEFINE_S96A_MIV(lin_s96a_miv_sram_20k, 4224u)
DEFINE_S96A_MIV(lin_s96a_miv_sram_24k, 5248u)
DEFINE_S96A_MIV(lin_s96a_miv_sram_32k, 7296u)

DEFINE_S96A_Q8(lin_s96a_q8_prod,     0u)
DEFINE_S96A_Q8(lin_s96a_q8_sram_12k, 2176u)
DEFINE_S96A_Q8(lin_s96a_q8_sram_16k, 3200u)
DEFINE_S96A_Q8(lin_s96a_q8_sram_24k, 5248u)
DEFINE_S96A_Q8(lin_s96a_q8_sram_32k, 7296u)

#undef DEFINE_S96A_HC4
#undef DEFINE_S96A_MIV
#undef DEFINE_S96A_Q8

[[max_total_threads_per_threadgroup(256u)]]
kernel void lin_s96a_l2_flush(device uint4 *buf [[buffer(0)]],
                              constant uint &n_vec4 [[buffer(1)]],
                              uint gid [[thread_position_in_grid]]) {
  if (gid >= n_vec4) {
    return;
  }
  uint4 v = buf[gid];
  buf[gid] = v + uint4(1u);
}

[[max_total_threads_per_threadgroup(1u)]]
kernel void lin_s96a_dummy_barrier(device uint *sink [[buffer(0)]],
                                   constant uint &tag [[buffer(1)]],
                                   uint gid [[thread_position_in_grid]]) {
  if (gid == 0u) {
    sink[0] = sink[0] + tag;
  }
}
