// Standalone diagnostic kernels for Stage 9 Step 9-4b (routed_chained_m8_bt internal breakdown).
// NOT linked into production inference libraries or omlx_m5_qwen_forward_resources.
#include "common_math.h"
#include "fp4_codec.h"
#include "fwht64.h"
#include <metal_atomic>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct S94bMoe9GemmBtParams {
  uint f;
  uint h;
  uint routed_padded_k;
  uint shared_padded_k;
  uint shared_tiled;
  uint num_experts;
  uint top_k;
  uint flags;
  uint rows;
};

// flag bit 8 (256u): force cnt==1 through NAX bm8 path (for col1 vs bm8 BW comparison at identical bytes)
// flag bit 9 (512u): enable diag_out writes inside static-slot kernel
constant constexpr uint kS94bFlagForceBm8 = 256u;
constant constexpr uint kS94bFlagDiagOut = 512u;

template <uint Codebook>
__attribute__((always_inline)) inline half2 s94b_lut2_entry(uint idx) {
  return half2(
      half(omlx_m5_mivfp4_decode_unit_f32<Codebook>(idx & 0xFu)),
      half(omlx_m5_mivfp4_decode_unit_f32<Codebook>(idx >> 4u)));
}

__attribute__((always_inline)) inline half4 s94b_mivfp4_decode_u4_h4(uint ms_u) {
  return as_type<half4>(ushort4(
      0x6400u | ((ms_u >> 16u) & 0xFu),
      0x6400u | ((ms_u >> 20u) & 0xFu),
      0x6400u | ((ms_u >> 24u) & 0xFu),
      0x6400u | ((ms_u >> 28u) & 0xFu))) - half4(1024.0h);
}

__attribute__((always_inline)) inline float s94b_mivfp4_dot16_bf4_preloaded(
    uint2 cw,
    half4 uh,
    bfloat4 b0, bfloat4 b1, bfloat4 b2, bfloat4 b3,
    threadgroup const half2 *lut2) {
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

__attribute__((always_inline)) inline float s94b_mivfp4_dot16_f32_preloaded(
    uint2 cw,
    half4 uh,
    float4 x0, float4 x1, float4 x2, float4 x3,
    threadgroup const half2 *lut2) {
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

__attribute__((always_inline)) inline bfloat4 s94b_zram_mivfp4_unpack4(
    uint h16, float s, threadgroup const half2 *lut2) {
  const half2 p0 = lut2[h16 & 0xFFu];
  const half2 p1 = lut2[(h16 >> 8u) & 0xFFu];
  return bfloat4(float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y)) * s);
}

template <bool AccumC = true>
__attribute__((always_inline)) inline void s94b_nax_mma_bm8_bf16(
    thread float4 &c,
    bfloat4 a0_lo, bfloat4 a1_lo,
    bfloat4 b0_lo, bfloat4 b0_hi, bfloat4 b1_lo, bfloat4 b1_hi) {
  constexpr auto desc = matmul2d_descriptor(
      16, 16, 32, false, /*transpose_right=*/true, /*relaxed_precision=*/true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>,
      remove_addrspace_t<decltype(ct_b)>, float>();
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

template <uint MaxM>
struct S94bChainedTgScratch {
  half2 lut2[256];
  uint tg_rows[MaxM];
  uint tg_assign[MaxM];
  uint tg_mid_slot[MaxM];
  float tg_scores[MaxM];
  uint tg_flag;
  uint tg_marks[32];
  union {
    bfloat gate_y[MaxM][64];
    float dn_parts[4][MaxM][16];
  } scratch;
};

static inline void s94b_gu_col1(
    device const bfloat *norm,
    device coherent(device) float *mid_f32,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    const threadgroup half2 *lut2,
    uint exp_id,
    uint row_idx,
    uint mid_slot,
    uint fg,
    uint h,
    uint f,
    uint routed_padded_k,
    uint flags,
    uint tid,
    uint lane,
    uint sg,
    threadgroup bfloat (&tg_y)[64]) {
  (void)tid;
  const uint g_sub = lane >> 2u;
  const uint k_l = lane & 3u;
  const uint groups = h >> 6u;
  const uint r_groups = routed_padded_k >> 6u;
  const uint padded_f = (f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;
  const ulong exp_ms_base = ulong(exp_id) * ulong(r_groups);
  const ulong n_r4 = ulong(padded_f >> 2u);
  const uint ms_g_stride = padded_f << 1u;
  device const bfloat *x_row = norm + ulong(row_idx) * h;

  #pragma clang loop unroll(disable)
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint eff_sg = pass * 8u + sg;
    const uint tile_n = fg * 4u + (eff_sg >> 2u);
    const uint rn0 = (eff_sg & 3u) * 4u;
    const uint row_sg = tile_n * 16u + rn0;
    const ulong tile_base =
        (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
    const ulong r4_sg = ulong(row_sg >> 2u);
    device const uchar *gc_base = routed_gc + tile_base * 1024ul + ulong(rn0) * 32ul;
    device const uint *ms_base = routed_gms + (exp_ms_base * n_r4 + r4_sg) * 8ul;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    for (uint cur_g = g_sub; cur_g < groups; cur_g += 8u) {
      device const bfloat4 *xb4 =
          reinterpret_cast<device const bfloat4 *>(x_row + ulong(cur_g) * 64ul);
      const bfloat4 b0 = xb4[0u + k_l];
      const bfloat4 b1 = xb4[4u + k_l];
      const bfloat4 b2 = xb4[8u + k_l];
      const bfloat4 b3 = xb4[12u + k_l];
      device const uchar *gc_t = gc_base + ulong(cur_g) * 1024ul;
      device const uint *ms_t = ms_base + ulong(cur_g) * ulong(ms_g_stride);

      const uint4 gp4 = *reinterpret_cast<device const uint4 *>(ms_t);
      const uint2 gcw0 = reinterpret_cast<device const uint2 *>(gc_t + 0ul)[k_l];
      const uint2 gcw1 = reinterpret_cast<device const uint2 *>(gc_t + 32ul)[k_l];
      ag0 = fma(as_type<float>((gp4.x & 0xFFFFu) << 16u),
                s94b_mivfp4_dot16_bf4_preloaded(gcw0, s94b_mivfp4_decode_u4_h4(gp4.x), b0, b1, b2, b3, lut2), ag0);
      ag1 = fma(as_type<float>((gp4.y & 0xFFFFu) << 16u),
                s94b_mivfp4_dot16_bf4_preloaded(gcw1, s94b_mivfp4_decode_u4_h4(gp4.y), b0, b1, b2, b3, lut2), ag1);
      const uint2 gcw2 = reinterpret_cast<device const uint2 *>(gc_t + 64ul)[k_l];
      const uint2 gcw3 = reinterpret_cast<device const uint2 *>(gc_t + 96ul)[k_l];
      ag2 = fma(as_type<float>((gp4.z & 0xFFFFu) << 16u),
                s94b_mivfp4_dot16_bf4_preloaded(gcw2, s94b_mivfp4_decode_u4_h4(gp4.z), b0, b1, b2, b3, lut2), ag2);
      ag3 = fma(as_type<float>((gp4.w & 0xFFFFu) << 16u),
                s94b_mivfp4_dot16_bf4_preloaded(gcw3, s94b_mivfp4_decode_u4_h4(gp4.w), b0, b1, b2, b3, lut2), ag3);

      const uint4 up4 = *reinterpret_cast<device const uint4 *>(ms_t + 4ul);
      const uint2 ucw0 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 0ul)[k_l];
      const uint2 ucw1 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 32ul)[k_l];
      au0 = fma(as_type<float>((up4.x & 0xFFFFu) << 16u),
                s94b_mivfp4_dot16_bf4_preloaded(ucw0, s94b_mivfp4_decode_u4_h4(up4.x), b0, b1, b2, b3, lut2), au0);
      au1 = fma(as_type<float>((up4.y & 0xFFFFu) << 16u),
                s94b_mivfp4_dot16_bf4_preloaded(ucw1, s94b_mivfp4_decode_u4_h4(up4.y), b0, b1, b2, b3, lut2), au1);
      const uint2 ucw2 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 64ul)[k_l];
      const uint2 ucw3 = reinterpret_cast<device const uint2 *>(gc_t + 512ul + 96ul)[k_l];
      au2 = fma(as_type<float>((up4.z & 0xFFFFu) << 16u),
                s94b_mivfp4_dot16_bf4_preloaded(ucw2, s94b_mivfp4_decode_u4_h4(up4.z), b0, b1, b2, b3, lut2), au2);
      au3 = fma(as_type<float>((up4.w & 0xFFFFu) << 16u),
                s94b_mivfp4_dot16_bf4_preloaded(ucw3, s94b_mivfp4_decode_u4_h4(up4.w), b0, b1, b2, b3, lut2), au3);
    }
    const bfloat y0 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag0)))) * float(bfloat(simd_sum(au0))));
    const bfloat y1 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag1)))) * float(bfloat(simd_sum(au1))));
    const bfloat y2 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag2)))) * float(bfloat(simd_sum(au2))));
    const bfloat y3 = bfloat(nax_silu_f32(float(bfloat(simd_sum(ag3)))) * float(bfloat(simd_sum(au3))));
    if (lane == 0u) {
      const uint sg_base = eff_sg * 4u;
      tg_y[sg_base + 0u] = y0;
      tg_y[sg_base + 1u] = y1;
      tg_y[sg_base + 2u] = y2;
      tg_y[sg_base + 3u] = y3;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint k4 = lane & 3u;
    auto load_tg_bf4 = [&](uint q) -> float4 {
      const uint base = q * 4u;
      return float4(float(tg_y[base + 0u]), float(tg_y[base + 1u]),
                    float(tg_y[base + 2u]), float(tg_y[base + 3u]));
    };
    float4 x0 = load_tg_bf4(0u + k4);
    float4 x1 = load_tg_bf4(4u + k4);
    float4 x2 = load_tg_bf4(8u + k4);
    float4 x3 = load_tg_bf4(12u + k4);
    if ((flags & 4u) != 0u) {
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
      x0 *= 0.125f;
      x1 *= 0.125f;
      x2 *= 0.125f;
      x3 *= 0.125f;
    }
    if (lane < 4u) {
      device coherent(device) float4 *dst4 = reinterpret_cast<device coherent(device) float4 *>(
          mid_f32 + ulong(mid_slot) * f + ulong(fg) * 64ul);
      dst4[0u + lane] = x0;
      dst4[4u + lane] = x1;
      dst4[8u + lane] = x2;
      dst4[12u + lane] = x3;
    }
  }
}

template <uint MaxM>
static inline void s94b_gu_nax_bm8(
    device const bfloat *norm,
    device coherent(device) float *mid_f32,
    device const uchar *routed_gc,
    device const uint *routed_gms,
    const threadgroup half2 *lut2,
    const threadgroup uint *tg_rows,
    const threadgroup uint *tg_mid_slot,
    uint exp_id,
    uint cnt,
    uint fg,
    uint h,
    uint f,
    uint routed_padded_k,
    uint flags,
    uint lane,
    uint sg,
    threadgroup bfloat (&tg_gate_y)[MaxM][64]) {
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
  const uint q = (qid & 2u) | (lane & 1u);
  const uint fn = q * 4u;
  const bool is_up = (sg >= 4u);
  const uint sub_tn = sg & 3u;
  const uint tile_n = fg * 4u + sub_tn;
  const uint groups = h >> 6u;
  const uint r_groups = routed_padded_k >> 6u;
  const uint padded_f = (f + 15u) & ~15u;
  const uint tiles_f = padded_f >> 4u;

  const bool has_r0 = (fm < cnt);
  device const bfloat *xr0 = has_r0 ? (norm + ulong(tg_rows[fm]) * h + fn) : nullptr;
  const ulong gc_exp_tile =
      (ulong(exp_id) * ulong(tiles_f) + ulong(tile_n)) * ulong(r_groups);
  device const uchar *wc0 =
      routed_gc + gc_exp_tile * 1024ul + (is_up ? 512ul : 0ul) + ulong(fm) * 32ul + ulong(q) * 8ul;
  device const uint *ms0_p =
      routed_gms + ulong(exp_id) * ulong(r_groups) * ulong(padded_f << 1u) +
      ulong(tile_n) * 32ul + (is_up ? 4ul : 0ul);
  const uint ms_stride = padded_f << 1u;
  const uint r4_lo_off = (fm >> 2u) * 8u + (fm & 3u);
  const uint r4_hi_off = r4_lo_off + 16u;

  float4 D0(0.0f);
  #pragma clang loop unroll(disable)
  for (uint g = 0u; g < groups; ++g, xr0 += 64u, wc0 += 1024ul, ms0_p += ms_stride) {
    const uint ms0 = ms0_p[r4_lo_off];
    const uint ms1 = ms0_p[r4_hi_off];
    const float ss0 = as_type<float>((ms0 & 0xFFFFu) << 16u);
    const float ss1 = as_type<float>((ms1 & 0xFFFFu) << 16u);
    const half4 uh0 = s94b_mivfp4_decode_u4_h4(ms0);
    const half4 uh1 = s94b_mivfp4_decode_u4_h4(ms1);
    const uint2 cw0 = *reinterpret_cast<device const uint2 *>(wc0 + 0ul);
    const uint2 cw1 = *reinterpret_cast<device const uint2 *>(wc0 + 256ul);
    {
      const bfloat4 b0_lo = s94b_zram_mivfp4_unpack4(cw0.x, ss0 * float(uh0.x), lut2);
      const bfloat4 b0_hi = s94b_zram_mivfp4_unpack4(cw1.x, ss1 * float(uh1.x), lut2);
      const bfloat4 b1_lo = s94b_zram_mivfp4_unpack4(cw0.x >> 16u, ss0 * float(uh0.y), lut2);
      const bfloat4 b1_hi = s94b_zram_mivfp4_unpack4(cw1.x >> 16u, ss1 * float(uh1.y), lut2);
      const bfloat4 a00 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(xr0 + 0u) : bfloat4(0.0bf);
      const bfloat4 a01 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(xr0 + 16u) : bfloat4(0.0bf);
      s94b_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
    }
    simdgroup_barrier(mem_flags::mem_none);
    {
      const bfloat4 b2_lo = s94b_zram_mivfp4_unpack4(cw0.y, ss0 * float(uh0.z), lut2);
      const bfloat4 b2_hi = s94b_zram_mivfp4_unpack4(cw1.y, ss1 * float(uh1.z), lut2);
      const bfloat4 b3_lo = s94b_zram_mivfp4_unpack4(cw0.y >> 16u, ss0 * float(uh0.w), lut2);
      const bfloat4 b3_hi = s94b_zram_mivfp4_unpack4(cw1.y >> 16u, ss1 * float(uh1.w), lut2);
      const bfloat4 a02 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(xr0 + 32u) : bfloat4(0.0bf);
      const bfloat4 a03 = has_r0 ? *reinterpret_cast<device const bfloat4 *>(xr0 + 48u) : bfloat4(0.0bf);
      s94b_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
    }
  }

  const uint tg_col = sub_tn * 16u + fn;
  if (!is_up && has_r0) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      tg_gate_y[fm][tg_col + j] = bfloat(D0[j]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_up && has_r0) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float g_f = float(tg_gate_y[fm][tg_col + j]);
      const float u_f = float(bfloat(D0[j]));
      tg_gate_y[fm][tg_col + j] = bfloat(nax_silu_f32(g_f) * u_f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < cnt) {
    const uint k4 = lane & 3u;
    auto load_bf4 = [&](uint offset) -> float4 {
      const uint c = offset + k4 * 4u;
      return float4(float(tg_gate_y[sg][c + 0u]), float(tg_gate_y[sg][c + 1u]),
                    float(tg_gate_y[sg][c + 2u]), float(tg_gate_y[sg][c + 3u]));
    };
    float4 x0 = load_bf4(0u);
    float4 x1 = load_bf4(16u);
    float4 x2 = load_bf4(32u);
    float4 x3 = load_bf4(48u);
    if ((flags & 4u) != 0u) {
      omlx_m5_fwht64_sub4_pi64_noscale(x0, x1, x2, x3, lane);
      x0 *= 0.125f;
      x1 *= 0.125f;
      x2 *= 0.125f;
      x3 *= 0.125f;
    }
    if (lane < 4u) {
      device coherent(device) float4 *dst4 = reinterpret_cast<device coherent(device) float4 *>(
          mid_f32 + ulong(tg_mid_slot[sg]) * f + ulong(fg) * 64ul);
      dst4[0u + lane] = x0;
      dst4[4u + lane] = x1;
      dst4[8u + lane] = x2;
      dst4[12u + lane] = x3;
    }
  }
}

static inline void s94b_dn_col1(
    device coherent(device) const float *mid_f32,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device bfloat *expert_out,
    const threadgroup half2 *lut2,
    uint exp_id,
    uint assign,
    uint mid_slot,
    float sc,
    uint dx,
    uint h,
    uint f,
    uint dn_padded_k,
    uint lane,
    uint sg) {
  const uint cur_g = lane >> 2u;
  const uint k_l = lane & 3u;
  const ulong r_groups = ulong(dn_padded_k >> 6u);
  const ulong padded_h = ulong((h + 15u) & ~15u);
  const ulong tiles_h = padded_h >> 4u;

  device coherent(device) const float4 *xf4 = reinterpret_cast<device coherent(device) const float4 *>(
      mid_f32 + ulong(mid_slot) * f + ulong(cur_g) * 64ul);
  const float4 x0 = xf4[0u + k_l];
  const float4 x1 = xf4[4u + k_l];
  const float4 x2 = xf4[8u + k_l];
  const float4 x3 = xf4[12u + k_l];

  #pragma clang loop unroll(disable)
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint eff_sg = pass * 8u + sg;
    const uint tile_n = dx * 4u + (eff_sg >> 2u);
    const uint rn_sg = (eff_sg & 3u) * 4u;
    const uint row_sg = tile_n * 16u + rn_sg;
    if (row_sg >= h) {
      continue;
    }
    const ulong idx = (ulong(exp_id) * tiles_h + ulong(tile_n)) * r_groups + ulong(cur_g);
    const ulong ms_off = (ulong(exp_id) * r_groups + ulong(cur_g)) * padded_h + ulong(row_sg);
    device const uchar *dc_t = routed_dc + idx * 512ul + ulong(rn_sg) * 32ul;
    const uint4 ms4 = *reinterpret_cast<device const uint4 *>(routed_dms + ms_off);
    const uint2 cw0 = reinterpret_cast<device const uint2 *>(dc_t + 0ul)[k_l];
    const uint2 cw1 = reinterpret_cast<device const uint2 *>(dc_t + 32ul)[k_l];
    const uint2 cw2 = reinterpret_cast<device const uint2 *>(dc_t + 64ul)[k_l];
    const uint2 cw3 = reinterpret_cast<device const uint2 *>(dc_t + 96ul)[k_l];
    const float a0 = as_type<float>((ms4.x & 0xFFFFu) << 16u) *
        s94b_mivfp4_dot16_f32_preloaded(cw0, s94b_mivfp4_decode_u4_h4(ms4.x), x0, x1, x2, x3, lut2);
    const float a1 = as_type<float>((ms4.y & 0xFFFFu) << 16u) *
        s94b_mivfp4_dot16_f32_preloaded(cw1, s94b_mivfp4_decode_u4_h4(ms4.y), x0, x1, x2, x3, lut2);
    const float a2 = as_type<float>((ms4.z & 0xFFFFu) << 16u) *
        s94b_mivfp4_dot16_f32_preloaded(cw2, s94b_mivfp4_decode_u4_h4(ms4.z), x0, x1, x2, x3, lut2);
    const float a3 = as_type<float>((ms4.w & 0xFFFFu) << 16u) *
        s94b_mivfp4_dot16_f32_preloaded(cw3, s94b_mivfp4_decode_u4_h4(ms4.w), x0, x1, x2, x3, lut2);
    const float v0 = simd_sum(a0);
    const float v1 = simd_sum(a1);
    const float v2 = simd_sum(a2);
    const float v3 = simd_sum(a3);
    if (lane == 0u) {
      device bfloat4 *out4 = reinterpret_cast<device bfloat4 *>(
          expert_out + ulong(assign) * h + row_sg);
      *out4 = bfloat4(
          bfloat(float(bfloat(v0)) * sc),
          bfloat(float(bfloat(v1)) * sc),
          bfloat(float(bfloat(v2)) * sc),
          bfloat(float(bfloat(v3)) * sc));
    }
  }
}

template <uint MaxM>
static inline void s94b_dn_nax_bm8(
    device coherent(device) const float *mid_f32,
    device const uchar *routed_dc,
    device const uint *routed_dms,
    device bfloat *expert_out,
    const threadgroup half2 *lut2,
    const threadgroup uint *tg_assign,
    const threadgroup uint *tg_mid_slot,
    const threadgroup float *tg_scores,
    uint exp_id,
    uint cnt,
    uint dx,
    uint h,
    uint f,
    uint dn_padded_k,
    uint lane,
    uint sg,
    threadgroup float (&dn_parts)[4][MaxM][16]) {
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
  const uint q = (qid & 2u) | (lane & 1u);
  const uint fn = q * 4u;
  const uint sub_tn = sg & 3u;
  const uint k_half = sg >> 2u;
  const uint tile_n = dx * 4u + sub_tn;
  const ulong r_groups = ulong(dn_padded_k >> 6u);
  const ulong padded_h = ulong((h + 15u) & ~15u);
  const ulong tiles_h = padded_h >> 4u;
  const uint g0 = k_half * 4u;

  const bool has_r0 = (fm < cnt);
  device coherent(device) const float *xf0 = has_r0
      ? (mid_f32 + ulong(tg_mid_slot[fm]) * f + ulong(g0) * 64ul + fn)
      : nullptr;
  device const uchar *wc0 =
      routed_dc + ((ulong(exp_id) * tiles_h + ulong(tile_n)) * r_groups + ulong(g0)) * 512ul +
      ulong(fm) * 32ul + ulong(q) * 8ul;
  device const uint *ms0_p =
      routed_dms + (ulong(exp_id) * r_groups + ulong(g0)) * padded_h + ulong(tile_n) * 16ul + fm;

  float4 D0(0.0f);
  if (tile_n * 16u < h) {
    #pragma clang loop unroll(disable)
    for (uint gg = 0u; gg < 4u; ++gg, xf0 += 64u, wc0 += 512ul, ms0_p += padded_h) {
      const uint ms0 = ms0_p[0ul];
      const uint ms1 = ms0_p[8ul];
      const float ss0 = as_type<float>((ms0 & 0xFFFFu) << 16u);
      const float ss1 = as_type<float>((ms1 & 0xFFFFu) << 16u);
      const half4 uh0 = s94b_mivfp4_decode_u4_h4(ms0);
      const half4 uh1 = s94b_mivfp4_decode_u4_h4(ms1);
      const uint2 cw0 = *reinterpret_cast<device const uint2 *>(wc0 + 0ul);
      const uint2 cw1 = *reinterpret_cast<device const uint2 *>(wc0 + 256ul);
      {
        const bfloat4 b0_lo = s94b_zram_mivfp4_unpack4(cw0.x, ss0 * float(uh0.x), lut2);
        const bfloat4 b0_hi = s94b_zram_mivfp4_unpack4(cw1.x, ss1 * float(uh1.x), lut2);
        const bfloat4 b1_lo = s94b_zram_mivfp4_unpack4(cw0.x >> 16u, ss0 * float(uh0.y), lut2);
        const bfloat4 b1_hi = s94b_zram_mivfp4_unpack4(cw1.x >> 16u, ss1 * float(uh1.y), lut2);
        const bfloat4 a00 = has_r0 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf0 + 0u)) : bfloat4(0.0bf);
        const bfloat4 a01 = has_r0 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf0 + 16u)) : bfloat4(0.0bf);
        s94b_nax_mma_bm8_bf16<true>(D0, a00, a01, b0_lo, b0_hi, b1_lo, b1_hi);
      }
      simdgroup_barrier(mem_flags::mem_none);
      {
        const bfloat4 b2_lo = s94b_zram_mivfp4_unpack4(cw0.y, ss0 * float(uh0.z), lut2);
        const bfloat4 b2_hi = s94b_zram_mivfp4_unpack4(cw1.y, ss1 * float(uh1.z), lut2);
        const bfloat4 b3_lo = s94b_zram_mivfp4_unpack4(cw0.y >> 16u, ss0 * float(uh0.w), lut2);
        const bfloat4 b3_hi = s94b_zram_mivfp4_unpack4(cw1.y >> 16u, ss1 * float(uh1.w), lut2);
        const bfloat4 a02 = has_r0 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf0 + 32u)) : bfloat4(0.0bf);
        const bfloat4 a03 = has_r0 ? bfloat4(*reinterpret_cast<device coherent(device) const float4 *>(xf0 + 48u)) : bfloat4(0.0bf);
        s94b_nax_mma_bm8_bf16<true>(D0, a02, a03, b2_lo, b2_hi, b3_lo, b3_hi);
      }
    }
  }
  if (k_half == 1u && has_r0) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      dn_parts[sub_tn][fm][fn + j] = D0[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_half == 0u && has_r0 && tile_n * 16u + fn < h) {
    const float sc = tg_scores[fm];
    const uint assign = tg_assign[fm];
    const float4 p1(
        dn_parts[sub_tn][fm][fn + 0u],
        dn_parts[sub_tn][fm][fn + 1u],
        dn_parts[sub_tn][fm][fn + 2u],
        dn_parts[sub_tn][fm][fn + 3u]);
    const float4 sum = D0 + p1;
    *reinterpret_cast<device bfloat4 *>(expert_out + ulong(assign) * h + tile_n * 16u + fn) =
        bfloat4(
            bfloat(float(bfloat(sum.x)) * sc),
            bfloat(float(bfloat(sum.y)) * sc),
            bfloat(float(bfloat(sum.z)) * sc),
            bfloat(float(bfloat(sum.w)) * sc));
  }
}

// 1. GU-only isolated kernel (no sync_buf handshake, no seq_cst fence).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_s94b_gu_only_m8(
    device const bfloat *norm [[buffer(0)]],
    device const uchar *routed_gc [[buffer(1)]],
    device const uint *routed_gms [[buffer(2)]],
    device coherent(device) float *mid_f32 [[buffer(3)]],
    device atomic_uint *sync_buf [[buffer(4)]],
    constant S94bMoe9GemmBtParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup S94bChainedTgScratch<8u> tg_s;
  const uint y = tg.x >> 3u;
  const uint fg = tg.x & 7u;
  const uint live = atomic_load_explicit(&sync_buf[0], memory_order_relaxed);
  if (y >= live) {
    return;
  }
  const uint desc = atomic_load_explicit(&sync_buf[4u + y], memory_order_relaxed);
  const uint exp_id = desc & 0xFFu;
  const uint first_row = (desc >> 8u) & 0xFFu;
  const uint cnt = min((desc >> 16u) & 0xFFu, 8u);
  if (cnt == 0u) {
    return;
  }
  tg_s.lut2[tid] = s94b_lut2_entry<1u>(tid);
  if (tid < cnt) {
    const uint a = atomic_load_explicit(&sync_buf[132u + first_row + tid], memory_order_relaxed);
    const uint r = a >> 3u;
    const uint sl = a & 7u;
    tg_s.tg_rows[tid] = r;
    tg_s.tg_mid_slot[tid] = r * 9u + sl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool force_bm8 = (p.flags & kS94bFlagForceBm8) != 0u;
  if (cnt == 1u && !force_bm8) {
    s94b_gu_col1(
        norm, mid_f32, routed_gc, routed_gms, tg_s.lut2,
        exp_id, tg_s.tg_rows[0], tg_s.tg_mid_slot[0], fg,
        p.h, p.f, p.routed_padded_k, p.flags, tid, lane, sg, tg_s.scratch.gate_y[0]);
  } else {
    s94b_gu_nax_bm8<8u>(
        norm, mid_f32, routed_gc, routed_gms, tg_s.lut2,
        tg_s.tg_rows, tg_s.tg_mid_slot, exp_id, cnt, fg,
        p.h, p.f, p.routed_padded_k, p.flags, lane, sg, tg_s.scratch.gate_y);
  }
}

// 2. Down-only isolated kernel (no sync_buf handshake, no seq_cst fence).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_s94b_dn_only_m8(
    device const bfloat *route_scores [[buffer(0)]],
    device const uchar *routed_dc [[buffer(1)]],
    device const uint *routed_dms [[buffer(2)]],
    device coherent(device) const float *mid_f32 [[buffer(3)]],
    device bfloat *expert_out [[buffer(4)]],
    device atomic_uint *sync_buf [[buffer(5)]],
    constant S94bMoe9GemmBtParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup S94bChainedTgScratch<8u> tg_s;
  const uint y = tg.x >> 5u;
  const uint dx = tg.x & 31u;
  const uint live = atomic_load_explicit(&sync_buf[0], memory_order_relaxed);
  if (y >= live) {
    return;
  }
  const uint desc = atomic_load_explicit(&sync_buf[4u + y], memory_order_relaxed);
  const uint exp_id = desc & 0xFFu;
  const uint first_row = (desc >> 8u) & 0xFFu;
  const uint cnt = min((desc >> 16u) & 0xFFu, 8u);
  if (cnt == 0u) {
    return;
  }
  tg_s.lut2[tid] = s94b_lut2_entry<1u>(tid);
  if (tid < cnt) {
    const uint a = atomic_load_explicit(&sync_buf[132u + first_row + tid], memory_order_relaxed);
    const uint r = a >> 3u;
    const uint sl = a & 7u;
    tg_s.tg_assign[tid] = a;
    tg_s.tg_mid_slot[tid] = r * 9u + sl;
    tg_s.tg_scores[tid] = float(route_scores[a]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool force_bm8 = (p.flags & kS94bFlagForceBm8) != 0u;
  if (cnt == 1u && !force_bm8) {
    s94b_dn_col1(
        mid_f32, routed_dc, routed_dms, expert_out, tg_s.lut2,
        exp_id, tg_s.tg_assign[0], tg_s.tg_mid_slot[0], tg_s.tg_scores[0],
        dx, p.h, p.f, p.shared_padded_k, lane, sg);
  } else {
    s94b_dn_nax_bm8<8u>(
        mid_f32, routed_dc, routed_dms, expert_out, tg_s.lut2,
        tg_s.tg_assign, tg_s.tg_mid_slot, tg_s.tg_scores,
        exp_id, cnt, dx, p.h, p.f, p.shared_padded_k, lane, sg, tg_s.scratch.dn_parts);
  }
}

// 3. Exact-grid routed_chained_m8_bt (max_tiles = p.num_experts) + optional force_bm8.
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_s94b_routed_chained_m8_exact_grid(
    device const bfloat *norm [[buffer(0)]],
    device const bfloat *route_scores [[buffer(1)]],
    device const uchar *routed_gc [[buffer(2)]],
    device const uint *routed_gms [[buffer(3)]],
    device const uchar *routed_dc [[buffer(4)]],
    device const uint *routed_dms [[buffer(5)]],
    device coherent(device) float *mid_f32 [[buffer(6)]],
    device bfloat *expert_out [[buffer(7)]],
    device atomic_uint *sync_buf [[buffer(8)]],
    constant S94bMoe9GemmBtParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup S94bChainedTgScratch<8u> tg_s;
  const uint max_tiles = p.num_experts;
  const uint gu_tgs = max_tiles * 8u;
  const bool is_gu = (tg.x < gu_tgs);
  const uint y = is_gu ? (tg.x >> 3u) : ((tg.x - gu_tgs) >> 5u);
  const uint live = atomic_load_explicit(&sync_buf[0], memory_order_relaxed);
  if (y >= live) {
    return;
  }

  const uint desc = atomic_load_explicit(&sync_buf[4u + y], memory_order_relaxed);
  const uint exp_id = desc & 0xFFu;
  const uint first_row = (desc >> 8u) & 0xFFu;
  const uint cnt = min((desc >> 16u) & 0xFFu, 8u);
  if (cnt == 0u) {
    return;
  }

  tg_s.lut2[tid] = s94b_lut2_entry<1u>(tid);
  if (tid == 0u) {
    tg_s.tg_flag = 0u;
  }
  if (tid < cnt) {
    const uint a = atomic_load_explicit(&sync_buf[132u + first_row + tid], memory_order_relaxed);
    const uint r = a >> 3u;
    const uint sl = a & 7u;
    tg_s.tg_assign[tid] = a;
    tg_s.tg_rows[tid] = r;
    tg_s.tg_mid_slot[tid] = r * 9u + sl;
    tg_s.tg_scores[tid] = float(route_scores[a]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool force_bm8 = (p.flags & kS94bFlagForceBm8) != 0u;
  uint dx_start = 0u;
  uint dx_end = 0u;
  bool check_marks = false;

  if (is_gu) {
    const uint fg = tg.x & 7u;
    if (cnt == 1u && !force_bm8) {
      s94b_gu_col1(
          norm, mid_f32, routed_gc, routed_gms, tg_s.lut2,
          exp_id, tg_s.tg_rows[0], tg_s.tg_mid_slot[0], fg,
          p.h, p.f, p.routed_padded_k, p.flags, tid, lane, sg, tg_s.scratch.gate_y[0]);
    } else {
      s94b_gu_nax_bm8<8u>(
          norm, mid_f32, routed_gc, routed_gms, tg_s.lut2,
          tg_s.tg_rows, tg_s.tg_mid_slot, exp_id, cnt, fg,
          p.h, p.f, p.routed_padded_k, p.flags, lane, sg, tg_s.scratch.gate_y);
    }

    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid == 0u) {
      const uint prev = atomic_fetch_add_explicit(
          &sync_buf[260u + y * 33u], 1u, memory_order_relaxed);
      tg_s.tg_flag = (prev + 1u == 8u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_s.tg_flag == 0u) {
      return;
    }
    if (tid < 32u) {
      tg_s.tg_marks[tid] = atomic_exchange_explicit(
          &sync_buf[260u + y * 33u + 1u + tid], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    dx_start = 0u;
    dx_end = 32u;
    check_marks = true;
  } else {
    const uint dx = (tg.x - gu_tgs) & 31u;
    const uint polls = p.shared_tiled;
    if (tid == 0u) {
      bool ready = false;
      device atomic_uint *mark = &sync_buf[260u + y * 33u + 1u + dx];
      for (uint poll = 0u; poll < polls && !ready; ++poll) {
        ready = (atomic_load_explicit(mark, memory_order_relaxed) == 1u);
      }
      const bool take = ready || (atomic_exchange_explicit(mark, 2u, memory_order_relaxed) == 1u);
      tg_s.tg_flag = take ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_s.tg_flag == 0u) {
      return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    dx_start = dx;
    dx_end = dx + 1u;
    check_marks = false;
  }

  for (uint dx = dx_start; dx < dx_end; ++dx) {
    if (check_marks && tg_s.tg_marks[dx] != 2u) {
      continue;
    }
    if (cnt == 1u && !force_bm8) {
      s94b_dn_col1(
          mid_f32, routed_dc, routed_dms, expert_out, tg_s.lut2,
          exp_id, tg_s.tg_assign[0], tg_s.tg_mid_slot[0], tg_s.tg_scores[0],
          dx, p.h, p.f, p.shared_padded_k, lane, sg);
    } else {
      s94b_dn_nax_bm8<8u>(
          mid_f32, routed_dc, routed_dms, expert_out, tg_s.lut2,
          tg_s.tg_assign, tg_s.tg_mid_slot, tg_s.tg_scores,
          exp_id, cnt, dx, p.h, p.f, p.shared_padded_k, lane, sg, tg_s.scratch.dn_parts);
    }
    if (check_marks) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// 4. Spin-wait profiler variant (records poll_iters, outcome, and GU takeover count).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_s94b_routed_chained_m8_spin_prof(
    device const bfloat *norm [[buffer(0)]],
    device const bfloat *route_scores [[buffer(1)]],
    device const uchar *routed_gc [[buffer(2)]],
    device const uint *routed_gms [[buffer(3)]],
    device const uchar *routed_dc [[buffer(4)]],
    device const uint *routed_dms [[buffer(5)]],
    device coherent(device) float *mid_f32 [[buffer(6)]],
    device bfloat *expert_out [[buffer(7)]],
    device atomic_uint *sync_buf [[buffer(8)]],
    constant S94bMoe9GemmBtParams &p [[buffer(9)]],
    device uint *diag_out [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup S94bChainedTgScratch<8u> tg_s;
  const uint rows = min(p.rows, 8u);
  const uint max_tiles = min(rows * 8u, 256u);
  const uint gu_tgs = max_tiles * 8u;
  const bool is_gu = (tg.x < gu_tgs);
  const uint y = is_gu ? (tg.x >> 3u) : ((tg.x - gu_tgs) >> 5u);
  const uint live = atomic_load_explicit(&sync_buf[0], memory_order_relaxed);
  if (y >= live) {
    return;
  }

  const uint desc = atomic_load_explicit(&sync_buf[4u + y], memory_order_relaxed);
  const uint exp_id = desc & 0xFFu;
  const uint first_row = (desc >> 8u) & 0xFFu;
  const uint cnt = min((desc >> 16u) & 0xFFu, 8u);
  if (cnt == 0u) {
    return;
  }

  tg_s.lut2[tid] = s94b_lut2_entry<1u>(tid);
  if (tid == 0u) {
    tg_s.tg_flag = 0u;
  }
  if (tid < cnt) {
    const uint a = atomic_load_explicit(&sync_buf[132u + first_row + tid], memory_order_relaxed);
    const uint r = a >> 3u;
    const uint sl = a & 7u;
    tg_s.tg_assign[tid] = a;
    tg_s.tg_rows[tid] = r;
    tg_s.tg_mid_slot[tid] = r * 9u + sl;
    tg_s.tg_scores[tid] = float(route_scores[a]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint dx_start = 0u;
  uint dx_end = 0u;
  bool check_marks = false;

  if (is_gu) {
    const uint fg = tg.x & 7u;
    if (cnt == 1u) {
      s94b_gu_col1(
          norm, mid_f32, routed_gc, routed_gms, tg_s.lut2,
          exp_id, tg_s.tg_rows[0], tg_s.tg_mid_slot[0], fg,
          p.h, p.f, p.routed_padded_k, p.flags, tid, lane, sg, tg_s.scratch.gate_y[0]);
    } else {
      s94b_gu_nax_bm8<8u>(
          norm, mid_f32, routed_gc, routed_gms, tg_s.lut2,
          tg_s.tg_rows, tg_s.tg_mid_slot, exp_id, cnt, fg,
          p.h, p.f, p.routed_padded_k, p.flags, lane, sg, tg_s.scratch.gate_y);
    }

    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid == 0u) {
      const uint prev = atomic_fetch_add_explicit(
          &sync_buf[260u + y * 33u], 1u, memory_order_relaxed);
      tg_s.tg_flag = (prev + 1u == 8u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_s.tg_flag == 0u) {
      return;
    }
    if (tid < 32u) {
      tg_s.tg_marks[tid] = atomic_exchange_explicit(
          &sync_buf[260u + y * 33u + 1u + tid], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    dx_start = 0u;
    dx_end = 32u;
    check_marks = true;
  } else {
    const uint dx = (tg.x - gu_tgs) & 31u;
    const uint polls = p.shared_tiled;
    if (tid == 0u) {
      uint poll = 0u;
      bool ready = false;
      device atomic_uint *mark = &sync_buf[260u + y * 33u + 1u + dx];
      for (; poll < polls && !ready; ++poll) {
        ready = (atomic_load_explicit(mark, memory_order_relaxed) == 1u);
      }
      uint outcome = 0u;
      bool take = ready;
      if (ready) {
        outcome = (poll == 1u) ? 0u : 1u;
      } else {
        const uint old = atomic_exchange_explicit(mark, 2u, memory_order_relaxed);
        take = (old == 1u);
        outcome = take ? 2u : 3u;
      }
      diag_out[(y * 32u + dx) * 2u + 0u] = poll;
      diag_out[(y * 32u + dx) * 2u + 1u] = outcome;
      tg_s.tg_flag = take ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_s.tg_flag == 0u) {
      return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    dx_start = dx;
    dx_end = dx + 1u;
    check_marks = false;
  }

  for (uint dx = dx_start; dx < dx_end; ++dx) {
    if (check_marks && tg_s.tg_marks[dx] != 2u) {
      continue;
    }
    if (check_marks && tid == 0u) {
      atomic_fetch_add_explicit(
          reinterpret_cast<device atomic_uint *>(&diag_out[4096]), 1u, memory_order_relaxed);
    }
    if (cnt == 1u) {
      s94b_dn_col1(
          mid_f32, routed_dc, routed_dms, expert_out, tg_s.lut2,
          exp_id, tg_s.tg_assign[0], tg_s.tg_mid_slot[0], tg_s.tg_scores[0],
          dx, p.h, p.f, p.shared_padded_k, lane, sg);
    } else {
      s94b_dn_nax_bm8<8u>(
          mid_f32, routed_dc, routed_dms, expert_out, tg_s.lut2,
          tg_s.tg_assign, tg_s.tg_mid_slot, tg_s.tg_scores,
          exp_id, cnt, dx, p.h, p.f, p.shared_padded_k, lane, sg, tg_s.scratch.dn_parts);
    }
    if (check_marks) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// 5. Static slot compaction microbenchmark kernel (S = p.num_experts in {16,24,32,48,64}).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_s94b_routed_chained_m8_slots(
    device const bfloat *norm [[buffer(0)]],
    device const bfloat *route_scores [[buffer(1)]],
    device const uchar *routed_gc [[buffer(2)]],
    device const uint *routed_gms [[buffer(3)]],
    device const uchar *routed_dc [[buffer(4)]],
    device const uint *routed_dms [[buffer(5)]],
    device coherent(device) float *mid_f32 [[buffer(6)]],
    device bfloat *expert_out [[buffer(7)]],
    device atomic_uint *sync_buf [[buffer(8)]],
    constant S94bMoe9GemmBtParams &p [[buffer(9)]],
    device uint *diag_out [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup S94bChainedTgScratch<8u> tg_s;
  const uint S = p.num_experts;
  const uint gu_tgs = S * 8u;
  const bool is_gu = (tg.x < gu_tgs);
  const uint slot = is_gu ? (tg.x >> 3u) : ((tg.x - gu_tgs) >> 5u);
  const uint live = atomic_load_explicit(&sync_buf[0], memory_order_relaxed);
  if (slot >= live || S == 0u) {
    return;
  }
  const bool write_diag = (p.flags & kS94bFlagDiagOut) != 0u;
  tg_s.lut2[tid] = s94b_lut2_entry<1u>(tid);

  for (uint y = slot; y < live; y += S) {
    const uint desc = atomic_load_explicit(&sync_buf[4u + y], memory_order_relaxed);
    const uint exp_id = desc & 0xFFu;
    const uint first_row = (desc >> 8u) & 0xFFu;
    const uint cnt = min((desc >> 16u) & 0xFFu, 8u);
    if (cnt == 0u) {
      continue;
    }

    if (tid == 0u) {
      tg_s.tg_flag = 0u;
    }
    if (tid < cnt) {
      const uint a = atomic_load_explicit(&sync_buf[132u + first_row + tid], memory_order_relaxed);
      const uint r = a >> 3u;
      const uint sl = a & 7u;
      tg_s.tg_assign[tid] = a;
      tg_s.tg_rows[tid] = r;
      tg_s.tg_mid_slot[tid] = r * 9u + sl;
      tg_s.tg_scores[tid] = float(route_scores[a]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dx_start = 0u;
    uint dx_end = 0u;
    bool check_marks = false;

    if (is_gu) {
      const uint fg = tg.x & 7u;
      if (cnt == 1u) {
        s94b_gu_col1(
            norm, mid_f32, routed_gc, routed_gms, tg_s.lut2,
            exp_id, tg_s.tg_rows[0], tg_s.tg_mid_slot[0], fg,
            p.h, p.f, p.routed_padded_k, p.flags, tid, lane, sg, tg_s.scratch.gate_y[0]);
      } else {
        s94b_gu_nax_bm8<8u>(
            norm, mid_f32, routed_gc, routed_gms, tg_s.lut2,
            tg_s.tg_rows, tg_s.tg_mid_slot, exp_id, cnt, fg,
            p.h, p.f, p.routed_padded_k, p.flags, lane, sg, tg_s.scratch.gate_y);
      }

      threadgroup_barrier(mem_flags::mem_device);
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(
            &sync_buf[260u + y * 33u], 1u, memory_order_relaxed);
        tg_s.tg_flag = (prev + 1u == 8u) ? 1u : 0u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tg_s.tg_flag == 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        continue;
      }
      if (tid < 32u) {
        tg_s.tg_marks[tid] = atomic_exchange_explicit(
            &sync_buf[260u + y * 33u + 1u + tid], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      dx_start = 0u;
      dx_end = 32u;
      check_marks = true;
    } else {
      const uint dx = (tg.x - gu_tgs) & 31u;
      const uint polls = p.shared_tiled;
      if (tid == 0u) {
        uint poll = 0u;
        bool ready = false;
        device atomic_uint *mark = &sync_buf[260u + y * 33u + 1u + dx];
        for (; poll < polls && !ready; ++poll) {
          ready = (atomic_load_explicit(mark, memory_order_relaxed) == 1u);
        }
        bool take = ready;
        uint outcome = ready ? ((poll == 1u) ? 0u : 1u) : 3u;
        if (!ready) {
          const uint old = atomic_exchange_explicit(mark, 2u, memory_order_relaxed);
          take = (old == 1u);
          outcome = take ? 2u : 3u;
        }
        if (write_diag) {
          diag_out[(y * 32u + dx) * 2u + 0u] = poll;
          diag_out[(y * 32u + dx) * 2u + 1u] = outcome;
        }
        tg_s.tg_flag = take ? 1u : 0u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tg_s.tg_flag == 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        continue;
      }
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      dx_start = dx;
      dx_end = dx + 1u;
      check_marks = false;
    }

    for (uint dx = dx_start; dx < dx_end; ++dx) {
      if (check_marks && tg_s.tg_marks[dx] != 2u) {
        continue;
      }
      if (check_marks && write_diag && tid == 0u) {
        atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_uint *>(&diag_out[4096]), 1u, memory_order_relaxed);
      }
      if (cnt == 1u) {
        s94b_dn_col1(
            mid_f32, routed_dc, routed_dms, expert_out, tg_s.lut2,
            exp_id, tg_s.tg_assign[0], tg_s.tg_mid_slot[0], tg_s.tg_scores[0],
            dx, p.h, p.f, p.shared_padded_k, lane, sg);
      } else {
        s94b_dn_nax_bm8<8u>(
            mid_f32, routed_dc, routed_dms, expert_out, tg_s.lut2,
            tg_s.tg_assign, tg_s.tg_mid_slot, tg_s.tg_scores,
            exp_id, cnt, dx, p.h, p.f, p.shared_padded_k, lane, sg, tg_s.scratch.dn_parts);
      }
      if (check_marks) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 6. Poll iteration latency calibration (160 TGs, 32 TGs per expert cacheline matching Down layout).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_s94b_poll_calib(
    device atomic_uint *sync_buf [[buffer(0)]],
    device uint *out_sink [[buffer(1)]],
    constant S94bMoe9GemmBtParams &p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tid != 0u) {
    return;
  }
  const uint n_iters = p.shared_tiled;
  const uint y = tg.x >> 5u;
  const uint dx = tg.x & 31u;
  device atomic_uint *mark = &sync_buf[260u + y * 33u + 1u + dx];
  bool ready = false;
  uint hits = 0u;
  for (uint i = 0u; i < n_iters && !ready; ++i) {
    ready = (atomic_load_explicit(mark, memory_order_relaxed) == 1u);
    hits += ready ? 1u : 0u;
  }
  out_sink[tg.x] = hits;
}

// 7. Reset handshake counters sync_buf[260..260+64*33-1] across N layers (untimed).
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_s94b_reset_sync(
    device uint *sync_buf [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint kCtlWords = 64u * 33u;
  for (uint i = tid; i < kCtlWords; i += 256u) {
    sync_buf[260u + i] = 0u;
  }
}
