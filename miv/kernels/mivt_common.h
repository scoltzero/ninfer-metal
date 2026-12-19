#pragma once

// [MODEL:DeepSeek-V4.1-Flash] Stage 5 shared Metal 4 SyAv MIVT2.5e helpers.
// Locked WI4.0 contract:
//   - Layout: L0 mivt_expert_tile16_q4_v1
//   - Input transform: rht64 (shared w1/w3 isign, layer-shared w2 isign)
//   - SyAv bias identity:
//       d = ((r1 & 0x87878787u) * 0x11u) + r1
//       s = int8_t(d ^ 0x80808080u) = b - 128
//       delta_c = 128 - 32347/256 = 421.0f / 256.0f = 1.64453125f
//       z_rot[r] = rscale[e, r] * UNIT * (dot(s, x_rot) + delta_c * sum(x_rot))

#include <metal_stdlib>
#include "fwht64.h"

using namespace metal;

constant uint kMivtSyAvK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDU};
constant float kMivtSyAvCentre = 32347.0f / 256.0f;
constant float kMivtSyAvDeltaC = 421.0f / 256.0f;

template <uint FormatId>
struct MivtFormatTraits;

template <>
struct MivtFormatTraits<0u> { // mivt_syav_t2_v1
  static constant constexpr uint kKs = 8u;
  static constant constexpr uint kWordsPerTile = 16u;
  static constant constexpr uint kWordGroups = 4u;
  static constant constexpr float kUnit = 0.01878814958035946f;
};

template <>
struct MivtFormatTraits<1u> { // mivt_syav_t2p5_v1
  static constant constexpr uint kKs = 10u;
  static constant constexpr uint kWordsPerTile = 20u;
  static constant constexpr uint kWordGroups = 5u;
  static constant constexpr float kUnit = 0.020539404824376106f;
};

template <>
struct MivtFormatTraits<2u> { // mivt_syav_t3_v1
  static constant constexpr uint kKs = 12u;
  static constant constexpr uint kWordsPerTile = 24u;
  static constant constexpr uint kWordGroups = 6u;
  static constant constexpr float kUnit = 0.02089974470436573f;
};

// L0 offset helper (64-bit safe for >4 GB 384-expert planes; actually ~1.70 GB max).
inline uint4 mivt_l0_load_u4(
    const device uint *tq_words,
    ulong expert_stride_u32,
    uint nt,
    uint kt_groups,
    uint w_groups,
    uint e_id,
    uint tn,
    uint g,
    uint sub,
    uint q4) {
  (void)nt;
  const ulong tile_g = ulong(tn) * ulong(kt_groups) + ulong(g);
  const ulong u4_off =
      ulong(e_id) * expert_stride_u32 +
      (((tile_g * ulong(w_groups) + ulong(q4)) * 4ul + ulong(sub)) * 4ul);
  return *reinterpret_cast<const device uint4 *>(tq_words + u4_off);
}

inline uint mivt_l0_load_u32(
    const device uint *tq_words,
    ulong expert_stride_u32,
    uint nt,
    uint kt_groups,
    uint w_groups,
    uint e_id,
    uint tn,
    uint g,
    uint sub,
    uint wi) {
  (void)nt;
  const uint q4 = wi >> 2u;
  const uint lane = wi & 3u;
  const ulong tile_g = ulong(tn) * ulong(kt_groups) + ulong(g);
  const ulong off =
      ulong(e_id) * expert_stride_u32 +
      (((tile_g * ulong(w_groups) + ulong(q4)) * 4ul + ulong(sub)) * 4ul + ulong(lane));
  return tq_words[off];
}

template <uint KS, uint WWords>
inline uint mivt_extract_row_state16(
    const device uint *tq_words,
    ulong expert_stride_u32,
    uint nt,
    uint kt_groups,
    uint w_groups,
    uint e_id,
    uint tn,
    uint g,
    uint sub,
    uint rl,
    uint ql) {
  const uint bp = (rl * 4u + ql) * KS;
  const uint wi = bp >> 5u;
  const uint bo = bp & 31u;
  const uint w0 = mivt_l0_load_u32(
      tq_words, expert_stride_u32, nt, kt_groups, w_groups, e_id, tn, g, sub, wi);
  if (bo == 0u) {
    return w0 & 0xFFFFu;
  }
  const uint wi1 = (wi + 1u == WWords) ? 0u : (wi + 1u);
  const uint w1 = mivt_l0_load_u32(
      tq_words, expert_stride_u32, nt, kt_groups, w_groups, e_id, tn, g, sub, wi1);
  return ((w0 >> bo) | (w1 << (32u - bo))) & 0xFFFFu;
}

template <uint WGroups, uint KS, uint WWords>
inline void mivt_load_tile_l0_regs(
    const device uint *tq_words,
    ulong expert_stride_u32,
    uint nt,
    uint kt_groups,
    uint e_id,
    uint tn,
    uint g,
    uint sub,
    thread uint4 (&wbuf)[WGroups]) {
  #pragma clang loop unroll(full)
  for (uint q4 = 0u; q4 < WGroups; ++q4) {
    wbuf[q4] = mivt_l0_load_u4(
        tq_words, expert_stride_u32, nt, kt_groups, WGroups, e_id, tn, g, sub, q4);
  }
}

template <uint WGroups, uint KS, uint WWords>
inline uint mivt_extract_from_wbuf(
    thread const uint4 (&wbuf)[WGroups],
    uint rl,
    uint ql) {
  const uint bp = (rl * 4u + ql) * KS;
  const uint wi = bp >> 5u;
  const uint bo = bp & 31u;
  const uint w0 = wbuf[wi >> 2u][wi & 3u];
  if (bo == 0u) {
    return w0 & 0xFFFFu;
  }
  const uint wi1 = (wi + 1u == WWords) ? 0u : (wi + 1u);
  const uint w1 = wbuf[wi1 >> 2u][wi1 & 3u];
  return ((w0 >> bo) | (w1 << (32u - bo))) & 0xFFFFu;
}

// Direct signed-int8 packed word (s_i = b_i - 128 = d_byte ^ 0x80).
inline uint mivt_syav_decode_quad_i8_packed(uint state16, uint ql) {
  const uint r1 = (state16 & 0xFFFFu) * kMivtSyAvK[ql];
  const uint d = ((r1 & 0x87878787u) * 0x11u) + r1;
  return d ^ 0x80808080u;
}

// Decode 4 zero-shifted signed elements (b_i - 128) as float4.
inline float4 mivt_syav_decode_quad_s8_f4(uint state16, uint ql) {
  const char4 s = as_type<char4>(mivt_syav_decode_quad_i8_packed(state16, ql));
  return float4(float(s.x), float(s.y), float(s.z), float(s.w));
}

// Decode 4 zero-shifted signed elements (b_i - 128) as half4.
inline half4 mivt_syav_decode_quad_s8_h4(uint state16, uint ql) {
  const char4 s = as_type<char4>(mivt_syav_decode_quad_i8_packed(state16, ql));
  return half4(half(s.x), half(s.y), half(s.z), half(s.w));
}

// Zero-SRAM 16-point normalized FWHT across lanes `base + 0..15`.
inline float mivt_fwht16_lane16(float v, uint lane16) {
  #pragma clang loop unroll(full)
  for (uint d = 0u; d < 4u; ++d) {
    const uint mask = 1u << d;
    const bool is_lo = ((lane16 & mask) == 0u);
    const float peer = simd_shuffle_xor(v, ushort(mask));
    v = is_lo ? (v + peer) : (peer - v);
  }
  return v * 0.25f;
}

inline float mivt_read_bitmask_sign(
    const device uchar *bits,
    ulong row_byte_off,
    uint idx) {
  const uchar byte_val = bits[row_byte_off + ulong(idx >> 3u)];
  return (((byte_val >> (idx & 7u)) & 1u) != 0u) ? -1.0f : 1.0f;
}

inline float mivt_dsv41_clamped_swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    g = min(g, limit);
    u = clamp(u, -limit, limit);
  }
  return (g / (1.0f + exp(-g))) * u;
}
