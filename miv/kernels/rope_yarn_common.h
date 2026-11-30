#ifndef OMLX_M5_ROPE_YARN_COMMON_H
#define OMLX_M5_ROPE_YARN_COMMON_H

#include <metal_stdlib>

// Shared GPU buffer ABI & exact 48-bit 2*pi range reduction for 512K/1M
// Dynamic/Static YaRN RoPE across Metal 3.2 (-fno-fast-math) and Metal 4.0
// (-ffast-math) shaders.
//
// Buffer layout (`RopeYarnGpuTable`):
//   Offset 0..15:  RopeYarnGpuHeader (16 B)
//   Offset 16..:   RopeYarnFreqPair[half_rotary_dim] (8 B each)
//   Per-slot stride for batched mixed-tier mode: 1,040 B (16 + 128 * 8 B).

constant constexpr uint kRopeYarnFlagActive = 1u << 0;
constant constexpr uint kRopeYarnFlagExact2Pi = 1u << 1;
constant constexpr uint kRopeYarnFlagPerSlotTables = 1u << 2;
constant constexpr uint kRopeYarnTableStrideBytes = 1040u;

struct RopeYarnGpuHeader {
  float mscale;
  float attn_scale_multiplier;
  uint flags;
  uint half_rotary_dim;
};

struct RopeYarnFreqPair {
  float freq_over_2pi_hi;
  float freq_over_2pi_lo;
};

inline device const uchar *
rope_yarn_select_table(device const uchar *table_base, uint slot) {
  if (table_base == nullptr) {
    return nullptr;
  }
  const RopeYarnGpuHeader h0 =
      *reinterpret_cast<device const RopeYarnGpuHeader *>(table_base);
  if ((h0.flags & kRopeYarnFlagPerSlotTables) != 0u) {
    return table_base + ulong(slot) * ulong(kRopeYarnTableStrideBytes);
  }
  return table_base;
}

// Fast-math-immune exact 48-bit 2*pi range reduction for any uint32 position:
//   pos = p2 (10 sig bits) + p1 (11 sig bits) + p0 (11 sig bits)
//   f_hi = f_top (12 sig bits) + f_bot (<=12 sig bits)
// Every product p_i * f_{top,bot} has <= 23 significant bits and is therefore
// bit-exact in IEEE-754 float32 even under `-ffast-math` (never relies on
// `fma(a, b, -(a*b))` which fast-math reassociation could fold to zero!).
inline void rope_exact_sincos_from_turns_hilo(uint pos, float f_hi, float f_lo,
                                              thread float &cs,
                                              thread float &sn) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  const float p2 = float(pos & 0xFFC00000u); // bits 31..22 (<=10 sig bits)
  const float p1 = float(pos & 0x003FF800u); // bits 21..11 (<=11 sig bits)
  const float p0 = float(pos & 0x000007FFu); // bits 10..0  (<=11 sig bits)

  // Split 24-bit mantissa of f_hi into exact 12-bit + 12-bit halves via bitmask.
  const float f_top = as_type<float>(as_type<uint>(f_hi) & 0xFFFFF000u);
  const float f_bot = f_hi - f_top;

  const float t2_top = p2 * f_top;
  const float t1_top = p1 * f_top;
  const float t0_top = p0 * f_top;
  const float t2_bot = p2 * f_bot;
  const float t1_bot = p1 * f_bot;
  const float t0_bot = p0 * f_bot;

  // Reduce integer turns of each exact product independently before summing.
  const float f2_top = t2_top - metal::precise::rint(t2_top);
  const float f1_top = t1_top - metal::precise::rint(t1_top);
  const float f0_top = t0_top - metal::precise::rint(t0_top);
  const float f2_bot = t2_bot - metal::precise::rint(t2_bot);
  const float f1_bot = t1_bot - metal::precise::rint(t1_bot);
  const float f0_bot = t0_bot - metal::precise::rint(t0_bot);

  // Low-order correction pos * f_lo (split across p2, p1, p0 so pos > 2^24 stays exact).
  const float lo_term = (p2 * f_lo) + ((p1 * f_lo) + (p0 * f_lo));
  const float f_lo_red = lo_term - metal::precise::rint(lo_term);

  // Sum fractional turns and wrap cleanly into [-0.5, 0.5].
  float turns = ((f2_top + f1_top) + (f0_top + f2_bot)) +
                ((f1_bot + f0_bot) + f_lo_red);
  turns = turns - metal::precise::rint(turns);

  const float half_turns = 2.0f * turns; // in [-1.0, 1.0]
  cs = metal::precise::cospi(half_turns);
  sn = metal::precise::sinpi(half_turns);
}

// Defense-in-depth 2*pi range reduction when no FP64 host table is bound.
inline void rope_reduced_sincos_from_inv_freq(uint pos, float inv_freq,
                                              thread float &cs,
                                              thread float &sn) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  // Exact 12-bit + 12-bit + 24-bit split of 1 / (2 * pi) (err = 8.3e-17):
  constexpr float kInvTwoPiTop = 0.15911865234375f;        // 0x3e22f000 (12 sig bits)
  constexpr float kInvTwoPiMid = 3.628432750701904e-05f;   // 0x38183000 (12 sig bits)
  constexpr float kInvTwoPiLow = 6.4206382432985265e-09f;  // 0x31dc9c88 (24 sig bits)
  const float if_top = as_type<float>(as_type<uint>(inv_freq) & 0xFFFFF000u);
  const float if_bot = inv_freq - if_top;
  const float f_hi = if_top * kInvTwoPiTop;
  const float f_lo =
      (if_bot * kInvTwoPiTop) + (inv_freq * kInvTwoPiMid) +
      (inv_freq * kInvTwoPiLow);
  rope_exact_sincos_from_turns_hilo(pos, f_hi, f_lo, cs, sn);
}

// Unified YaRN / Exact-2pi / 0-ULP-Legacy pair sincos helper.
// When `(hdr.flags & (Active | Exact2Pi)) == 0`, executes the exact native
// legacy RoPE formula for 0-ULP invariance with `off` mode.
inline void rope_yarn_pair_sincos(device const uchar *table_ptr, uint pos,
                                  uint pair, uint rotary_dim, float theta,
                                  bool use_precise_legacy, thread float &cs,
                                  thread float &sn) {
  if (table_ptr != nullptr) {
    const RopeYarnGpuHeader hdr =
        *reinterpret_cast<device const RopeYarnGpuHeader *>(table_ptr);
    if (((hdr.flags & (kRopeYarnFlagActive | kRopeYarnFlagExact2Pi)) != 0u) &&
        pair < hdr.half_rotary_dim) {
      device const RopeYarnFreqPair *entries =
          reinterpret_cast<device const RopeYarnFreqPair *>(table_ptr + 16ul);
      const RopeYarnFreqPair fp = entries[pair];
      rope_exact_sincos_from_turns_hilo(pos, fp.freq_over_2pi_hi,
                                        fp.freq_over_2pi_lo, cs, sn);
      return;
    }
  }
  if (use_precise_legacy) {
    const float exponent =
        metal::precise::divide(float(2u * pair), float(rotary_dim));
    const float angle = metal::precise::divide(
        float(pos), metal::precise::pow(theta, exponent));
    cs = metal::precise::cos(angle);
    sn = metal::precise::sin(angle);
  } else {
    const float exponent = float(2u * pair) / float(rotary_dim);
    const float angle = float(pos) / metal::pow(theta, exponent);
    cs = metal::cos(angle);
    sn = metal::sin(angle);
  }
}

// Returns the uniform Query scale (`mscale^2`) when YaRN is active, or `1.0f`
// when inactive/off (keeping K and cos/sin unit-norm and unscaled).
inline float rope_yarn_query_scale(device const uchar *table_ptr) {
  if (table_ptr == nullptr) {
    return 1.0f;
  }
  const RopeYarnGpuHeader hdr =
      *reinterpret_cast<device const RopeYarnGpuHeader *>(table_ptr);
  if ((hdr.flags & kRopeYarnFlagActive) == 0u) {
    return 1.0f;
  }
  return (hdr.attn_scale_multiplier > 0.0f &&
          metal::isfinite(hdr.attn_scale_multiplier))
             ? hdr.attn_scale_multiplier
             : 1.0f;
}

#endif // OMLX_M5_ROPE_YARN_COMMON_H
