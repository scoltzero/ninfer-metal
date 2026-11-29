#pragma once
#include <metal_stdlib>

// E2M1 magnitudes times two: {0,1,2,3,4,6,8,12}. Keeping the complete codec
// in an immediate avoids an implicit global-constant resource. That resource
// produced zero LUT values in Metal 4 pipelines under GPU Shader Validation.
inline float omlx_m5_decode_fp4(uint code) {
  const float magnitude =
      0.5f * float((0xc8643210u >> ((code & 7u) * 4u)) & 15u);
  return (code & 8u) == 0 ? magnitude : -magnitude;
}

// mivfp4_{e2m1,gauss}_g64_s16_v1 register-only 32-bit immediate decoders (0 B LUT, 0 64-bit shifts).
// Codebook 0 (E2M1_X2):      ±{0, 1, 2, 3, 4, 6, 8, 12}, u_s in 0..10 -> [-120, +120]
// Codebook 1 (MIV_GAUSS_I8): ±{0, 1, 3, 5, 7, 10, 13, 18}, u_s in 0..7 -> [-126, +126]
// Note: for MIV_GAUSS_I8, (mag - m) = {0, 0, 1, 2, 3, 5, 7, 11} fits in a single 32-bit uint (0xB7532100u).
template <uint Codebook>
inline int8_t omlx_m5_mivfp4_decode_unit_i8(uint nib) {
  const uint m = nib & 7u;
  const int mag = (Codebook == 0u)
      ? int((0xC8643210u >> (m * 4u)) & 0xFu)
      : int(m + ((0xB7532100u >> (m * 4u)) & 0xFu));
  return int8_t((nib & 8u) ? -mag : mag);
}

template <uint Codebook>
inline float omlx_m5_mivfp4_decode_unit_f32(uint nib) {
  const uint m = nib & 7u;
  const uint mag = (Codebook == 0u)
      ? ((0xC8643210u >> (m * 4u)) & 0xFu)
      : (m + ((0xB7532100u >> (m * 4u)) & 0xFu));
  const half h = as_type<half>(ushort(0x6400u | mag)) - 1024.0h;
  return float(as_type<half>(ushort(as_type<ushort>(h) | ((nib & 8u) << 12u))));
}

inline int8_t omlx_m5_mivfp4_decode_unit_i8_dyn(uint nib, uint codebook) {
  const uint m = nib & 7u;
  const int mag = (codebook == 0u)
      ? int((0xC8643210u >> (m * 4u)) & 0xFu)
      : int(m + ((0xB7532100u >> (m * 4u)) & 0xFu));
  return int8_t((nib & 8u) ? -mag : mag);
}

inline float omlx_m5_mivfp4_super_scale_f32(uint ms_u) {
  return as_type<float>((ms_u & 0xFFFFu) << 16u);
}

inline int8_t omlx_m5_mivfp4_sub_scale_i8(uint ms_u, uint s) {
  return int8_t((ms_u >> (16u + (s & 3u) * 4u)) & 0xFu);
}

template <uint Codebook>
inline float omlx_m5_mivfp4_dequant_f32(uint nib, uint ms_u, uint s) {
  const int prod = int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(nib)) *
                   int(omlx_m5_mivfp4_sub_scale_i8(ms_u, s));
  return omlx_m5_mivfp4_super_scale_f32(ms_u) * float(prod);
}

template <uint Codebook>
inline float omlx_m5_mivfp4_dequant_f32(uint nib, float sc, int8_t u_s) {
  const int prod =
      int(omlx_m5_mivfp4_decode_unit_i8<Codebook>(nib)) * int(u_s);
  return sc * float(prod);
}

inline float omlx_m5_mivfp4_dequant_dyn_f32(uint nib, uint ms_u, uint s,
                                            uint codebook) {
  const int prod = int(omlx_m5_mivfp4_decode_unit_i8_dyn(nib, codebook)) *
                   int(omlx_m5_mivfp4_sub_scale_i8(ms_u, s));
  return omlx_m5_mivfp4_super_scale_f32(ms_u) * float(prod);
}
