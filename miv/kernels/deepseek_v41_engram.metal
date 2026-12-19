// [MODEL:DeepSeek-V4.1-Flash] Physically isolated Row-Interleaved FP8 Engram
// dequantization (264 B/row) and signed-sqrt gated injection shaders.
#include <metal_stdlib>
using namespace metal;

struct Dsv41EngramDequantParams {
  uint num_rows;
};

struct Dsv41EngramRowDequantParams {
  uint num_rows;
  uint head_dim;
  uint row_bytes;
};

struct Dsv41EngramGateParams {
  uint n;
  uint hc_mult;
  uint dim;
  float eps;
  float clamp_value;
  uint has_token_mask;
  uint disable_signed_sqrt;
};

inline float dsv41_decode_f8_e4m3fn(uint code) {
  const float sign_v = (code & 0x80u) != 0u ? -1.0f : 1.0f;
  const uint exp = (code >> 3u) & 0x0Fu;
  const uint mant = code & 0x07u;
  if (exp == 15u && mant == 7u) {
    return NAN;
  }
  const float mag = (exp == 0u)
                        ? ldexp(float(mant) / 8.0f, -6)
                        : ldexp(1.0f + float(mant) / 8.0f, int(exp) - 7);
  return copysign(mag, sign_v);
}

inline float dsv41_decode_e8m0(uchar code) {
  return as_type<float>(code == 0u ? 0x00400000u : (uint(code) << 23u));
}

inline float dsv41_bf16_bits_to_f32(ushort bits) {
  return as_type<float>(uint(bits) << 16u);
}

inline ushort dsv41_bits_to_bf16_bits(uint bits) {
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return ushort((bits >> 16u) | 0x0040u);
  }
  const uint lsb = (bits >> 16u) & 1u;
  return ushort((bits + 0x7FFFu + lsb) >> 16u);
}

inline ushort dsv41_f32_to_bf16_bits(float v) {
  return dsv41_bits_to_bf16_bits(as_type<uint>(v));
}

// Exact IEEE-754 integer decode of F8_E4M3FN * F8_E8M0 -> FP32 bit pattern.
// Avoids Metal float-ALU denormal FTZ when s_code is small (e.g. E8M0=0 -> 2^-127).
inline uint dsv41_dequant_fp8_e8m0_bits(uchar w_code, uchar s_code) {
  const uint sign_bit = (uint(w_code) & 0x80u) << 24u;
  const uint e4 = (uint(w_code) >> 3u) & 0x0Fu;
  const uint m4 = uint(w_code) & 0x07u;
  if ((e4 == 15u && m4 == 7u) || s_code == 255u) {
    return 0x7FC00000u;
  }
  if ((w_code & 0x7Fu) == 0u) {
    return sign_bit;
  }
  uint sig = 0u;
  int e_w = 0;
  if (e4 == 0u) {
    sig = m4;
    e_w = -6;
    while ((sig & 8u) == 0u) {
      sig <<= 1u;
      --e_w;
    }
  } else {
    sig = 8u | m4;
    e_w = int(e4) - 7;
  }
  const int e_tot = e_w + (int(s_code) - 127);
  if (e_tot > 127) {
    return sign_bit | 0x7F800000u;
  }
  if (e_tot >= -126) {
    return sign_bit | (uint(e_tot + 127) << 23u) | ((sig & 7u) << 20u);
  }
  const uint shift = uint(-126 - e_tot);
  const uint mant24 = sig << 20u;
  return sign_bit | ((shift < 24u) ? (mant24 >> shift) : 0u);
}

// 256-dim native FP8+UE8M0 row: [256 B F8_E4M3FN | 8 B F8_E8M0] = 264 B/row
kernel void dsv41_engram_dequant_fp8_row_f32(
    device const uchar *packed_rows [[buffer(0)]],
    device uint *out_bits [[buffer(1)]],
    constant Dsv41EngramDequantParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total = p.num_rows * 256u;
  if (gid >= total) {
    return;
  }
  const uint row = gid >> 8u;
  const uint col = gid & 255u;
  const uint row_byte = row * 264u;
  const uchar w_code = packed_rows[row_byte + col];
  const uchar s_code = packed_rows[row_byte + 256u + (col >> 5u)];
  out_bits[gid] = dsv41_dequant_fp8_e8m0_bits(w_code, s_code);
}

kernel void dsv41_engram_dequant_fp8_row_bf16(
    device const uchar *packed_rows [[buffer(0)]],
    device ushort *out_bf16 [[buffer(1)]],
    constant Dsv41EngramRowDequantParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total = p.num_rows * p.head_dim;
  if (gid >= total || p.head_dim == 0u) {
    return;
  }
  const uint row = gid / p.head_dim;
  const uint col = gid % p.head_dim;
  const uint row_byte = row * p.row_bytes;
  const uchar w_code = packed_rows[row_byte + col];
  const uchar s_code = packed_rows[row_byte + p.head_dim + (col >> 5u)];
  out_bf16[gid] =
      dsv41_bits_to_bf16_bits(dsv41_dequant_fp8_e8m0_bits(w_code, s_code));
}

inline float dsv41_dequant_q6_elem(device const uchar *packed_rows,
                                   uint row_byte, uint head_dim, uint col) {
  const uchar b = packed_rows[row_byte + (col >> 1u)];
  const uchar hi = packed_rows[row_byte + (head_dim >> 1u) + (col >> 2u)];
  const uint code = ((uint(b) >> ((col & 1u) * 4u)) & 0x0Fu) |
                    (((uint(hi) >> ((col & 3u) * 2u)) & 0x03u) << 4u);
  const uint sb_off =
      row_byte + (head_dim >> 1u) + (head_dim >> 2u) + (col >> 6u) * 4u;
  const ushort sc_bits =
      ushort(packed_rows[sb_off]) | (ushort(packed_rows[sb_off + 1u]) << 8u);
  const ushort bi_bits = ushort(packed_rows[sb_off + 2u]) |
                         (ushort(packed_rows[sb_off + 3u]) << 8u);
  return fma(dsv41_bf16_bits_to_f32(sc_bits), float(code),
             dsv41_bf16_bits_to_f32(bi_bits));
}

kernel void dsv41_engram_dequant_q6_row_f32(
    device const uchar *packed_rows [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant Dsv41EngramRowDequantParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total = p.num_rows * p.head_dim;
  if (gid >= total || p.head_dim == 0u) {
    return;
  }
  const uint row = gid / p.head_dim;
  const uint col = gid % p.head_dim;
  out[gid] = dsv41_dequant_q6_elem(packed_rows, row * p.row_bytes, p.head_dim,
                                   col);
}

kernel void dsv41_engram_dequant_q6_row_bf16(
    device const uchar *packed_rows [[buffer(0)]],
    device ushort *out_bf16 [[buffer(1)]],
    constant Dsv41EngramRowDequantParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total = p.num_rows * p.head_dim;
  if (gid >= total || p.head_dim == 0u) {
    return;
  }
  const uint row = gid / p.head_dim;
  const uint col = gid % p.head_dim;
  const float val = dsv41_dequant_q6_elem(packed_rows, row * p.row_bytes,
                                          p.head_dim, col);
  out_bf16[gid] = dsv41_f32_to_bf16_bits(val);
}

// 1 SIMD group (32 threads) per (token, hc_copy) stream. Zero TG SRAM.
[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_engram_gate_inject_f32(
    device const float *h [[buffer(0)]],
    device const float *key [[buffer(1)]],
    device const float *value [[buffer(2)]],
    device const float *q_weight [[buffer(3)]],
    device const float *k_weight [[buffer(4)]],
    device const uchar *token_mask [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant Dsv41EngramGateParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint stream_row = tg_pos.x;
  const uint total_rows = p.n * p.hc_mult;
  if (stream_row >= total_rows || p.dim == 0u) {
    return;
  }
  const uint tok = stream_row / p.hc_mult;
  const uint c = stream_row % p.hc_mult;

  const uint vec_off = stream_row * p.dim;
  const uint w_off = c * p.dim;
  const uint val_off = tok * p.dim;

  float sum_h2 = 0.0f;
  float sum_k2 = 0.0f;
  float sum_dot = 0.0f;
  for (uint d = lane; d < p.dim; d += 32u) {
    const float hv = h[vec_off + d];
    const float kv = key[vec_off + d];
    const float w = q_weight[w_off + d] * k_weight[w_off + d];
    sum_h2 += hv * hv;
    sum_k2 += kv * kv;
    sum_dot += hv * w * kv;
  }
  const float inv_dim = 1.0f / float(p.dim);
  const float mean_h2 = simd_sum(sum_h2) * inv_dim;
  const float mean_k2 = simd_sum(sum_k2) * inv_dim;
  const float dot_total = simd_sum(sum_dot);
  const float rstd = rsqrt(mean_h2 + p.eps) * rsqrt(mean_k2 + p.eps);
  const float dot = dot_total * rstd * rsqrt(float(p.dim));

  float gate_in = dot;
  if (p.disable_signed_sqrt == 0u) {
    const float mag = sqrt(max(fabs(dot), p.clamp_value));
    gate_in = copysign(mag, dot);
  }
  float gate = 1.0f / (1.0f + exp(-gate_in));
  if (p.has_token_mask != 0u && token_mask[tok] == 0u) {
    gate = 0.0f;
  }

  for (uint d = lane; d < p.dim; d += 32u) {
    out[vec_off + d] = h[vec_off + d] + gate * value[val_off + d];
  }
}
