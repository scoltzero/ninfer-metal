// [MODEL:DeepSeek-V4.1-Flash] Physically isolated Metal 4 backend compute
// kernels for end-to-end 40L DeepSeek-V4.1-Flash-1214 + DSpark MTP + Engram.
// Every kernel stays strictly <= 10,240 B TG SRAM with zero thread-local arrays
// and 0 B AGX register spills on Apple10. Must NEVER be merged into Qwen paths.

#include "common_math.h"
#include "fp4_codec.h"
#include "fwht64.h"
#include "mivt_common.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct Dsv41EmbedParams {
  uint rows;
  uint dim;
  uint padded_k;
  uint hc_mult;
  uint init_pre_mix;
};

struct Dsv41EmbedDirectParams {
  uint rows;
  uint dim;
  uint hc_mult;
  uint is_f32;
  uint init_pre_mix;
};

struct Dsv41HcMixProjParams {
  uint rows;
  uint mix_hc;
  uint hc_dim;
  float norm_eps;
};

struct Dsv41HcPreRmsParams {
  uint rows;
  uint dim;
  uint hc_mult;
  uint write_bf16;
  float eps;
};

struct Dsv41RmsNormParams {
  uint rows;
  uint dim;
  uint write_bf16;
  float eps;
};

struct Dsv41QuantA8Params {
  uint rows;
  uint k_dim;
  uint padded_k;
  uint mp;
};

struct Dsv41Q8GemvParams {
  uint n_per_group;
  uint group_in;
  uint o_groups;
  uint groups_per_row;
  uint q8_out_k;
};

struct Dsv41Q8SmallMParams {
  uint n_per_group;
  uint group_in;
  uint o_groups;
  uint groups_per_row;
  uint q8_out_k;
  uint rows;
  uint y_stride;
};

struct Dsv41Q8GemmParams {
  uint rows;
  uint n;
  uint k_in;
  uint group_k;
  uint mp;
  uint y_stride;
  uint o_groups;
  uint write_mask; // bit 0: float y_f32, bit 1: bfloat y_bf16
};

struct Dsv41Mivfp4GemvParams {
  uint n;
  uint k;
  uint padded_k;
  uint bn;
  uint padded_n;
};

struct Dsv41Mivfp4SmallMParams {
  uint n;
  uint k;
  uint padded_k;
  uint bn;
  uint padded_n;
  uint rows;
};

struct Dsv41DirectLinearParams {
  uint rows;
  uint n;
  uint k;
  uint is_f32;
  float out_scale;
};

struct Dsv41RopePosParams {
  uint bsz;
  uint seq_len;
  uint heads;
  uint stride;
  uint rope_dim;
  uint inverse;
  uint start_pos;
  uint use_pos_buf;
};

struct Dsv41WindowKvWriteParams {
  uint bsz;
  uint seq_len;
  uint head_dim;
  uint win_size;
  uint start_pos;
  uint stride_t;
};

struct Dsv41CompressorPoolParams {
  uint bsz;
  uint seq_len;
  uint head_dim;
  uint ratio;
  uint start_pos;
  uint new_latents;
};

struct Dsv41CompressKvStoreParams {
  uint bsz;
  uint new_latents;
  uint head_dim;
  uint prev_compress_len;
  uint max_compress_len;
  uint is_fp4;
  uint record_bytes;
};

struct Dsv41IndexerKStoreParams {
  uint bsz;
  uint new_latents;
  uint ihd;
  uint prev_compress_len;
  uint max_compress_len;
};

struct Dsv41IndexerScoreParams {
  uint bsz;
  uint seq_len;
  uint total_c;
  uint inh;
  uint ihd;
  uint start_pos;
  uint ratio;
  uint max_compress_len;
  uint full_c_stride;
};

struct Dsv41IndexerCandParams {
  uint bsz;
  uint seq_len;
  uint total_c;
  uint ratio;
  uint start_pos;
  uint topk_blocks;
  uint block_size;
  uint cand_stride;
};

struct Dsv41IndexerTopkParams {
  uint rows;
  uint total_c;
  uint topk;
  uint ratio;
  uint start_pos;
  uint seq_len;
  uint use_cand_mask;
  uint cand_stride;
};

struct Dsv41Csa2AttnParams {
  uint bsz;
  uint seq_len;
  uint heads;
  uint head_dim;
  uint rope_dim;
  uint win_size;
  uint start_pos;
  uint comp_k;
  uint max_compress_len;
  uint is_fp4;
  uint record_bytes;
  uint disable_sink;
  uint inverse_rope;
  float softmax_scale;
};

struct Dsv41VerifyBucketParams {
  uint rows;
  uint num_experts;
  uint top_k;
  uint bm;
  uint gu_grid_x;
  uint dn_grid_x;
};

struct Dsv41WxA8BucketParams {
  uint rows;
  uint num_experts;
  uint top_k;
  uint hot_threshold;
  uint hetero_enabled;
  uint gu_grid_x;
  uint dn_grid_x;
};

struct Dsv41CollapseRmsParams {
  uint out_rows;
  uint total_rows;
  uint dim;
  uint hc_mult;
  uint use_row_indices;
  float eps;
};

struct Dsv41ArgmaxParams {
  uint rows;
  uint vocab;
};

struct Dsv41CopyParams {
  uint count;
};

struct Dsv41Mivfp4SwigluGemvParams {
  uint n;
  uint k;
  uint padded_k;
  uint bn;
  uint padded_n;
  float swiglu_limit;
};

struct Dsv41Mivfp4SwigluSmallMParams {
  uint n;
  uint k;
  uint padded_k;
  uint bn;
  uint padded_n;
  uint rows;
  float swiglu_limit;
};

struct Dsv41HcSplitSinkhornSplitKParams {
  uint n;
  uint hc_mult;
  uint mix_hc;
  uint hc_dim;
  uint sinkhorn_iters;
  float eps;
  float norm_eps;
};

struct Dsv41HcPostVec4Params {
  uint n;
  uint d;
  uint hc_mult;
};

struct Dsv41HcPostCollapseParams {
  uint rows;
  uint dim;
  uint hc_mult;
  uint has_x_sub_add;
  float eps;
};

struct Dsv41Csa2SplitKvParams {
  uint bsz;
  uint seq_len;
  uint heads;
  uint head_dim;
  uint rope_dim;
  uint win_size;
  uint start_pos;
  uint comp_k;
  uint max_compress_len;
  uint is_fp4;
  uint record_bytes;
  uint disable_sink;
  uint inverse_rope;
  uint num_splits;
  float softmax_scale;
};

struct Dsv41MivtRowExactGateUpParams {
  uint rows;
  uint top_k;
  uint nt;
  uint kt_groups;
  uint n_dim;
  uint padded_k;
  ulong expert_stride_u32;
  uint osign_stride_bytes;
  uint w2_isign_stride_bytes;
  uint inter_blocks;
  uint fmt13_id;
  float swiglu_limit;
};

struct Dsv41MivtRowExactDownParams {
  uint rows;
  uint top_k;
  uint nt;
  uint kt_groups;
  uint n_dim;
  uint padded_k;
  ulong expert_stride_u32;
  uint osign_stride_bytes;
  uint mid_xsum_blocks;
  uint fmt2_id;
  uint has_shared;
  uint has_residual;
};

struct Dsv41MarkovGatherParams {
  uint rank;
  uint padded_k;
  uint step_idx;
};

struct Dsv41MarkovAddArgmaxParams {
  uint vocab;
  uint step_idx;
  uint write_bf16;
  uint do_argmax;
};

struct Dsv41VerifyRingCopyParams {
  uint hd;
  uint win_size;
  uint start_pos;
  uint idx_begin;
  uint idx_end;
  uint restore;
  uint backup_stride;
};

struct Dsv41VerifyCompReconstructParams {
  uint hd;
  uint ratio;
  uint sp;
  uint new_pos;
};

namespace {

inline uint dsv41_pi64(uint off) {
  return ((off & 12u) << 2u) | ((off >> 2u) & 12u) | (off & 3u);
}

constant constexpr int kDsv41GaussMag[8] = {0, 1, 3, 5, 7, 10, 13, 18};
constant constexpr float kDsv41GaussF32[16] = {
    0.0f,  1.0f,  3.0f,  5.0f,  7.0f,  10.0f,  13.0f,  18.0f,
    0.0f, -1.0f, -3.0f, -5.0f, -7.0f, -10.0f, -13.0f, -18.0f,
};

inline int dsv41_mivfp4_gauss_unit(uint nib) {
  const int v = kDsv41GaussMag[nib & 7u];
  return ((nib & 8u) != 0u) ? -v : v;
}

inline uint dsv41_encode_e4m3fn_u8(float x) {
  const float clamped = clamp(x, -448.0f, 448.0f);
  const float ax = fabs(clamped);
  const uint sign = (clamped < 0.0f) ? 0x80u : 0u;
  if (ax == 0.0f) {
    return sign;
  }
  uint best_code = 0u;
  float best_err = 1e30f;
  for (uint e = 0u; e < 16u; ++e) {
    const uint m_max = (e == 15u) ? 7u : 8u;
    for (uint m = 0u; m < m_max; ++m) {
      const float val = (e == 0u) ? ldexp(float(m) / 8.0f, -6)
                                  : ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
      const float err = fabs(ax - val);
      if (err < best_err || (err == best_err && (m & 1u) == 0u)) {
        best_err = err;
        best_code = (e << 3u) | m;
      }
    }
  }
  return sign | best_code;
}

inline float dsv41_decode_e4m3fn(uint code) {
  const float sgn = (code & 0x80u) != 0u ? -1.0f : 1.0f;
  const uint e = (code >> 3u) & 0x0Fu;
  const uint m = code & 0x07u;
  if (e == 15u && m == 7u) {
    return NAN;
  }
  const float mag = (e == 0u) ? ldexp(float(m) / 8.0f, -6)
                              : ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
  return copysign(mag, sgn);
}

inline uint dsv41_float_to_ordered_u32(float f) {
  const uint u = as_type<uint>(f);
  return ((u & 0x80000000u) != 0u) ? ~u : (u ^ 0x80000000u);
}

inline float dsv41_ordered_u32_to_float(uint o) {
  const uint u = ((o & 0x80000000u) != 0u) ? (o ^ 0x80000000u) : ~o;
  return as_type<float>(u);
}

inline bool dsv41_has_apple10_i8_layout() {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto b = op.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  ushort i0 = 0u;
  ushort i2 = 2u;
  return (int(b.get_multidimensional_index(i2)[0]) -
          int(b.get_multidimensional_index(i0)[0])) == 2;
}

struct Dsv41Q8NaxTgStorage {
  alignas(16) int8_t As_i8[64u * 64u]; // 4,096 B
  alignas(16) int8_t Ws_i8[64u * 64u]; // 4,096 B
  float Sa_s[64u];                      //   256 B
  float Ra_s[64u];                      //   256 B
  float Sc_s[64u];                      //   256 B
  float Bw_s[64u];                      //   256 B
};
static_assert(sizeof(Dsv41Q8NaxTgStorage) == 9216ul,
              "Dsv41Q8NaxTgStorage must be 9,216 B <= 10.0 KiB");
static_assert(sizeof(Dsv41Q8NaxTgStorage) <= kApple10HighOccTgSramBytes,
              "Dsv41Q8NaxTgStorage exceeds 10.0 KiB budget");

} // namespace

// ============================================================================
// 1. Embedding + 4-Stream HC + RMSNorm + Format Conversion
// ============================================================================

kernel void dsv41_embed_q8_to_hc_f32(
    device const uchar *codes [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const int *token_ids [[buffer(3)]],
    device float *h_stream [[buffer(4)]],
    device float *pre_mix [[buffer(5)]],
    constant Dsv41EmbedParams &p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x;
  const uint row = gid.y;
  if (row >= p.rows || d >= p.dim) {
    return;
  }
  const int tid = token_ids[row];
  const uint g = d >> 6u;
  const uint groups_per_row = p.padded_k >> 6u;
  const ulong w_off = ulong(tid) * ulong(p.padded_k) + ulong(d);
  const ulong g_off = ulong(tid) * ulong(groups_per_row) + ulong(g);
  const float val = fma(float(scales[g_off]), float(codes[w_off]), float(biases[g_off]));
  const ulong dst_base = ulong(row) * ulong(p.hc_mult) * ulong(p.dim) + ulong(d);
  for (uint c = 0u; c < p.hc_mult; ++c) {
    h_stream[dst_base + ulong(c) * ulong(p.dim)] = val;
  }
  if (p.init_pre_mix != 0u && d < p.hc_mult) {
    pre_mix[ulong(row) * ulong(p.hc_mult) + ulong(d)] = (d == 0u) ? 1.0f : 0.0f;
  }
}

kernel void dsv41_embed_direct_to_hc_f32(
    device const uchar *data [[buffer(0)]],
    device const int *token_ids [[buffer(1)]],
    device float *h_stream [[buffer(2)]],
    device float *pre_mix [[buffer(3)]],
    constant Dsv41EmbedDirectParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x;
  const uint row = gid.y;
  if (row >= p.rows || d >= p.dim) {
    return;
  }
  const int tid = token_ids[row];
  const ulong elem = ulong(tid) * ulong(p.dim) + ulong(d);
  float val = 0.0f;
  if (p.is_f32 != 0u) {
    val = reinterpret_cast<device const float *>(data)[elem];
  } else {
    val = float(reinterpret_cast<device const bfloat *>(data)[elem]);
  }
  const ulong dst_base = ulong(row) * ulong(p.hc_mult) * ulong(p.dim) + ulong(d);
  for (uint c = 0u; c < p.hc_mult; ++c) {
    h_stream[dst_base + ulong(c) * ulong(p.dim)] = val;
  }
  if (p.init_pre_mix != 0u && d < p.hc_mult) {
    pre_mix[ulong(row) * ulong(p.hc_mult) + ulong(d)] = (d == 0u) ? 1.0f : 0.0f;
  }
}

kernel void dsv41_q8_g64_gather_f32(
    device const uchar *codes [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const int *token_ids [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Dsv41EmbedParams &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x;
  const uint row = gid.y;
  if (row >= p.rows || d >= p.dim) {
    return;
  }
  const int tid = token_ids[row];
  const uint g = d >> 6u;
  const uint groups_per_row = p.padded_k >> 6u;
  const ulong w_off = ulong(tid) * ulong(p.padded_k) + ulong(d);
  const ulong g_off = ulong(tid) * ulong(groups_per_row) + ulong(g);
  out[ulong(row) * ulong(p.dim) + ulong(d)] =
      fma(float(scales[g_off]), float(codes[w_off]), float(biases[g_off]));
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_hc_mix_proj_f32(
    device const float *h_stream [[buffer(0)]],
    device const float *hc_fn [[buffer(1)]],
    device float *mixes [[buffer(2)]],
    constant Dsv41HcMixProjParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint m = tg.x;
  const uint row = tg.y;
  if (row >= p.rows || m >= p.mix_hc) {
    return;
  }
  threadgroup float tg_h2[4];
  threadgroup float tg_dot[4];
  const ulong h_base = ulong(row) * ulong(p.hc_dim);
  const ulong w_base = ulong(m) * ulong(p.hc_dim);

  float sum_h2 = 0.0f;
  float sum_dot = 0.0f;
  const uint vec4_n = p.hc_dim >> 2u;
  device const float4 *h4 = reinterpret_cast<device const float4 *>(h_stream + h_base);
  device const float4 *w4 = reinterpret_cast<device const float4 *>(hc_fn + w_base);
  for (uint i = tid; i < vec4_n; i += 128u) {
    const float4 hv = h4[i];
    const float4 wv = w4[i];
    sum_h2 += dot(hv, hv);
    sum_dot += dot(hv, wv);
  }
  const float sg_h2 = simd_sum(sum_h2);
  const float sg_dt = simd_sum(sum_dot);
  if (lane == 0u) {
    tg_h2[sg] = sg_h2;
    tg_dot[sg] = sg_dt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot_h2 = simd_sum((lane < 4u) ? tg_h2[lane] : 0.0f);
    const float tot_dt = simd_sum((lane < 4u) ? tg_dot[lane] : 0.0f);
    if (lane == 0u) {
      const float rstd = rsqrt(tot_h2 / float(p.hc_dim) + p.norm_eps);
      mixes[ulong(row) * ulong(p.mix_hc) + ulong(m)] = tot_dt * rstd;
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_hc_pre_rmsnorm_bf16w_f32(
    device const float *h_stream [[buffer(0)]],
    device const float *pre_mix [[buffer(1)]],
    device const bfloat *norm_w [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    device bfloat *out_bf16 [[buffer(4)]],
    constant Dsv41HcPreRmsParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x;
  if (row >= p.rows) {
    return;
  }
  threadgroup float tg_ss[8];
  const ulong h_base = ulong(row) * ulong(p.hc_mult) * ulong(p.dim);
  const ulong m_base = ulong(row) * ulong(p.hc_mult);
  const ulong o_base = ulong(row) * ulong(p.dim);

  float ss = 0.0f;
  if ((p.dim & 3u) == 0u && p.dim <= 5120u && p.write_bf16 == 0u) {
    const uint dim4 = p.dim >> 2u;
    float4 acc_reg[5];
    #pragma clang loop unroll(full)
    for (uint step = 0u; step < 5u; ++step) {
      const uint d4 = tid + step * 256u;
      if (d4 < dim4) {
        float4 acc4 = float4(0.0f);
        const ulong d_off = ulong(d4) * 4ul;
        for (uint c = 0u; c < p.hc_mult; ++c) {
          const float4 hv = *reinterpret_cast<const device float4 *>(
              h_stream + h_base + ulong(c) * ulong(p.dim) + d_off);
          acc4 += pre_mix[m_base + ulong(c)] * hv;
        }
        acc_reg[step] = acc4;
        ss += dot(acc4, acc4);
      } else {
        acc_reg[step] = float4(0.0f);
      }
    }
    const float sg_ss = simd_sum(ss);
    if (lane == 0u) {
      tg_ss[sg] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float tot = simd_sum((lane < 8u) ? tg_ss[lane] : 0.0f);
      if (lane == 0u) {
        tg_ss[0] = rsqrt(tot / float(p.dim) + p.eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = tg_ss[0];
    device float4 *out4 = reinterpret_cast<device float4 *>(out_f32 + o_base);
    device const bfloat *nw = norm_w;
    #pragma clang loop unroll(full)
    for (uint step = 0u; step < 5u; ++step) {
      const uint d4 = tid + step * 256u;
      if (d4 < dim4) {
        const ulong d_off = ulong(d4) * 4ul;
        const float4 w4 = float4(float(nw[d_off]), float(nw[d_off + 1ul]),
                                 float(nw[d_off + 2ul]), float(nw[d_off + 3ul]));
        out4[d4] = acc_reg[step] * rstd * w4;
      }
    }
    return;
  }
  if ((p.dim & 3u) == 0u) {
    const uint dim4 = p.dim >> 2u;
    device float4 *out4 = reinterpret_cast<device float4 *>(out_f32 + o_base);
    for (uint d4 = tid; d4 < dim4; d4 += 256u) {
      float4 acc4 = float4(0.0f);
      const ulong d_off = ulong(d4) * 4ul;
      for (uint c = 0u; c < p.hc_mult; ++c) {
        const float4 hv = *reinterpret_cast<const device float4 *>(
            h_stream + h_base + ulong(c) * ulong(p.dim) + d_off);
        acc4 += pre_mix[m_base + ulong(c)] * hv;
      }
      out4[d4] = acc4;
      ss += dot(acc4, acc4);
    }
  } else {
    for (uint d = tid; d < p.dim; d += 256u) {
      float acc = 0.0f;
      for (uint c = 0u; c < p.hc_mult; ++c) {
        acc += pre_mix[m_base + ulong(c)] *
               h_stream[h_base + ulong(c) * ulong(p.dim) + ulong(d)];
      }
      out_f32[o_base + ulong(d)] = acc;
      ss += acc * acc;
    }
  }
  const float sg_ss = simd_sum(ss);
  if (lane == 0u) {
    tg_ss[sg] = sg_ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot = simd_sum((lane < 8u) ? tg_ss[lane] : 0.0f);
    if (lane == 0u) {
      tg_ss[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = tg_ss[0];
  if ((p.dim & 3u) == 0u) {
    const uint dim4 = p.dim >> 2u;
    device float4 *out4 = reinterpret_cast<device float4 *>(out_f32 + o_base);
    device const bfloat *nw = norm_w;
    for (uint d4 = tid; d4 < dim4; d4 += 256u) {
      const ulong d_off = ulong(d4) * 4ul;
      const float4 w4 = float4(float(nw[d_off]), float(nw[d_off + 1ul]),
                               float(nw[d_off + 2ul]), float(nw[d_off + 3ul]));
      const float4 y4 = out4[d4] * rstd * w4;
      out4[d4] = y4;
      if (p.write_bf16 != 0u) {
        device bfloat *ob = out_bf16 + o_base + d_off;
        ob[0] = bfloat(y4.x);
        ob[1] = bfloat(y4.y);
        ob[2] = bfloat(y4.z);
        ob[3] = bfloat(y4.w);
      }
    }
  } else {
    for (uint d = tid; d < p.dim; d += 256u) {
      const float y = out_f32[o_base + ulong(d)] * rstd * float(norm_w[d]);
      out_f32[o_base + ulong(d)] = y;
      if (p.write_bf16 != 0u) {
        out_bf16[o_base + ulong(d)] = bfloat(y);
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_rmsnorm_bf16w_f32(
    device const float *x [[buffer(0)]],
    device const bfloat *norm_w [[buffer(1)]],
    device float *out_f32 [[buffer(2)]],
    device bfloat *out_bf16 [[buffer(3)]],
    constant Dsv41RmsNormParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x;
  if (row >= p.rows) {
    return;
  }
  threadgroup float tg_ss[8];
  const ulong base = ulong(row) * ulong(p.dim);
  float ss = 0.0f;
  for (uint d = tid; d < p.dim; d += 256u) {
    const float v = x[base + ulong(d)];
    ss += v * v;
  }
  const float sg_ss = simd_sum(ss);
  if (lane == 0u) {
    tg_ss[sg] = sg_ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot = simd_sum((lane < 8u) ? tg_ss[lane] : 0.0f);
    if (lane == 0u) {
      tg_ss[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = tg_ss[0];
  for (uint d = tid; d < p.dim; d += 256u) {
    const float y = x[base + ulong(d)] * rstd * float(norm_w[d]);
    out_f32[base + ulong(d)] = y;
    if (p.write_bf16 != 0u) {
      out_bf16[base + ulong(d)] = bfloat(y);
    }
  }
}

kernel void dsv41_bf16_to_f32(
    device const bfloat *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < count) {
    dst[gid] = float(src[gid]);
  }
}

kernel void dsv41_f32_to_bf16(
    device const float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < count) {
    dst[gid] = bfloat(src[gid]);
  }
}

kernel void dsv41_add_f32(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < count) {
    out[gid] = a[gid] + b[gid];
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_fwht64_f32(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint &k_dim [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint g = tg.x;
  const uint row = tg.y;
  const ulong off = ulong(row) * ulong(k_dim) + ulong(g) * 64ul;
  float v0 = x[off + ulong(lane * 2u + 0u)];
  float v1 = x[off + ulong(lane * 2u + 1u)];
  omlx_m5_fwht64_sg32(v0, v1, lane);
  out[off + ulong(lane * 2u + 0u)] = v0;
  out[off + ulong(lane * 2u + 1u)] = v1;
}

// ============================================================================
// 2. Q8 (oq_affine_q8_g64_bf16_v1 / oq_rowsplit_k128_v1) Linear Suite
// ============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_q8_g64_gemv_f32(
    device const float *x [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]],
    device const bfloat *biases [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Dsv41Q8GemvParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row_in_group = tg.x * 4u + sg;
  const uint g_idx = tg.y;
  if (row_in_group >= p.n_per_group || g_idx >= p.o_groups) {
    return;
  }
  const uint w_row = g_idx * p.n_per_group + row_in_group;
  const uint k_groups = p.group_in >> 6u;
  const ulong x_base = ulong(g_idx) * ulong(p.group_in);
  const ulong w_base = ulong(w_row) * ulong(p.q8_out_k);
  const ulong sb_base = ulong(w_row) * ulong(p.groups_per_row);

  if (p.group_in >= 64u && (p.group_in & 63u) == 0u &&
      (p.q8_out_k & 63u) == 0u) {
    const uint quad = lane >> 2u;
    const uint sub = lane & 3u;
    float acc = 0.0f;
    for (uint g_base = 0u; g_base < k_groups; g_base += 8u) {
      const uint g = g_base + quad;
      const bool active = (g < k_groups);
      float l_xsum = 0.0f;
      float l_qdot = 0.0f;
      if (active) {
        const ulong c0 = ulong(g) * 64ul + ulong(sub) * 16ul;
        const uint4 cw =
            *reinterpret_cast<device const uint4 *>(codes + w_base + c0);
        const device float4 *xp =
            reinterpret_cast<device const float4 *>(x + x_base + c0);
        const float4 xv0 = xp[0];
        const float4 xv1 = xp[1];
        const float4 xv2 = xp[2];
        const float4 xv3 = xp[3];
        const float4 w0 = float4(
            float(cw.x & 0xFFu), float((cw.x >> 8u) & 0xFFu),
            float((cw.x >> 16u) & 0xFFu), float((cw.x >> 24u) & 0xFFu));
        const float4 w1 = float4(
            float(cw.y & 0xFFu), float((cw.y >> 8u) & 0xFFu),
            float((cw.y >> 16u) & 0xFFu), float((cw.y >> 24u) & 0xFFu));
        const float4 w2 = float4(
            float(cw.z & 0xFFu), float((cw.z >> 8u) & 0xFFu),
            float((cw.z >> 16u) & 0xFFu), float((cw.z >> 24u) & 0xFFu));
        const float4 w3 = float4(
            float(cw.w & 0xFFu), float((cw.w >> 8u) & 0xFFu),
            float((cw.w >> 16u) & 0xFFu), float((cw.w >> 24u) & 0xFFu));
        const float4 xsum4 = xv0 + xv1 + xv2 + xv3;
        l_xsum = xsum4.x + xsum4.y + xsum4.z + xsum4.w;
        l_qdot = dot(xv0, w0) + dot(xv1, w1) + dot(xv2, w2) + dot(xv3, w3);
      }
      l_xsum += simd_shuffle_xor(l_xsum, 1u);
      l_xsum += simd_shuffle_xor(l_xsum, 2u);
      l_qdot += simd_shuffle_xor(l_qdot, 1u);
      l_qdot += simd_shuffle_xor(l_qdot, 2u);
      if (sub == 0u && active) {
        const float sc = float(scales[sb_base + ulong(g)]);
        const float bi = float(biases[sb_base + ulong(g)]);
        acc = fma(sc, l_qdot, fma(bi, l_xsum, acc));
      }
    }
    const float total = simd_sum(acc);
    if (lane == 0u) {
      y[w_row] = total;
    }
    return;
  }

  float acc = 0.0f;
  for (uint g = 0u; g < k_groups; ++g) {
    const uint c0 = g * 64u + lane * 2u;
    const float x0 = x[x_base + ulong(c0)];
    const float x1 = x[x_base + ulong(c0 + 1u)];
    const uchar2 w2 = *reinterpret_cast<device const uchar2 *>(codes + w_base + ulong(c0));
    const float xsum = simd_sum(x0 + x1);
    const float qdot = simd_sum(fma(x0, float(w2.x), x1 * float(w2.y)));
    if (lane == 0u) {
      const float sc = float(scales[sb_base + ulong(g)]);
      const float bi = float(biases[sb_base + ulong(g)]);
      acc = fma(sc, qdot, fma(bi, xsum, acc));
    }
  }
  if (lane == 0u) {
    y[w_row] = acc;
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_quantize_f32_to_a8_g64(
    device const float *x [[buffer(0)]],
    device int8_t *qa_out [[buffer(1)]],
    device float *sa_out [[buffer(2)]],
    device float *ra_out [[buffer(3)]],
    constant Dsv41QuantA8Params &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint g = tg.x;
  const uint row = tg.y;
  const uint groups = p.padded_k >> 6u;
  if (g >= groups || row >= p.mp) {
    return;
  }
  const ulong col_off = ulong(row) * ulong(p.padded_k) + ulong(g) * 64ul;
  if (row >= p.rows) {
    reinterpret_cast<device char2 *>(qa_out + col_off)[lane] = char2(0);
    if (lane == 0u) {
      sa_out[ulong(g) * ulong(p.mp) + ulong(row)] = 0.0f;
      ra_out[ulong(g) * ulong(p.mp) + ulong(row)] = 0.0f;
    }
    return;
  }
  const uint c0 = g * 64u + lane * 2u;
  const float x0 = (c0 < p.k_dim) ? x[ulong(row) * ulong(p.k_dim) + ulong(c0)] : 0.0f;
  const float x1 = (c0 + 1u < p.k_dim) ? x[ulong(row) * ulong(p.k_dim) + ulong(c0 + 1u)] : 0.0f;
  const float amax = simd_max(max(fabs(x0), fabs(x1)));
  const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
  const float inv_scale = scale > 0.0f ? (127.0f / amax) : 0.0f;
  const int q0 = clamp(int(rint(x0 * inv_scale)), -127, 127);
  const int q1 = clamp(int(rint(x1 * inv_scale)), -127, 127);
  reinterpret_cast<device char2 *>(qa_out + col_off)[lane] = char2(int8_t(q0), int8_t(q1));
  const float ra_v = simd_sum(x0 + x1);
  if (lane == 0u) {
    const ulong s_off = ulong(g) * ulong(p.mp) + ulong(row);
    sa_out[s_off] = scale;
    ra_out[s_off] = ra_v;
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_q8_g64_gemm_nax_f32(
    device const int8_t *qa [[buffer(0)]],
    device const float *sa [[buffer(1)]],
    device const float *ra [[buffer(2)]],
    device const uchar *codes [[buffer(3)]],
    device const bfloat *scales [[buffer(4)]],
    device const bfloat *biases [[buffer(5)]],
    device float *y_f32 [[buffer(6)]],
    device bfloat *y_bf16 [[buffer(7)]],
    constant Dsv41Q8GemmParams &p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint n0 = tg.x * 64u;
  const uint rb = tg.y * 64u;
  const uint o_grp = tg.z;
  if (n0 >= p.n || rb >= p.rows || o_grp >= p.o_groups) {
    return;
  }
  threadgroup Dsv41Q8NaxTgStorage tg_mem;

  const uint tid = sg * 32u + lane;
  const uint k_stride_a = p.o_groups * p.k_in;
  const uint g_off_a = o_grp * (p.k_in >> 6u);
  const uint w_row_base = o_grp * p.n;
  const uint groups = p.k_in >> 6u;
  const uint w_groups_row = p.group_k >> 6u;

  const uint a_r0 = tid >> 2u;
  const uint a_r1 = a_r0 + 32u;
  const uint a_c16 = (tid & 3u) * 16u;
  const uint w_row = tid >> 1u;
  const uint w_c32 = (tid & 1u) * 32u;

  const uint l_n = n0 + w_row;
  const bool w_live = (l_n < p.n);
  const ulong w_global_row = ulong(w_row_base) + ulong(l_n);

  if (dsv41_has_apple10_i8_layout()) {
    constexpr auto dm = matmul2d_descriptor(
        32, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply);
    constexpr auto da = matmul2d_descriptor(
        32, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroup> op_m;
    matmul2d<da, execution_simdgroup> op_a;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        tg_mem.As_i8, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        tg_mem.Ws_i8, dextents<int32_t, 2>(64, 64));

    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;
    const uint rb_sg = rb + sg_m * 32u;
    const uint n0_sg = n0 + sg_n * 32u;
    const bool sg_active = (rb_sg < p.rows) && (n0_sg < p.n);

    float acc_f32[32];
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 32u; ++i) {
      acc_f32[i] = 0.0f;
    }

    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint r_base = sg_m * 32u + fm;
    const uint sw_base = sg_n * 32u + fn;

    for (uint g = 0u; g < groups; ++g) {
      const uint k0 = o_grp * p.k_in + g * 64u;
      const uint4 qa0 = (rb + a_r0 < p.rows)
          ? *reinterpret_cast<device const uint4 *>(qa + ulong(rb + a_r0) * ulong(k_stride_a) + ulong(k0 + a_c16))
          : uint4(0u);
      const uint4 qa1 = (rb + a_r1 < p.rows)
          ? *reinterpret_cast<device const uint4 *>(qa + ulong(rb + a_r1) * ulong(k_stride_a) + ulong(k0 + a_c16))
          : uint4(0u);
      uint4 wu0 = uint4(0u);
      uint4 wu1 = uint4(0u);
      if (w_live) {
        device const uint4 *w_p = reinterpret_cast<device const uint4 *>(
            codes + w_global_row * ulong(p.group_k) + ulong(g * 64u + w_c32));
        wu0 = w_p[0] ^ uint4(0x80808080u);
        wu1 = w_p[1] ^ uint4(0x80808080u);
      }
      float sa_v = 0.0f;
      float ra_v = 0.0f;
      if (tid < 64u && rb + tid < p.rows) {
        const ulong a_s_off = ulong(g_off_a + g) * ulong(p.mp) + ulong(rb + tid);
        sa_v = sa[a_s_off];
        ra_v = ra[a_s_off];
      }
      float sc_v = 0.0f;
      float bw_v = 0.0f;
      if (w_live && (tid & 1u) == 0u) {
        const ulong sb_off = w_global_row * ulong(w_groups_row) + ulong(g);
        sc_v = float(scales[sb_off]);
        bw_v = fma(128.0f, sc_v, float(biases[sb_off]));
      }
      if (g > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.As_i8 + a_r0 * 64u + a_c16) = qa0;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.As_i8 + a_r1 * 64u + a_c16) = qa1;
      device const uint4 *dummy_unused = nullptr;
      (void)dummy_unused;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.Ws_i8 + w_row * 64u + w_c32 + 0u) = wu0;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.Ws_i8 + w_row * 64u + w_c32 + 16u) = wu1;
      if (tid < 64u) {
        tg_mem.Sa_s[tid] = sa_v;
        tg_mem.Ra_s[tid] = ra_v;
      }
      if ((tid & 1u) == 0u) {
        tg_mem.Sc_s[w_row] = sc_v;
        tg_mem.Bw_s[w_row] = bw_v;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        auto a0 = tA.slice(0, int(sg_m * 32u));
        auto a1 = tA.slice(32, int(sg_m * 32u));
        auto b0 = tB.slice(0, int(sg_n * 32u));
        auto b1 = tB.slice(32, int(sg_n * 32u));
        auto ci = op_m.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
        op_m.run(a0, b0, ci);
        op_a.run(a1, b1, ci);

        const float sa0 = tg_mem.Sa_s[r_base];
        const float sa1 = tg_mem.Sa_s[r_base + 8u];
        const float sa2 = tg_mem.Sa_s[r_base + 16u];
        const float sa3 = tg_mem.Sa_s[r_base + 24u];
        const float ra0 = tg_mem.Ra_s[r_base];
        const float ra1 = tg_mem.Ra_s[r_base + 8u];
        const float ra2 = tg_mem.Ra_s[r_base + 16u];
        const float ra3 = tg_mem.Ra_s[r_base + 24u];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          const float sc0 = tg_mem.Sc_s[sw_base + c];
          const float sc1 = tg_mem.Sc_s[sw_base + 16u + c];
          const float bw0 = tg_mem.Bw_s[sw_base + c];
          const float bw1 = tg_mem.Bw_s[sw_base + 16u + c];
          acc_f32[ 0u + c] = fma(sa0 * sc0, float(ci[ 0u + c]), fma(ra0, bw0, acc_f32[ 0u + c]));
          acc_f32[ 4u + c] = fma(sa1 * sc0, float(ci[ 4u + c]), fma(ra1, bw0, acc_f32[ 4u + c]));
          acc_f32[ 8u + c] = fma(sa0 * sc1, float(ci[ 8u + c]), fma(ra0, bw1, acc_f32[ 8u + c]));
          acc_f32[12u + c] = fma(sa1 * sc1, float(ci[12u + c]), fma(ra1, bw1, acc_f32[12u + c]));
          acc_f32[16u + c] = fma(sa2 * sc0, float(ci[16u + c]), fma(ra2, bw0, acc_f32[16u + c]));
          acc_f32[20u + c] = fma(sa3 * sc0, float(ci[20u + c]), fma(ra3, bw0, acc_f32[20u + c]));
          acc_f32[24u + c] = fma(sa2 * sc1, float(ci[24u + c]), fma(ra2, bw1, acc_f32[24u + c]));
          acc_f32[28u + c] = fma(sa3 * sc1, float(ci[28u + c]), fma(ra3, bw1, acc_f32[28u + c]));
        }
      }
    }

    if (sg_active) {
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < 2u; ++mm) {
        if (rb_sg + mm * 16u < p.rows) {
          #pragma clang loop unroll(full)
          for (uint h = 0u; h < 2u; ++h) {
            const uint row = rb_sg + mm * 16u + fm + h * 8u;
            if (row < p.rows) {
              #pragma clang loop unroll(full)
              for (uint u = 0u; u < 2u; ++u) {
                const uint lcol = n0_sg + u * 16u + fn;
                const uint gcol = w_row_base + lcol;
                if (lcol < p.n) {
                  const uint e = mm * 16u + u * 8u + h * 4u;
                  #pragma clang loop unroll(full)
                  for (uint j = 0u; j < 4u; ++j) {
                    if (lcol + j < p.n) {
                      const ulong y_off = ulong(row) * ulong(p.y_stride) + ulong(gcol + j);
                      const float val = acc_f32[e + j];
                      if ((p.write_mask & 1u) != 0u) {
                        y_f32[y_off] = val;
                      }
                      if ((p.write_mask & 2u) != 0u) {
                        y_bf16[y_off] = bfloat(val);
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
    return;
  }

  // Portable Apple9 fallback: 4-row-per-pass scalar dot (0 B stack spill).
  const uint c_l = tid & 63u;
  const uint r_base_a9 = (tid >> 6u) * 32u;
  const uint lcol_a9 = n0 + c_l;
  const uint gcol_a9 = w_row_base + lcol_a9;
  const bool col_live_a9 = (lcol_a9 < p.n);
  const ulong w_row_a9 = ulong(gcol_a9);

  for (uint r_pass = 0u; r_pass < 8u; ++r_pass) {
    if (rb + r_pass * 4u >= p.rows) {
      break;
    }
    float4 acc4 = float4(0.0f);
    const uint pass_row0 = r_base_a9 + r_pass * 4u;
    const bool pass_row_active = (rb + pass_row0 < p.rows);
    for (uint g = 0u; g < groups; ++g) {
      if (g > 0u || r_pass > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const uint k0 = o_grp * p.k_in + g * 64u;
      const uint4 qa0 = (rb + a_r0 < p.rows)
          ? *reinterpret_cast<device const uint4 *>(qa + ulong(rb + a_r0) * ulong(k_stride_a) + ulong(k0 + a_c16))
          : uint4(0u);
      const uint4 qa1 = (rb + a_r1 < p.rows)
          ? *reinterpret_cast<device const uint4 *>(qa + ulong(rb + a_r1) * ulong(k_stride_a) + ulong(k0 + a_c16))
          : uint4(0u);
      uint4 wu0 = uint4(0u);
      uint4 wu1 = uint4(0u);
      if (w_live) {
        device const uint4 *w_p = reinterpret_cast<device const uint4 *>(
            codes + w_global_row * ulong(p.group_k) + ulong(g * 64u + w_c32));
        wu0 = w_p[0] ^ uint4(0x80808080u);
        wu1 = w_p[1] ^ uint4(0x80808080u);
      }
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.As_i8 + a_r0 * 64u + a_c16) = qa0;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.As_i8 + a_r1 * 64u + a_c16) = qa1;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.Ws_i8 + w_row * 64u + w_c32 + 0u) = wu0;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.Ws_i8 + w_row * 64u + w_c32 + 16u) = wu1;
      if (tid < 64u) {
        const ulong a_s_off = ulong(g_off_a + g) * ulong(p.mp) + ulong(rb + tid);
        tg_mem.Sa_s[tid] = (rb + tid < p.rows) ? sa[a_s_off] : 0.0f;
        tg_mem.Ra_s[tid] = (rb + tid < p.rows) ? ra[a_s_off] : 0.0f;
      }
      if ((tid & 1u) == 0u) {
        const ulong sb_off = w_global_row * ulong(w_groups_row) + ulong(g);
        const float sc_v = w_live ? float(scales[sb_off]) : 0.0f;
        tg_mem.Sc_s[w_row] = sc_v;
        tg_mem.Bw_s[w_row] = w_live ? fma(128.0f, sc_v, float(biases[sb_off])) : 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (col_live_a9 && pass_row_active) {
        const float sc = tg_mem.Sc_s[c_l];
        const float bw = tg_mem.Bw_s[c_l];
        for (uint rr = 0u; rr < 4u; ++rr) {
          const uint r_l = pass_row0 + rr;
          if (rb + r_l < p.rows) {
            int32_t dp = 0;
            for (uint k = 0u; k < 64u; ++k) {
              dp += int32_t(tg_mem.As_i8[r_l * 64u + k]) *
                    int32_t(tg_mem.Ws_i8[c_l * 64u + k]);
            }
            acc4[rr] = fma(tg_mem.Sa_s[r_l] * sc, float(dp), fma(tg_mem.Ra_s[r_l], bw, acc4[rr]));
          }
        }
      }
    }
    if (col_live_a9 && pass_row_active) {
      for (uint rr = 0u; rr < 4u; ++rr) {
        const uint row = rb + pass_row0 + rr;
        if (row < p.rows) {
          const ulong y_off = ulong(row) * ulong(p.y_stride) + ulong(gcol_a9);
          if ((p.write_mask & 1u) != 0u) {
            y_f32[y_off] = acc4[rr];
          }
          if ((p.write_mask & 2u) != 0u) {
            y_bf16[y_off] = bfloat(acc4[rr]);
          }
        }
      }
    }
    (void)w_row_a9;
  }
}

// ============================================================================
// 3. MIVFP4 Gauss (mivfp4_nax_lane_g64_v2, fwht64) M=1 GEMV & Direct Linear
// ============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_gemv_f32(
    device const float *x_rot [[buffer(0)]],
    device const uchar *nax_codes [[buffer(1)]],
    device const uint *nax_ms [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Dsv41Mivfp4GemvParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x * 4u + sg;
  if (row >= p.n) {
    return;
  }
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row / p.bn;
  const uint rn = row % p.bn;
  const uint quad = lane >> 3u;
  const uint sub8 = lane & 7u;
  const uint c0_a = dsv41_pi64((sub8 * 4u + 0u) * 2u);
  const uint c0_b = dsv41_pi64((sub8 * 4u + 1u) * 2u);
  const uint c0_c = dsv41_pi64((sub8 * 4u + 2u) * 2u);
  const uint c0_d = dsv41_pi64((sub8 * 4u + 3u) * 2u);
  const uint sub_lo = (sub8 & 1u) * 2u;
  const uint sub_hi = sub_lo + 1u;

  float partial = 0.0f;
  for (uint g_base = 0u; g_base < groups; g_base += 4u) {
    const uint g = g_base + quad;
    if (g < groups) {
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
      const ulong c_off = tile_idx * (ulong(p.bn) * 32ul) + ulong(rn) * 32ul + ulong(sub8 * 4u);
      const uint c4 = *reinterpret_cast<device const uint *>(nax_codes + c_off);
      const uint ms_u = nax_ms[ulong(g) * ulong(p.padded_n) + ulong(row)];
      const float sc = omlx_m5_mivfp4_super_scale_f32(ms_u);
      const float u0 = sc * float((ms_u >> (16u + sub_lo * 4u)) & 0x0Fu);
      const float u1 = sc * float((ms_u >> (16u + sub_hi * 4u)) & 0x0Fu);
      const uint col_base = g * 64u;
      const uint k_a = col_base + c0_a;
      const uint k_b = col_base + c0_b;
      const uint k_c = col_base + c0_c;
      const uint k_d = col_base + c0_d;
      const float2 xa = (k_a + 1u < p.k) ? *reinterpret_cast<device const float2 *>(x_rot + k_a)
                                         : float2((k_a < p.k) ? x_rot[k_a] : 0.0f, 0.0f);
      const float2 xb = (k_b + 1u < p.k) ? *reinterpret_cast<device const float2 *>(x_rot + k_b)
                                         : float2((k_b < p.k) ? x_rot[k_b] : 0.0f, 0.0f);
      const float2 xc = (k_c + 1u < p.k) ? *reinterpret_cast<device const float2 *>(x_rot + k_c)
                                         : float2((k_c < p.k) ? x_rot[k_c] : 0.0f, 0.0f);
      const float2 xd = (k_d + 1u < p.k) ? *reinterpret_cast<device const float2 *>(x_rot + k_d)
                                         : float2((k_d < p.k) ? x_rot[k_d] : 0.0f, 0.0f);
      const uint b0 = c4 & 0xFFu;
      const uint b1 = (c4 >> 8u) & 0xFFu;
      const uint b2 = (c4 >> 16u) & 0xFFu;
      const uint b3 = c4 >> 24u;
      const float p_lo =
          xa.x * float(dsv41_mivfp4_gauss_unit(b0 & 0x0Fu)) +
          xa.y * float(dsv41_mivfp4_gauss_unit(b0 >> 4u)) +
          xb.x * float(dsv41_mivfp4_gauss_unit(b1 & 0x0Fu)) +
          xb.y * float(dsv41_mivfp4_gauss_unit(b1 >> 4u));
      const float p_hi =
          xc.x * float(dsv41_mivfp4_gauss_unit(b2 & 0x0Fu)) +
          xc.y * float(dsv41_mivfp4_gauss_unit(b2 >> 4u)) +
          xd.x * float(dsv41_mivfp4_gauss_unit(b3 & 0x0Fu)) +
          xd.y * float(dsv41_mivfp4_gauss_unit(b3 >> 4u));
      partial = fma(u0, p_lo, fma(u1, p_hi, partial));
    }
  }
  const float acc = simd_sum(partial);
  if (lane == 0u) {
    y[row] = acc;
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_gate_up_swiglu_gemv_f32(
    device const float *x_rot [[buffer(0)]],
    device const uchar *w1_codes [[buffer(1)]],
    device const uint *w1_ms [[buffer(2)]],
    device const uchar *w3_codes [[buffer(3)]],
    device const uint *w3_ms [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant Dsv41Mivfp4SwigluGemvParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x * 4u + sg;
  if (row >= p.n) {
    return;
  }
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row / p.bn;
  const uint rn = row % p.bn;
  const uint quad = lane >> 3u;
  const uint sub8 = lane & 7u;
  const uint c0_a = dsv41_pi64((sub8 * 4u + 0u) * 2u);
  const uint c0_b = dsv41_pi64((sub8 * 4u + 1u) * 2u);
  const uint c0_c = dsv41_pi64((sub8 * 4u + 2u) * 2u);
  const uint c0_d = dsv41_pi64((sub8 * 4u + 3u) * 2u);
  const uint sub_lo = (sub8 & 1u) * 2u;
  const uint sub_hi = sub_lo + 1u;

  float p_gate = 0.0f;
  float p_up = 0.0f;
  for (uint g_base = 0u; g_base < groups; g_base += 4u) {
    const uint g = g_base + quad;
    if (g < groups) {
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
      const ulong c_off = tile_idx * (ulong(p.bn) * 32ul) + ulong(rn) * 32ul + ulong(sub8 * 4u);
      const ulong ms_off = ulong(g) * ulong(p.padded_n) + ulong(row);
      const uint c1_4 = *reinterpret_cast<device const uint *>(w1_codes + c_off);
      const uint ms1 = w1_ms[ms_off];
      const uint c3_4 = *reinterpret_cast<device const uint *>(w3_codes + c_off);
      const uint ms3 = w3_ms[ms_off];
      const float sc1 = omlx_m5_mivfp4_super_scale_f32(ms1);
      const float u1_0 = sc1 * float((ms1 >> (16u + sub_lo * 4u)) & 0x0Fu);
      const float u1_1 = sc1 * float((ms1 >> (16u + sub_hi * 4u)) & 0x0Fu);
      const float sc3 = omlx_m5_mivfp4_super_scale_f32(ms3);
      const float u3_0 = sc3 * float((ms3 >> (16u + sub_lo * 4u)) & 0x0Fu);
      const float u3_1 = sc3 * float((ms3 >> (16u + sub_hi * 4u)) & 0x0Fu);

      const uint col_base = g * 64u;
      const uint k_a = col_base + c0_a;
      const uint k_b = col_base + c0_b;
      const uint k_c = col_base + c0_c;
      const uint k_d = col_base + c0_d;
      const float2 xa = (k_a + 1u < p.k) ? *reinterpret_cast<device const float2 *>(x_rot + k_a)
                                         : float2((k_a < p.k) ? x_rot[k_a] : 0.0f, 0.0f);
      const float2 xb = (k_b + 1u < p.k) ? *reinterpret_cast<device const float2 *>(x_rot + k_b)
                                         : float2((k_b < p.k) ? x_rot[k_b] : 0.0f, 0.0f);
      const float2 xc = (k_c + 1u < p.k) ? *reinterpret_cast<device const float2 *>(x_rot + k_c)
                                         : float2((k_c < p.k) ? x_rot[k_c] : 0.0f, 0.0f);
      const float2 xd = (k_d + 1u < p.k) ? *reinterpret_cast<device const float2 *>(x_rot + k_d)
                                         : float2((k_d < p.k) ? x_rot[k_d] : 0.0f, 0.0f);

      const uint g_b0 = c1_4 & 0xFFu, g_b1 = (c1_4 >> 8u) & 0xFFu;
      const uint g_b2 = (c1_4 >> 16u) & 0xFFu, g_b3 = c1_4 >> 24u;
      p_gate = fma(u1_0,
                   xa.x * float(dsv41_mivfp4_gauss_unit(g_b0 & 0x0Fu)) +
                   xa.y * float(dsv41_mivfp4_gauss_unit(g_b0 >> 4u)) +
                   xb.x * float(dsv41_mivfp4_gauss_unit(g_b1 & 0x0Fu)) +
                   xb.y * float(dsv41_mivfp4_gauss_unit(g_b1 >> 4u)),
                   p_gate);
      p_gate = fma(u1_1,
                   xc.x * float(dsv41_mivfp4_gauss_unit(g_b2 & 0x0Fu)) +
                   xc.y * float(dsv41_mivfp4_gauss_unit(g_b2 >> 4u)) +
                   xd.x * float(dsv41_mivfp4_gauss_unit(g_b3 & 0x0Fu)) +
                   xd.y * float(dsv41_mivfp4_gauss_unit(g_b3 >> 4u)),
                   p_gate);

      const uint u_b0 = c3_4 & 0xFFu, u_b1 = (c3_4 >> 8u) & 0xFFu;
      const uint u_b2 = (c3_4 >> 16u) & 0xFFu, u_b3 = c3_4 >> 24u;
      p_up = fma(u3_0,
                 xa.x * float(dsv41_mivfp4_gauss_unit(u_b0 & 0x0Fu)) +
                 xa.y * float(dsv41_mivfp4_gauss_unit(u_b0 >> 4u)) +
                 xb.x * float(dsv41_mivfp4_gauss_unit(u_b1 & 0x0Fu)) +
                 xb.y * float(dsv41_mivfp4_gauss_unit(u_b1 >> 4u)),
                 p_up);
      p_up = fma(u3_1,
                 xc.x * float(dsv41_mivfp4_gauss_unit(u_b2 & 0x0Fu)) +
                 xc.y * float(dsv41_mivfp4_gauss_unit(u_b2 >> 4u)) +
                 xd.x * float(dsv41_mivfp4_gauss_unit(u_b3 & 0x0Fu)) +
                 xd.y * float(dsv41_mivfp4_gauss_unit(u_b3 >> 4u)),
                 p_up);
    }
  }
  const float acc_g = simd_sum(p_gate);
  const float acc_u = simd_sum(p_up);
  if (lane == 0u) {
    y[row] = mivt_dsv41_clamped_swiglu(acc_g, acc_u, p.swiglu_limit);
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_direct_linear_f32(
    device const float *x [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant Dsv41DirectLinearParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint out_r = tg.x * 4u + sg;
  const uint row = tg.y;
  if (out_r >= p.n || row >= p.rows) {
    return;
  }
  const ulong x_base = ulong(row) * ulong(p.k);
  const ulong w_base = ulong(out_r) * ulong(p.k);
  float dot_v = 0.0f;
  if ((p.k & 3u) == 0u) {
    const uint k4 = p.k >> 2u;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + x_base);
    if (p.is_f32 != 0u) {
      device const float4 *w4 =
          reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(weights) + w_base);
      for (uint c4 = lane; c4 < k4; c4 += 32u) {
        dot_v += dot(x4[c4], w4[c4]);
      }
    } else {
      device const bfloat *wb = reinterpret_cast<device const bfloat *>(weights) + w_base;
      for (uint c4 = lane; c4 < k4; c4 += 32u) {
        const ulong c = ulong(c4) * 4ul;
        const float4 wv = float4(float(wb[c]), float(wb[c + 1ul]),
                                 float(wb[c + 2ul]), float(wb[c + 3ul]));
        dot_v += dot(x4[c4], wv);
      }
    }
  } else {
    if (p.is_f32 != 0u) {
      device const float *wf = reinterpret_cast<device const float *>(weights) + w_base;
      for (uint c = lane; c < p.k; c += 32u) {
        dot_v += x[x_base + ulong(c)] * wf[c];
      }
    } else {
      device const bfloat *wb = reinterpret_cast<device const bfloat *>(weights) + w_base;
      for (uint c = lane; c < p.k; c += 32u) {
        dot_v += x[x_base + ulong(c)] * float(wb[c]);
      }
    }
  }
  const float sum_v = simd_sum(dot_v) * p.out_scale;
  if (lane == 0u) {
    y[ulong(row) * ulong(p.n) + ulong(out_r)] = sum_v;
  }
}

// ============================================================================
// 4. On-the-Fly Interleaved YaRN RoPE & Indexer FP4 UE8M0 Activation Quant
// ============================================================================

kernel void dsv41_rope_interleaved_pos_f32(
    device float *x [[buffer(0)]],
    device const float *inv_freq [[buffer(1)]],
    device const int *pos_buf [[buffer(2)]],
    constant Dsv41RopePosParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const uint half_r = p.rope_dim >> 1u;
  const uint total = p.bsz * p.seq_len * p.heads * half_r;
  if (gid >= total || half_r == 0u) {
    return;
  }
  const uint pair = gid % half_r;
  const uint row = gid / half_r;
  const uint bs = row / p.heads;
  const uint pos = (p.use_pos_buf != 0u) ? uint(pos_buf[bs]) : (p.start_pos + (bs % p.seq_len));
  const float ang = float(pos) * inv_freq[pair];
  const float cs = cos(ang);
  const float sn_raw = sin(ang);
  const float sn = (p.inverse != 0u) ? -sn_raw : sn_raw;
  const ulong off = ulong(row) * ulong(p.stride) + ulong(p.stride - p.rope_dim) + ulong(pair * 2u);
  const float x0 = x[off];
  const float x1 = x[off + 1ul];
  x[off] = x0 * cs - x1 * sn;
  x[off + 1ul] = x1 * cs + x0 * sn;
}

kernel void dsv41_fp4_act_quant_e8m0_f32(
    device float *data [[buffer(0)]],
    constant uint &total_groups_32 [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= total_groups_32) {
    return;
  }
  const ulong base = ulong(gid) * 32ul;
  float amax = 6.0f * exp2(-126.0f);
  for (uint i = 0u; i < 32u; ++i) {
    amax = max(amax, fabs(data[base + ulong(i)]));
  }
  const float sc = nax_decode_e8m0(nax_encode_e8m0_round_up(amax / 6.0f));
  const float inv = 1.0f / sc;
  for (uint i = 0u; i < 32u; ++i) {
    const float u = clamp(data[base + ulong(i)] * inv, -6.0f, 6.0f);
    data[base + ulong(i)] = fp4_nibble_to_float(nax_encode_e2m1(u)) * sc;
  }
}

// ============================================================================
// 5. CSA2 Window KV Ring, Compressor, Indexer, and Unified Sparse Attention
// ============================================================================

kernel void dsv41_window_kv_write_f32(
    device const float *kv_chunk [[buffer(0)]],
    device float *win_cache [[buffer(1)]],
    constant Dsv41WindowKvWriteParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total = p.bsz * p.seq_len * p.head_dim;
  if (gid >= total) {
    return;
  }
  const uint d = gid % p.head_dim;
  const uint rem = gid / p.head_dim;
  const uint t = rem % p.seq_len;
  const uint b = rem / p.seq_len;
  const uint pos = p.start_pos + t;
  const uint slot = pos % p.win_size;
  const ulong src_off = (ulong(b) * ulong(p.seq_len) + ulong(t)) * ulong(p.stride_t) + ulong(d);
  const ulong dst_off = (ulong(b) * ulong(p.win_size) + ulong(slot)) * ulong(p.head_dim) + ulong(d);
  win_cache[dst_off] = kv_chunk[src_off];
}

kernel void dsv41_compressor_pool_f32(
    device const float *c_kv [[buffer(0)]],
    device const float *c_sc [[buffer(1)]],
    device const bfloat *comp_norm [[buffer(2)]],
    device float *kv_state [[buffer(3)]],
    device float *sc_state [[buffer(4)]],
    device float *latents_out [[buffer(5)]],
    constant Dsv41CompressorPoolParams &p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total = p.bsz * p.head_dim;
  if (gid >= total || p.ratio == 0u) {
    return;
  }
  const uint d = gid % p.head_dim;
  const uint b = gid / p.head_dim;
  const ulong st_base = ulong(b) * ulong(p.ratio) * ulong(p.head_dim);
  const ulong src_b = ulong(b) * ulong(p.seq_len) * ulong(p.head_dim);
  uint out_j = 0u;
  for (uint t = 0u; t < p.seq_len; ++t) {
    const uint pos = p.start_pos + t;
    const uint slot = pos % p.ratio;
    const ulong s_off = src_b + ulong(t) * ulong(p.head_dim) + ulong(d);
    const ulong st_off = st_base + ulong(slot) * ulong(p.head_dim) + ulong(d);
    kv_state[st_off] = c_kv[s_off];
    sc_state[st_off] = c_sc[s_off];
    if (((pos + 1u) % p.ratio == 0u) && out_j < p.new_latents) {
      float smax = -INFINITY;
      for (uint s = 0u; s < p.ratio; ++s) {
        smax = max(smax, sc_state[st_base + ulong(s) * ulong(p.head_dim) + ulong(d)]);
      }
      float ssum = 0.0f;
      for (uint s = 0u; s < p.ratio; ++s) {
        ssum += exp(sc_state[st_base + ulong(s) * ulong(p.head_dim) + ulong(d)] - smax);
      }
      float acc = 0.0f;
      for (uint s = 0u; s < p.ratio; ++s) {
        const float w = exp(sc_state[st_base + ulong(s) * ulong(p.head_dim) + ulong(d)] - smax) / ssum;
        acc += w * kv_state[st_base + ulong(s) * ulong(p.head_dim) + ulong(d)];
      }
      latents_out[(ulong(b) * ulong(p.new_latents) + ulong(out_j)) * ulong(p.head_dim) + ulong(d)] = acc;
      ++out_j;
    }
  }
  (void)comp_norm;
}

kernel void dsv41_compress_kv_store(
    device const float *latents [[buffer(0)]],
    device uchar *compress_kv_cache [[buffer(1)]],
    constant Dsv41CompressKvStoreParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (p.is_fp4 != 0u) {
    const uint groups_per_row = p.head_dim >> 4u;
    const uint total = p.bsz * p.new_latents * groups_per_row;
    if (gid >= total) {
      return;
    }
    const uint g = gid % groups_per_row;
    const uint rem = gid / groups_per_row;
    const uint j = rem % p.new_latents;
    const uint b = rem / p.new_latents;
    const ulong src_off = (ulong(b) * ulong(p.new_latents) + ulong(j)) * ulong(p.head_dim) + ulong(g * 16u);
    float amax = 6.0f * exp2(-9.0f);
    for (uint i = 0u; i < 16u; ++i) {
      amax = max(amax, fabs(latents[src_off + ulong(i)]));
    }
    const uint sc_u8 = dsv41_encode_e4m3fn_u8(amax / 6.0f);
    const float sc = dsv41_decode_e4m3fn(sc_u8);
    const float inv = 1.0f / sc;
    const ulong c_idx = ulong(b) * ulong(p.max_compress_len) + ulong(p.prev_compress_len + j);
    const ulong dst_row = c_idx * ulong(p.record_bytes);
    const ulong code_off = dst_row + ulong(g * 8u);
    const ulong sc_off = dst_row + ulong(p.head_dim >> 1u) + ulong(g);
    compress_kv_cache[sc_off] = uchar(sc_u8);
    for (uint i = 0u; i < 16u; i += 2u) {
      const uchar n0 = nax_encode_e2m1(clamp(latents[src_off + ulong(i)] * inv, -6.0f, 6.0f));
      const uchar n1 = nax_encode_e2m1(clamp(latents[src_off + ulong(i + 1u)] * inv, -6.0f, 6.0f));
      compress_kv_cache[code_off + ulong(i >> 1u)] = uchar(n0 | (n1 << 4u));
    }
  } else {
    const uint total = p.bsz * p.new_latents * p.head_dim;
    if (gid >= total) {
      return;
    }
    const uint d = gid % p.head_dim;
    const uint rem = gid / p.head_dim;
    const uint j = rem % p.new_latents;
    const uint b = rem / p.new_latents;
    const ulong src_off = (ulong(b) * ulong(p.new_latents) + ulong(j)) * ulong(p.head_dim) + ulong(d);
    const ulong c_idx = ulong(b) * ulong(p.max_compress_len) + ulong(p.prev_compress_len + j);
    device bfloat *dst = reinterpret_cast<device bfloat *>(compress_kv_cache);
    dst[c_idx * ulong(p.head_dim) + ulong(d)] = bfloat(latents[src_off]);
  }
}

kernel void dsv41_indexer_k_store_bf16(
    device const float *k_new [[buffer(0)]],
    device bfloat *index_k_cache [[buffer(1)]],
    constant Dsv41IndexerKStoreParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total = p.bsz * p.new_latents * p.ihd;
  if (gid >= total) {
    return;
  }
  const uint d = gid % p.ihd;
  const uint rem = gid / p.ihd;
  const uint j = rem % p.new_latents;
  const uint b = rem / p.new_latents;
  const ulong dst_c = ulong(b) * ulong(p.max_compress_len) + ulong(p.prev_compress_len + j);
  index_k_cache[dst_c * ulong(p.ihd) + ulong(d)] =
      bfloat(k_new[(ulong(b) * ulong(p.new_latents) + ulong(j)) * ulong(p.ihd) + ulong(d)]);
}

// 1 SG (32 threads) per (c, tok) entry. Reads index_k[b, c, :] in 4 bfloats/lane once.
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_indexer_score_f32(
    device const float *q_idx [[buffer(0)]],
    device const bfloat *index_k_cache [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *scores_out [[buffer(3)]],
    constant Dsv41IndexerScoreParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint c = tg.x * 4u + sg;
  const uint tok = tg.y;
  const uint rows = p.bsz * p.seq_len;
  if (c >= p.total_c || tok >= rows) {
    return;
  }
  const uint b = tok / p.seq_len;
  const uint t = tok % p.seq_len;
  const uint pos = p.start_pos + t;
  const uint clen = (pos + 1u) / p.ratio;
  const ulong out_idx = ulong(tok) * ulong(p.full_c_stride) + ulong(c);
  if (c >= clen) {
    if (lane == 0u) {
      scores_out[out_idx] = -INFINITY;
    }
    return;
  }
  const uint ihd_per_lane = p.ihd >> 5u;
  const ulong kc_base = (ulong(b) * ulong(p.max_compress_len) + ulong(c)) * ulong(p.ihd);
  device const bfloat *k_ptr = index_k_cache + kc_base;
  device const float *q_ptr = q_idx + ulong(tok) * ulong(p.inh) * ulong(p.ihd);
  device const float *w_ptr = weights + ulong(tok) * ulong(p.inh);

  // Load up to 4 floats/lane of key cleanly (ihd=128 -> 4, tiny=64 -> 2, max=128)
  const float k0 = (lane < p.ihd) ? float(k_ptr[lane]) : 0.0f;
  const float k1 = (lane + 32u < p.ihd) ? float(k_ptr[lane + 32u]) : 0.0f;
  const float k2 = (lane + 64u < p.ihd) ? float(k_ptr[lane + 64u]) : 0.0f;
  const float k3 = (lane + 96u < p.ihd) ? float(k_ptr[lane + 96u]) : 0.0f;
  (void)ihd_per_lane;

  float s_acc = 0.0f;
  for (uint h = 0u; h < p.inh; ++h) {
    device const float *qh = q_ptr + ulong(h) * ulong(p.ihd);
    float part = 0.0f;
    if (lane < p.ihd) part += k0 * qh[lane];
    if (lane + 32u < p.ihd) part += k1 * qh[lane + 32u];
    if (lane + 64u < p.ihd) part += k2 * qh[lane + 64u];
    if (lane + 96u < p.ihd) part += k3 * qh[lane + 96u];
    const float dval = simd_sum(part);
    if (lane == 0u) {
      s_acc += max(0.0f, dval) * w_ptr[h];
    }
  }
  if (lane == 0u) {
    scores_out[out_idx] = s_acc;
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_indexer_cand_blocks_f32(
    device const float *row_scores [[buffer(0)]],
    device uchar *cand_mask [[buffer(1)]],
    constant Dsv41IndexerCandParams &p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint tok = tg.x;
  const uint rows = p.bsz * p.seq_len;
  if (tok >= rows || p.block_size == 0u) {
    return;
  }
  const uint t = tok % p.seq_len;
  const uint pos = p.start_pos + t;
  const uint clen = (pos + 1u) / p.ratio;
  const uint num_valid_blocks =
      (clen == 0u) ? 0u : ((clen - 1u) / p.block_size + 1u);
  device const float *sc_row = row_scores + ulong(tok) * ulong(p.total_c);
  device uchar *out_row = cand_mask + ulong(tok) * ulong(p.cand_stride);

  if (clen == 0u || num_valid_blocks <= p.topk_blocks) {
    for (uint c = tid; c < p.total_c; c += 256u) {
      out_row[c] = (c < clen) ? uchar(1u) : uchar(0u);
    }
    return;
  }

  threadgroup atomic_uint tg_hist[16];
  threadgroup uint tg_meta[4]; // {thresh, eq_budget, rem_k, active_cnt}
  const uint last_blk = (clen - 1u) / p.block_size;

  if (tid == 0u) {
    tg_meta[0] = 0u;
    tg_meta[1] = 0u;
    tg_meta[2] = p.topk_blocks;
    tg_meta[3] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Radix-16 descending threshold selection over valid causal blocks [0, num_valid_blocks).
  for (int shift = 28; shift >= 0; shift -= 4) {
    if (tid < 16u) {
      atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint prefix_val = tg_meta[0];
    const uint prefix_mask = (shift == 28) ? 0u : (~((1u << (shift + 4)) - 1u));
    for (uint blk = tid; blk < num_valid_blocks; blk += 256u) {
      float bmax = -INFINITY;
      if (blk == last_blk) {
        bmax = INFINITY;
      } else {
        const uint j0 = blk * p.block_size;
        const uint j1 = min(clen, j0 + p.block_size);
        for (uint j = j0; j < j1; ++j) {
          bmax = max(bmax, sc_row[j]);
        }
      }
      if (bmax > -INFINITY) {
        const uint ok = dsv41_float_to_ordered_u32(bmax);
        if ((ok & prefix_mask) == prefix_val) {
          const uint nib = (ok >> uint(shift)) & 0x0Fu;
          atomic_fetch_add_explicit(&tg_hist[nib], 1u, memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      uint rem = tg_meta[2];
      uint chosen = 0u;
      for (int nib = 15; nib >= 0; --nib) {
        const uint cnt = atomic_load_explicit(&tg_hist[uint(nib)], memory_order_relaxed);
        if (cnt < rem) {
          rem -= cnt;
        } else {
          chosen = uint(nib);
          tg_meta[2] = rem;
          break;
        }
      }
      tg_meta[0] = prefix_val | (chosen << uint(shift));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float thresh = dsv41_ordered_u32_to_float(tg_meta[0]);
  threadgroup uint tg_gt[8];
  uint gt_local = 0u;
  for (uint blk = tid; blk < num_valid_blocks; blk += 256u) {
    float bmax = -INFINITY;
    if (blk == last_blk) {
      bmax = INFINITY;
    } else {
      const uint j0 = blk * p.block_size;
      const uint j1 = min(clen, j0 + p.block_size);
      for (uint j = j0; j < j1; ++j) {
        bmax = max(bmax, sc_row[j]);
      }
    }
    if (bmax > thresh && bmax > -INFINITY) {
      ++gt_local;
    }
  }
  const uint sg_gt = simd_sum(gt_local);
  if (lane == 0u) {
    tg_gt[sg] = sg_gt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint tot_gt = 0u;
    for (uint s = 0u; s < 8u; ++s) tot_gt += tg_gt[s];
    tg_meta[1] = (p.topk_blocks > tot_gt) ? (p.topk_blocks - tot_gt) : 0u;
    atomic_store_explicit(&tg_hist[0], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Deterministic causal-order chunked prefix scan for block tie-breaking (bmax == thresh).
  const uint eq_budget = tg_meta[1];
  const uint blk_chunks = (num_valid_blocks + 255u) >> 8u;
  for (uint ch = 0u; ch < blk_chunks; ++ch) {
    const uint blk = ch * 256u + tid;
    float bmax = -INFINITY;
    if (blk < num_valid_blocks) {
      if (blk == last_blk) {
        bmax = INFINITY;
      } else {
        const uint j0 = blk * p.block_size;
        const uint j1 = min(clen, j0 + p.block_size);
        for (uint j = j0; j < j1; ++j) {
          bmax = max(bmax, sc_row[j]);
        }
      }
    }
    const uint is_eq = (blk < num_valid_blocks && bmax == thresh && bmax > -INFINITY) ? 1u : 0u;
    const uint eq_pre = simd_prefix_exclusive_sum(is_eq);
    const uint eq_sgt = simd_sum(is_eq);
    if (lane == 0u) tg_gt[sg] = eq_sgt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint eq_base = atomic_load_explicit(&tg_hist[0], memory_order_relaxed);
      uint run = 0u;
      for (uint s = 0u; s < 8u; ++s) {
        const uint st = tg_gt[s];
        tg_gt[s] = eq_base + run;
        run += st;
      }
      atomic_store_explicit(&tg_hist[0], eq_base + run, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (blk < num_valid_blocks) {
      bool keep = false;
      if (bmax > -INFINITY) {
        if (bmax > thresh) {
          keep = true;
        } else if (is_eq != 0u) {
          keep = ((tg_gt[sg] + eq_pre) < eq_budget);
        }
      }
      const uint j0 = blk * p.block_size;
      const uint j1 = min(p.total_c, j0 + p.block_size);
      for (uint j = j0; j < j1; ++j) {
        out_row[j] = (keep && j < clen) ? uchar(1u) : uchar(0u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint c = num_valid_blocks * p.block_size + tid; c < p.total_c; c += 256u) {
    out_row[c] = uchar(0u);
  }
}

kernel void dsv41_indexer_apply_cands_f32(
    device float *scores [[buffer(0)]],
    device const uchar *cand_mask [[buffer(1)]],
    constant uint2 &shape_rows_cols [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.y < shape_rows_cols.x && gid.x < shape_rows_cols.y) {
    const ulong off = ulong(gid.y) * ulong(shape_rows_cols.y) + ulong(gid.x);
    if (cand_mask[off] == 0u) {
      scores[off] = -INFINITY;
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_indexer_topk_f32(
    device const float *scores [[buffer(0)]],
    device const uchar *cand_mask [[buffer(1)]],
    device int *topk_out [[buffer(2)]],
    constant Dsv41IndexerTopkParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint tok = tg.x;
  if (tok >= p.rows || p.topk == 0u) {
    return;
  }
  const uint t = tok % p.seq_len;
  const uint pos = p.start_pos + t;
  const uint clen = (pos + 1u) / p.ratio;
  const uint avail = min(clen, p.total_c);
  device int *dst = topk_out + ulong(tok) * ulong(p.topk);

  if (avail <= p.topk) {
    for (uint k = tid; k < p.topk; k += 256u) {
      dst[k] = (k < avail) ? int(k) : -1;
    }
    return;
  }

  device const float *sc_row = scores + ulong(tok) * ulong(p.total_c);
  device const uchar *cm_row = cand_mask + ulong(tok) * ulong(p.cand_stride);
  threadgroup atomic_uint tg_hist[16];
  threadgroup uint tg_meta[4]; // {thresh_ord, eq_budget, rem_k, active_cand}
  threadgroup uint tg_gt[8];

  uint gt_fin = 0u;
  for (uint c = tid; c < avail; c += 256u) {
    const float v = (p.use_cand_mask != 0u && cm_row[c] == 0u) ? -INFINITY : sc_row[c];
    if (v > -INFINITY) {
      ++gt_fin;
    }
  }
  const uint sg_fin = simd_sum(gt_fin);
  if (lane == 0u) {
    tg_gt[sg] = sg_fin;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint tot = 0u;
    for (uint s = 0u; s < 8u; ++s) tot += tg_gt[s];
    tg_meta[0] = 0u;
    tg_meta[1] = 0u;
    tg_meta[2] = min(p.topk, tot);
    tg_meta[3] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tg_meta[3] == 0u) {
    for (uint k = tid; k < p.topk; k += 256u) {
      dst[k] = -1;
    }
    return;
  }

  if (tg_meta[3] <= p.topk) {
    // Emit all finite positions in causal order via chunked prefix scan.
    if (tid == 0u) {
      atomic_store_explicit(&tg_hist[0], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint chunks = (avail + 255u) >> 8u;
    for (uint ch = 0u; ch < chunks; ++ch) {
      const uint c = ch * 256u + tid;
      const float v = (c < avail) ? ((p.use_cand_mask != 0u && cm_row[c] == 0u) ? -INFINITY : sc_row[c]) : -INFINITY;
      const uint keep = (c < avail && v > -INFINITY) ? 1u : 0u;
      const uint sg_p = simd_prefix_exclusive_sum(keep);
      const uint sg_t = simd_sum(keep);
      if (lane == 0u) tg_gt[sg] = sg_t;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        uint base = atomic_load_explicit(&tg_hist[0], memory_order_relaxed);
        uint run = 0u;
        for (uint s = 0u; s < 8u; ++s) {
          const uint st = tg_gt[s];
          tg_gt[s] = base + run;
          run += st;
        }
        atomic_store_explicit(&tg_hist[0], base + run, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (keep != 0u) {
        const uint out_p = tg_gt[sg] + sg_p;
        if (out_p < p.topk) {
          dst[out_p] = int(c);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint filled = atomic_load_explicit(&tg_hist[0], memory_order_relaxed);
    for (uint k = filled + tid; k < p.topk; k += 256u) {
      dst[k] = -1;
    }
    return;
  }

  // Radix-16 descending threshold selection for target k = tg_meta[2].
  for (int shift = 28; shift >= 0; shift -= 4) {
    if (tid < 16u) {
      atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint prefix_val = tg_meta[0];
    const uint prefix_mask = (shift == 28) ? 0u : (~((1u << (shift + 4)) - 1u));
    for (uint c = tid; c < avail; c += 256u) {
      const float v = (p.use_cand_mask != 0u && cm_row[c] == 0u) ? -INFINITY : sc_row[c];
      if (v > -INFINITY) {
        const uint ok = dsv41_float_to_ordered_u32(v);
        if ((ok & prefix_mask) == prefix_val) {
          atomic_fetch_add_explicit(&tg_hist[(ok >> uint(shift)) & 0x0Fu], 1u, memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint rem = tg_meta[2];
      uint chosen = 0u;
      for (int nib = 15; nib >= 0; --nib) {
        const uint cnt = atomic_load_explicit(&tg_hist[uint(nib)], memory_order_relaxed);
        if (cnt < rem) {
          rem -= cnt;
        } else {
          chosen = uint(nib);
          tg_meta[2] = rem;
          break;
        }
      }
      tg_meta[0] = prefix_val | (chosen << uint(shift));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float thresh = dsv41_ordered_u32_to_float(tg_meta[0]);
  uint gt_cnt = 0u;
  for (uint c = tid; c < avail; c += 256u) {
    const float v = (p.use_cand_mask != 0u && cm_row[c] == 0u) ? -INFINITY : sc_row[c];
    if (v > thresh && v > -INFINITY) {
      ++gt_cnt;
    }
  }
  const uint sg_gt = simd_sum(gt_cnt);
  if (lane == 0u) tg_gt[sg] = sg_gt;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint tot_gt = 0u;
    for (uint s = 0u; s < 8u; ++s) tot_gt += tg_gt[s];
    const uint k_target = min(p.topk, tg_meta[3]);
    tg_meta[1] = (k_target > tot_gt) ? (k_target - tot_gt) : 0u;
    tg_meta[2] = k_target;
    atomic_store_explicit(&tg_hist[0], 0u, memory_order_relaxed); // out count
    atomic_store_explicit(&tg_hist[1], 0u, memory_order_relaxed); // eq seen
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Ordered causal chunked scan for output indices
  const uint chunks = (avail + 255u) >> 8u;
  const uint eq_budget = tg_meta[1];
  const uint k_target = tg_meta[2];
  for (uint ch = 0u; ch < chunks; ++ch) {
    const uint c = ch * 256u + tid;
    const float v = (c < avail) ? ((p.use_cand_mask != 0u && cm_row[c] == 0u) ? -INFINITY : sc_row[c]) : -INFINITY;
    const uint is_gt = (c < avail && v > thresh && v > -INFINITY) ? 1u : 0u;
    const uint is_eq = (c < avail && v == thresh && v > -INFINITY) ? 1u : 0u;
    const uint eq_pre = simd_prefix_exclusive_sum(is_eq);
    const uint eq_sgt = simd_sum(is_eq);
    if (lane == 0u) tg_gt[sg] = eq_sgt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint eq_base = atomic_load_explicit(&tg_hist[1], memory_order_relaxed);
      uint run = 0u;
      for (uint s = 0u; s < 8u; ++s) {
        const uint st = tg_gt[s];
        tg_gt[s] = eq_base + run;
        run += st;
      }
      atomic_store_explicit(&tg_hist[1], eq_base + run, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint keep = is_gt;
    if (is_eq != 0u) {
      const uint eq_rank = tg_gt[sg] + eq_pre;
      if (eq_rank < eq_budget) keep = 1u;
    }
    const uint kp_pre = simd_prefix_exclusive_sum(keep);
    const uint kp_sgt = simd_sum(keep);
    if (lane == 0u) tg_gt[sg] = kp_sgt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint out_base = atomic_load_explicit(&tg_hist[0], memory_order_relaxed);
      uint run = 0u;
      for (uint s = 0u; s < 8u; ++s) {
        const uint st = tg_gt[s];
        tg_gt[s] = out_base + run;
        run += st;
      }
      atomic_store_explicit(&tg_hist[0], out_base + run, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (keep != 0u) {
      const uint out_p = tg_gt[sg] + kp_pre;
      if (out_p < k_target) {
        dst[out_p] = int(c);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint k = k_target + tid; k < p.topk; k += 256u) {
    dst[k] = -1;
  }
}

// Unified CSA2 Sparse Attention: reads directly from ring window_kv_cache +
// compressed cache (FP4 E2M1+E4M3 per-16 or BF16), adds attn_sink, applies inverse RoPE.
// TG SRAM = 4,096 B (tg_q[512] + tg_acc[512]), 0 B spills.
[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_csa2_sparse_attn_f32(
    device const float *q [[buffer(0)]],
    device const float *win_cache [[buffer(1)]],
    device const uchar *compress_kv_cache [[buffer(2)]],
    device const float *attn_sink [[buffer(3)]],
    device const int *comp_topk_idxs [[buffer(4)]],
    device const float *inv_freq [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant Dsv41Csa2AttnParams &p [[buffer(7)]],
    device const float *kv_chunk [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint total_q = p.bsz * p.seq_len * p.heads;
  const uint q_row = tg_pos.x;
  if (q_row >= total_q || p.head_dim == 0u || p.head_dim > 512u) {
    return;
  }
  const uint h = q_row % p.heads;
  const uint tok = q_row / p.heads;
  const uint b = tok / p.seq_len;
  const uint s = tok % p.seq_len;
  const uint pos = p.start_pos + s;

  threadgroup float tg_q[512];
  threadgroup float tg_acc[512];

  const ulong q_base = ulong(q_row) * ulong(p.head_dim);
  for (uint col = lane; col < p.head_dim; col += 32u) {
    tg_q[col] = q[q_base + ulong(col)];
    tg_acc[col] = 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  float max_logit = -1e30f;
  float sum_exp = 0.0f;

  // 1. Causal sliding window [max(0, pos - win + 1) .. pos]
  const uint w_start = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const ulong win_b_base = ulong(b) * ulong(p.win_size) * ulong(p.head_dim);
  for (uint k_pos = w_start; k_pos <= pos; ++k_pos) {
    device const float *kv = (k_pos >= p.start_pos)
        ? (kv_chunk + (ulong(b) * ulong(p.seq_len) + ulong(k_pos - p.start_pos)) * ulong(p.head_dim))
        : (win_cache + win_b_base + ulong(k_pos % p.win_size) * ulong(p.head_dim));
    float partial = 0.0f;
    for (uint col = lane; col < p.head_dim; col += 32u) {
      partial += tg_q[col] * kv[col];
    }
    const float logit = simd_sum(partial) * p.softmax_scale;
    const float new_max = max(max_logit, logit);
    const float rescale = exp(max_logit - new_max);
    const float w = exp(logit - new_max);
    sum_exp = sum_exp * rescale + w;
    max_logit = new_max;
    for (uint col = lane; col < p.head_dim; col += 32u) {
      tg_acc[col] = tg_acc[col] * rescale + w * kv[col];
    }
  }

  // 2. Selected compressed KV positions from owner cache
  if (p.comp_k > 0u) {
    const ulong idx_base = ulong(tok) * ulong(p.comp_k);
    const ulong c_b_base = ulong(b) * ulong(p.max_compress_len);
    for (uint ti = 0u; ti < p.comp_k; ++ti) {
      const int c_pos = comp_topk_idxs[idx_base + ulong(ti)];
      if (c_pos < 0 || uint(c_pos) >= p.max_compress_len) {
        continue;
      }
      const ulong c_idx = c_b_base + ulong(c_pos);
      if (p.is_fp4 != 0u) {
        device const uchar *rec = compress_kv_cache + c_idx * ulong(p.record_bytes);
        device const uchar *sc_ptr = rec + ulong(p.head_dim >> 1u);
        float partial = 0.0f;
        for (uint col2 = lane * 2u; col2 < p.head_dim; col2 += 64u) {
          const uchar pk = rec[col2 >> 1u];
          const float sc = dsv41_decode_e4m3fn(uint(sc_ptr[col2 >> 4u]));
          const float v0 = fp4_nibble_to_float(uint(pk) & 0x0Fu) * sc;
          const float v1 = fp4_nibble_to_float(uint(pk) >> 4u) * sc;
          partial += tg_q[col2] * v0 + tg_q[col2 + 1u] * v1;
        }
        const float logit = simd_sum(partial) * p.softmax_scale;
        const float new_max = max(max_logit, logit);
        const float rescale = exp(max_logit - new_max);
        const float w = exp(logit - new_max);
        sum_exp = sum_exp * rescale + w;
        max_logit = new_max;
        for (uint col2 = lane * 2u; col2 < p.head_dim; col2 += 64u) {
          const uchar pk = rec[col2 >> 1u];
          const float sc = dsv41_decode_e4m3fn(uint(sc_ptr[col2 >> 4u]));
          const float v0 = fp4_nibble_to_float(uint(pk) & 0x0Fu) * sc;
          const float v1 = fp4_nibble_to_float(uint(pk) >> 4u) * sc;
          tg_acc[col2] = tg_acc[col2] * rescale + w * v0;
          tg_acc[col2 + 1u] = tg_acc[col2 + 1u] * rescale + w * v1;
        }
      } else {
        device const bfloat *kv = reinterpret_cast<device const bfloat *>(compress_kv_cache) +
                                  c_idx * ulong(p.head_dim);
        float partial = 0.0f;
        for (uint col = lane; col < p.head_dim; col += 32u) {
          partial += tg_q[col] * float(kv[col]);
        }
        const float logit = simd_sum(partial) * p.softmax_scale;
        const float new_max = max(max_logit, logit);
        const float rescale = exp(max_logit - new_max);
        const float w = exp(logit - new_max);
        sum_exp = sum_exp * rescale + w;
        max_logit = new_max;
        for (uint col = lane; col < p.head_dim; col += 32u) {
          tg_acc[col] = tg_acc[col] * rescale + w * float(kv[col]);
        }
      }
    }
  }

  float sink_rescale = 1.0f;
  if (p.disable_sink == 0u) {
    const float sink_l = attn_sink[h];
    const float final_max = max(max_logit, sink_l);
    sink_rescale = exp(max_logit - final_max);
    sum_exp = sum_exp * sink_rescale + exp(sink_l - final_max);
  }
  const float inv_sum =
      (sum_exp > 0.0f && isfinite(sum_exp)) ? (sink_rescale / sum_exp) : 0.0f;
  for (uint col = lane; col < p.head_dim; col += 32u) {
    tg_acc[col] *= inv_sum;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // Apply inverse interleaved RoPE directly inside TG SRAM for the last rope_dim cols
  if (p.inverse_rope != 0u && p.rope_dim > 0u) {
    const uint half_r = p.rope_dim >> 1u;
    const uint r_off = p.head_dim - p.rope_dim;
    for (uint pair = lane; pair < half_r; pair += 32u) {
      const float ang = float(pos) * inv_freq[pair];
      const float cs = cos(ang);
      const float sn = -sin(ang); // inverse
      const float x0 = tg_acc[r_off + pair * 2u];
      const float x1 = tg_acc[r_off + pair * 2u + 1u];
      tg_acc[r_off + pair * 2u] = x0 * cs - x1 * sn;
      tg_acc[r_off + pair * 2u + 1u] = x1 * cs + x0 * sn;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint col = lane; col < p.head_dim; col += 32u) {
    out[q_base + ulong(col)] = tg_acc[col];
  }
}

// Split-KV CSA2 Sparse Attention Stage 1: partitions [window + comp_k] across
// `p.num_splits` splits so decode/verify saturate all 80 M5 Ultra cores.
// TG SRAM = 4,096 B (tg_q[512] + tg_acc[512]), 0 B spills.
[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_csa2_sparse_attn_splitkv_f32(
    device const float *q [[buffer(0)]],
    device const float *win_cache [[buffer(1)]],
    device const uchar *compress_kv_cache [[buffer(2)]],
    device const int *comp_topk_idxs [[buffer(3)]],
    device const float *kv_chunk [[buffer(4)]],
    device float *part_max_lse [[buffer(5)]],
    device float *part_acc [[buffer(6)]],
    constant Dsv41Csa2SplitKvParams &p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint total_q = p.bsz * p.seq_len * p.heads;
  const uint q_row = tg_pos.x;
  const uint split_idx = tg_pos.y;
  if (q_row >= total_q || split_idx >= p.num_splits ||
      p.head_dim == 0u || p.head_dim > 512u) {
    return;
  }
  const uint tok = q_row / p.heads;
  const uint b = tok / p.seq_len;
  const uint s = tok % p.seq_len;
  const uint pos = p.start_pos + s;

  threadgroup float tg_q[512];
  threadgroup float tg_acc[512];

  const ulong q_base = ulong(q_row) * ulong(p.head_dim);
  for (uint col = lane; col < p.head_dim; col += 32u) {
    tg_q[col] = q[q_base + ulong(col)];
    tg_acc[col] = 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const uint w_start = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint win_len = pos - w_start + 1u;
  const uint total_keys = win_len + p.comp_k;
  const uint k_beg = (total_keys * split_idx) / p.num_splits;
  const uint k_end = (total_keys * (split_idx + 1u)) / p.num_splits;

  float max_logit = -1e30f;
  float sum_exp = 0.0f;
  const ulong win_b_base = ulong(b) * ulong(p.win_size) * ulong(p.head_dim);
  const ulong idx_base = ulong(tok) * ulong(p.comp_k);
  const ulong c_b_base = ulong(b) * ulong(p.max_compress_len);

  for (uint ki = k_beg; ki < k_end; ++ki) {
    if (ki < win_len) {
      const uint k_pos = w_start + ki;
      device const float *kv = (k_pos >= p.start_pos)
          ? (kv_chunk + (ulong(b) * ulong(p.seq_len) + ulong(k_pos - p.start_pos)) * ulong(p.head_dim))
          : (win_cache + win_b_base + ulong(k_pos % p.win_size) * ulong(p.head_dim));
      float partial = 0.0f;
      for (uint col = lane; col < p.head_dim; col += 32u) {
        partial += tg_q[col] * kv[col];
      }
      const float logit = simd_sum(partial) * p.softmax_scale;
      const float new_max = (sum_exp > 0.0f) ? max(max_logit, logit) : logit;
      const float rescale = (sum_exp > 0.0f) ? exp(max_logit - new_max) : 0.0f;
      const float w = exp(logit - new_max);
      sum_exp = sum_exp * rescale + w;
      max_logit = new_max;
      for (uint col = lane; col < p.head_dim; col += 32u) {
        tg_acc[col] = tg_acc[col] * rescale + w * kv[col];
      }
    } else {
      const uint ti = ki - win_len;
      const int c_pos = comp_topk_idxs[idx_base + ulong(ti)];
      if (c_pos < 0 || uint(c_pos) >= p.max_compress_len) {
        continue;
      }
      const ulong c_idx = c_b_base + ulong(c_pos);
      if (p.is_fp4 != 0u) {
        device const uchar *rec = compress_kv_cache + c_idx * ulong(p.record_bytes);
        device const uchar *sc_ptr = rec + ulong(p.head_dim >> 1u);
        float partial = 0.0f;
        for (uint col2 = lane * 2u; col2 < p.head_dim; col2 += 64u) {
          const uchar pk = rec[col2 >> 1u];
          const float sc = dsv41_decode_e4m3fn(uint(sc_ptr[col2 >> 4u]));
          const float v0 = fp4_nibble_to_float(uint(pk) & 0x0Fu) * sc;
          const float v1 = fp4_nibble_to_float(uint(pk) >> 4u) * sc;
          partial += tg_q[col2] * v0 + tg_q[col2 + 1u] * v1;
        }
        const float logit = simd_sum(partial) * p.softmax_scale;
        const float new_max = (sum_exp > 0.0f) ? max(max_logit, logit) : logit;
        const float rescale = (sum_exp > 0.0f) ? exp(max_logit - new_max) : 0.0f;
        const float w = exp(logit - new_max);
        sum_exp = sum_exp * rescale + w;
        max_logit = new_max;
        for (uint col2 = lane * 2u; col2 < p.head_dim; col2 += 64u) {
          const uchar pk = rec[col2 >> 1u];
          const float sc = dsv41_decode_e4m3fn(uint(sc_ptr[col2 >> 4u]));
          const float v0 = fp4_nibble_to_float(uint(pk) & 0x0Fu) * sc;
          const float v1 = fp4_nibble_to_float(uint(pk) >> 4u) * sc;
          tg_acc[col2] = tg_acc[col2] * rescale + w * v0;
          tg_acc[col2 + 1u] = tg_acc[col2 + 1u] * rescale + w * v1;
        }
      } else {
        device const bfloat *kv =
            reinterpret_cast<device const bfloat *>(compress_kv_cache) +
            c_idx * ulong(p.head_dim);
        float partial = 0.0f;
        for (uint col = lane; col < p.head_dim; col += 32u) {
          partial += tg_q[col] * float(kv[col]);
        }
        const float logit = simd_sum(partial) * p.softmax_scale;
        const float new_max = (sum_exp > 0.0f) ? max(max_logit, logit) : logit;
        const float rescale = (sum_exp > 0.0f) ? exp(max_logit - new_max) : 0.0f;
        const float w = exp(logit - new_max);
        sum_exp = sum_exp * rescale + w;
        max_logit = new_max;
        for (uint col = lane; col < p.head_dim; col += 32u) {
          tg_acc[col] = tg_acc[col] * rescale + w * float(kv[col]);
        }
      }
    }
  }

  const ulong slot_idx = ulong(q_row) * ulong(p.num_splits) + ulong(split_idx);
  if (lane == 0u) {
    part_max_lse[slot_idx * 2ul + 0ul] = max_logit;
    part_max_lse[slot_idx * 2ul + 1ul] = sum_exp;
  }
  const ulong acc_base = slot_idx * ulong(p.head_dim);
  for (uint col = lane; col < p.head_dim; col += 32u) {
    part_acc[acc_base + ulong(col)] = tg_acc[col];
  }
}

// Split-KV CSA2 Sparse Attention Stage 2: reduces splits + attn_sink + inverse RoPE.
// TG SRAM = 2,048 B (tg_acc[512]), 0 B spills.
[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_csa2_sparse_attn_reduce_f32(
    device const float *part_max_lse [[buffer(0)]],
    device const float *part_acc [[buffer(1)]],
    device const float *attn_sink [[buffer(2)]],
    device const float *inv_freq [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Dsv41Csa2SplitKvParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint total_q = p.bsz * p.seq_len * p.heads;
  const uint q_row = tg_pos.x;
  if (q_row >= total_q || p.head_dim == 0u || p.head_dim > 512u) {
    return;
  }
  const uint h = q_row % p.heads;
  const uint tok = q_row / p.heads;
  const uint s = tok % p.seq_len;
  const uint pos = p.start_pos + s;

  threadgroup float tg_acc[512];
  for (uint col = lane; col < p.head_dim; col += 32u) {
    tg_acc[col] = 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  float global_max = (p.disable_sink == 0u) ? attn_sink[h] : -1e30f;
  bool has_any = (p.disable_sink == 0u);
  const ulong base_slot = ulong(q_row) * ulong(p.num_splits);
  for (uint sp_i = 0u; sp_i < p.num_splits; ++sp_i) {
    const float m_s = part_max_lse[(base_slot + ulong(sp_i)) * 2ul + 0ul];
    const float e_s = part_max_lse[(base_slot + ulong(sp_i)) * 2ul + 1ul];
    if (e_s > 0.0f) {
      global_max = has_any ? max(global_max, m_s) : m_s;
      has_any = true;
    }
  }

  float total_sum = (p.disable_sink == 0u) ? exp(attn_sink[h] - global_max) : 0.0f;
  for (uint sp_i = 0u; sp_i < p.num_splits; ++sp_i) {
    const ulong slot_idx = base_slot + ulong(sp_i);
    const float m_s = part_max_lse[slot_idx * 2ul + 0ul];
    const float e_s = part_max_lse[slot_idx * 2ul + 1ul];
    if (e_s > 0.0f) {
      const float alpha = exp(m_s - global_max);
      total_sum += e_s * alpha;
      const ulong acc_base = slot_idx * ulong(p.head_dim);
      for (uint col = lane; col < p.head_dim; col += 32u) {
        tg_acc[col] += part_acc[acc_base + ulong(col)] * alpha;
      }
    }
  }

  const float inv_sum =
      (total_sum > 0.0f && isfinite(total_sum)) ? (1.0f / total_sum) : 0.0f;
  for (uint col = lane; col < p.head_dim; col += 32u) {
    tg_acc[col] *= inv_sum;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (p.inverse_rope != 0u && p.rope_dim > 0u) {
    const uint half_r = p.rope_dim >> 1u;
    const uint r_off = p.head_dim - p.rope_dim;
    for (uint pair = lane; pair < half_r; pair += 32u) {
      const float ang = float(pos) * inv_freq[pair];
      const float cs = cos(ang);
      const float sn = -sin(ang);
      const float x0 = tg_acc[r_off + pair * 2u];
      const float x1 = tg_acc[r_off + pair * 2u + 1u];
      tg_acc[r_off + pair * 2u] = x0 * cs - x1 * sn;
      tg_acc[r_off + pair * 2u + 1u] = x1 * cs + x0 * sn;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  const ulong q_base = ulong(q_row) * ulong(p.head_dim);
  for (uint col = lane; col < p.head_dim; col += 32u) {
    out[q_base + ulong(col)] = tg_acc[col];
  }
}

// ============================================================================
// 5b. Stage S1 Fast CSA2 Kernels (Register, MQA-4 Split-KV, Reduce, NAX Prefill)
// ============================================================================

inline float4 dsv41_csa2_load_kv_f4(
    uint ki,
    uint win_len,
    uint w_start,
    uint start_pos,
    uint seq_len,
    uint b,
    uint win_size,
    uint head_dim,
    uint max_compress_len,
    uint is_fp4,
    uint record_bytes,
    int c_pos,
    uint col4,
    device const float *win_cache,
    device const float *kv_chunk,
    device const uchar *compress_kv_cache) {
  if (ki < win_len) {
    const uint k_pos = w_start + ki;
    device const float *kv =
        (k_pos >= start_pos)
            ? (kv_chunk + (ulong(b) * ulong(seq_len) + ulong(k_pos - start_pos)) * ulong(head_dim))
            : (win_cache + (ulong(b) * ulong(win_size) + ulong(k_pos % win_size)) * ulong(head_dim));
    return *reinterpret_cast<device const float4 *>(kv + col4);
  }
  if (c_pos < 0 || uint(c_pos) >= max_compress_len) {
    return float4(0.0f);
  }
  const ulong c_idx = ulong(b) * ulong(max_compress_len) + ulong(c_pos);
  if (is_fp4 != 0u) {
    device const uchar *rec = compress_kv_cache + c_idx * ulong(record_bytes);
    device const uchar *sc_ptr = rec + ulong(head_dim >> 1u);
    const float sc = dsv41_decode_e4m3fn(uint(sc_ptr[col4 >> 4u]));
    const uchar b0 = rec[(col4 >> 1u) + 0u];
    const uchar b1 = rec[(col4 >> 1u) + 1u];
    return float4(fp4_nibble_to_float(uint(b0) & 0x0Fu),
                  fp4_nibble_to_float(uint(b0) >> 4u),
                  fp4_nibble_to_float(uint(b1) & 0x0Fu),
                  fp4_nibble_to_float(uint(b1) >> 4u)) * sc;
  }
  device const bfloat *kv =
      reinterpret_cast<device const bfloat *>(compress_kv_cache) +
      c_idx * ulong(head_dim) + ulong(col4);
  return float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));
}

inline void dsv41_csa2_load_kv_f16_col16(
    uint ki,
    uint win_len,
    uint w_start,
    uint start_pos,
    uint seq_len,
    uint b,
    uint win_size,
    uint head_dim,
    uint max_compress_len,
    uint is_fp4,
    uint record_bytes,
    int c_pos,
    uint col16,
    device const float *win_cache,
    device const float *kv_chunk,
    device const uchar *compress_kv_cache,
    threadgroup half *dst) {
  if (ki < win_len) {
    const uint k_pos = w_start + ki;
    device const float *kv =
        (k_pos >= start_pos)
            ? (kv_chunk + (ulong(b) * ulong(seq_len) + ulong(k_pos - start_pos)) * ulong(head_dim))
            : (win_cache + (ulong(b) * ulong(win_size) + ulong(k_pos % win_size)) * ulong(head_dim));
    device const float4 *src = reinterpret_cast<device const float4 *>(kv + col16);
    *reinterpret_cast<threadgroup half4 *>(dst + 0u) = half4(src[0]);
    *reinterpret_cast<threadgroup half4 *>(dst + 4u) = half4(src[1]);
    *reinterpret_cast<threadgroup half4 *>(dst + 8u) = half4(src[2]);
    *reinterpret_cast<threadgroup half4 *>(dst + 12u) = half4(src[3]);
    return;
  }
  if (c_pos < 0 || uint(c_pos) >= max_compress_len) {
    *reinterpret_cast<threadgroup half4 *>(dst + 0u) = half4(0.0h);
    *reinterpret_cast<threadgroup half4 *>(dst + 4u) = half4(0.0h);
    *reinterpret_cast<threadgroup half4 *>(dst + 8u) = half4(0.0h);
    *reinterpret_cast<threadgroup half4 *>(dst + 12u) = half4(0.0h);
    return;
  }
  const ulong c_idx = ulong(b) * ulong(max_compress_len) + ulong(c_pos);
  if (is_fp4 != 0u) {
    device const uchar *rec = compress_kv_cache + c_idx * ulong(record_bytes);
    device const uchar *sc_ptr = rec + ulong(head_dim >> 1u);
    const half sc = half(dsv41_decode_e4m3fn(uint(sc_ptr[col16 >> 4u])));
    device const uchar *p8 = rec + ulong(col16 >> 1u);
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
      const uchar b0 = p8[q * 2u + 0u];
      const uchar b1 = p8[q * 2u + 1u];
      *reinterpret_cast<threadgroup half4 *>(dst + q * 4u) =
          half4(half(fp4_nibble_to_float(uint(b0) & 0x0Fu)),
                half(fp4_nibble_to_float(uint(b0) >> 4u)),
                half(fp4_nibble_to_float(uint(b1) & 0x0Fu)),
                half(fp4_nibble_to_float(uint(b1) >> 4u))) * sc;
    }
  } else {
    device const bfloat *kv =
        reinterpret_cast<device const bfloat *>(compress_kv_cache) +
        c_idx * ulong(head_dim) + ulong(col16);
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
      const uint o = q * 4u;
      *reinterpret_cast<threadgroup half4 *>(dst + o) =
          half4(half(float(kv[o + 0u])), half(float(kv[o + 1u])),
                half(float(kv[o + 2u])), half(float(kv[o + 3u])));
    }
  }
}

// Fast single-pass register CSA2 for eff_keys < 64 && head_dim == 512 (512 B TG SRAM).
[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_csa2_reg_attn_f32(
    device const float *q [[buffer(0)]],
    device const float *win_cache [[buffer(1)]],
    device const uchar *compress_kv_cache [[buffer(2)]],
    device const float *attn_sink [[buffer(3)]],
    device const int *comp_topk_idxs [[buffer(4)]],
    device const float *inv_freq [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant Dsv41Csa2AttnParams &p [[buffer(7)]],
    device const float *kv_chunk [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint total_q = p.bsz * p.seq_len * p.heads;
  const uint q_row = tg_pos.x;
  if (q_row >= total_q || p.head_dim != 512u || p.rope_dim > 128u) {
    return;
  }
  const uint h = q_row % p.heads;
  const uint tok = q_row / p.heads;
  const uint b = tok / p.seq_len;
  const uint s = tok % p.seq_len;
  const uint pos = p.start_pos + s;

  const ulong q_base = ulong(q_row) * 512ul;
  const uint c0 = lane * 4u;
  const float4 q0 = *reinterpret_cast<device const float4 *>(q + q_base + c0 + 0u);
  const float4 q1 = *reinterpret_cast<device const float4 *>(q + q_base + c0 + 128u);
  const float4 q2 = *reinterpret_cast<device const float4 *>(q + q_base + c0 + 256u);
  const float4 q3 = *reinterpret_cast<device const float4 *>(q + q_base + c0 + 384u);

  float4 a0 = float4(0.0f);
  float4 a1 = float4(0.0f);
  float4 a2 = float4(0.0f);
  float4 a3 = float4(0.0f);
  float max_logit = -1e30f;
  float sum_exp = 0.0f;

  const uint w_start = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint win_len = pos - w_start + 1u;
  const uint total_keys = win_len + p.comp_k;
  const ulong idx_base = ulong(tok) * ulong(p.comp_k);

  for (uint ki = 0u; ki < total_keys; ++ki) {
    int c_pos = -1;
    if (ki >= win_len) {
      c_pos = comp_topk_idxs[idx_base + ulong(ki - win_len)];
      if (c_pos < 0 || uint(c_pos) >= p.max_compress_len) {
        continue;
      }
    }
    const float4 k0 = dsv41_csa2_load_kv_f4(
        ki, win_len, w_start, p.start_pos, p.seq_len, b, p.win_size, 512u,
        p.max_compress_len, p.is_fp4, p.record_bytes, c_pos, c0 + 0u,
        win_cache, kv_chunk, compress_kv_cache);
    const float4 k1 = dsv41_csa2_load_kv_f4(
        ki, win_len, w_start, p.start_pos, p.seq_len, b, p.win_size, 512u,
        p.max_compress_len, p.is_fp4, p.record_bytes, c_pos, c0 + 128u,
        win_cache, kv_chunk, compress_kv_cache);
    const float4 k2 = dsv41_csa2_load_kv_f4(
        ki, win_len, w_start, p.start_pos, p.seq_len, b, p.win_size, 512u,
        p.max_compress_len, p.is_fp4, p.record_bytes, c_pos, c0 + 256u,
        win_cache, kv_chunk, compress_kv_cache);
    const float4 k3 = dsv41_csa2_load_kv_f4(
        ki, win_len, w_start, p.start_pos, p.seq_len, b, p.win_size, 512u,
        p.max_compress_len, p.is_fp4, p.record_bytes, c_pos, c0 + 384u,
        win_cache, kv_chunk, compress_kv_cache);
    const float partial = dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
    const float logit = simd_sum(partial) * p.softmax_scale;
    const float new_max = (sum_exp > 0.0f) ? max(max_logit, logit) : logit;
    const float rescale = (sum_exp > 0.0f) ? exp(max_logit - new_max) : 0.0f;
    const float w = exp(logit - new_max);
    sum_exp = sum_exp * rescale + w;
    max_logit = new_max;
    a0 = fma(w, k0, a0 * rescale);
    a1 = fma(w, k1, a1 * rescale);
    a2 = fma(w, k2, a2 * rescale);
    a3 = fma(w, k3, a3 * rescale);
  }

  float sink_rescale = 1.0f;
  if (p.disable_sink == 0u) {
    const float sink_l = attn_sink[h];
    const float final_max = (sum_exp > 0.0f) ? max(max_logit, sink_l) : sink_l;
    sink_rescale = (sum_exp > 0.0f) ? exp(max_logit - final_max) : 0.0f;
    sum_exp = sum_exp * sink_rescale + exp(sink_l - final_max);
  }
  const float inv_sum =
      (sum_exp > 0.0f && isfinite(sum_exp)) ? (sink_rescale / sum_exp) : 0.0f;
  *reinterpret_cast<device float4 *>(out + q_base + c0 + 0u) = a0 * inv_sum;
  *reinterpret_cast<device float4 *>(out + q_base + c0 + 128u) = a1 * inv_sum;
  *reinterpret_cast<device float4 *>(out + q_base + c0 + 256u) = a2 * inv_sum;

  if (p.inverse_rope != 0u && p.rope_dim > 0u) {
    threadgroup float tg_tail[128];
    *reinterpret_cast<threadgroup float4 *>(tg_tail + c0) = a3 * inv_sum;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_r = p.rope_dim >> 1u;
    const uint t_off = 128u - p.rope_dim;
    for (uint pair = lane; pair < half_r; pair += 32u) {
      const float ang = float(pos) * inv_freq[pair];
      const float cs = cos(ang);
      const float sn = -sin(ang);
      const float x0 = tg_tail[t_off + pair * 2u];
      const float x1 = tg_tail[t_off + pair * 2u + 1u];
      tg_tail[t_off + pair * 2u] = x0 * cs - x1 * sn;
      tg_tail[t_off + pair * 2u + 1u] = x1 * cs + x0 * sn;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    *reinterpret_cast<device float4 *>(out + q_base + c0 + 384u) =
        *reinterpret_cast<threadgroup float4 *>(tg_tail + c0);
  } else {
    *reinterpret_cast<device float4 *>(out + q_base + c0 + 384u) = a3 * inv_sum;
  }
}

// MQA 4-head/TG K_BLK=4 float4 Split-KV CSA2 Stage 1 (8,196 B TG SRAM <= 10 KiB).
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_csa2_mqa_splitkv_f32(
    device const float *q [[buffer(0)]],
    device const float *win_cache [[buffer(1)]],
    device const uchar *compress_kv_cache [[buffer(2)]],
    device const int *comp_topk_idxs [[buffer(3)]],
    device const float *kv_chunk [[buffer(4)]],
    device float *part_max_lse [[buffer(5)]],
    device float *part_acc [[buffer(6)]],
    constant Dsv41Csa2SplitKvParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint h_groups = p.heads >> 2u;
  const uint total_g = p.bsz * p.seq_len * h_groups;
  const uint g_idx = tg_pos.x;
  const uint split_idx = tg_pos.y;
  if (g_idx >= total_g || split_idx >= p.num_splits ||
      p.head_dim != 512u || (p.heads & 3u) != 0u) {
    return;
  }
  const uint hg = g_idx % h_groups;
  const uint tok = g_idx / h_groups;
  const uint b = tok / p.seq_len;
  const uint s = tok % p.seq_len;
  const uint pos = p.start_pos + s;
  const uint h = hg * 4u + sg;
  const uint q_row = tok * p.heads + h;

  const ulong q_base = ulong(q_row) * 512ul;
  const uint c0 = lane * 4u;
  const float4 q0 = *reinterpret_cast<device const float4 *>(q + q_base + c0 + 0u);
  const float4 q1 = *reinterpret_cast<device const float4 *>(q + q_base + c0 + 128u);
  const float4 q2 = *reinterpret_cast<device const float4 *>(q + q_base + c0 + 256u);
  const float4 q3 = *reinterpret_cast<device const float4 *>(q + q_base + c0 + 384u);

  alignas(16) threadgroup float tg_kv[4][512];
  threadgroup uchar tg_valid[4];

  const uint w_start = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint win_len = pos - w_start + 1u;
  const uint total_keys = win_len + p.comp_k;
  const uint k_beg = (total_keys * split_idx) / p.num_splits;
  const uint k_end = (total_keys * (split_idx + 1u)) / p.num_splits;
  const ulong idx_base = ulong(tok) * ulong(p.comp_k);
  const uint col4 = tid * 4u;

  float4 a0 = float4(0.0f);
  float4 a1 = float4(0.0f);
  float4 a2 = float4(0.0f);
  float4 a3 = float4(0.0f);
  float max_logit = -1e30f;
  float sum_exp = 0.0f;

  for (uint ki = k_beg; ki < k_end; ki += 4u) {
    const uint n_blk = min(4u, k_end - ki);
    #pragma clang loop unroll(disable)
    for (uint bi = 0u; bi < n_blk; ++bi) {
      const uint k_idx = ki + bi;
      int c_pos = -1;
      bool valid = true;
      if (k_idx >= win_len) {
        c_pos = comp_topk_idxs[idx_base + ulong(k_idx - win_len)];
        valid = (c_pos >= 0 && uint(c_pos) < p.max_compress_len);
      }
      if (tid == 0u) {
        tg_valid[bi] = valid ? uchar(1u) : uchar(0u);
      }
      const float4 kv = valid
          ? dsv41_csa2_load_kv_f4(
                k_idx, win_len, w_start, p.start_pos, p.seq_len, b, p.win_size,
                512u, p.max_compress_len, p.is_fp4, p.record_bytes, c_pos, col4,
                win_cache, kv_chunk, compress_kv_cache)
          : float4(0.0f);
      *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + col4) = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lg[4];
    float blk_max = -1e30f;
    bool any_valid = false;
    #pragma clang loop unroll(full)
    for (uint bi = 0u; bi < 4u; ++bi) {
      if (bi < n_blk && tg_valid[bi] != 0u) {
        const float4 k0 = *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 0u);
        const float4 k1 = *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 128u);
        const float4 k2 = *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 256u);
        const float4 k3 = *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 384u);
        const float lval = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) *
                           p.softmax_scale;
        lg[bi] = lval;
        blk_max = any_valid ? max(blk_max, lval) : lval;
        any_valid = true;
      } else {
        lg[bi] = -1e30f;
      }
    }
    if (any_valid) {
      const float new_max = (sum_exp > 0.0f) ? max(max_logit, blk_max) : blk_max;
      const float rescale = (sum_exp > 0.0f) ? exp(max_logit - new_max) : 0.0f;
      a0 *= rescale;
      a1 *= rescale;
      a2 *= rescale;
      a3 *= rescale;
      sum_exp *= rescale;
      max_logit = new_max;
      #pragma clang loop unroll(full)
      for (uint bi = 0u; bi < 4u; ++bi) {
        if (bi < n_blk && tg_valid[bi] != 0u) {
          const float w = exp(lg[bi] - max_logit);
          sum_exp += w;
          a0 = fma(w, *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 0u), a0);
          a1 = fma(w, *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 128u), a1);
          a2 = fma(w, *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 256u), a2);
          a3 = fma(w, *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 384u), a3);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const ulong slot_idx = ulong(q_row) * ulong(p.num_splits) + ulong(split_idx);
  if (lane == 0u) {
    part_max_lse[slot_idx * 2ul + 0ul] = max_logit;
    part_max_lse[slot_idx * 2ul + 1ul] = sum_exp;
  }
  const ulong acc_base = slot_idx * 512ul;
  *reinterpret_cast<device float4 *>(part_acc + acc_base + c0 + 0u) = a0;
  *reinterpret_cast<device float4 *>(part_acc + acc_base + c0 + 128u) = a1;
  *reinterpret_cast<device float4 *>(part_acc + acc_base + c0 + 256u) = a2;
  *reinterpret_cast<device float4 *>(part_acc + acc_base + c0 + 384u) = a3;
}

// Vectorized register Split-KV Stage 2 Reduce for head_dim == 512 (512 B TG SRAM).
[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_csa2_mqa_reduce_f32(
    device const float *part_max_lse [[buffer(0)]],
    device const float *part_acc [[buffer(1)]],
    device const float *attn_sink [[buffer(2)]],
    device const float *inv_freq [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Dsv41Csa2SplitKvParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint total_q = p.bsz * p.seq_len * p.heads;
  const uint q_row = tg_pos.x;
  if (q_row >= total_q || p.head_dim != 512u || p.rope_dim > 128u) {
    return;
  }
  const uint h = q_row % p.heads;
  const uint tok = q_row / p.heads;
  const uint s = tok % p.seq_len;
  const uint pos = p.start_pos + s;

  float global_max = (p.disable_sink == 0u) ? attn_sink[h] : -1e30f;
  bool has_any = (p.disable_sink == 0u);
  const ulong base_slot = ulong(q_row) * ulong(p.num_splits);
  for (uint sp_i = 0u; sp_i < p.num_splits; ++sp_i) {
    const float m_s = part_max_lse[(base_slot + ulong(sp_i)) * 2ul + 0ul];
    const float e_s = part_max_lse[(base_slot + ulong(sp_i)) * 2ul + 1ul];
    if (e_s > 0.0f) {
      global_max = has_any ? max(global_max, m_s) : m_s;
      has_any = true;
    }
  }

  const uint c0 = lane * 4u;
  float4 a0 = float4(0.0f);
  float4 a1 = float4(0.0f);
  float4 a2 = float4(0.0f);
  float4 a3 = float4(0.0f);
  float total_sum = (p.disable_sink == 0u) ? exp(attn_sink[h] - global_max) : 0.0f;
  for (uint sp_i = 0u; sp_i < p.num_splits; ++sp_i) {
    const ulong slot_idx = base_slot + ulong(sp_i);
    const float m_s = part_max_lse[slot_idx * 2ul + 0ul];
    const float e_s = part_max_lse[slot_idx * 2ul + 1ul];
    if (e_s > 0.0f) {
      const float alpha = exp(m_s - global_max);
      total_sum += e_s * alpha;
      const ulong acc_base = slot_idx * 512ul;
      a0 = fma(alpha, *reinterpret_cast<device const float4 *>(part_acc + acc_base + c0 + 0u), a0);
      a1 = fma(alpha, *reinterpret_cast<device const float4 *>(part_acc + acc_base + c0 + 128u), a1);
      a2 = fma(alpha, *reinterpret_cast<device const float4 *>(part_acc + acc_base + c0 + 256u), a2);
      a3 = fma(alpha, *reinterpret_cast<device const float4 *>(part_acc + acc_base + c0 + 384u), a3);
    }
  }

  const float inv_sum =
      (total_sum > 0.0f && isfinite(total_sum)) ? (1.0f / total_sum) : 0.0f;
  const ulong q_base = ulong(q_row) * 512ul;
  *reinterpret_cast<device float4 *>(out + q_base + c0 + 0u) = a0 * inv_sum;
  *reinterpret_cast<device float4 *>(out + q_base + c0 + 128u) = a1 * inv_sum;
  *reinterpret_cast<device float4 *>(out + q_base + c0 + 256u) = a2 * inv_sum;

  if (p.inverse_rope != 0u && p.rope_dim > 0u) {
    threadgroup float tg_tail[128];
    *reinterpret_cast<threadgroup float4 *>(tg_tail + c0) = a3 * inv_sum;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_r = p.rope_dim >> 1u;
    const uint t_off = 128u - p.rope_dim;
    for (uint pair = lane; pair < half_r; pair += 32u) {
      const float ang = float(pos) * inv_freq[pair];
      const float cs = cos(ang);
      const float sn = -sin(ang);
      const float x0 = tg_tail[t_off + pair * 2u];
      const float x1 = tg_tail[t_off + pair * 2u + 1u];
      tg_tail[t_off + pair * 2u] = x0 * cs - x1 * sn;
      tg_tail[t_off + pair * 2u + 1u] = x1 * cs + x0 * sn;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    *reinterpret_cast<device float4 *>(out + q_base + c0 + 384u) =
        *reinterpret_cast<threadgroup float4 *>(tg_tail + c0);
  } else {
    *reinterpret_cast<device float4 *>(out + q_base + c0 + 384u) = a3 * inv_sum;
  }
}

inline short2 dsv41_csa2_frag16_coord(ushort lane) {
  const short qid = short(lane >> 2u);
  const short fm = (qid & 4) | short((lane >> 1u) & 3u);
  const short fn = ((qid & 2) | short(lane & 1u)) * 4;
  return short2(fn, fm);
}

template <bool TransposeB>
__attribute__((always_inline))
inline void dsv41_csa2_mma_1x2_f16(
    thread vec<float, 8> &c0,
    thread vec<float, 8> &c1,
    const thread vec<half, 8> &a,
    const thread vec<half, 8> &b0,
    const thread vec<half, 8> &b1) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, TransposeB, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a =
      op.template get_left_input_cooperative_tensor<half, half, float>();
  auto ct_b =
      op.template get_right_input_cooperative_tensor<half, half, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>,
      remove_addrspace_t<decltype(ct_b)>, float>();
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) {
    ct_a[i] = a[i];
    ct_b[i] = b0[i];
    ct_b[8 + i] = b1[i];
    ct_c[i] = c0[i];
    ct_c[8 + i] = c1[i];
  }
  op.run(ct_a, ct_b, ct_c);
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) {
    c0[i] = ct_c[i];
    c1[i] = ct_c[8 + i];
  }
}

struct Csa2NaxPrefillTg {
  union {
    alignas(16) float xchg[4u][32u * 16u];
    alignas(16) float Tail[16u * 64u];
  };
  int k_cpos[32];
  uchar k_valid[32];
};
static_assert(sizeof(Csa2NaxPrefillTg) == 8352ul,
              "Csa2NaxPrefillTg must be exactly 8,352 B");
static_assert(sizeof(Csa2NaxPrefillTg) <= 10240ul,
              "Csa2NaxPrefillTg must fit within 10 KiB Apple10 TG cap");

inline vec<half, 8> dsv41_csa2_load_kv_frag_h8(
    uint k0,
    uint k_local_base,
    uint col4,
    uint win_len,
    uint w_start,
    uint start_pos,
    uint seq_len,
    uint b,
    uint win_size,
    uint max_compress_len,
    uint is_fp4,
    uint record_bytes,
    short2 sc,
    threadgroup const int *k_cpos,
    threadgroup const uchar *k_valid,
    device const float *win_cache,
    device const float *kv_chunk,
    device const uchar *compress_kv_cache) {
  const uint l0 = k_local_base + uint(sc.y);
  const uint l1 = l0 + 8u;
  const half4 v0 = (k_valid[l0] != 0u)
      ? half4(dsv41_csa2_load_kv_f4(
            k0 + l0, win_len, w_start, start_pos, seq_len, b, win_size, 512u,
            max_compress_len, is_fp4, record_bytes, k_cpos[l0], col4,
            win_cache, kv_chunk, compress_kv_cache))
      : half4(0.0h);
  const half4 v1 = (k_valid[l1] != 0u)
      ? half4(dsv41_csa2_load_kv_f4(
            k0 + l1, win_len, w_start, start_pos, seq_len, b, win_size, 512u,
            max_compress_len, is_fp4, record_bytes, k_cpos[l1], col4,
            win_cache, kv_chunk, compress_kv_cache))
      : half4(0.0h);
  return vec<half, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}

// Apple10 NAX MQA Flash-Prefill CSA2 (SSA-fragment idiom, K_BLK=32, 8,352 B TG SRAM, 0 B spill).
[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_csa2_nax_prefill_f32(
    device const float *q [[buffer(0)]],
    device const float *win_cache [[buffer(1)]],
    device const uchar *compress_kv_cache [[buffer(2)]],
    device const float *attn_sink [[buffer(3)]],
    device const int *comp_topk_idxs [[buffer(4)]],
    device const float *inv_freq [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant Dsv41Csa2AttnParams &p [[buffer(7)]],
    device const float *kv_chunk [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  constexpr float kNegInf = -3.402823466e+38f;
  constexpr float kNegInfHalf = -1.701411733e+38f;
  constexpr float kLog2e = 1.4426950408889634f;

  const uint s = tg_pos.x;
  const uint hg = tg_pos.y;
  const uint b = tg_pos.z;
  const uint h_groups = p.heads >> 4u;
  if (b >= p.bsz || s >= p.seq_len || hg >= h_groups ||
      p.head_dim != 512u || (p.heads & 15u) != 0u || p.rope_dim > 64u) {
    return;
  }
  const uint tok = b * p.seq_len + s;
  const uint pos = p.start_pos + s;
  const uint h_base = hg * 16u;
  const uint d_sg = sg * 64u;
  const uint w_start = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint win_len = pos - w_start + 1u;
  const uint total_keys = win_len + p.comp_k;
  const ulong idx_base = ulong(tok) * ulong(p.comp_k);
  const float scale2 = p.softmax_scale * kLog2e;
  const short2 sc = dsv41_csa2_frag16_coord(ushort(lane));

  threadgroup Csa2NaxPrefillTg tg_mem;

  using H8 = vec<half, 8>;
  using F8 = vec<float, 8>;

  auto load_q_h8 = [&](uint off_c) -> H8 {
    const ulong q_r0 = ulong(tok * p.heads + h_base + uint(sc.y)) * 512ul +
                       ulong(d_sg + off_c + uint(sc.x));
    const ulong q_r1 = q_r0 + 8ul * 512ul;
    const half4 v0 = half4(*reinterpret_cast<device const float4 *>(q + q_r0));
    const half4 v1 = half4(*reinterpret_cast<device const float4 *>(q + q_r1));
    return H8(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
  };

  F8 O0(0.0f), O1(0.0f), O2(0.0f), O3(0.0f);
  float max_s0 = kNegInf;
  float max_s1 = kNegInf;
  float sum_s0 = 0.0f;
  float sum_s1 = 0.0f;

  for (uint k0 = 0u; k0 < total_keys; k0 += 32u) {
    const uint n_blk = min(32u, total_keys - k0);
    if (tid < 32u) {
      if (tid < n_blk) {
        const uint k_idx = k0 + tid;
        if (k_idx < win_len) {
          tg_mem.k_cpos[tid] = -1;
          tg_mem.k_valid[tid] = 1u;
        } else {
          const int cp = comp_topk_idxs[idx_base + ulong(k_idx - win_len)];
          tg_mem.k_cpos[tid] = cp;
          tg_mem.k_valid[tid] =
              (cp >= 0 && uint(cp) < p.max_compress_len) ? uchar(1u) : uchar(0u);
        }
      } else {
        tg_mem.k_cpos[tid] = -1;
        tg_mem.k_valid[tid] = 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: S[16, 32] partial from each SG's 64-dim slice (rolled to keep GPRs low)
    F8 S0(0.0f), S1(0.0f);
    #pragma clang loop unroll(disable)
    for (uint j = 0u; j < 4u; ++j) {
      const uint off_c = j * 16u;
      const H8 Qj = load_q_h8(off_c);
      const uint c4 = d_sg + off_c + uint(sc.x);
      const H8 K0 = dsv41_csa2_load_kv_frag_h8(
          k0, 0u, c4, win_len, w_start, p.start_pos, p.seq_len, b,
          p.win_size, p.max_compress_len, p.is_fp4, p.record_bytes, sc,
          tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
      const H8 K1 = dsv41_csa2_load_kv_frag_h8(
          k0, 16u, c4, win_len, w_start, p.start_pos, p.seq_len, b,
          p.win_size, p.max_compress_len, p.is_fp4, p.record_bytes, sc,
          tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
      dsv41_csa2_mma_1x2_f16<true>(S0, S1, Qj, K0, K1);
    }

    // Cross-SG reduction across 8 SGs -> identical full S0, S1 in every SG (2 barriers)
    if (sg >= 4u) {
      threadgroup float4 *slot = reinterpret_cast<threadgroup float4 *>(
          tg_mem.xchg[sg - 4u] + lane * 16u);
      slot[0] = float4(S0[0], S0[1], S0[2], S0[3]);
      slot[1] = float4(S0[4], S0[5], S0[6], S0[7]);
      slot[2] = float4(S1[0], S1[1], S1[2], S1[3]);
      slot[3] = float4(S1[4], S1[5], S1[6], S1[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 4u) {
      threadgroup float4 *slot = reinterpret_cast<threadgroup float4 *>(
          tg_mem.xchg[sg] + lane * 16u);
      const float4 p0 = slot[0], p1 = slot[1], p2 = slot[2], p3 = slot[3];
      S0 += F8(p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w);
      S1 += F8(p2.x, p2.y, p2.z, p2.w, p3.x, p3.y, p3.z, p3.w);
      slot[0] = float4(S0[0], S0[1], S0[2], S0[3]);
      slot[1] = float4(S0[4], S0[5], S0[6], S0[7]);
      slot[2] = float4(S1[0], S1[1], S1[2], S1[3]);
      slot[3] = float4(S1[4], S1[5], S1[6], S1[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    S0 = F8(0.0f);
    S1 = F8(0.0f);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
      threadgroup const float4 *slot = reinterpret_cast<threadgroup const float4 *>(
          tg_mem.xchg[r] + lane * 16u);
      const float4 p0 = slot[0], p1 = slot[1], p2 = slot[2], p3 = slot[3];
      S0 += F8(p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w);
      S1 += F8(p2.x, p2.y, p2.z, p2.w, p3.x, p3.y, p3.z, p3.w);
    }

    // In-register online softmax (base-2)
    const uint c0_l = uint(sc.x);
    const bool4 ok0 = bool4(tg_mem.k_valid[c0_l + 0u] != 0u,
                            tg_mem.k_valid[c0_l + 1u] != 0u,
                            tg_mem.k_valid[c0_l + 2u] != 0u,
                            tg_mem.k_valid[c0_l + 3u] != 0u);
    const bool4 ok1 = bool4(tg_mem.k_valid[16u + c0_l + 0u] != 0u,
                            tg_mem.k_valid[16u + c0_l + 1u] != 0u,
                            tg_mem.k_valid[16u + c0_l + 2u] != 0u,
                            tg_mem.k_valid[16u + c0_l + 3u] != 0u);
    const float4 s00 = select(float4(kNegInf), float4(S0[0], S0[1], S0[2], S0[3]) * scale2, ok0);
    const float4 s01 = select(float4(kNegInf), float4(S0[4], S0[5], S0[6], S0[7]) * scale2, ok0);
    const float4 s10 = select(float4(kNegInf), float4(S1[0], S1[1], S1[2], S1[3]) * scale2, ok1);
    const float4 s11 = select(float4(kNegInf), float4(S1[4], S1[5], S1[6], S1[7]) * scale2, ok1);

    float m0 = max(max(max(s00.x, s00.y), max(s00.z, s00.w)),
                   max(max(s10.x, s10.y), max(s10.z, s10.w)));
    m0 = max(m0, simd_shuffle_xor(m0, ushort(1)));
    m0 = max(m0, simd_shuffle_xor(m0, ushort(8)));
    const float new_m0 = max(max_s0, m0);

    float m1 = max(max(max(s01.x, s01.y), max(s01.z, s01.w)),
                   max(max(s11.x, s11.y), max(s11.z, s11.w)));
    m1 = max(m1, simd_shuffle_xor(m1, ushort(1)));
    m1 = max(m1, simd_shuffle_xor(m1, ushort(8)));
    const float new_m1 = max(max_s1, m1);

    const float fac0 = (max_s0 <= kNegInfHalf) ? 0.0f : fast::exp2(max_s0 - new_m0);
    const float fac1 = (max_s1 <= kNegInfHalf) ? 0.0f : fast::exp2(max_s1 - new_m1);
    max_s0 = new_m0;
    max_s1 = new_m1;
    sum_s0 *= fac0;
    sum_s1 *= fac1;

    const bool emp0 = (new_m0 <= kNegInfHalf);
    const bool emp1 = (new_m1 <= kNegInfHalf);
    const float4 p00 = select(fast::exp2(s00 - new_m0), float4(0.0f), emp0 || (s00 <= kNegInfHalf));
    const float4 p01 = select(fast::exp2(s01 - new_m1), float4(0.0f), emp1 || (s01 <= kNegInfHalf));
    const float4 p10 = select(fast::exp2(s10 - new_m0), float4(0.0f), emp0 || (s10 <= kNegInfHalf));
    const float4 p11 = select(fast::exp2(s11 - new_m1), float4(0.0f), emp1 || (s11 <= kNegInfHalf));

    const float4 ps0 = p00 + p10;
    float tsum0 = (ps0.x + ps0.y) + (ps0.z + ps0.w);
    tsum0 += simd_shuffle_xor(tsum0, ushort(1));
    tsum0 += simd_shuffle_xor(tsum0, ushort(8));
    sum_s0 += tsum0;

    const float4 ps1 = p01 + p11;
    float tsum1 = (ps1.x + ps1.y) + (ps1.z + ps1.w);
    tsum1 += simd_shuffle_xor(tsum1, ushort(1));
    tsum1 += simd_shuffle_xor(tsum1, ushort(8));
    sum_s1 += tsum1;

    const half4 hp00 = half4(p00), hp01 = half4(p01);
    const half4 hp10 = half4(p10), hp11 = half4(p11);
    const H8 P0(hp00.x, hp00.y, hp00.z, hp00.w, hp01.x, hp01.y, hp01.z, hp01.w);
    const H8 P1(hp10.x, hp10.y, hp10.z, hp10.w, hp11.x, hp11.y, hp11.z, hp11.w);

    const F8 fac_vec(fac0, fac0, fac0, fac0, fac1, fac1, fac1, fac1);
    O0 *= fac_vec;
    O1 *= fac_vec;
    O2 *= fac_vec;
    O3 *= fac_vec;

    // Phase 2: O[16, 64] += P[16, 32] @ V[32, 64] (rolled to keep GPRs low, 0 inner barriers)
    #pragma clang loop unroll(disable)
    for (uint kp = 0u; kp < 2u; ++kp) {
      const H8 Pcur = (kp == 0u) ? P0 : P1;
      const uint k_off = kp * 16u;
      {
        const H8 V0 = dsv41_csa2_load_kv_frag_h8(
            k0, k_off, d_sg + 0u + uint(sc.x), win_len, w_start, p.start_pos, p.seq_len, b,
            p.win_size, p.max_compress_len, p.is_fp4, p.record_bytes, sc,
            tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
        const H8 V1 = dsv41_csa2_load_kv_frag_h8(
            k0, k_off, d_sg + 16u + uint(sc.x), win_len, w_start, p.start_pos, p.seq_len, b,
            p.win_size, p.max_compress_len, p.is_fp4, p.record_bytes, sc,
            tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
        dsv41_csa2_mma_1x2_f16<false>(O0, O1, Pcur, V0, V1);
      }
      {
        const H8 V0 = dsv41_csa2_load_kv_frag_h8(
            k0, k_off, d_sg + 32u + uint(sc.x), win_len, w_start, p.start_pos, p.seq_len, b,
            p.win_size, p.max_compress_len, p.is_fp4, p.record_bytes, sc,
            tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
        const H8 V1 = dsv41_csa2_load_kv_frag_h8(
            k0, k_off, d_sg + 48u + uint(sc.x), win_len, w_start, p.start_pos, p.seq_len, b,
            p.win_size, p.max_compress_len, p.is_fp4, p.record_bytes, sc,
            tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
        dsv41_csa2_mma_1x2_f16<false>(O2, O3, Pcur, V0, V1);
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: sink + inv_sum
  const uint r0 = h_base + uint(sc.y);
  const uint r1 = h_base + uint(sc.y + 8);
  if (p.disable_sink == 0u) {
    const float sk0 = attn_sink[r0] * kLog2e;
    const float sk1 = attn_sink[r1] * kLog2e;
    const float fm0 = (sum_s0 > 0.0f) ? max(max_s0, sk0) : sk0;
    const float fm1 = (sum_s1 > 0.0f) ? max(max_s1, sk1) : sk1;
    const float rs0 = (sum_s0 > 0.0f) ? fast::exp2(max_s0 - fm0) : 0.0f;
    const float rs1 = (sum_s1 > 0.0f) ? fast::exp2(max_s1 - fm1) : 0.0f;
    const float ts0 = sum_s0 * rs0 + fast::exp2(sk0 - fm0);
    const float ts1 = sum_s1 * rs1 + fast::exp2(sk1 - fm1);
    const float inv0 = (ts0 > 0.0f && isfinite(ts0)) ? (rs0 / ts0) : 0.0f;
    const float inv1 = (ts1 > 0.0f && isfinite(ts1)) ? (rs1 / ts1) : 0.0f;
    const F8 iv(inv0, inv0, inv0, inv0, inv1, inv1, inv1, inv1);
    O0 *= iv; O1 *= iv; O2 *= iv; O3 *= iv;
  } else {
    const float inv0 = (sum_s0 > 0.0f && isfinite(sum_s0)) ? (1.0f / sum_s0) : 0.0f;
    const float inv1 = (sum_s1 > 0.0f && isfinite(sum_s1)) ? (1.0f / sum_s1) : 0.0f;
    const F8 iv(inv0, inv0, inv0, inv0, inv1, inv1, inv1, inv1);
    O0 *= iv; O1 *= iv; O2 *= iv; O3 *= iv;
  }

  const bool need_rope = (sg == 7u && p.inverse_rope != 0u && p.rope_dim > 0u);
  if (!need_rope) {
    const ulong base0 = ulong(tok * p.heads + r0) * 512ul + ulong(d_sg + uint(sc.x));
    const ulong base1 = ulong(tok * p.heads + r1) * 512ul + ulong(d_sg + uint(sc.x));
    *reinterpret_cast<device float4 *>(out + base0 + 0ul) = float4(O0[0], O0[1], O0[2], O0[3]);
    *reinterpret_cast<device float4 *>(out + base1 + 0ul) = float4(O0[4], O0[5], O0[6], O0[7]);
    *reinterpret_cast<device float4 *>(out + base0 + 16ul) = float4(O1[0], O1[1], O1[2], O1[3]);
    *reinterpret_cast<device float4 *>(out + base1 + 16ul) = float4(O1[4], O1[5], O1[6], O1[7]);
    *reinterpret_cast<device float4 *>(out + base0 + 32ul) = float4(O2[0], O2[1], O2[2], O2[3]);
    *reinterpret_cast<device float4 *>(out + base1 + 32ul) = float4(O2[4], O2[5], O2[6], O2[7]);
    *reinterpret_cast<device float4 *>(out + base0 + 48ul) = float4(O3[0], O3[1], O3[2], O3[3]);
    *reinterpret_cast<device float4 *>(out + base1 + 48ul) = float4(O3[4], O3[5], O3[6], O3[7]);
  } else {
    const uint y0 = uint(sc.y);
    const uint y1 = y0 + 8u;
    const uint xc = uint(sc.x);
    *reinterpret_cast<threadgroup float4 *>(tg_mem.Tail + y0 * 64u + xc + 0u) = float4(O0[0], O0[1], O0[2], O0[3]);
    *reinterpret_cast<threadgroup float4 *>(tg_mem.Tail + y1 * 64u + xc + 0u) = float4(O0[4], O0[5], O0[6], O0[7]);
    *reinterpret_cast<threadgroup float4 *>(tg_mem.Tail + y0 * 64u + xc + 16u) = float4(O1[0], O1[1], O1[2], O1[3]);
    *reinterpret_cast<threadgroup float4 *>(tg_mem.Tail + y1 * 64u + xc + 16u) = float4(O1[4], O1[5], O1[6], O1[7]);
    *reinterpret_cast<threadgroup float4 *>(tg_mem.Tail + y0 * 64u + xc + 32u) = float4(O2[0], O2[1], O2[2], O2[3]);
    *reinterpret_cast<threadgroup float4 *>(tg_mem.Tail + y1 * 64u + xc + 32u) = float4(O2[4], O2[5], O2[6], O2[7]);
    *reinterpret_cast<threadgroup float4 *>(tg_mem.Tail + y0 * 64u + xc + 48u) = float4(O3[0], O3[1], O3[2], O3[3]);
    *reinterpret_cast<threadgroup float4 *>(tg_mem.Tail + y1 * 64u + xc + 48u) = float4(O3[4], O3[5], O3[6], O3[7]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_r = p.rope_dim >> 1u;
    const uint t_off = 64u - p.rope_dim;
    if (lane < half_r) {
      const float ang = float(pos) * inv_freq[lane];
      const float cs = cos(ang);
      const float sn = -sin(ang);
      const uint c_pair = t_off + lane * 2u;
      for (uint r = 0u; r < 16u; ++r) {
        const float x0 = tg_mem.Tail[r * 64u + c_pair];
        const float x1 = tg_mem.Tail[r * 64u + c_pair + 1u];
        tg_mem.Tail[r * 64u + c_pair] = x0 * cs - x1 * sn;
        tg_mem.Tail[r * 64u + c_pair + 1u] = x1 * cs + x0 * sn;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 16u; ++r) {
      const ulong out_base = ulong(tok * p.heads + h_base + r) * 512ul + 448ul;
      out[out_base + ulong(lane * 2u + 0u)] = tg_mem.Tail[r * 64u + lane * 2u + 0u];
      out[out_base + ulong(lane * 2u + 1u)] = tg_mem.Tail[r * 64u + lane * 2u + 1u];
    }
  }
}

// ============================================================================
// 6. MoE Verify GPU Bucketizer, Engram BF16 Gate, DSpark Tap, Collapse, Argmax
// ============================================================================

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_mivt_verify_bucketize_u32(
    device const int *topk_indices [[buffer(0)]],
    device const float *route_weights [[buffer(1)]],
    device uint *tile_expert [[buffer(2)]],
    device uint *tile_valid_rows [[buffer(3)]],
    device uint *tile_assign [[buffer(4)]],
    device float *sorted_route_weights [[buffer(5)]],
    device uint *assign_to_pos [[buffer(6)]],
    device uint *indirect_gu [[buffer(7)]],
    device uint *indirect_dn [[buffer(8)]],
    constant Dsv41VerifyBucketParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (p.num_experts == 0u || p.num_experts > 512u) {
    return;
  }
  threadgroup atomic_uint tg_hist[512];
  threadgroup uint tg_off8[512];
  threadgroup uint tg_t0[512];

  for (uint e = tid; e < 512u; e += 256u) {
    atomic_store_explicit(&tg_hist[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_assigns = p.rows * p.top_k;
  for (uint a = tid; a < total_assigns; a += 256u) {
    const int eid = topk_indices[a];
    if (eid >= 0 && uint(eid) < p.num_experts) {
      atomic_fetch_add_explicit(&tg_hist[uint(eid)], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint cur_off8 = 0u;
    uint cur_tiles = 0u;
    for (uint e = 0u; e < p.num_experts; ++e) {
      const uint cnt = atomic_load_explicit(&tg_hist[e], memory_order_relaxed);
      tg_off8[e] = cur_off8;
      tg_t0[e] = cur_tiles;
      cur_off8 += (cnt + 7u) & ~7u;
      if (cnt > 0u) {
        cur_tiles += (cnt + p.bm - 1u) / p.bm;
      }
    }
    indirect_gu[0] = p.gu_grid_x;
    indirect_gu[1] = max(cur_tiles, 1u);
    indirect_gu[2] = 1u;
    indirect_dn[0] = p.dn_grid_x;
    indirect_dn[1] = max(cur_tiles, 1u);
    indirect_dn[2] = 1u;
    if (cur_tiles == 0u) {
      tile_expert[0] = 0u;
      tile_valid_rows[0] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < p.num_experts; e += 256u) {
    const uint cnt = atomic_load_explicit(&tg_hist[e], memory_order_relaxed);
    const uint rb = tg_off8[e];
    if (cnt > 0u) {
      const uint t0 = tg_t0[e];
      const uint nt_e = (cnt + p.bm - 1u) / p.bm;
      for (uint k = 0u; k < nt_e; ++k) {
        const uint row0 = rb + k * p.bm;
        tile_expert[t0 + k] = (e & 0xFFFFu) | ((row0 >> 3u) << 16u);
        tile_valid_rows[t0 + k] = min(p.bm, cnt - k * p.bm);
      }
    }
    atomic_store_explicit(&tg_hist[e], rb, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint a = tid; a < total_assigns; a += 256u) {
    const int eid = topk_indices[a];
    if (eid >= 0 && uint(eid) < p.num_experts) {
      const uint pos =
          atomic_fetch_add_explicit(&tg_hist[uint(eid)], 1u, memory_order_relaxed);
      tile_assign[pos] = a / p.top_k;
      sorted_route_weights[pos] = route_weights[a];
      assign_to_pos[a] = pos;
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_mivt_wxa8_bucketize_u32(
    device const int *topk_indices [[buffer(0)]],
    device const float *route_weights [[buffer(1)]],
    device uint *hot_tile_expert [[buffer(2)]],
    device uint *hot_tile_valid_rows [[buffer(3)]],
    device uint *tail_tile_expert [[buffer(4)]],
    device uint *tail_tile_valid_rows [[buffer(5)]],
    device uint *tile_assign [[buffer(6)]],
    device float *sorted_route_weights [[buffer(7)]],
    device uint *assign_to_pos [[buffer(8)]],
    device uint *indirect_meta [[buffer(9)]], // 4x3 indirect args: hot_gu, hot_dn, tail_gu, tail_dn
    constant Dsv41WxA8BucketParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (p.num_experts == 0u || p.num_experts > 512u) {
    return;
  }
  threadgroup atomic_uint tg_hist[512];
  threadgroup uint tg_off8[512];
  threadgroup uint tg_hot_off[512];
  threadgroup uint tg_tail_off[512];

  for (uint e = tid; e < 512u; e += 256u) {
    atomic_store_explicit(&tg_hist[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_assigns = p.rows * p.top_k;
  for (uint a = tid; a < total_assigns; a += 256u) {
    const int eid = topk_indices[a];
    if (eid >= 0 && uint(eid) < p.num_experts) {
      atomic_fetch_add_explicit(&tg_hist[uint(eid)], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint cur_off8 = 0u;
    uint cur_hot = 0u;
    uint cur_tail = 0u;
    for (uint e = 0u; e < p.num_experts; ++e) {
      const uint cnt = atomic_load_explicit(&tg_hist[e], memory_order_relaxed);
      tg_off8[e] = cur_off8;
      tg_hot_off[e] = cur_hot;
      tg_tail_off[e] = cur_tail;
      cur_off8 += (cnt + 7u) & ~7u;
      if (cnt > 0u) {
        if (p.hetero_enabled != 0u && cnt <= p.hot_threshold) {
          cur_tail += (cnt + 15u) >> 4u;
        } else {
          cur_hot += (cnt + 63u) >> 6u;
        }
      }
    }
    indirect_meta[0] = p.gu_grid_x;
    indirect_meta[1] = max(cur_hot, 1u);
    indirect_meta[2] = 1u;
    indirect_meta[3] = p.dn_grid_x;
    indirect_meta[4] = max(cur_hot, 1u);
    indirect_meta[5] = 1u;
    indirect_meta[6] = p.gu_grid_x;
    indirect_meta[7] = max(cur_tail, 1u);
    indirect_meta[8] = 1u;
    indirect_meta[9] = p.dn_grid_x;
    indirect_meta[10] = max(cur_tail, 1u);
    indirect_meta[11] = 1u;
    if (cur_hot == 0u) {
      hot_tile_expert[0] = 0u;
      hot_tile_valid_rows[0] = 0u;
    }
    if (cur_tail == 0u) {
      tail_tile_expert[0] = 0u;
      tail_tile_valid_rows[0] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < p.num_experts; e += 256u) {
    const uint cnt = atomic_load_explicit(&tg_hist[e], memory_order_relaxed);
    const uint rb = tg_off8[e];
    if (cnt > 0u) {
      if (p.hetero_enabled != 0u && cnt <= p.hot_threshold) {
        const uint t0 = tg_tail_off[e];
        const uint nt = (cnt + 15u) >> 4u;
        for (uint k = 0u; k < nt; ++k) {
          const uint row0 = rb + k * 16u;
          tail_tile_expert[t0 + k] = (e & 0xFFFFu) | ((row0 >> 3u) << 16u);
          tail_tile_valid_rows[t0 + k] = min(16u, cnt - k * 16u);
        }
      } else {
        const uint t0 = tg_hot_off[e];
        const uint nt = (cnt + 63u) >> 6u;
        for (uint k = 0u; k < nt; ++k) {
          const uint row0 = rb + k * 64u;
          hot_tile_expert[t0 + k] = (e & 0xFFFFu) | ((row0 >> 3u) << 16u);
          hot_tile_valid_rows[t0 + k] = min(64u, cnt - k * 64u);
        }
      }
    }
    atomic_store_explicit(&tg_hist[e], rb, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint a = tid; a < total_assigns; a += 256u) {
    const int eid = topk_indices[a];
    if (eid >= 0 && uint(eid) < p.num_experts) {
      const uint pos =
          atomic_fetch_add_explicit(&tg_hist[uint(eid)], 1u, memory_order_relaxed);
      tile_assign[pos] = a / p.top_k;
      sorted_route_weights[pos] = route_weights[a];
      assign_to_pos[a] = pos;
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_engram_gate_inject_bf16w_f32(
    device const float *h [[buffer(0)]],
    device const float *kv [[buffer(1)]],
    device const bfloat *q_weight [[buffer(2)]],
    device const bfloat *k_weight [[buffer(3)]],
    device const uchar *token_mask [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Dsv41HcPreRmsParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint stream_row = tg_pos.x;
  const uint total_rows = p.rows * p.hc_mult;
  if (stream_row >= total_rows || p.dim == 0u) {
    return;
  }
  threadgroup float tg_red[3][8];
  const uint tok = stream_row / p.hc_mult;
  const uint c = stream_row % p.hc_mult;
  const uint kv_stride = (p.hc_mult + 1u) * p.dim;
  const ulong kv_off = ulong(tok) * ulong(kv_stride);
  const ulong key_off = kv_off + ulong(c) * ulong(p.dim);
  const ulong val_off = kv_off + ulong(p.hc_mult) * ulong(p.dim);
  const ulong vec_off = ulong(stream_row) * ulong(p.dim);
  const ulong w_off = ulong(c) * ulong(p.dim);

  float sum_h2 = 0.0f;
  float sum_k2 = 0.0f;
  float sum_dot = 0.0f;
  if ((p.dim & 3u) == 0u) {
    const uint dim4 = p.dim >> 2u;
    const device float4 *h4 = reinterpret_cast<const device float4 *>(h + vec_off);
    const device float4 *k4 = reinterpret_cast<const device float4 *>(kv + key_off);
    const device bfloat *qw = q_weight + w_off;
    const device bfloat *kw = k_weight + w_off;
    for (uint d4 = tid; d4 < dim4; d4 += 256u) {
      const ulong d0 = ulong(d4) * 4ul;
      const float4 hv = h4[d4];
      const float4 kv_v = k4[d4];
      const float4 qv = float4(float(qw[d0 + 0ul]), float(qw[d0 + 1ul]),
                               float(qw[d0 + 2ul]), float(qw[d0 + 3ul]));
      const float4 kv_w = float4(float(kw[d0 + 0ul]), float(kw[d0 + 1ul]),
                                 float(kw[d0 + 2ul]), float(kw[d0 + 3ul]));
      const float4 w = qv * kv_w;
      sum_h2 += dot(hv, hv);
      sum_k2 += dot(kv_v, kv_v);
      sum_dot += dot(hv * w, kv_v);
    }
  } else {
    for (uint d = tid; d < p.dim; d += 256u) {
      const float hv = h[vec_off + ulong(d)];
      const float kv_v = kv[key_off + ulong(d)];
      const float w = float(q_weight[w_off + ulong(d)]) * float(k_weight[w_off + ulong(d)]);
      sum_h2 += hv * hv;
      sum_k2 += kv_v * kv_v;
      sum_dot += hv * w * kv_v;
    }
  }
  const float sg_h2 = simd_sum(sum_h2);
  const float sg_k2 = simd_sum(sum_k2);
  const float sg_dot = simd_sum(sum_dot);
  if (lane == 0u) {
    tg_red[0][sg] = sg_h2;
    tg_red[1][sg] = sg_k2;
    tg_red[2][sg] = sg_dot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float th2 = simd_sum((lane < 8u) ? tg_red[0][lane] : 0.0f);
    const float tk2 = simd_sum((lane < 8u) ? tg_red[1][lane] : 0.0f);
    const float tdt = simd_sum((lane < 8u) ? tg_red[2][lane] : 0.0f);
    if (lane == 0u) {
      const float inv_dim = 1.0f / float(p.dim);
      const float rstd = rsqrt(th2 * inv_dim + p.eps) *
                         rsqrt(tk2 * inv_dim + p.eps);
      const float dot_v = tdt * rstd * rsqrt(float(p.dim));
      const float g_in = copysign(sqrt(max(fabs(dot_v), 1.0e-6f)), dot_v);
      float gate = 1.0f / (1.0f + exp(-g_in));
      if (p.write_bf16 != 0u && token_mask[tok] == 0u) {
        gate = 0.0f;
      }
      tg_red[0][0] = gate;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float gate = tg_red[0][0];
  if ((p.dim & 3u) == 0u) {
    const uint dim4 = p.dim >> 2u;
    const device float4 *h4 = reinterpret_cast<const device float4 *>(h + vec_off);
    const device float4 *v4 = reinterpret_cast<const device float4 *>(kv + val_off);
    device float4 *o4 = reinterpret_cast<device float4 *>(out + vec_off);
    for (uint d4 = tid; d4 < dim4; d4 += 256u) {
      o4[d4] = h4[d4] + gate * v4[d4];
    }
  } else {
    for (uint d = tid; d < p.dim; d += 256u) {
      out[vec_off + ulong(d)] = h[vec_off + ulong(d)] + gate * kv[val_off + ulong(d)];
    }
  }
}

kernel void dsv41_dspark_tap_mean_f32(
    device const float *h_stream [[buffer(0)]],
    device float *main_hidden [[buffer(1)]],
    constant Dsv41CollapseRmsParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  // use p.out_rows as n_targets, p.use_row_indices as ti, p.total_rows as rows
  const uint d = gid.x;
  const uint tok = gid.y;
  if (tok >= p.total_rows || d >= p.dim) {
    return;
  }
  const float inv_hc = 1.0f / float(p.hc_mult);
  const ulong src = ulong(tok) * ulong(p.hc_mult) * ulong(p.dim) + ulong(d);
  float sum = 0.0f;
  for (uint c = 0u; c < p.hc_mult; ++c) {
    sum += h_stream[src + ulong(c) * ulong(p.dim)];
  }
  const ulong dst = (ulong(tok) * ulong(p.out_rows) + ulong(p.use_row_indices)) * ulong(p.dim) + ulong(d);
  main_hidden[dst] = sum * inv_hc;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_collapse_rows_rmsnorm_bf16w_f32(
    device const float *h_stream [[buffer(0)]],
    device const float *pre_mix [[buffer(1)]],
    device const bfloat *norm_w [[buffer(2)]],
    device const uint *row_indices [[buffer(3)]],
    device float *out_f32 [[buffer(4)]],
    constant Dsv41CollapseRmsParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint out_r = tg.x;
  if (out_r >= p.out_rows) {
    return;
  }
  const uint tok = (p.use_row_indices != 0u) ? row_indices[out_r] : out_r;
  if (tok >= p.total_rows) {
    return;
  }
  threadgroup float tg_ss[8];
  const ulong h_base = ulong(tok) * ulong(p.hc_mult) * ulong(p.dim);
  const ulong m_base = ulong(tok) * ulong(p.hc_mult);
  const ulong o_base = ulong(out_r) * ulong(p.dim);

  float ss = 0.0f;
  for (uint d = tid; d < p.dim; d += 256u) {
    float acc = 0.0f;
    for (uint c = 0u; c < p.hc_mult; ++c) {
      acc += pre_mix[m_base + ulong(c)] *
             h_stream[h_base + ulong(c) * ulong(p.dim) + ulong(d)];
    }
    out_f32[o_base + ulong(d)] = acc;
    ss += acc * acc;
  }
  const float sg_ss = simd_sum(ss);
  if (lane == 0u) tg_ss[sg] = sg_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot = simd_sum((lane < 8u) ? tg_ss[lane] : 0.0f);
    if (lane == 0u) tg_ss[0] = rsqrt(tot / float(p.dim) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = tg_ss[0];
  for (uint d = tid; d < p.dim; d += 256u) {
    out_f32[o_base + ulong(d)] *= rstd * float(norm_w[d]);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_argmax_f32(
    device const float *logits [[buffer(0)]],
    device int *out_tokens [[buffer(1)]],
    constant Dsv41ArgmaxParams &p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x;
  if (row >= p.rows) {
    return;
  }
  threadgroup float tg_scores[256];
  threadgroup uint tg_ids[256];
  const ulong base = ulong(row) * ulong(p.vocab);
  float my_score = -INFINITY;
  uint my_id = 0u;
  for (uint v = tid; v < p.vocab; v += 256u) {
    const float val = logits[base + ulong(v)];
    if (val > my_score || (val == my_score && v < my_id)) {
      my_score = val;
      my_id = v;
    }
  }
  float best_s = -INFINITY;
  uint best_i = 0u;
  reduce_argmax_256(my_score, my_id, tg_scores, tg_ids, tid, best_s, best_i);
  if (tid == 0u) {
    out_tokens[row] = int(best_i);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_copy_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant Dsv41CopyParams &p [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
  if (id < p.count) {
    dst[id] = src[id];
  }
}

// ============================================================================
// RowExactPortableV1 Reference MIVT Kernels + Markov Head + GPU Verify Helpers
// ============================================================================

inline uint dsv41_row_exact_extract_state16(
    const device uint *tq_words,
    ulong expert_stride_u32,
    uint nt,
    uint kt_groups,
    uint fmt_id,
    uint e_id,
    uint tn,
    uint g,
    uint sub,
    uint rl,
    uint ql) {
  if (fmt_id == 0u) {
    return mivt_extract_row_state16<8u, 16u>(
        tq_words, expert_stride_u32, nt, kt_groups, 4u, e_id, tn, g, sub, rl, ql);
  }
  if (fmt_id == 1u) {
    return mivt_extract_row_state16<10u, 20u>(
        tq_words, expert_stride_u32, nt, kt_groups, 5u, e_id, tn, g, sub, rl, ql);
  }
  return mivt_extract_row_state16<12u, 24u>(
      tq_words, expert_stride_u32, nt, kt_groups, 6u, e_id, tn, g, sub, rl, ql);
}

inline float dsv41_row_exact_unit(uint fmt_id) {
  if (fmt_id == 0u) return MivtFormatTraits<0u>::kUnit;
  if (fmt_id == 1u) return MivtFormatTraits<1u>::kUnit;
  return MivtFormatTraits<2u>::kUnit;
}

// Grid = (inter_blocks = n_dim/64, rows * top_k, 1), TPB = 128 (4 SGs, each owns one 16-row tile).
// TG SRAM = 256 B (tg_mid[64]), 0 B spills.
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivt_row_exact_gate_up_f32(
    const device uint *tq_words_w1 [[buffer(0)]],
    const device half *tq_rscale_w1 [[buffer(1)]],
    const device uchar *tq_osign_w1 [[buffer(2)]],
    const device uint *tq_words_w3 [[buffer(3)]],
    const device half *tq_rscale_w3 [[buffer(4)]],
    const device uchar *tq_osign_w3 [[buffer(5)]],
    const device uchar *tq_isign_w2 [[buffer(6)]],
    const device float *x_rot [[buffer(7)]],
    const device float *xsum_buf [[buffer(8)]],
    const device uint *expert_ids [[buffer(9)]],
    device float *mid_rot [[buffer(10)]],
    device float *mid_block_xsum [[buffer(11)]],
    constant Dsv41MivtRowExactGateUpParams &p [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint tn4 = tg.x;
  const uint slot = tg.y;
  const uint total_slots = p.rows * p.top_k;
  if (tn4 >= p.inter_blocks || slot >= total_slots) {
    return;
  }
  const uint tok = slot / p.top_k;
  const uint tn = tn4 * 4u + sg;
  const uint e_id = expert_ids[slot];
  const float kUnit = dsv41_row_exact_unit(p.fmt13_id);
  const device float *xr = x_rot + ulong(tok) * ulong(p.padded_k);
  const float xsum = xsum_buf[tok];

  threadgroup float tg_mid[64];
  float g_val = 0.0f;
  float u_val = 0.0f;
  if (lane < 16u && tn < p.nt) {
    const uint rl = lane;
    for (uint g = 0u; g < p.kt_groups; ++g) {
      for (uint sub = 0u; sub < 4u; ++sub) {
        const uint k_sub = g * 64u + sub * 16u;
        const float4 x0 = *reinterpret_cast<const device float4 *>(xr + k_sub + 0u);
        const float4 x1 = *reinterpret_cast<const device float4 *>(xr + k_sub + 4u);
        const float4 x2 = *reinterpret_cast<const device float4 *>(xr + k_sub + 8u);
        const float4 x3 = *reinterpret_cast<const device float4 *>(xr + k_sub + 12u);
        for (uint ql = 0u; ql < 4u; ++ql) {
          const float4 xq = (ql == 0u) ? x0 : ((ql == 1u) ? x1 : ((ql == 2u) ? x2 : x3));
          const uint s1 = dsv41_row_exact_extract_state16(
              tq_words_w1, p.expert_stride_u32, p.nt, p.kt_groups, p.fmt13_id,
              e_id, tn, g, sub, rl, ql);
          g_val += dot(mivt_syav_decode_quad_s8_f4(s1, ql), xq);
          const uint s3 = dsv41_row_exact_extract_state16(
              tq_words_w3, p.expert_stride_u32, p.nt, p.kt_groups, p.fmt13_id,
              e_id, tn, g, sub, rl, ql);
          u_val += dot(mivt_syav_decode_quad_s8_f4(s3, ql), xq);
        }
      }
    }
    const uint out_r = tn * 16u + rl;
    const ulong rs_idx = ulong(e_id) * ulong(p.n_dim) + ulong(out_r);
    g_val = float(tq_rscale_w1[rs_idx]) * kUnit * fma(kMivtSyAvDeltaC, xsum, g_val);
    u_val = float(tq_rscale_w3[rs_idx]) * kUnit * fma(kMivtSyAvDeltaC, xsum, u_val);
  }
  if (tn < p.nt) {
    g_val = mivt_fwht16_lane16(g_val, lane & 15u);
    u_val = mivt_fwht16_lane16(u_val, lane & 15u);
    if (lane < 16u) {
      const uint out_r = tn * 16u + lane;
      const ulong os_off = ulong(e_id) * ulong(p.osign_stride_bytes);
      g_val *= mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);
      u_val *= mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);
      const float swi = mivt_dsv41_clamped_swiglu(g_val, u_val, p.swiglu_limit);
      const ulong w2_is_off = (p.w2_isign_stride_bytes == 0u)
                                  ? 0ul
                                  : ulong(e_id) * ulong(p.w2_isign_stride_bytes);
      tg_mid[sg * 16u + lane] = swi * mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, out_r);
    }
  } else if (lane < 16u) {
    tg_mid[sg * 16u + lane] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v0 = tg_mid[lane * 2u + 0u];
    float v1 = tg_mid[lane * 2u + 1u];
    omlx_m5_fwht64_sg32(v0, v1, lane);
    const ulong mid_base =
        ulong(slot) * ulong(p.n_dim) + ulong(tn4 * 64u) + ulong(lane * 2u);
    mid_rot[mid_base + 0ul] = v0;
    mid_rot[mid_base + 1ul] = v1;
    const float blk_sum = simd_sum(v0 + v1);
    if (lane == 0u) {
      mid_block_xsum[ulong(slot) * ulong(p.inter_blocks) + ulong(tn4)] = blk_sum;
    }
  }
}

// Grid = (nt = n_dim/16, rows, 1), TPB = 32 (lanes 0..15 compute exact row-by-row over top_k).
// TG SRAM = 0 B, 0 B spills.
[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_mivt_row_exact_down_f32(
    const device uint *tq_words_w2 [[buffer(0)]],
    const device half *tq_rscale_w2 [[buffer(1)]],
    const device uchar *tq_osign_w2 [[buffer(2)]],
    const device float *mid_rot [[buffer(3)]],
    const device float *mid_xsum [[buffer(4)]],
    const device uint *expert_ids [[buffer(5)]],
    const device float *route_weights [[buffer(6)]],
    const device float *shared_out [[buffer(7)]],
    const device float *residual [[buffer(8)]],
    device float *y_out [[buffer(9)]],
    constant Dsv41MivtRowExactDownParams &p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint tn = tg.x;
  const uint tok = tg.y;
  if (tn >= p.nt || tok >= p.rows) {
    return;
  }
  const float kUnit = dsv41_row_exact_unit(p.fmt2_id);
  const uint rl = lane & 15u;
  const uint out_r = tn * 16u + rl;
  float out_total = 0.0f;

  for (uint k = 0u; k < p.top_k; ++k) {
    const uint slot = tok * p.top_k + k;
    const uint e_id = expert_ids[slot];
    const float rw = route_weights[slot];
    const device float *xr = mid_rot + ulong(slot) * ulong(p.padded_k);
    float acc = 0.0f;
    if (lane < 16u) {
      for (uint g = 0u; g < p.kt_groups; ++g) {
        for (uint sub = 0u; sub < 4u; ++sub) {
          const uint k_sub = g * 64u + sub * 16u;
          const float4 x0 = *reinterpret_cast<const device float4 *>(xr + k_sub + 0u);
          const float4 x1 = *reinterpret_cast<const device float4 *>(xr + k_sub + 4u);
          const float4 x2 = *reinterpret_cast<const device float4 *>(xr + k_sub + 8u);
          const float4 x3 = *reinterpret_cast<const device float4 *>(xr + k_sub + 12u);
          for (uint ql = 0u; ql < 4u; ++ql) {
            const float4 xq = (ql == 0u) ? x0 : ((ql == 1u) ? x1 : ((ql == 2u) ? x2 : x3));
            const uint st = dsv41_row_exact_extract_state16(
                tq_words_w2, p.expert_stride_u32, p.nt, p.kt_groups, p.fmt2_id,
                e_id, tn, g, sub, rl, ql);
            acc += dot(mivt_syav_decode_quad_s8_f4(st, ql), xq);
          }
        }
      }
      float slot_xsum = 0.0f;
      if (p.mid_xsum_blocks > 0u) {
        const ulong xb = ulong(slot) * ulong(p.mid_xsum_blocks);
        for (uint b = 0u; b < p.mid_xsum_blocks; ++b) {
          slot_xsum += mid_xsum[xb + ulong(b)];
        }
      } else {
        slot_xsum = mid_xsum[slot];
      }
      const ulong rs_idx = ulong(e_id) * ulong(p.n_dim) + ulong(out_r);
      acc = float(tq_rscale_w2[rs_idx]) * kUnit * fma(kMivtSyAvDeltaC, slot_xsum, acc);
    }
    acc = mivt_fwht16_lane16(acc, lane & 15u);
    if (lane < 16u) {
      const ulong os_off = ulong(e_id) * ulong(p.osign_stride_bytes);
      acc *= mivt_read_bitmask_sign(tq_osign_w2, os_off, out_r);
      out_total += rw * acc;
    }
  }

  if (lane < 16u) {
    const ulong y_idx = ulong(tok) * ulong(p.n_dim) + ulong(out_r);
    if (p.has_shared != 0u) {
      out_total += shared_out[y_idx];
    }
    if (p.has_residual != 0u) {
      out_total += residual[y_idx];
    }
    y_out[y_idx] = out_total;
  }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void dsv41_markov_step_gather_f32(
    device const uchar *codes [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device const bfloat *biases [[buffer(2)]],
    device const int *seed_tok_buf [[buffer(3)]],
    device const int *draft_toks_buf [[buffer(4)]],
    device float *out_f32 [[buffer(5)]],
    constant Dsv41MarkovGatherParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint col_base = tg.x * 64u;
  const uint col = col_base + tid;
  if (col >= p.rank) {
    return;
  }
  const int tok =
      (p.step_idx == 0u) ? seed_tok_buf[0] : draft_toks_buf[p.step_idx - 1u];
  const uint g = col >> 6u;
  const ulong row_base = ulong(tok) * ulong(p.padded_k);
  const ulong sb_idx = ulong(tok) * ulong(p.padded_k >> 6u) + ulong(g);
  const float qv = float(codes[row_base + ulong(col)]);
  const float sc = float(scales[sb_idx]);
  const float bi = float(biases[sb_idx]);
  out_f32[col] = fma(qv, sc, bi);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_markov_add_argmax_f32(
    device const float *base_logits [[buffer(0)]],
    device const float *markov_logits [[buffer(1)]],
    device bfloat *out_bf16 [[buffer(2)]],
    device int *draft_tokens [[buffer(3)]],
    constant Dsv41MarkovAddArgmaxParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float tg_scores[256];
  threadgroup uint tg_ids[256];
  const ulong base_off = ulong(p.step_idx) * ulong(p.vocab);
  float my_score = -INFINITY;
  uint my_id = 0u;
  for (uint v = tid; v < p.vocab; v += 256u) {
    const float sum_v = base_logits[base_off + ulong(v)] + markov_logits[v];
    if (p.write_bf16 != 0u) {
      out_bf16[v] = bfloat(sum_v);
    }
    if (p.do_argmax != 0u) {
      if (sum_v > my_score || (sum_v == my_score && v < my_id)) {
        my_score = sum_v;
        my_id = v;
      }
    }
  }
  if (p.do_argmax != 0u) {
    float best_s = -INFINITY;
    uint best_i = 0u;
    reduce_argmax_256(my_score, my_id, tg_scores, tg_ids, tid, best_s, best_i);
    if (tid == 0u) {
      draft_tokens[p.step_idx] = int(best_i);
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_verify_win_ring_copy_f32(
    device float *ring_cache [[buffer(0)]],
    device float *backup_buf [[buffer(1)]],
    constant Dsv41VerifyRingCopyParams &p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint idx = p.idx_begin + tg.x;
  if (idx >= p.idx_end) {
    return;
  }
  const uint slot = (p.start_pos + idx) % p.win_size;
  const ulong ring_off = ulong(slot) * ulong(p.hd);
  const ulong bak_off = ulong(idx) * ulong(p.backup_stride);
  for (uint col = tid; col < p.hd; col += 256u) {
    if (p.restore != 0u) {
      ring_cache[ring_off + ulong(col)] = backup_buf[bak_off + ulong(col)];
    } else {
      backup_buf[bak_off + ulong(col)] = ring_cache[ring_off + ulong(col)];
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_verify_comp_reconstruct_f32(
    device float *comp_kv_state [[buffer(0)]],
    device float *comp_sc_state [[buffer(1)]],
    device const float *bak_kv_state [[buffer(2)]],
    device const float *bak_sc_state [[buffer(3)]],
    device const float *ver_kv_buf [[buffer(4)]],
    device const float *ver_sc_buf [[buffer(5)]],
    constant Dsv41VerifyCompReconstructParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (p.ratio <= 1u) {
    return;
  }
  const uint rem = p.new_pos % p.ratio;
  const uint r = tg.x;
  if (r >= rem) {
    return;
  }
  const uint pos = p.new_pos - rem + r;
  const ulong dst_off = ulong(r) * ulong(p.hd);
  if (pos >= p.sp) {
    const ulong src_off = ulong(pos - p.sp) * ulong(p.hd);
    for (uint col = tid; col < p.hd; col += 256u) {
      comp_kv_state[dst_off + ulong(col)] = ver_kv_buf[src_off + ulong(col)];
      comp_sc_state[dst_off + ulong(col)] = ver_sc_buf[src_off + ulong(col)];
    }
  } else {
    for (uint col = tid; col < p.hd; col += 256u) {
      comp_kv_state[dst_off + ulong(col)] = bak_kv_state[dst_off + ulong(col)];
      comp_sc_state[dst_off + ulong(col)] = bak_sc_state[dst_off + ulong(col)];
    }
  }
}

// ============================================================================
// 7. Gate B Step 2: Small-M Multi-Row GEMVs + Split-K HC + Vectorized HC Post
// ============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_hc_mix_proj_splitk_f32(
    device const float *h_stream [[buffer(0)]],
    device const float *hc_fn [[buffer(1)]],
    device float2 *part_out [[buffer(2)]],
    constant Dsv41HcMixProjParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint m = tg.x;
  const uint row = tg.y;
  const uint split = tg.z;
  if (row >= p.rows || m >= p.mix_hc || split >= 4u) {
    return;
  }
  threadgroup float tg_h2[4];
  threadgroup float tg_dot[4];
  const ulong h_base = ulong(row) * ulong(p.hc_dim);
  const ulong w_base = ulong(m) * ulong(p.hc_dim);
  const uint vec4_n = p.hc_dim >> 2u;
  const uint i0 = (vec4_n * split) >> 2u;
  const uint i1 = (vec4_n * (split + 1u)) >> 2u;
  device const float4 *h4 = reinterpret_cast<device const float4 *>(h_stream + h_base);
  device const float4 *w4 = reinterpret_cast<device const float4 *>(hc_fn + w_base);

  float sum_h2 = 0.0f;
  float sum_dot = 0.0f;
  for (uint i = i0 + tid; i < i1; i += 128u) {
    const float4 hv = h4[i];
    const float4 wv = w4[i];
    sum_h2 += dot(hv, hv);
    sum_dot += dot(hv, wv);
  }
  const float sg_h2 = simd_sum(sum_h2);
  const float sg_dt = simd_sum(sum_dot);
  if (lane == 0u) {
    tg_h2[sg] = sg_h2;
    tg_dot[sg] = sg_dt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot_h2 = simd_sum((lane < 4u) ? tg_h2[lane] : 0.0f);
    const float tot_dt = simd_sum((lane < 4u) ? tg_dot[lane] : 0.0f);
    if (lane == 0u) {
      part_out[(ulong(row) * ulong(p.mix_hc) + ulong(m)) * 4ul + ulong(split)] =
          float2(tot_h2, tot_dt);
    }
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_hc_split_sinkhorn_splitk_f32(
    device const float2 *part_in [[buffer(0)]],
    device const float *hc_scale [[buffer(1)]],
    device const float *hc_base [[buffer(2)]],
    device float *pre [[buffer(3)]],
    device float *post [[buffer(4)]],
    device float *comb [[buffer(5)]],
    constant Dsv41HcSplitSinkhornSplitKParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint tok = tg_pos.x;
  if (tok >= p.n || p.hc_mult == 0u || p.hc_mult > 8u) {
    return;
  }
  const uint hc = p.hc_mult;
  threadgroup float tg_mix[64];
  threadgroup float tg_comb[64];

  for (uint m = lane; m < p.mix_hc; m += 32u) {
    const ulong base_m = (ulong(tok) * ulong(p.mix_hc) + ulong(m)) * 4ul;
    const float2 p0 = part_in[base_m + 0ul];
    const float2 p1 = part_in[base_m + 1ul];
    const float2 p2 = part_in[base_m + 2ul];
    const float2 p3 = part_in[base_m + 3ul];
    const float tot_h2 = p0.x + p1.x + p2.x + p3.x;
    const float tot_dt = p0.y + p1.y + p2.y + p3.y;
    const float rstd = rsqrt(tot_h2 / float(p.hc_dim) + p.norm_eps);
    tg_mix[m] = tot_dt * rstd;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (lane < hc) {
    const float vp = tg_mix[lane] * hc_scale[0] + hc_base[lane];
    pre[tok * hc + lane] = (1.0f / (1.0f + exp(-vp))) + p.eps;
    const uint post_off = hc + lane;
    const float vq = tg_mix[post_off] * hc_scale[1] + hc_base[post_off];
    post[tok * hc + lane] = 2.0f / (1.0f + exp(-vq));
  }
  const uint mat_count = hc * hc;
  const float s2 = hc_scale[2];
  if (hc == 4u) {
    float v = (lane < 16u) ? (tg_mix[8u + lane] * s2 + hc_base[8u + lane]) : 0.0f;
    float rmax = v;
    rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
    rmax = max(rmax, simd_shuffle_xor(rmax, ushort(2)));
    v = exp(v - rmax);
    float rsum = v;
    rsum += simd_shuffle_xor(rsum, ushort(1));
    rsum += simd_shuffle_xor(rsum, ushort(2));
    v = v * (1.0f / rsum) + p.eps;
    float csum = v;
    csum += simd_shuffle_xor(csum, ushort(4));
    csum += simd_shuffle_xor(csum, ushort(8));
    v *= 1.0f / (csum + p.eps);
    for (uint it = 1u; it < p.sinkhorn_iters; ++it) {
      float rs = v;
      rs += simd_shuffle_xor(rs, ushort(1));
      rs += simd_shuffle_xor(rs, ushort(2));
      v *= 1.0f / (rs + p.eps);
      float cs = v;
      cs += simd_shuffle_xor(cs, ushort(4));
      cs += simd_shuffle_xor(cs, ushort(8));
      v *= 1.0f / (cs + p.eps);
    }
    if (lane < 16u) {
      comb[tok * 16u + lane] = v;
    }
    return;
  }
  for (uint idx = lane; idx < mat_count; idx += 32u) {
    const uint m_idx = 2u * hc + idx;
    tg_comb[idx] = tg_mix[m_idx] * s2 + hc_base[m_idx];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (lane == 0u) {
    for (uint r = 0u; r < hc; ++r) {
      float rmax = tg_comb[r * hc];
      for (uint c = 1u; c < hc; ++c) rmax = max(rmax, tg_comb[r * hc + c]);
      float rsum = 0.0f;
      for (uint c = 0u; c < hc; ++c) {
        const float v = exp(tg_comb[r * hc + c] - rmax);
        tg_comb[r * hc + c] = v;
        rsum += v;
      }
      const float inv = 1.0f / rsum;
      for (uint c = 0u; c < hc; ++c) tg_comb[r * hc + c] = tg_comb[r * hc + c] * inv + p.eps;
    }
    for (uint c = 0u; c < hc; ++c) {
      float csum = 0.0f;
      for (uint r = 0u; r < hc; ++r) csum += tg_comb[r * hc + c];
      const float inv = 1.0f / (csum + p.eps);
      for (uint r = 0u; r < hc; ++r) tg_comb[r * hc + c] *= inv;
    }
    for (uint it = 1u; it < p.sinkhorn_iters; ++it) {
      for (uint r = 0u; r < hc; ++r) {
        float rsum = 0.0f;
        for (uint c = 0u; c < hc; ++c) rsum += tg_comb[r * hc + c];
        const float inv = 1.0f / (rsum + p.eps);
        for (uint c = 0u; c < hc; ++c) tg_comb[r * hc + c] *= inv;
      }
      for (uint c = 0u; c < hc; ++c) {
        float csum = 0.0f;
        for (uint r = 0u; r < hc; ++r) csum += tg_comb[r * hc + c];
        const float inv = 1.0f / (csum + p.eps);
        for (uint r = 0u; r < hc; ++r) tg_comb[r * hc + c] *= inv;
      }
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const uint comb_base = tok * mat_count;
  for (uint idx = lane; idx < mat_count; idx += 32u) {
    comb[comb_base + idx] = tg_comb[idx];
  }
}

kernel void dsv41_hc_post_vec4_f32(
    device const float *x_sub [[buffer(0)]],
    device const float *residual [[buffer(1)]],
    device const float *post [[buffer(2)]],
    device const float *comb [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Dsv41HcPostVec4Params &p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  const uint d4 = p.d >> 2u;
  const uint total = p.n * p.hc_mult * d4;
  if (gid >= total) {
    return;
  }
  const uint col4 = gid % d4;
  const uint rem = gid / d4;
  const uint c_out = rem % p.hc_mult;
  const uint tok = rem / p.hc_mult;
  const uint hc = p.hc_mult;
  const ulong col_off = ulong(col4) * 4ul;

  const float4 xsub4 = *reinterpret_cast<const device float4 *>(
      x_sub + ulong(tok) * ulong(p.d) + col_off);
  float4 acc4 = post[tok * hc + c_out] * xsub4;
  const ulong r_base = ulong(tok) * ulong(hc) * ulong(p.d) + col_off;
  const ulong comb_base = ulong(tok) * ulong(hc) * ulong(hc) + ulong(c_out);
  for (uint c_in = 0u; c_in < hc; ++c_in) {
    const float4 r4 = *reinterpret_cast<const device float4 *>(
        residual + r_base + ulong(c_in) * ulong(p.d));
    acc4 += comb[comb_base + ulong(c_in) * ulong(hc)] * r4;
  }
  *reinterpret_cast<device float4 *>(out + ulong(gid) * 4ul) = acc4;
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_q8_g64_gemv_smallm_f32(
    device const float *x [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]],
    device const bfloat *biases [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Dsv41Q8SmallMParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)tid;
  const uint row_in_group = tg.x * 4u + sg;
  const uint g_idx = tg.y;
  if (p.rows == 0u || p.rows > 8u || g_idx >= p.o_groups || row_in_group >= p.n_per_group) {
    return;
  }
  const uint w_row = g_idx * p.n_per_group + row_in_group;
  const uint k_groups = p.group_in >> 6u;
  const uint k_row_stride = p.o_groups * p.group_in;
  const ulong x_base = ulong(g_idx) * ulong(p.group_in);
  const ulong w_base = ulong(w_row) * ulong(p.q8_out_k);
  const ulong sb_base = ulong(w_row) * ulong(p.groups_per_row);
  const uint quad = lane >> 2u;
  const uint sub = lane & 3u;
  const ulong c_sub = ulong(sub) * 16ul;
  const bool has_hi = (p.rows > 4u);

  float4 acc_lo = float4(0.0f);
  float4 acc_hi = float4(0.0f);

  for (uint g_base = 0u; g_base < k_groups; g_base += 8u) {
    const uint g = g_base + quad;
    if (g < k_groups) {
      const ulong c0 = ulong(g) * 64ul + c_sub;
      const uint4 cw = *reinterpret_cast<device const uint4 *>(codes + w_base + c0);
      const float sc = float(scales[sb_base + ulong(g)]);
      const float bi = float(biases[sb_base + ulong(g)]);
      const float4 w0 = float4(float(cw.x & 0xFFu), float((cw.x >> 8u) & 0xFFu),
                               float((cw.x >> 16u) & 0xFFu), float(cw.x >> 24u)) * sc;
      const float4 w1 = float4(float(cw.y & 0xFFu), float((cw.y >> 8u) & 0xFFu),
                               float((cw.y >> 16u) & 0xFFu), float(cw.y >> 24u)) * sc;
      const float4 w2 = float4(float(cw.z & 0xFFu), float((cw.z >> 8u) & 0xFFu),
                               float((cw.z >> 16u) & 0xFFu), float(cw.z >> 24u)) * sc;
      const float4 w3 = float4(float(cw.w & 0xFFu), float((cw.w >> 8u) & 0xFFu),
                               float((cw.w >> 16u) & 0xFFu), float(cw.w >> 24u)) * sc;
      const ulong x_col_base = x_base + c0;

      #define DSV41_Q8_SM_ROW(R, ACC_F) \
        if (p.rows > (R)) { \
          device const float4 *xp = reinterpret_cast<device const float4 *>( \
              x + ulong(R) * ulong(k_row_stride) + x_col_base); \
          const float4 xv0 = xp[0]; \
          const float4 xv1 = xp[1]; \
          const float4 xv2 = xp[2]; \
          const float4 xv3 = xp[3]; \
          const float4 xsum4 = xv0 + xv1 + xv2 + xv3; \
          const float l_xsum = xsum4.x + xsum4.y + xsum4.z + xsum4.w; \
          const float l_qdot = dot(xv0, w0) + dot(xv1, w1) + dot(xv2, w2) + dot(xv3, w3); \
          (ACC_F) += l_qdot + bi * l_xsum; \
        }
      DSV41_Q8_SM_ROW(0u, acc_lo.x)
      DSV41_Q8_SM_ROW(1u, acc_lo.y)
      DSV41_Q8_SM_ROW(2u, acc_lo.z)
      DSV41_Q8_SM_ROW(3u, acc_lo.w)
      if (has_hi) {
        DSV41_Q8_SM_ROW(4u, acc_hi.x)
        DSV41_Q8_SM_ROW(5u, acc_hi.y)
        DSV41_Q8_SM_ROW(6u, acc_hi.z)
        DSV41_Q8_SM_ROW(7u, acc_hi.w)
      }
      #undef DSV41_Q8_SM_ROW
    }
  }

  acc_lo += simd_shuffle_xor(acc_lo, 1u);
  acc_lo += simd_shuffle_xor(acc_lo, 2u);
  acc_lo += simd_shuffle_xor(acc_lo, 4u);
  acc_lo += simd_shuffle_xor(acc_lo, 8u);
  acc_lo += simd_shuffle_xor(acc_lo, 16u);
  if (has_hi) {
    acc_hi += simd_shuffle_xor(acc_hi, 1u);
    acc_hi += simd_shuffle_xor(acc_hi, 2u);
    acc_hi += simd_shuffle_xor(acc_hi, 4u);
    acc_hi += simd_shuffle_xor(acc_hi, 8u);
    acc_hi += simd_shuffle_xor(acc_hi, 16u);
  }
  if (lane == 0u) {
    if (p.rows > 0u) y[0ul * ulong(p.y_stride) + ulong(w_row)] = acc_lo.x;
    if (p.rows > 1u) y[1ul * ulong(p.y_stride) + ulong(w_row)] = acc_lo.y;
    if (p.rows > 2u) y[2ul * ulong(p.y_stride) + ulong(w_row)] = acc_lo.z;
    if (p.rows > 3u) y[3ul * ulong(p.y_stride) + ulong(w_row)] = acc_lo.w;
    if (p.rows > 4u) y[4ul * ulong(p.y_stride) + ulong(w_row)] = acc_hi.x;
    if (p.rows > 5u) y[5ul * ulong(p.y_stride) + ulong(w_row)] = acc_hi.y;
    if (p.rows > 6u) y[6ul * ulong(p.y_stride) + ulong(w_row)] = acc_hi.z;
    if (p.rows > 7u) y[7ul * ulong(p.y_stride) + ulong(w_row)] = acc_hi.w;
  }
}
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_gemv_smallm_f32(
    device const float *x_rot [[buffer(0)]],
    device const uchar *nax_codes [[buffer(1)]],
    device const uint *nax_ms [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Dsv41Mivfp4SmallMParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x * 4u + sg;
  if (p.rows == 0u || p.rows > 8u || row >= p.n) {
    return;
  }
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row / p.bn;
  const uint rn = row % p.bn;
  const uint quad = lane >> 3u;
  const uint sub8 = lane & 7u;
  const uint c0_a = dsv41_pi64((sub8 * 4u + 0u) * 2u);
  const uint c0_b = dsv41_pi64((sub8 * 4u + 1u) * 2u);
  const uint c0_c = dsv41_pi64((sub8 * 4u + 2u) * 2u);
  const uint c0_d = dsv41_pi64((sub8 * 4u + 3u) * 2u);
  const uint sub_lo = (sub8 & 1u) * 2u;
  const uint sub_hi = sub_lo + 1u;
  const bool has_hi = (p.rows > 4u);

  float4 acc_lo = float4(0.0f);
  float4 acc_hi = float4(0.0f);

  for (uint g_base = 0u; g_base < groups; g_base += 4u) {
    const uint g = g_base + quad;
    if (g < groups) {
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
      const ulong c_off = tile_idx * (ulong(p.bn) * 32ul) + ulong(rn) * 32ul + ulong(sub8 * 4u);
      const uint c4 = *reinterpret_cast<device const uint *>(nax_codes + c_off);
      const uint ms_u = nax_ms[ulong(g) * ulong(p.padded_n) + ulong(row)];
      const float sc = omlx_m5_mivfp4_super_scale_f32(ms_u);
      const float u0 = sc * float((ms_u >> (16u + sub_lo * 4u)) & 0x0Fu);
      const float u1 = sc * float((ms_u >> (16u + sub_hi * 4u)) & 0x0Fu);
      const uint b0 = c4 & 0xFFu;
      const uint b1 = (c4 >> 8u) & 0xFFu;
      const uint b2 = (c4 >> 16u) & 0xFFu;
      const uint b3 = c4 >> 24u;
      const float2 wa = u0 * float2(float(dsv41_mivfp4_gauss_unit(b0 & 0x0Fu)),
                                    float(dsv41_mivfp4_gauss_unit(b0 >> 4u)));
      const float2 wb = u0 * float2(float(dsv41_mivfp4_gauss_unit(b1 & 0x0Fu)),
                                    float(dsv41_mivfp4_gauss_unit(b1 >> 4u)));
      const float2 wc = u1 * float2(float(dsv41_mivfp4_gauss_unit(b2 & 0x0Fu)),
                                    float(dsv41_mivfp4_gauss_unit(b2 >> 4u)));
      const float2 wd = u1 * float2(float(dsv41_mivfp4_gauss_unit(b3 & 0x0Fu)),
                                    float(dsv41_mivfp4_gauss_unit(b3 >> 4u)));
      const uint k_g = g * 64u;
      const uint ka = k_g + c0_a;
      const uint kb = k_g + c0_b;
      const uint kc = k_g + c0_c;
      const uint kd = k_g + c0_d;

      if (k_g + 64u <= p.k) {
        #define DSV41_MIVFP4_SM_ROW_FAST(R, ACC_F) \
          if (p.rows > (R)) { \
            device const float *xr = x_rot + ulong(R) * ulong(p.padded_k); \
            const float2 xa = *reinterpret_cast<device const float2 *>(xr + ka); \
            const float2 xb = *reinterpret_cast<device const float2 *>(xr + kb); \
            const float2 xc = *reinterpret_cast<device const float2 *>(xr + kc); \
            const float2 xd = *reinterpret_cast<device const float2 *>(xr + kd); \
            (ACC_F) += dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd); \
          }
        DSV41_MIVFP4_SM_ROW_FAST(0u, acc_lo.x)
        DSV41_MIVFP4_SM_ROW_FAST(1u, acc_lo.y)
        DSV41_MIVFP4_SM_ROW_FAST(2u, acc_lo.z)
        DSV41_MIVFP4_SM_ROW_FAST(3u, acc_lo.w)
        if (has_hi) {
          DSV41_MIVFP4_SM_ROW_FAST(4u, acc_hi.x)
          DSV41_MIVFP4_SM_ROW_FAST(5u, acc_hi.y)
          DSV41_MIVFP4_SM_ROW_FAST(6u, acc_hi.z)
          DSV41_MIVFP4_SM_ROW_FAST(7u, acc_hi.w)
        }
        #undef DSV41_MIVFP4_SM_ROW_FAST
      } else {
        #define DSV41_MIVFP4_LOAD2_SAFE(XR, KX) \
          (((KX) + 1u < p.k) ? *reinterpret_cast<device const float2 *>((XR) + (KX)) \
                             : float2(((KX) < p.k) ? (XR)[(KX)] : 0.0f, 0.0f))
        #define DSV41_MIVFP4_SM_ROW_SAFE(R, ACC_F) \
          if (p.rows > (R)) { \
            device const float *xr = x_rot + ulong(R) * ulong(p.padded_k); \
            const float2 xa = DSV41_MIVFP4_LOAD2_SAFE(xr, ka); \
            const float2 xb = DSV41_MIVFP4_LOAD2_SAFE(xr, kb); \
            const float2 xc = DSV41_MIVFP4_LOAD2_SAFE(xr, kc); \
            const float2 xd = DSV41_MIVFP4_LOAD2_SAFE(xr, kd); \
            (ACC_F) += dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd); \
          }
        DSV41_MIVFP4_SM_ROW_SAFE(0u, acc_lo.x)
        DSV41_MIVFP4_SM_ROW_SAFE(1u, acc_lo.y)
        DSV41_MIVFP4_SM_ROW_SAFE(2u, acc_lo.z)
        DSV41_MIVFP4_SM_ROW_SAFE(3u, acc_lo.w)
        if (has_hi) {
          DSV41_MIVFP4_SM_ROW_SAFE(4u, acc_hi.x)
          DSV41_MIVFP4_SM_ROW_SAFE(5u, acc_hi.y)
          DSV41_MIVFP4_SM_ROW_SAFE(6u, acc_hi.z)
          DSV41_MIVFP4_SM_ROW_SAFE(7u, acc_hi.w)
        }
        #undef DSV41_MIVFP4_SM_ROW_SAFE
        #undef DSV41_MIVFP4_LOAD2_SAFE
      }
    }
  }

  acc_lo += simd_shuffle_xor(acc_lo, 1u);
  acc_lo += simd_shuffle_xor(acc_lo, 2u);
  acc_lo += simd_shuffle_xor(acc_lo, 4u);
  acc_lo += simd_shuffle_xor(acc_lo, 8u);
  acc_lo += simd_shuffle_xor(acc_lo, 16u);
  if (has_hi) {
    acc_hi += simd_shuffle_xor(acc_hi, 1u);
    acc_hi += simd_shuffle_xor(acc_hi, 2u);
    acc_hi += simd_shuffle_xor(acc_hi, 4u);
    acc_hi += simd_shuffle_xor(acc_hi, 8u);
    acc_hi += simd_shuffle_xor(acc_hi, 16u);
  }
  if (lane == 0u) {
    if (p.rows > 0u) y[0ul * ulong(p.n) + ulong(row)] = acc_lo.x;
    if (p.rows > 1u) y[1ul * ulong(p.n) + ulong(row)] = acc_lo.y;
    if (p.rows > 2u) y[2ul * ulong(p.n) + ulong(row)] = acc_lo.z;
    if (p.rows > 3u) y[3ul * ulong(p.n) + ulong(row)] = acc_lo.w;
    if (p.rows > 4u) y[4ul * ulong(p.n) + ulong(row)] = acc_hi.x;
    if (p.rows > 5u) y[5ul * ulong(p.n) + ulong(row)] = acc_hi.y;
    if (p.rows > 6u) y[6ul * ulong(p.n) + ulong(row)] = acc_hi.z;
    if (p.rows > 7u) y[7ul * ulong(p.n) + ulong(row)] = acc_hi.w;
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_gate_up_swiglu_smallm_f32(
    device const float *x_rot [[buffer(0)]],
    device const uchar *w1_codes [[buffer(1)]],
    device const uint *w1_ms [[buffer(2)]],
    device const uchar *w3_codes [[buffer(3)]],
    device const uint *w3_ms [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant Dsv41Mivfp4SwigluSmallMParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x * 4u + sg;
  if (p.rows == 0u || p.rows > 8u || row >= p.n) {
    return;
  }
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row / p.bn;
  const uint rn = row % p.bn;
  const uint quad = lane >> 3u;
  const uint sub8 = lane & 7u;
  const uint c0_a = dsv41_pi64((sub8 * 4u + 0u) * 2u);
  const uint c0_b = dsv41_pi64((sub8 * 4u + 1u) * 2u);
  const uint c0_c = dsv41_pi64((sub8 * 4u + 2u) * 2u);
  const uint c0_d = dsv41_pi64((sub8 * 4u + 3u) * 2u);
  const uint sub_lo = (sub8 & 1u) * 2u;
  const uint sub_hi = sub_lo + 1u;
  const bool has_hi = (p.rows > 4u);

  float4 g_lo = float4(0.0f), g_hi = float4(0.0f);
  float4 u_lo = float4(0.0f), u_hi = float4(0.0f);

  for (uint g_base = 0u; g_base < groups; g_base += 4u) {
    const uint g = g_base + quad;
    if (g < groups) {
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
      const ulong c_off = tile_idx * (ulong(p.bn) * 32ul) + ulong(rn) * 32ul + ulong(sub8 * 4u);
      const ulong ms_off = ulong(g) * ulong(p.padded_n) + ulong(row);
      const uint c4_1 = *reinterpret_cast<device const uint *>(w1_codes + c_off);
      const uint ms1 = w1_ms[ms_off];
      const uint c4_3 = *reinterpret_cast<device const uint *>(w3_codes + c_off);
      const uint ms3 = w3_ms[ms_off];

      const float sc1 = omlx_m5_mivfp4_super_scale_f32(ms1);
      const float u1_lo = sc1 * float((ms1 >> (16u + sub_lo * 4u)) & 0x0Fu);
      const float u1_hi = sc1 * float((ms1 >> (16u + sub_hi * 4u)) & 0x0Fu);
      const uint b1_0 = c4_1 & 0xFFu;
      const uint b1_1 = (c4_1 >> 8u) & 0xFFu;
      const uint b1_2 = (c4_1 >> 16u) & 0xFFu;
      const uint b1_3 = c4_1 >> 24u;
      const float2 wa1 = u1_lo * float2(float(dsv41_mivfp4_gauss_unit(b1_0 & 0x0Fu)),
                                        float(dsv41_mivfp4_gauss_unit(b1_0 >> 4u)));
      const float2 wb1 = u1_lo * float2(float(dsv41_mivfp4_gauss_unit(b1_1 & 0x0Fu)),
                                        float(dsv41_mivfp4_gauss_unit(b1_1 >> 4u)));
      const float2 wc1 = u1_hi * float2(float(dsv41_mivfp4_gauss_unit(b1_2 & 0x0Fu)),
                                        float(dsv41_mivfp4_gauss_unit(b1_2 >> 4u)));
      const float2 wd1 = u1_hi * float2(float(dsv41_mivfp4_gauss_unit(b1_3 & 0x0Fu)),
                                        float(dsv41_mivfp4_gauss_unit(b1_3 >> 4u)));

      const float sc3 = omlx_m5_mivfp4_super_scale_f32(ms3);
      const float u3_lo = sc3 * float((ms3 >> (16u + sub_lo * 4u)) & 0x0Fu);
      const float u3_hi = sc3 * float((ms3 >> (16u + sub_hi * 4u)) & 0x0Fu);
      const uint b3_0 = c4_3 & 0xFFu;
      const uint b3_1 = (c4_3 >> 8u) & 0xFFu;
      const uint b3_2 = (c4_3 >> 16u) & 0xFFu;
      const uint b3_3 = c4_3 >> 24u;
      const float2 wa3 = u3_lo * float2(float(dsv41_mivfp4_gauss_unit(b3_0 & 0x0Fu)),
                                        float(dsv41_mivfp4_gauss_unit(b3_0 >> 4u)));
      const float2 wb3 = u3_lo * float2(float(dsv41_mivfp4_gauss_unit(b3_1 & 0x0Fu)),
                                        float(dsv41_mivfp4_gauss_unit(b3_1 >> 4u)));
      const float2 wc3 = u3_hi * float2(float(dsv41_mivfp4_gauss_unit(b3_2 & 0x0Fu)),
                                        float(dsv41_mivfp4_gauss_unit(b3_2 >> 4u)));
      const float2 wd3 = u3_hi * float2(float(dsv41_mivfp4_gauss_unit(b3_3 & 0x0Fu)),
                                        float(dsv41_mivfp4_gauss_unit(b3_3 >> 4u)));

      const uint k_g = g * 64u;
      const uint ka = k_g + c0_a;
      const uint kb = k_g + c0_b;
      const uint kc = k_g + c0_c;
      const uint kd = k_g + c0_d;

      if (k_g + 64u <= p.k) {
        #define DSV41_SWI_SM_ROW_FAST(R, G_F, U_F) \
          if (p.rows > (R)) { \
            device const float *xr = x_rot + ulong(R) * ulong(p.padded_k); \
            const float2 xa = *reinterpret_cast<device const float2 *>(xr + ka); \
            const float2 xb = *reinterpret_cast<device const float2 *>(xr + kb); \
            const float2 xc = *reinterpret_cast<device const float2 *>(xr + kc); \
            const float2 xd = *reinterpret_cast<device const float2 *>(xr + kd); \
            (G_F) += dot(wa1, xa) + dot(wb1, xb) + dot(wc1, xc) + dot(wd1, xd); \
            (U_F) += dot(wa3, xa) + dot(wb3, xb) + dot(wc3, xc) + dot(wd3, xd); \
          }
        DSV41_SWI_SM_ROW_FAST(0u, g_lo.x, u_lo.x)
        DSV41_SWI_SM_ROW_FAST(1u, g_lo.y, u_lo.y)
        DSV41_SWI_SM_ROW_FAST(2u, g_lo.z, u_lo.z)
        DSV41_SWI_SM_ROW_FAST(3u, g_lo.w, u_lo.w)
        if (has_hi) {
          DSV41_SWI_SM_ROW_FAST(4u, g_hi.x, u_hi.x)
          DSV41_SWI_SM_ROW_FAST(5u, g_hi.y, u_hi.y)
          DSV41_SWI_SM_ROW_FAST(6u, g_hi.z, u_hi.z)
          DSV41_SWI_SM_ROW_FAST(7u, g_hi.w, u_hi.w)
        }
        #undef DSV41_SWI_SM_ROW_FAST
      } else {
        #define DSV41_SWI_LOAD2_SAFE(XR, KX) \
          (((KX) + 1u < p.k) ? *reinterpret_cast<device const float2 *>((XR) + (KX)) \
                             : float2(((KX) < p.k) ? (XR)[(KX)] : 0.0f, 0.0f))
        #define DSV41_SWI_SM_ROW_SAFE(R, G_F, U_F) \
          if (p.rows > (R)) { \
            device const float *xr = x_rot + ulong(R) * ulong(p.padded_k); \
            const float2 xa = DSV41_SWI_LOAD2_SAFE(xr, ka); \
            const float2 xb = DSV41_SWI_LOAD2_SAFE(xr, kb); \
            const float2 xc = DSV41_SWI_LOAD2_SAFE(xr, kc); \
            const float2 xd = DSV41_SWI_LOAD2_SAFE(xr, kd); \
            (G_F) += dot(wa1, xa) + dot(wb1, xb) + dot(wc1, xc) + dot(wd1, xd); \
            (U_F) += dot(wa3, xa) + dot(wb3, xb) + dot(wc3, xc) + dot(wd3, xd); \
          }
        DSV41_SWI_SM_ROW_SAFE(0u, g_lo.x, u_lo.x)
        DSV41_SWI_SM_ROW_SAFE(1u, g_lo.y, u_lo.y)
        DSV41_SWI_SM_ROW_SAFE(2u, g_lo.z, u_lo.z)
        DSV41_SWI_SM_ROW_SAFE(3u, g_lo.w, u_lo.w)
        if (has_hi) {
          DSV41_SWI_SM_ROW_SAFE(4u, g_hi.x, u_hi.x)
          DSV41_SWI_SM_ROW_SAFE(5u, g_hi.y, u_hi.y)
          DSV41_SWI_SM_ROW_SAFE(6u, g_hi.z, u_hi.z)
          DSV41_SWI_SM_ROW_SAFE(7u, g_hi.w, u_hi.w)
        }
        #undef DSV41_SWI_SM_ROW_SAFE
        #undef DSV41_SWI_LOAD2_SAFE
      }
    }
  }

  g_lo += simd_shuffle_xor(g_lo, 1u);  g_lo += simd_shuffle_xor(g_lo, 2u);
  g_lo += simd_shuffle_xor(g_lo, 4u);  g_lo += simd_shuffle_xor(g_lo, 8u);  g_lo += simd_shuffle_xor(g_lo, 16u);
  u_lo += simd_shuffle_xor(u_lo, 1u);  u_lo += simd_shuffle_xor(u_lo, 2u);
  u_lo += simd_shuffle_xor(u_lo, 4u);  u_lo += simd_shuffle_xor(u_lo, 8u);  u_lo += simd_shuffle_xor(u_lo, 16u);
  if (has_hi) {
    g_hi += simd_shuffle_xor(g_hi, 1u);  g_hi += simd_shuffle_xor(g_hi, 2u);
    g_hi += simd_shuffle_xor(g_hi, 4u);  g_hi += simd_shuffle_xor(g_hi, 8u);  g_hi += simd_shuffle_xor(g_hi, 16u);
    u_hi += simd_shuffle_xor(u_hi, 1u);  u_hi += simd_shuffle_xor(u_hi, 2u);
    u_hi += simd_shuffle_xor(u_hi, 4u);  u_hi += simd_shuffle_xor(u_hi, 8u);  u_hi += simd_shuffle_xor(u_hi, 16u);
  }
  if (lane == 0u) {
    if (p.rows > 0u) y[0ul * ulong(p.n) + ulong(row)] = mivt_dsv41_clamped_swiglu(g_lo.x, u_lo.x, p.swiglu_limit);
    if (p.rows > 1u) y[1ul * ulong(p.n) + ulong(row)] = mivt_dsv41_clamped_swiglu(g_lo.y, u_lo.y, p.swiglu_limit);
    if (p.rows > 2u) y[2ul * ulong(p.n) + ulong(row)] = mivt_dsv41_clamped_swiglu(g_lo.z, u_lo.z, p.swiglu_limit);
    if (p.rows > 3u) y[3ul * ulong(p.n) + ulong(row)] = mivt_dsv41_clamped_swiglu(g_lo.w, u_lo.w, p.swiglu_limit);
    if (p.rows > 4u) y[4ul * ulong(p.n) + ulong(row)] = mivt_dsv41_clamped_swiglu(g_hi.x, u_hi.x, p.swiglu_limit);
    if (p.rows > 5u) y[5ul * ulong(p.n) + ulong(row)] = mivt_dsv41_clamped_swiglu(g_hi.y, u_hi.y, p.swiglu_limit);
    if (p.rows > 6u) y[6ul * ulong(p.n) + ulong(row)] = mivt_dsv41_clamped_swiglu(g_hi.z, u_hi.z, p.swiglu_limit);
    if (p.rows > 7u) y[7ul * ulong(p.n) + ulong(row)] = mivt_dsv41_clamped_swiglu(g_hi.w, u_hi.w, p.swiglu_limit);
  }
}

// ============================================================================
// 8. Stage S2: SmallM HC + Fused Post-Collapse-RMSNorm + Coalesced 16-row GEMVs
// ============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_hc_mix_proj_splitk_smallm_f32(
    device const float *h_stream [[buffer(0)]],
    device const float *hc_fn [[buffer(1)]],
    device float2 *part_out [[buffer(2)]],
    constant Dsv41HcMixProjParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint m = tg.x;
  const uint split = tg.z;
  if (p.rows == 0u || p.rows > 8u || m >= p.mix_hc || split >= 4u) {
    return;
  }
  threadgroup float tg_h2[4][8];
  threadgroup float tg_dot[4][8];
  const uint vec4_n = p.hc_dim >> 2u;
  const uint i0 = (vec4_n * split) >> 2u;
  const uint i1 = (vec4_n * (split + 1u)) >> 2u;
  device const float4 *w4 =
      reinterpret_cast<device const float4 *>(hc_fn + ulong(m) * ulong(p.hc_dim));

  float sum_h2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float sum_dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint i = i0 + tid; i < i1; i += 128u) {
    const float4 wv = w4[i];
    for (uint r = 0u; r < p.rows; ++r) {
      const float4 hv = *reinterpret_cast<device const float4 *>(
          h_stream + ulong(r) * ulong(p.hc_dim) + ulong(i) * 4ul);
      sum_h2[r] += dot(hv, hv);
      sum_dot[r] += dot(hv, wv);
    }
  }
  for (uint r = 0u; r < p.rows; ++r) {
    const float sg_h2 = simd_sum(sum_h2[r]);
    const float sg_dt = simd_sum(sum_dot[r]);
    if (lane == 0u) {
      tg_h2[sg][r] = sg_h2;
      tg_dot[sg][r] = sg_dt;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    for (uint r = 0u; r < p.rows; ++r) {
      const float tot_h2 = simd_sum((lane < 4u) ? tg_h2[lane][r] : 0.0f);
      const float tot_dt = simd_sum((lane < 4u) ? tg_dot[lane][r] : 0.0f);
      if (lane == 0u) {
        part_out[(ulong(r) * ulong(p.mix_hc) + ulong(m)) * 4ul + ulong(split)] =
            float2(tot_h2, tot_dt);
      }
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_hc_post_collapse_rmsnorm_f32(
    device const float *x_sub [[buffer(0)]],
    device const float *x_sub_add [[buffer(1)]],
    device const float *residual [[buffer(2)]],
    device const float *post [[buffer(3)]],
    device const float *comb [[buffer(4)]],
    device const float *pre_mix [[buffer(5)]],
    device const bfloat *norm_w [[buffer(6)]],
    device float *h_out [[buffer(7)]],
    device float *x_norm_out [[buffer(8)]],
    constant Dsv41HcPostCollapseParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x;
  if (row >= p.rows || p.hc_mult == 0u || p.hc_mult > 8u ||
      (p.dim & 3u) != 0u || p.dim > 5120u) {
    return;
  }
  threadgroup float tg_post[8];
  threadgroup float tg_pre[8];
  threadgroup float tg_comb[64];
  threadgroup float tg_ss[8];

  const uint hc = p.hc_mult;
  const uint mat = hc * hc;
  if (tid < hc) {
    tg_post[tid] = post[ulong(row) * ulong(hc) + ulong(tid)];
    tg_pre[tid] = pre_mix[ulong(row) * ulong(hc) + ulong(tid)];
  }
  if (tid < mat) {
    tg_comb[tid] = comb[ulong(row) * ulong(mat) + ulong(tid)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint dim4 = p.dim >> 2u;
  const ulong x_base = ulong(row) * ulong(p.dim);
  const ulong h_base = ulong(row) * ulong(hc) * ulong(p.dim);
  const device float4 *xs4 = reinterpret_cast<const device float4 *>(x_sub + x_base);
  const device float4 *xa4 = reinterpret_cast<const device float4 *>(x_sub_add + x_base);
  device float4 *xn4 = reinterpret_cast<device float4 *>(x_norm_out + x_base);

  float4 acc_reg[5];
  float ss = 0.0f;
  if (hc == 4u) {
    const float p0 = tg_post[0], p1 = tg_post[1], p2 = tg_post[2], p3 = tg_post[3];
    const float q0 = tg_pre[0], q1 = tg_pre[1], q2 = tg_pre[2], q3 = tg_pre[3];
    #pragma clang loop unroll(full)
    for (uint step = 0u; step < 5u; ++step) {
      const uint d4 = tid + step * 256u;
      if (d4 < dim4) {
        const ulong d_off = ulong(d4) * 4ul;
        float4 xv = xs4[d4];
        if (p.has_x_sub_add != 0u) {
          xv += xa4[d4];
        }
        const float4 r0 = *reinterpret_cast<const device float4 *>(residual + h_base + 0ul * ulong(p.dim) + d_off);
        const float4 r1 = *reinterpret_cast<const device float4 *>(residual + h_base + 1ul * ulong(p.dim) + d_off);
        const float4 r2 = *reinterpret_cast<const device float4 *>(residual + h_base + 2ul * ulong(p.dim) + d_off);
        const float4 r3 = *reinterpret_cast<const device float4 *>(residual + h_base + 3ul * ulong(p.dim) + d_off);
        const float4 h0 = p0 * xv + tg_comb[0] * r0 + tg_comb[4] * r1 + tg_comb[8]  * r2 + tg_comb[12] * r3;
        const float4 h1 = p1 * xv + tg_comb[1] * r0 + tg_comb[5] * r1 + tg_comb[9]  * r2 + tg_comb[13] * r3;
        const float4 h2 = p2 * xv + tg_comb[2] * r0 + tg_comb[6] * r1 + tg_comb[10] * r2 + tg_comb[14] * r3;
        const float4 h3 = p3 * xv + tg_comb[3] * r0 + tg_comb[7] * r1 + tg_comb[11] * r2 + tg_comb[15] * r3;
        *reinterpret_cast<device float4 *>(h_out + h_base + 0ul * ulong(p.dim) + d_off) = h0;
        *reinterpret_cast<device float4 *>(h_out + h_base + 1ul * ulong(p.dim) + d_off) = h1;
        *reinterpret_cast<device float4 *>(h_out + h_base + 2ul * ulong(p.dim) + d_off) = h2;
        *reinterpret_cast<device float4 *>(h_out + h_base + 3ul * ulong(p.dim) + d_off) = h3;
        const float4 col4 = q0 * h0 + q1 * h1 + q2 * h2 + q3 * h3;
        acc_reg[step] = col4;
        ss += dot(col4, col4);
      } else {
        acc_reg[step] = float4(0.0f);
      }
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint step = 0u; step < 5u; ++step) {
      const uint d4 = tid + step * 256u;
      if (d4 < dim4) {
        const ulong d_off = ulong(d4) * 4ul;
        float4 xv = xs4[d4];
        if (p.has_x_sub_add != 0u) {
          xv += xa4[d4];
        }
        float4 col4 = float4(0.0f);
        for (uint c_out = 0u; c_out < hc; ++c_out) {
          float4 hv = tg_post[c_out] * xv;
          for (uint c_in = 0u; c_in < hc; ++c_in) {
            const float4 rv = *reinterpret_cast<const device float4 *>(
                residual + h_base + ulong(c_in) * ulong(p.dim) + d_off);
            hv += tg_comb[c_in * hc + c_out] * rv;
          }
          *reinterpret_cast<device float4 *>(
              h_out + h_base + ulong(c_out) * ulong(p.dim) + d_off) = hv;
          col4 += tg_pre[c_out] * hv;
        }
        acc_reg[step] = col4;
        ss += dot(col4, col4);
      } else {
        acc_reg[step] = float4(0.0f);
      }
    }
  }

  const float sg_ss = simd_sum(ss);
  if (lane == 0u) {
    tg_ss[sg] = sg_ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot = simd_sum((lane < 8u) ? tg_ss[lane] : 0.0f);
    if (lane == 0u) {
      tg_ss[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = tg_ss[0];
  #pragma clang loop unroll(full)
  for (uint step = 0u; step < 5u; ++step) {
    const uint d4 = tid + step * 256u;
    if (d4 < dim4) {
      const ulong d_off = ulong(d4) * 4ul;
      const float4 w4 = float4(float(norm_w[d_off + 0ul]), float(norm_w[d_off + 1ul]),
                               float(norm_w[d_off + 2ul]), float(norm_w[d_off + 3ul]));
      xn4[d4] = acc_reg[step] * rstd * w4;
    }
  }
}

inline float dsv41_mivfp4_dot_u4_tg(
    uint4 cw,
    float u0, float u1, float u2, float u3,
    threadgroup const float *tx) {
  float acc = 0.0f;
  #define DSV41_MIVFP4_WORD(CW, ULO, UHI, BASE) { \
    const uint b0 = (CW) & 0xFFu; \
    const uint b1 = ((CW) >> 8u) & 0xFFu; \
    const uint b2 = ((CW) >> 16u) & 0xFFu; \
    const uint b3 = (CW) >> 24u; \
    const float4 w0 = float4(kDsv41GaussF32[b0 & 0x0Fu], kDsv41GaussF32[b0 >> 4u], \
                             kDsv41GaussF32[b1 & 0x0Fu], kDsv41GaussF32[b1 >> 4u]); \
    const float4 w1 = float4(kDsv41GaussF32[b2 & 0x0Fu], kDsv41GaussF32[b2 >> 4u], \
                             kDsv41GaussF32[b3 & 0x0Fu], kDsv41GaussF32[b3 >> 4u]); \
    const float4 x0 = *reinterpret_cast<threadgroup const float4 *>(tx + (BASE)); \
    const float4 x1 = *reinterpret_cast<threadgroup const float4 *>(tx + (BASE) + 4u); \
    acc = fma(ULO, dot(w0, x0), fma(UHI, dot(w1, x1), acc)); \
  }
  DSV41_MIVFP4_WORD(cw.x, u0, u1, 0u)
  DSV41_MIVFP4_WORD(cw.y, u2, u3, 8u)
  DSV41_MIVFP4_WORD(cw.z, u0, u1, 16u)
  DSV41_MIVFP4_WORD(cw.w, u2, u3, 24u)
  #undef DSV41_MIVFP4_WORD
  return acc;
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_gemv_coal16_f32(
    device const float *x_rot [[buffer(0)]],
    device const uchar *nax_codes [[buffer(1)]],
    device const uint *nax_ms [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Dsv41Mivfp4GemvParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = tg.x * 16u;
  if (row0 >= p.n) {
    return;
  }
  threadgroup union {
    alignas(16) float tg_x[4][64];
    float tg_red[4][16];
  } tg_mem;

  const uint rn16 = lane >> 1u;
  const uint half16 = lane & 1u;
  const uint row = row0 + rn16;
  const bool row_ok = (row < p.n);
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row0 / p.bn;
  const uint rn_in_tile = (row0 % p.bn) + rn16;
  const uint pi_k = dsv41_pi64(lane * 2u);

  float partial = 0.0f;
  for (uint g = sg; g < groups; g += 4u) {
    const uint col0 = g * 64u + pi_k;
    const float2 xv = (col0 + 1u < p.k)
        ? *reinterpret_cast<device const float2 *>(x_rot + col0)
        : float2((col0 < p.k) ? x_rot[col0] : 0.0f, 0.0f);
    *reinterpret_cast<threadgroup float2 *>(tg_mem.tg_x[sg] + lane * 2u) = xv;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (row_ok) {
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
      const ulong c_off =
          tile_idx * (ulong(p.bn) * 32ul) + ulong(rn_in_tile) * 32ul + ulong(half16 * 16u);
      const uint4 cw = *reinterpret_cast<device const uint4 *>(nax_codes + c_off);
      const uint ms_u = nax_ms[ulong(g) * ulong(p.padded_n) + ulong(row)];
      const float sc = omlx_m5_mivfp4_super_scale_f32(ms_u);
      const float u0 = sc * float((ms_u >> 16u) & 0x0Fu);
      const float u1 = sc * float((ms_u >> 20u) & 0x0Fu);
      const float u2 = sc * float((ms_u >> 24u) & 0x0Fu);
      const float u3 = sc * float((ms_u >> 28u) & 0x0Fu);
      partial += dsv41_mivfp4_dot_u4_tg(cw, u0, u1, u2, u3,
                                        tg_mem.tg_x[sg] + half16 * 32u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  partial += simd_shuffle_xor(partial, ushort(1));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (half16 == 0u) {
    tg_mem.tg_red[sg][rn16] = partial;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 16u && (row0 + lane) < p.n) {
    y[row0 + lane] = tg_mem.tg_red[0][lane] + tg_mem.tg_red[1][lane] +
                     tg_mem.tg_red[2][lane] + tg_mem.tg_red[3][lane];
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_gemv_smallm_coal16_f32(
    device const float *x_rot [[buffer(0)]],
    device const uchar *nax_codes [[buffer(1)]],
    device const uint *nax_ms [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Dsv41Mivfp4SmallMParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = tg.x * 16u;
  if (p.rows == 0u || p.rows > 8u || row0 >= p.n) {
    return;
  }
  threadgroup union {
    alignas(16) float tg_x[4][8][64];
    float tg_red[4][8][16];
  } tg_mem;

  const uint rn16 = lane >> 1u;
  const uint half16 = lane & 1u;
  const uint row = row0 + rn16;
  const bool row_ok = (row < p.n);
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row0 / p.bn;
  const uint rn_in_tile = (row0 % p.bn) + rn16;
  const uint pi_k = dsv41_pi64(lane * 2u);
  const bool has_hi = (p.rows > 4u);

  float4 acc_lo = float4(0.0f);
  float4 acc_hi = float4(0.0f);
  for (uint g = sg; g < groups; g += 4u) {
    const uint col0 = g * 64u + pi_k;
    for (uint r = 0u; r < p.rows; ++r) {
      device const float *xr = x_rot + ulong(r) * ulong(p.padded_k);
      const float2 xv = (col0 + 1u < p.k)
          ? *reinterpret_cast<device const float2 *>(xr + col0)
          : float2((col0 < p.k) ? xr[col0] : 0.0f, 0.0f);
      *reinterpret_cast<threadgroup float2 *>(tg_mem.tg_x[sg][r] + lane * 2u) = xv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (row_ok) {
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
      const ulong c_off =
          tile_idx * (ulong(p.bn) * 32ul) + ulong(rn_in_tile) * 32ul + ulong(half16 * 16u);
      const uint4 cw = *reinterpret_cast<device const uint4 *>(nax_codes + c_off);
      const uint ms_u = nax_ms[ulong(g) * ulong(p.padded_n) + ulong(row)];
      const float sc = omlx_m5_mivfp4_super_scale_f32(ms_u);
      const float u0 = sc * float((ms_u >> 16u) & 0x0Fu);
      const float u1 = sc * float((ms_u >> 20u) & 0x0Fu);
      const float u2 = sc * float((ms_u >> 24u) & 0x0Fu);
      const float u3 = sc * float((ms_u >> 28u) & 0x0Fu);
      const uint x_half = half16 * 32u;

      #define DSV41_MIVFP4_SM_WORD(CW, ULO, UHI, BASE) { \
        const uint b0 = (CW) & 0xFFu; \
        const uint b1 = ((CW) >> 8u) & 0xFFu; \
        const uint b2 = ((CW) >> 16u) & 0xFFu; \
        const uint b3 = (CW) >> 24u; \
        const float4 w0 = (ULO) * float4(kDsv41GaussF32[b0 & 0x0Fu], kDsv41GaussF32[b0 >> 4u], \
                                         kDsv41GaussF32[b1 & 0x0Fu], kDsv41GaussF32[b1 >> 4u]); \
        const float4 w1 = (UHI) * float4(kDsv41GaussF32[b2 & 0x0Fu], kDsv41GaussF32[b2 >> 4u], \
                                         kDsv41GaussF32[b3 & 0x0Fu], kDsv41GaussF32[b3 >> 4u]); \
        const uint off_x = x_half + (BASE); \
        if (p.rows > 0u) acc_lo.x += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][0] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][0] + off_x + 4u)); \
        if (p.rows > 1u) acc_lo.y += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][1] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][1] + off_x + 4u)); \
        if (p.rows > 2u) acc_lo.z += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][2] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][2] + off_x + 4u)); \
        if (p.rows > 3u) acc_lo.w += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][3] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][3] + off_x + 4u)); \
        if (has_hi) { \
          if (p.rows > 4u) acc_hi.x += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][4] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][4] + off_x + 4u)); \
          if (p.rows > 5u) acc_hi.y += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][5] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][5] + off_x + 4u)); \
          if (p.rows > 6u) acc_hi.z += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][6] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][6] + off_x + 4u)); \
          if (p.rows > 7u) acc_hi.w += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][7] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][7] + off_x + 4u)); \
        } \
      }
      DSV41_MIVFP4_SM_WORD(cw.x, u0, u1, 0u)
      DSV41_MIVFP4_SM_WORD(cw.y, u2, u3, 8u)
      DSV41_MIVFP4_SM_WORD(cw.z, u0, u1, 16u)
      DSV41_MIVFP4_SM_WORD(cw.w, u2, u3, 24u)
      #undef DSV41_MIVFP4_SM_WORD
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  acc_lo += simd_shuffle_xor(acc_lo, ushort(1));
  if (has_hi) {
    acc_hi += simd_shuffle_xor(acc_hi, ushort(1));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (half16 == 0u) {
    if (p.rows > 0u) tg_mem.tg_red[sg][0][rn16] = acc_lo.x;
    if (p.rows > 1u) tg_mem.tg_red[sg][1][rn16] = acc_lo.y;
    if (p.rows > 2u) tg_mem.tg_red[sg][2][rn16] = acc_lo.z;
    if (p.rows > 3u) tg_mem.tg_red[sg][3][rn16] = acc_lo.w;
    if (p.rows > 4u) tg_mem.tg_red[sg][4][rn16] = acc_hi.x;
    if (p.rows > 5u) tg_mem.tg_red[sg][5][rn16] = acc_hi.y;
    if (p.rows > 6u) tg_mem.tg_red[sg][6][rn16] = acc_hi.z;
    if (p.rows > 7u) tg_mem.tg_red[sg][7][rn16] = acc_hi.w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < 16u && (row0 + lane) < p.n) {
    for (uint r = sg; r < p.rows; r += 4u) {
      y[ulong(r) * ulong(p.n) + ulong(row0 + lane)] =
          tg_mem.tg_red[0][r][lane] + tg_mem.tg_red[1][r][lane] +
          tg_mem.tg_red[2][r][lane] + tg_mem.tg_red[3][r][lane];
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_gate_up_swiglu_gemv_coal16_f32(
    device const float *x_rot [[buffer(0)]],
    device const uchar *w1_codes [[buffer(1)]],
    device const uint *w1_ms [[buffer(2)]],
    device const uchar *w3_codes [[buffer(3)]],
    device const uint *w3_ms [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant Dsv41Mivfp4SwigluGemvParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = tg.x * 16u;
  if (row0 >= p.n) {
    return;
  }
  threadgroup union {
    alignas(16) float tg_x[4][64];
    struct {
      float tg_g[4][16];
      float tg_u[4][16];
    } red;
  } tg_mem;

  const uint rn16 = lane >> 1u;
  const uint half16 = lane & 1u;
  const uint row = row0 + rn16;
  const bool row_ok = (row < p.n);
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row0 / p.bn;
  const uint rn_in_tile = (row0 % p.bn) + rn16;
  const uint pi_k = dsv41_pi64(lane * 2u);

  float g_acc = 0.0f;
  float u_acc = 0.0f;
  for (uint g = sg; g < groups; g += 4u) {
    const uint col0 = g * 64u + pi_k;
    const float2 xv = (col0 + 1u < p.k)
        ? *reinterpret_cast<device const float2 *>(x_rot + col0)
        : float2((col0 < p.k) ? x_rot[col0] : 0.0f, 0.0f);
    *reinterpret_cast<threadgroup float2 *>(tg_mem.tg_x[sg] + lane * 2u) = xv;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (row_ok) {
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
      const ulong c_off =
          tile_idx * (ulong(p.bn) * 32ul) + ulong(rn_in_tile) * 32ul + ulong(half16 * 16u);
      const ulong ms_off = ulong(g) * ulong(p.padded_n) + ulong(row);
      threadgroup const float *tx = tg_mem.tg_x[sg] + half16 * 32u;

      const uint4 cw1 = *reinterpret_cast<device const uint4 *>(w1_codes + c_off);
      const uint ms1 = w1_ms[ms_off];
      const float sc1 = omlx_m5_mivfp4_super_scale_f32(ms1);
      g_acc += dsv41_mivfp4_dot_u4_tg(
          cw1,
          sc1 * float((ms1 >> 16u) & 0x0Fu),
          sc1 * float((ms1 >> 20u) & 0x0Fu),
          sc1 * float((ms1 >> 24u) & 0x0Fu),
          sc1 * float((ms1 >> 28u) & 0x0Fu),
          tx);

      const uint4 cw3 = *reinterpret_cast<device const uint4 *>(w3_codes + c_off);
      const uint ms3 = w3_ms[ms_off];
      const float sc3 = omlx_m5_mivfp4_super_scale_f32(ms3);
      u_acc += dsv41_mivfp4_dot_u4_tg(
          cw3,
          sc3 * float((ms3 >> 16u) & 0x0Fu),
          sc3 * float((ms3 >> 20u) & 0x0Fu),
          sc3 * float((ms3 >> 24u) & 0x0Fu),
          sc3 * float((ms3 >> 28u) & 0x0Fu),
          tx);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  g_acc += simd_shuffle_xor(g_acc, ushort(1));
  u_acc += simd_shuffle_xor(u_acc, ushort(1));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (half16 == 0u) {
    tg_mem.red.tg_g[sg][rn16] = g_acc;
    tg_mem.red.tg_u[sg][rn16] = u_acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 16u && (row0 + lane) < p.n) {
    const float gv = tg_mem.red.tg_g[0][lane] + tg_mem.red.tg_g[1][lane] +
                     tg_mem.red.tg_g[2][lane] + tg_mem.red.tg_g[3][lane];
    const float uv = tg_mem.red.tg_u[0][lane] + tg_mem.red.tg_u[1][lane] +
                     tg_mem.red.tg_u[2][lane] + tg_mem.red.tg_u[3][lane];
    y[row0 + lane] = mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit);
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_gate_up_swiglu_smallm_coal16_f32(
    device const float *x_rot [[buffer(0)]],
    device const uchar *w1_codes [[buffer(1)]],
    device const uint *w1_ms [[buffer(2)]],
    device const uchar *w3_codes [[buffer(3)]],
    device const uint *w3_ms [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant Dsv41Mivfp4SwigluSmallMParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = tg.x * 16u;
  if (p.rows == 0u || p.rows > 8u || row0 >= p.n) {
    return;
  }
  threadgroup union {
    alignas(16) float tg_x[4][8][64];
    struct {
      float tg_g[4][8][16];
      float tg_u[4][8][16];
    } red;
  } tg_mem;

  const uint rn16 = lane >> 1u;
  const uint half16 = lane & 1u;
  const uint row = row0 + rn16;
  const bool row_ok = (row < p.n);
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row0 / p.bn;
  const uint rn_in_tile = (row0 % p.bn) + rn16;
  const uint pi_k = dsv41_pi64(lane * 2u);
  const bool has_hi = (p.rows > 4u);

  float4 g_lo = float4(0.0f), g_hi = float4(0.0f);
  float4 u_lo = float4(0.0f), u_hi = float4(0.0f);
  for (uint g = sg; g < groups; g += 4u) {
    const uint col0 = g * 64u + pi_k;
    for (uint r = 0u; r < p.rows; ++r) {
      device const float *xr = x_rot + ulong(r) * ulong(p.padded_k);
      const float2 xv = (col0 + 1u < p.k)
          ? *reinterpret_cast<device const float2 *>(xr + col0)
          : float2((col0 < p.k) ? xr[col0] : 0.0f, 0.0f);
      *reinterpret_cast<threadgroup float2 *>(tg_mem.tg_x[sg][r] + lane * 2u) = xv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (row_ok) {
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
      const ulong c_off =
          tile_idx * (ulong(p.bn) * 32ul) + ulong(rn_in_tile) * 32ul + ulong(half16 * 16u);
      const ulong ms_off = ulong(g) * ulong(p.padded_n) + ulong(row);
      const uint x_half = half16 * 32u;

      #pragma clang loop unroll(disable)
      for (uint mat = 0u; mat < 2u; ++mat) {
        const device uchar *wc = (mat == 0u) ? w1_codes : w3_codes;
        const device uint *wm = (mat == 0u) ? w1_ms : w3_ms;
        const uint4 cw = *reinterpret_cast<device const uint4 *>(wc + c_off);
        const uint ms = wm[ms_off];
        const float sc = omlx_m5_mivfp4_super_scale_f32(ms);
        const float u0 = sc * float((ms >> 16u) & 0x0Fu);
        const float u1 = sc * float((ms >> 20u) & 0x0Fu);
        const float u2 = sc * float((ms >> 24u) & 0x0Fu);
        const float u3 = sc * float((ms >> 28u) & 0x0Fu);
        float4 a_lo = (mat == 0u) ? g_lo : u_lo;
        float4 a_hi = (mat == 0u) ? g_hi : u_hi;
        #pragma clang loop unroll(disable)
        for (uint wi = 0u; wi < 4u; ++wi) {
          const uint w_u = cw[wi];
          const float ulo = ((wi & 1u) == 0u) ? u0 : u2;
          const float uhi = ((wi & 1u) == 0u) ? u1 : u3;
          const uint b0 = w_u & 0xFFu;
          const uint b1 = (w_u >> 8u) & 0xFFu;
          const uint b2 = (w_u >> 16u) & 0xFFu;
          const uint b3 = w_u >> 24u;
          const float4 w0 = ulo * float4(kDsv41GaussF32[b0 & 0x0Fu], kDsv41GaussF32[b0 >> 4u],
                                         kDsv41GaussF32[b1 & 0x0Fu], kDsv41GaussF32[b1 >> 4u]);
          const float4 w1 = uhi * float4(kDsv41GaussF32[b2 & 0x0Fu], kDsv41GaussF32[b2 >> 4u],
                                         kDsv41GaussF32[b3 & 0x0Fu], kDsv41GaussF32[b3 >> 4u]);
          const uint off_x = x_half + wi * 8u;
          if (p.rows > 0u) a_lo.x += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][0] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][0] + off_x + 4u));
          if (p.rows > 1u) a_lo.y += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][1] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][1] + off_x + 4u));
          if (p.rows > 2u) a_lo.z += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][2] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][2] + off_x + 4u));
          if (p.rows > 3u) a_lo.w += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][3] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][3] + off_x + 4u));
          if (has_hi) {
            if (p.rows > 4u) a_hi.x += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][4] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][4] + off_x + 4u));
            if (p.rows > 5u) a_hi.y += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][5] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][5] + off_x + 4u));
            if (p.rows > 6u) a_hi.z += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][6] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][6] + off_x + 4u));
            if (p.rows > 7u) a_hi.w += dot(w0, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][7] + off_x)) + dot(w1, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[sg][7] + off_x + 4u));
          }
        }
        if (mat == 0u) {
          g_lo = a_lo;
          g_hi = a_hi;
        } else {
          u_lo = a_lo;
          u_hi = a_hi;
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  g_lo += simd_shuffle_xor(g_lo, ushort(1));
  u_lo += simd_shuffle_xor(u_lo, ushort(1));
  if (has_hi) {
    g_hi += simd_shuffle_xor(g_hi, ushort(1));
    u_hi += simd_shuffle_xor(u_hi, ushort(1));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (half16 == 0u) {
    if (p.rows > 0u) { tg_mem.red.tg_g[sg][0][rn16] = g_lo.x; tg_mem.red.tg_u[sg][0][rn16] = u_lo.x; }
    if (p.rows > 1u) { tg_mem.red.tg_g[sg][1][rn16] = g_lo.y; tg_mem.red.tg_u[sg][1][rn16] = u_lo.y; }
    if (p.rows > 2u) { tg_mem.red.tg_g[sg][2][rn16] = g_lo.z; tg_mem.red.tg_u[sg][2][rn16] = u_lo.z; }
    if (p.rows > 3u) { tg_mem.red.tg_g[sg][3][rn16] = g_lo.w; tg_mem.red.tg_u[sg][3][rn16] = u_lo.w; }
    if (p.rows > 4u) { tg_mem.red.tg_g[sg][4][rn16] = g_hi.x; tg_mem.red.tg_u[sg][4][rn16] = u_hi.x; }
    if (p.rows > 5u) { tg_mem.red.tg_g[sg][5][rn16] = g_hi.y; tg_mem.red.tg_u[sg][5][rn16] = u_hi.y; }
    if (p.rows > 6u) { tg_mem.red.tg_g[sg][6][rn16] = g_hi.z; tg_mem.red.tg_u[sg][6][rn16] = u_hi.z; }
    if (p.rows > 7u) { tg_mem.red.tg_g[sg][7][rn16] = g_hi.w; tg_mem.red.tg_u[sg][7][rn16] = u_hi.w; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < 16u && (row0 + lane) < p.n) {
    for (uint r = sg; r < p.rows; r += 4u) {
      const float gv = tg_mem.red.tg_g[0][r][lane] + tg_mem.red.tg_g[1][r][lane] +
                       tg_mem.red.tg_g[2][r][lane] + tg_mem.red.tg_g[3][r][lane];
      const float uv = tg_mem.red.tg_u[0][r][lane] + tg_mem.red.tg_u[1][r][lane] +
                       tg_mem.red.tg_u[2][r][lane] + tg_mem.red.tg_u[3][r][lane];
      y[ulong(r) * ulong(p.n) + ulong(row0 + lane)] =
          mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit);
    }
  }
}

struct Dsv41Q8SmallMCoal16Tg {
  alignas(16) float tg_x[8][128];
  float tg_xsum[8][2];
};
static_assert(sizeof(Dsv41Q8SmallMCoal16Tg) <= 10240ul,
              "Dsv41Q8SmallMCoal16Tg must fit within 10 KiB Apple10 TG cap");

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_q8_g64_gemv_smallm_coal16_f32(
    device const float *x [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]],
    device const bfloat *biases [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Dsv41Q8SmallMParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = tg.x * 16u;
  const uint g_idx = tg.y;
  if (p.rows == 0u || p.rows > 8u || g_idx >= p.o_groups || row0 >= p.n_per_group) {
    return;
  }
  threadgroup Dsv41Q8SmallMCoal16Tg tg_mem;

  const uint k_groups = p.group_in >> 6u;
  const uint k_row_stride = p.o_groups * p.group_in;
  const ulong x_base = ulong(g_idx) * ulong(p.group_in);
  const uint row_in_sg = lane >> 3u;
  const uint g_loc = (lane >> 2u) & 1u;
  const uint sub = lane & 3u;
  const uint row_in_group = row0 + sg * 4u + row_in_sg;
  const bool row_ok = (row_in_group < p.n_per_group);
  const uint w_row = g_idx * p.n_per_group + row_in_group;
  const ulong w_base = ulong(w_row) * ulong(p.q8_out_k);
  const ulong sb_base = ulong(w_row) * ulong(p.groups_per_row);
  const bool has_hi = (p.rows > 4u);
  const uint r_a = tid >> 5u;
  const uint c4 = tid & 31u;

  float4 acc_lo = float4(0.0f);
  float4 acc_hi = float4(0.0f);

  for (uint g_base = 0u; g_base < k_groups; g_base += 2u) {
    const uint c_col = g_base * 64u + c4 * 4u;
    if (r_a < p.rows) {
      const float4 xv = (c_col < p.group_in)
          ? *reinterpret_cast<device const float4 *>(
                x + ulong(r_a) * ulong(k_row_stride) + x_base + ulong(c_col))
          : float4(0.0f);
      *reinterpret_cast<threadgroup float4 *>(tg_mem.tg_x[r_a] + c4 * 4u) = xv;
      float gs = xv.x + xv.y + xv.z + xv.w;
      gs += simd_shuffle_xor(gs, ushort(1));
      gs += simd_shuffle_xor(gs, ushort(2));
      gs += simd_shuffle_xor(gs, ushort(4));
      gs += simd_shuffle_xor(gs, ushort(8));
      if ((c4 & 15u) == 0u) {
        tg_mem.tg_xsum[r_a][c4 >> 4u] = gs;
      }
    }
    if (has_hi && (r_a + 4u) < p.rows) {
      const uint r_b = r_a + 4u;
      const float4 xv = (c_col < p.group_in)
          ? *reinterpret_cast<device const float4 *>(
                x + ulong(r_b) * ulong(k_row_stride) + x_base + ulong(c_col))
          : float4(0.0f);
      *reinterpret_cast<threadgroup float4 *>(tg_mem.tg_x[r_b] + c4 * 4u) = xv;
      float gs = xv.x + xv.y + xv.z + xv.w;
      gs += simd_shuffle_xor(gs, ushort(1));
      gs += simd_shuffle_xor(gs, ushort(2));
      gs += simd_shuffle_xor(gs, ushort(4));
      gs += simd_shuffle_xor(gs, ushort(8));
      if ((c4 & 15u) == 0u) {
        tg_mem.tg_xsum[r_b][c4 >> 4u] = gs;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g = g_base + g_loc;
    if (row_ok && g < k_groups) {
      const uint4 cw = *reinterpret_cast<device const uint4 *>(
          codes + w_base + ulong(g) * 64ul + ulong(sub) * 16ul);
      const float sc = float(scales[sb_base + ulong(g)]);
      const float bi = float(biases[sb_base + ulong(g)]);
      const uint x_off = g_loc * 64u + sub * 16u;
      float4 q_lo = float4(0.0f);
      float4 q_hi = float4(0.0f);

      #define DSV41_Q8_COAL_WORD(CW, WI) { \
        const uint w_u = (CW); \
        const float4 wv = float4(float(w_u & 0xFFu), float((w_u >> 8u) & 0xFFu), \
                                 float((w_u >> 16u) & 0xFFu), float(w_u >> 24u)); \
        const uint xo = x_off + (WI) * 4u; \
        if (p.rows > 0u) q_lo.x += dot(wv, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[0] + xo)); \
        if (p.rows > 1u) q_lo.y += dot(wv, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[1] + xo)); \
        if (p.rows > 2u) q_lo.z += dot(wv, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[2] + xo)); \
        if (p.rows > 3u) q_lo.w += dot(wv, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[3] + xo)); \
        if (has_hi) { \
          if (p.rows > 4u) q_hi.x += dot(wv, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[4] + xo)); \
          if (p.rows > 5u) q_hi.y += dot(wv, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[5] + xo)); \
          if (p.rows > 6u) q_hi.z += dot(wv, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[6] + xo)); \
          if (p.rows > 7u) q_hi.w += dot(wv, *reinterpret_cast<threadgroup const float4 *>(tg_mem.tg_x[7] + xo)); \
        } \
      }
      DSV41_Q8_COAL_WORD(cw.x, 0u)
      DSV41_Q8_COAL_WORD(cw.y, 1u)
      DSV41_Q8_COAL_WORD(cw.z, 2u)
      DSV41_Q8_COAL_WORD(cw.w, 3u)
      #undef DSV41_Q8_COAL_WORD

      acc_lo = fma(float4(sc), q_lo, acc_lo);
      if (has_hi) {
        acc_hi = fma(float4(sc), q_hi, acc_hi);
      }
      if (sub == 0u) {
        if (p.rows > 0u) acc_lo.x = fma(bi, tg_mem.tg_xsum[0][g_loc], acc_lo.x);
        if (p.rows > 1u) acc_lo.y = fma(bi, tg_mem.tg_xsum[1][g_loc], acc_lo.y);
        if (p.rows > 2u) acc_lo.z = fma(bi, tg_mem.tg_xsum[2][g_loc], acc_lo.z);
        if (p.rows > 3u) acc_lo.w = fma(bi, tg_mem.tg_xsum[3][g_loc], acc_lo.w);
        if (has_hi) {
          if (p.rows > 4u) acc_hi.x = fma(bi, tg_mem.tg_xsum[4][g_loc], acc_hi.x);
          if (p.rows > 5u) acc_hi.y = fma(bi, tg_mem.tg_xsum[5][g_loc], acc_hi.y);
          if (p.rows > 6u) acc_hi.z = fma(bi, tg_mem.tg_xsum[6][g_loc], acc_hi.z);
          if (p.rows > 7u) acc_hi.w = fma(bi, tg_mem.tg_xsum[7][g_loc], acc_hi.w);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  acc_lo += simd_shuffle_xor(acc_lo, ushort(1));
  acc_lo += simd_shuffle_xor(acc_lo, ushort(2));
  acc_lo += simd_shuffle_xor(acc_lo, ushort(4));
  if (has_hi) {
    acc_hi += simd_shuffle_xor(acc_hi, ushort(1));
    acc_hi += simd_shuffle_xor(acc_hi, ushort(2));
    acc_hi += simd_shuffle_xor(acc_hi, ushort(4));
  }
  if ((lane & 7u) == 0u && row_ok) {
    if (p.rows > 0u) y[0ul * ulong(p.y_stride) + ulong(w_row)] = acc_lo.x;
    if (p.rows > 1u) y[1ul * ulong(p.y_stride) + ulong(w_row)] = acc_lo.y;
    if (p.rows > 2u) y[2ul * ulong(p.y_stride) + ulong(w_row)] = acc_lo.z;
    if (p.rows > 3u) y[3ul * ulong(p.y_stride) + ulong(w_row)] = acc_lo.w;
    if (p.rows > 4u) y[4ul * ulong(p.y_stride) + ulong(w_row)] = acc_hi.x;
    if (p.rows > 5u) y[5ul * ulong(p.y_stride) + ulong(w_row)] = acc_hi.y;
    if (p.rows > 6u) y[6ul * ulong(p.y_stride) + ulong(w_row)] = acc_hi.z;
    if (p.rows > 7u) y[7ul * ulong(p.y_stride) + ulong(w_row)] = acc_hi.w;
  }
}
