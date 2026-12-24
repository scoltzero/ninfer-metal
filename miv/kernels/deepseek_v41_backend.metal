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

struct Dsv41IndexerScoreNaxParams {
  uint bsz;
  uint seq_len;
  uint total_c;
  uint score_cols;
  uint inh;
  uint ihd;
  uint start_pos;
  uint ratio;
  uint max_compress_len;
  uint use_cand_ids;
  uint topk_blocks;
  uint block_size;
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
  uint score_cols;
  uint topk;
  uint ratio;
  uint start_pos;
  uint seq_len;
  uint use_cand_mask;
  uint cand_stride;
  uint use_compact_cands;
  uint topk_blocks;
  uint block_size;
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
  uint win_floor_pos;
};

struct Dsv41VerifyBucketParams {
  uint rows;
  uint num_experts;
  uint top_k;
  uint bm;
  uint gu_grid_x;
  uint dn_grid_x;
  uint multi_dn_grid_x;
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
  uint win_floor_pos;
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
  uint write_draft_tok;
};

struct Dsv41MarkovHeadPartParams {
  uint vocab;
  uint rank;
  uint padded_k;
  uint groups_per_row;
  uint step_idx;
  uint rows_per_tg;
  uint write_bf16;
  uint do_argmax;
};

struct Dsv41MarkovArgmaxReduceParams {
  uint num_tgs;
  uint step_idx;
  uint write_draft_tok;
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

inline uint dsv41_float_to_ordered_u32_canon(float f) {
  const uint u = (f == 0.0f) ? 0u : as_type<uint>(f);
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

kernel void dsv41_fp4_act_quant_e8m0_dual_f32_f16(
    device float *data [[buffer(0)]],
    device half *data_f16 [[buffer(1)]],
    constant uint &total_groups_32 [[buffer(2)]],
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
    const float qv = fp4_nibble_to_float(nax_encode_e2m1(u)) * sc;
    data[base + ulong(i)] = qv;
    data_f16[base + ulong(i)] = half(clamp(qv, -65504.0f, 65504.0f));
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
  const uint w_base = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint w_start = max(w_base, min(p.win_floor_pos, pos));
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

  const uint w_base = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint w_start = max(w_base, min(p.win_floor_pos, pos));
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

  const uint w_base = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint w_start = max(w_base, min(p.win_floor_pos, pos));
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

  const uint w_base = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint w_start = max(w_base, min(p.win_floor_pos, pos));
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

// Zero-copy bidirectional MQA Split-KV for DSpark MTP draft attention.
// Reads win_cache[0..comp_k-1] and kv_chunk[0..seq_len-1] directly.
// 4 Q heads per 128-thread TG, tg_kv[4][512] = 8,192 B TG SRAM.
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mtp_mqa_splitkv_f32(
    device const float *q [[buffer(0)]],
    device const float *win_cache [[buffer(1)]],
    device const float *kv_chunk [[buffer(2)]],
    device float *part_max_lse [[buffer(3)]],
    device float *part_acc [[buffer(4)]],
    constant Dsv41Csa2SplitKvParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint h_groups = p.heads >> 2u;
  const uint total_g = p.seq_len * h_groups;
  const uint g_idx = tg_pos.x;
  const uint split_idx = tg_pos.y;
  if (g_idx >= total_g || split_idx >= p.num_splits ||
      p.head_dim != 512u || (p.heads & 3u) != 0u) {
    return;
  }
  const uint hg = g_idx % h_groups;
  const uint s = g_idx / h_groups;
  const uint h = hg * 4u + sg;
  const uint q_row = s * p.heads + h;

  const ulong q_base = ulong(q_row) * 512ul;
  const uint c0 = lane * 4u;
  const float4 q0 = *reinterpret_cast<device const float4 *>(q + q_base + c0 + 0u);
  const float4 q1 = *reinterpret_cast<device const float4 *>(q + q_base + c0 + 128u);
  const float4 q2 = *reinterpret_cast<device const float4 *>(q + q_base + c0 + 256u);
  const float4 q3 = *reinterpret_cast<device const float4 *>(q + q_base + c0 + 384u);

  alignas(16) threadgroup float tg_kv[4][512];

  const uint n_win_vis = p.comp_k;
  const uint total_keys = n_win_vis + p.seq_len;
  const uint k_beg = (total_keys * split_idx) / p.num_splits;
  const uint k_end = (total_keys * (split_idx + 1u)) / p.num_splits;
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
      device const float *src = (k_idx < n_win_vis)
                                    ? (win_cache + ulong(k_idx) * 512ul + col4)
                                    : (kv_chunk + ulong(k_idx - n_win_vis) * 512ul + col4);
      *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + col4) =
          *reinterpret_cast<device const float4 *>(src);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lg[4];
    float blk_max = -1e30f;
    #pragma clang loop unroll(full)
    for (uint bi = 0u; bi < 4u; ++bi) {
      if (bi < n_blk) {
        const float4 k0 = *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 0u);
        const float4 k1 = *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 128u);
        const float4 k2 = *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 256u);
        const float4 k3 = *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 384u);
        const float lval = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) *
                           p.softmax_scale;
        lg[bi] = lval;
        blk_max = (bi == 0u) ? lval : max(blk_max, lval);
      } else {
        lg[bi] = -1e30f;
      }
    }
    if (n_blk > 0u) {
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
        if (bi < n_blk) {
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
  const uint w_base = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint w_start = max(w_base, min(p.win_floor_pos, pos));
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
    uint cur_unique = 0u;
    for (uint e = 0u; e < p.num_experts; ++e) {
      const uint cnt = atomic_load_explicit(&tg_hist[e], memory_order_relaxed);
      tg_off8[e] = cur_off8;
      tg_t0[e] = cur_tiles;
      cur_off8 += (cnt + 7u) & ~7u;
      if (cnt > 0u) {
        cur_unique += 1u;
        cur_tiles += (cnt + p.bm - 1u) / p.bm;
      }
    }
    indirect_gu[0] = p.gu_grid_x;
    indirect_gu[1] = max(cur_tiles, 1u);
    indirect_gu[2] = 1u;
    indirect_gu[3] = cur_unique;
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

// Stage S6-E-1 remainder-aware 2-tier bucketizer:
//   - while (rem > 32) -> BM64 hot tile (vr = min(64, rem), row0 stays 8-row aligned)
//   - if    (rem >  0) -> BM32 tail tile (1 <= vr <= 32, dispatched with 64t = 2 SGs)
[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_mivt_wxa8_bucketize_v3_u32(
    device const int *topk_indices [[buffer(0)]],
    device const float *route_weights [[buffer(1)]],
    device uint *hot_tile_expert [[buffer(2)]],
    device uint *hot_tile_valid_rows [[buffer(3)]],
    device uint *tail_tile_expert [[buffer(4)]],
    device uint *tail_tile_valid_rows [[buffer(5)]],
    device uint *tile_assign [[buffer(6)]],
    device float *sorted_route_weights [[buffer(7)]],
    device uint *assign_to_pos [[buffer(8)]],
    device uint *indirect_meta [[buffer(9)]],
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
        if (p.hetero_enabled != 0u) {
          const uint n_hot = (cnt > 32u) ? ((cnt + 31u) >> 6u) : 0u;
          const uint rem = cnt - min(cnt, n_hot * 64u);
          cur_hot += n_hot;
          if (rem > 0u) {
            cur_tail += 1u;
          }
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
      if (p.hetero_enabled != 0u) {
        uint rem = cnt;
        uint row0 = rb;
        uint h_idx = tg_hot_off[e];
        while (rem > 32u) {
          const uint vr = min(64u, rem);
          hot_tile_expert[h_idx] = (e & 0xFFFFu) | ((row0 >> 3u) << 16u);
          hot_tile_valid_rows[h_idx] = vr;
          ++h_idx;
          row0 += vr;
          rem -= vr;
        }
        if (rem > 0u) {
          const uint t_idx = tg_tail_off[e];
          tail_tile_expert[t_idx] = (e & 0xFFFFu) | ((row0 >> 3u) << 16u);
          tail_tile_valid_rows[t_idx] = rem;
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
  uint my_id = 0xFFFFFFFFu;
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

inline void dsv41_online_max_lse_merge(
    thread float &sa, thread float &la, thread uint &ia,
    float sb, float lb, uint ib) {
  if (sb > sa) {
    la = ((sa == -INFINITY) ? 0.0f : (la * exp(sa - sb))) + lb;
    sa = sb;
    ia = ib;
  } else if (sb > -INFINITY) {
    if (sb == sa && ib < ia) {
      ia = ib;
    }
    la += lb * exp(sb - sa);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_markov_add_argmax_f32(
    device const float *base_logits [[buffer(0)]],
    device const float *markov_logits [[buffer(1)]],
    device bfloat *out_bf16 [[buffer(2)]],
    device int *draft_tokens [[buffer(3)]],
    device float *draft_conf [[buffer(4)]],
    constant Dsv41MarkovAddArgmaxParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_scores[8];
  threadgroup float tg_lse[8];
  threadgroup uint tg_ids[8];
  const ulong base_off = ulong(p.step_idx) * ulong(p.vocab);
  float my_score = -INFINITY;
  float my_lse = 0.0f;
  uint my_id = 0xFFFFFFFFu;
  for (uint v = tid; v < p.vocab; v += 256u) {
    const float sum_v = base_logits[base_off + ulong(v)] + markov_logits[v];
    if (p.write_bf16 != 0u) {
      out_bf16[v] = bfloat(sum_v);
    }
    if (p.do_argmax != 0u) {
      dsv41_online_max_lse_merge(my_score, my_lse, my_id, sum_v, 1.0f, v);
    }
  }
  if (p.do_argmax != 0u) {
    for (uint off = 16u; off > 0u; off >>= 1u) {
      const float os = simd_shuffle_xor(my_score, off);
      const float ol = simd_shuffle_xor(my_lse, off);
      const uint oi = simd_shuffle_xor(my_id, off);
      dsv41_online_max_lse_merge(my_score, my_lse, my_id, os, ol, oi);
    }
    if (lane == 0u) {
      tg_scores[sg] = my_score;
      tg_lse[sg] = my_lse;
      tg_ids[sg] = my_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float best_s = tg_scores[0];
      float best_l = tg_lse[0];
      uint best_i = tg_ids[0];
      for (uint si = 1u; si < 8u; ++si) {
        dsv41_online_max_lse_merge(best_s, best_l, best_i,
                                   tg_scores[si], tg_lse[si], tg_ids[si]);
      }
      if (p.write_draft_tok != 0u) {
        draft_tokens[p.step_idx] = int(best_i);
      }
      draft_conf[p.step_idx] = (best_l > 0.0f) ? (1.0f / best_l) : 0.0f;
    }
  }
}

// Fused Markov Head Q8 GEMV + base_logits add + optional bf16 + TG argmax + online softmax top-1 prob.
// 16 lanes/row * 2 rows/SG * 4 SGs = 8 rows/iter per 128-thread TG.
// TG SRAM: 1,088 B (tg_x[256] + tg_xsum_g[4] + tg_scores[4] + tg_lse[4] + tg_ids[4]).
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_markov_head_add_argmax_part_f32(
    device const float *x [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]],
    device const bfloat *biases [[buffer(3)]],
    device const float *base_logits [[buffer(4)]],
    device bfloat *out_bf16 [[buffer(5)]],
    device float *part_scores [[buffer(6)]],
    device uint *part_ids [[buffer(7)]],
    device float *part_lse [[buffer(8)]],
    constant Dsv41MarkovHeadPartParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row_start = tg.x * p.rows_per_tg;
  if (row_start >= p.vocab || p.rank == 0u || p.rank > 256u ||
      (p.rank & 63u) != 0u) {
    return;
  }
  const uint row_end = min(row_start + p.rows_per_tg, p.vocab);
  const uint k_groups = p.rank >> 6u;

  alignas(16) threadgroup float tg_x[256];
  threadgroup float tg_xsum_g[4];
  threadgroup float tg_scores[4];
  threadgroup float tg_lse[4];
  threadgroup uint tg_ids[4];

  for (uint col = tid; col < p.rank; col += 128u) {
    tg_x[col] = x[col];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < k_groups) {
    const uint c0 = sg * 64u + lane * 2u;
    const float sx = simd_sum(tg_x[c0] + tg_x[c0 + 1u]);
    if (lane == 0u) {
      tg_xsum_g[sg] = sx;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row_in_sg = lane >> 4u;
  const uint half_lane = lane & 15u;
  const uint quad = half_lane >> 2u;
  const uint sub = half_lane & 3u;
  const uint my_row_off = sg * 2u + row_in_sg;
  const ulong base_off = ulong(p.step_idx) * ulong(p.vocab);

  float my_score = -INFINITY;
  float my_lse = 0.0f;
  uint my_id = 0xFFFFFFFFu;

  for (uint r_base = row_start; r_base < row_end; r_base += 8u) {
    const uint w_row = r_base + my_row_off;
    if (w_row < row_end) {
      const ulong w_base = ulong(w_row) * ulong(p.padded_k);
      const ulong sb_base = ulong(w_row) * ulong(p.groups_per_row);
      float acc = 0.0f;
      for (uint g = quad; g < k_groups; g += 4u) {
        const ulong c0 = ulong(g) * 64ul + ulong(sub) * 16ul;
        const uint4 cw =
            *reinterpret_cast<device const uint4 *>(codes + w_base + c0);
        const threadgroup float4 *xp =
            reinterpret_cast<const threadgroup float4 *>(tg_x + c0);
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
        float l_qdot = dot(xv0, w0) + dot(xv1, w1) + dot(xv2, w2) + dot(xv3, w3);
        l_qdot += simd_shuffle_xor(l_qdot, 1u);
        l_qdot += simd_shuffle_xor(l_qdot, 2u);
        if (sub == 0u) {
          const float sc = float(scales[sb_base + ulong(g)]);
          const float bi = float(biases[sb_base + ulong(g)]);
          acc = fma(sc, l_qdot, fma(bi, tg_xsum_g[g], acc));
        }
      }
      acc += simd_shuffle_xor(acc, 4u);
      acc += simd_shuffle_xor(acc, 8u);
      if (half_lane == 0u) {
        const float sum_v = base_logits[base_off + ulong(w_row)] + acc;
        if (p.write_bf16 != 0u) {
          out_bf16[w_row] = bfloat(sum_v);
        }
        if (p.do_argmax != 0u) {
          dsv41_online_max_lse_merge(my_score, my_lse, my_id, sum_v, 1.0f, w_row);
        }
      }
    }
  }

  if (p.do_argmax != 0u) {
    const float other_s = simd_shuffle_xor(my_score, 16u);
    const float other_l = simd_shuffle_xor(my_lse, 16u);
    const uint other_i = simd_shuffle_xor(my_id, 16u);
    dsv41_online_max_lse_merge(my_score, my_lse, my_id, other_s, other_l, other_i);
    if (lane == 0u) {
      tg_scores[sg] = my_score;
      tg_lse[sg] = my_lse;
      tg_ids[sg] = my_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float best_s = tg_scores[0];
      float best_l = tg_lse[0];
      uint best_i = tg_ids[0];
      for (uint si = 1u; si < 4u; ++si) {
        dsv41_online_max_lse_merge(best_s, best_l, best_i,
                                   tg_scores[si], tg_lse[si], tg_ids[si]);
      }
      part_scores[tg.x] = best_s;
      part_lse[tg.x] = best_l;
      part_ids[tg.x] = best_i;
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_markov_argmax_reduce_f32(
    device const float *part_scores [[buffer(0)]],
    device const uint *part_ids [[buffer(1)]],
    device const float *part_lse [[buffer(2)]],
    device int *draft_tokens [[buffer(3)]],
    device float *draft_conf [[buffer(4)]],
    constant Dsv41MarkovArgmaxReduceParams &p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_scores[8];
  threadgroup float tg_lse[8];
  threadgroup uint tg_ids[8];

  float my_score = -INFINITY;
  float my_lse = 0.0f;
  uint my_id = 0xFFFFFFFFu;
  for (uint i = tid; i < p.num_tgs; i += 256u) {
    dsv41_online_max_lse_merge(my_score, my_lse, my_id,
                               part_scores[i], part_lse[i], part_ids[i]);
  }
  for (uint off = 16u; off > 0u; off >>= 1u) {
    const float os = simd_shuffle_xor(my_score, off);
    const float ol = simd_shuffle_xor(my_lse, off);
    const uint oi = simd_shuffle_xor(my_id, off);
    dsv41_online_max_lse_merge(my_score, my_lse, my_id, os, ol, oi);
  }
  if (lane == 0u) {
    tg_scores[sg] = my_score;
    tg_lse[sg] = my_lse;
    tg_ids[sg] = my_id;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float best_s = tg_scores[0];
    float best_l = tg_lse[0];
    uint best_i = tg_ids[0];
    for (uint si = 1u; si < 8u; ++si) {
      dsv41_online_max_lse_merge(best_s, best_l, best_i,
                                 tg_scores[si], tg_lse[si], tg_ids[si]);
    }
    if (p.write_draft_tok != 0u) {
      draft_tokens[p.step_idx] = int(best_i);
    }
    draft_conf[p.step_idx] = (best_l > 0.0f) ? (1.0f / best_l) : 0.0f;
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

// ============================================================================
// Stage S3-B: M=2..8 Non-Expert Projections & lm_head -> Apple10 NAX + Split-K
// - Q8: half x device uint8_t (48 GPR, 4,736 B TG, 0 B spill)
// - MIVFP4: Biased-SWAR int8_t -> half x int8_t (49-60 GPR, <= 8,960 B TG, 0 B spill)
// - Deterministic ascending Split-K reducers (0-bit reproducible, no atomics)
// ============================================================================

struct Dsv41Q8SmallMNaxParams {
  uint n_per_group;
  uint group_in;
  uint o_groups;
  uint groups_per_row;
  uint q8_out_k;
  uint rows;
  uint y_stride;
  uint split_k;
};

struct Dsv41Mivfp4SmallMNaxParams {
  uint n;
  uint k;
  uint padded_k;
  uint bn;
  uint padded_n;
  uint rows;
  uint split_k;
};

struct Dsv41Mivfp4SwigluSmallMNaxParams {
  uint n;
  uint k;
  uint padded_k;
  uint bn;
  uint padded_n;
  uint rows;
  uint split_k;
  float swiglu_limit;
};

struct Dsv41SplitKReduceParams {
  uint count;
  uint split_k;
};

struct Dsv41SplitKReduceSwigluParams {
  uint count;
  uint split_k;
  float swiglu_limit;
};

namespace {

inline void dsv41_init_swar_gauss_lut(
    threadgroup ushort *tg_lut, uint tid, uint nthreads) {
  for (uint idx = tid; idx < 256u; idx += nthreads) {
    const uint b0 = uint(int(omlx_m5_mivfp4_decode_unit_i8<1u>(idx & 0xFu)) + 18);
    const uint b1 = uint(int(omlx_m5_mivfp4_decode_unit_i8<1u>(idx >> 4u)) + 18);
    tg_lut[idx] = ushort(b0 | (b1 << 8u));
  }
}

inline uint dsv41_swar4_gauss(
    uint h16, uint u, uint c4, threadgroup const ushort *tg_lut) {
  const uint b4 =
      uint(tg_lut[h16 & 0xFFu]) | (uint(tg_lut[(h16 >> 8u) & 0xFFu]) << 16u);
  const uint x = b4 * u;
  return ((x | 0x80808080u) - c4) ^ ((~x) & 0x80808080u);
}

inline void dsv41_unpack_mivfp4_swar_i8_u4(
    uint4 r0, uint ms_u, threadgroup const ushort *tg_lut,
    thread uint4 &wu0, thread uint4 &wu1) {
  constexpr uint kBiasRep = 18u * 0x01010101u;
  const uint u0 = (ms_u >> 16u) & 0xFu;
  const uint u1 = (ms_u >> 20u) & 0xFu;
  const uint u2 = (ms_u >> 24u) & 0xFu;
  const uint u3 = (ms_u >> 28u) & 0xFu;
  const uint c0 = u0 * kBiasRep;
  const uint c1 = u1 * kBiasRep;
  const uint c2 = u2 * kBiasRep;
  const uint c3 = u3 * kBiasRep;
  wu0.x = dsv41_swar4_gauss(r0.x,        u0, c0, tg_lut);
  wu0.y = dsv41_swar4_gauss(r0.x >> 16u, u1, c1, tg_lut);
  wu0.z = dsv41_swar4_gauss(r0.y,        u2, c2, tg_lut);
  wu0.w = dsv41_swar4_gauss(r0.y >> 16u, u3, c3, tg_lut);
  wu1.x = dsv41_swar4_gauss(r0.z,        u0, c0, tg_lut);
  wu1.y = dsv41_swar4_gauss(r0.z >> 16u, u1, c1, tg_lut);
  wu1.z = dsv41_swar4_gauss(r0.w,        u2, c2, tg_lut);
  wu1.w = dsv41_swar4_gauss(r0.w >> 16u, u3, c3, tg_lut);
}

struct Dsv41Q8NaxSmallMTg {
  union {
    struct {
      alignas(16) half As[4u][8u * 64u];
      float tg_xsum[4u][8u];
      float tg_sc[4u][16u];
      float tg_bi[4u][16u];
    } kloop;
    float tg_red[4u][8u * 16u];
  };
};
static_assert(sizeof(Dsv41Q8NaxSmallMTg) <= 10240ul,
              "Dsv41Q8NaxSmallMTg must fit within 10 KiB Apple10 TG cap");

struct Dsv41Q8NaxM32Bn64Tg {
  union {
    struct {
      alignas(16) half As[2u][8u * 64u];
      float tg_xsum[2u][8u];
      float tg_sc[4u][32u];
      float tg_bi[4u][32u];
    } kloop;
    float tg_red[2u][2u][8u * 32u];
  };
};
static_assert(sizeof(Dsv41Q8NaxM32Bn64Tg) <= 4096ul,
              "Dsv41Q8NaxM32Bn64Tg must fit within 4 KiB Apple10 TG cap");

template <uint NSG_N, uint SK_SG>
struct Dsv41Mivfp4SwarI8SmallMTg {
  union {
    struct {
      alignas(16) half As_f16[SK_SG][8u * 64u];
      alignas(16) int8_t Ws_i8[NSG_N * SK_SG][16u * 64u];
      float tg_sc[NSG_N * SK_SG][16u];
    } kloop;
    float tg_red[NSG_N][SK_SG][8u * 16u];
  };
  alignas(16) ushort tg_lut[256u];
};

struct Dsv41Mivfp4SwSwarI8SmallMTg {
  union {
    struct {
      alignas(16) half As_f16[4u][8u * 64u];
      alignas(16) int8_t Ws_i8[4u][16u * 64u];
      float tg_sc[4u][16u];
    } kloop;
    struct {
      float g[4u][8u * 16u];
      float u[4u][8u * 16u];
    } red;
  };
  alignas(16) ushort tg_lut[256u];
};
static_assert(sizeof(Dsv41Mivfp4SwSwarI8SmallMTg) <= 10240ul,
              "Dsv41Mivfp4SwSwarI8SmallMTg must fit within 10 KiB Apple10 TG cap");

template <uint NSG_N, uint SK_SG>
inline void dsv41_mivfp4_swar_i8_smallm_impl(
    device const float *x_rot,
    device const uchar *nax_codes,
    device const uint *nax_ms,
    device float *y,
    constant Dsv41Mivfp4SmallMNaxParams &p,
    threadgroup Dsv41Mivfp4SwarI8SmallMTg<NSG_N, SK_SG> &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  static_assert(sizeof(Dsv41Mivfp4SwarI8SmallMTg<NSG_N, SK_SG>) <= 10240ul,
                "Dsv41Mivfp4SwarI8SmallMTg must fit within 10 KiB Apple10 TG cap");
  const uint n_tile0 = tg.x * (NSG_N * 16u);
  const uint sk_id = tg.z;
  if (p.rows == 0u || p.rows > 8u || p.split_k == 0u ||
      n_tile0 >= p.n || sk_id >= p.split_k) {
    return;
  }

  dsv41_init_swar_gauss_lut(tg_mem.tg_lut, tid, NSG_N * SK_SG * 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_n = (NSG_N > 1u) ? (sg / SK_SG) : 0u;
  const uint sg_k = (SK_SG > 1u) ? (sg % SK_SG) : 0u;
  const uint row0 = n_tile0 + sg_n * 16u;
  const bool sg_n_live = (row0 < p.n);
  const uint rem_rows = sg_n_live ? min(16u, p.n - row0) : 0u;
  const uint groups = p.padded_k >> 6u;
  const uint g_begin = (sk_id * groups) / p.split_k;
  const uint g_end = ((sk_id + 1u) * groups) / p.split_k;
  const uint pi_k = dsv41_pi64(lane * 2u);
  const uint rn16 = lane >> 1u;
  const uint half16 = lane & 1u;
  const ulong y_sk_off = ulong(sk_id) * ulong(p.rows) * ulong(p.n);

  if constexpr (NSG_N == 1u) {
    for (uint r = p.rows; r < 8u; ++r) {
      *reinterpret_cast<threadgroup half2 *>(
          tg_mem.kloop.As_f16[sg_k] + r * 64u + lane * 2u) = half2(0.0h);
    }
  } else {
    for (uint r = p.rows + sg; r < 8u; r += NSG_N) {
      *reinterpret_cast<threadgroup half2 *>(
          tg_mem.kloop.As_f16[0] + r * 64u + lane * 2u) = half2(0.0h);
    }
  }

  constexpr auto desc = matmul2d_descriptor(
      8, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(
      tg_mem.kloop.As_f16[sg_k], dextents<int32_t, 2>(64, 8));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
      tg_mem.kloop.Ws_i8[sg], dextents<int32_t, 2>(64, 16));
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (uint g = g_begin + sg_k; g < g_end; g += SK_SG) {
    const uint col0 = g * 64u + pi_k;
    if constexpr (NSG_N == 1u) {
      for (uint r = 0u; r < p.rows; ++r) {
        device const float *xr = x_rot + ulong(r) * ulong(p.padded_k);
        const float2 fv = (col0 + 1u < p.k)
            ? *reinterpret_cast<device const float2 *>(xr + col0)
            : float2((col0 < p.k) ? xr[col0] : 0.0f, 0.0f);
        *reinterpret_cast<threadgroup half2 *>(
            tg_mem.kloop.As_f16[sg_k] + r * 64u + lane * 2u) = half2(fv);
      }
    } else {
      for (uint r = sg; r < p.rows; r += NSG_N) {
        device const float *xr = x_rot + ulong(r) * ulong(p.padded_k);
        const float2 fv = (col0 + 1u < p.k)
            ? *reinterpret_cast<device const float2 *>(xr + col0)
            : float2((col0 < p.k) ? xr[col0] : 0.0f, 0.0f);
        *reinterpret_cast<threadgroup half2 *>(
            tg_mem.kloop.As_f16[0] + r * 64u + lane * 2u) = half2(fv);
      }
    }
    if (sg_n_live) {
      const uint row = row0 + rn16;
      const uint w_dst = rn16 * 64u + half16 * 32u;
      if (row < p.n) {
        const uint tile_row = row0 / p.bn;
        const uint rn_in_tile = (row0 % p.bn) + rn16;
        const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
        const ulong c_off = tile_idx * (ulong(p.bn) * 32ul) +
                            ulong(rn_in_tile) * 32ul + ulong(half16 * 16u);
        const uint4 cw = *reinterpret_cast<device const uint4 *>(nax_codes + c_off);
        const uint ms_u = nax_ms[ulong(g) * ulong(p.padded_n) + ulong(row)];
        uint4 wu0, wu1;
        dsv41_unpack_mivfp4_swar_i8_u4(cw, ms_u, tg_mem.tg_lut, wu0, wu1);
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Ws_i8[sg] + w_dst + 0u) = wu0;
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Ws_i8[sg] + w_dst + 16u) = wu1;
        if (half16 == 0u) {
          tg_mem.kloop.tg_sc[sg][rn16] = omlx_m5_mivfp4_super_scale_f32(ms_u);
        }
      } else {
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Ws_i8[sg] + w_dst + 0u) = uint4(0u);
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Ws_i8[sg] + w_dst + 16u) = uint4(0u);
        if (half16 == 0u) {
          tg_mem.kloop.tg_sc[sg][rn16] = 0.0f;
        }
      }
    }
    if constexpr (NSG_N == 1u) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_n_live) {
      auto prod = op.template get_destination_cooperative_tensor<
          decltype(tA), decltype(tB), float>();
      op.run(tA, tB, prod);
      const uint elems = prod.get_capacity();
      for (uint i = 0u; i < elems; ++i) {
        if (prod.is_valid_element(i)) {
          const auto coord = prod.get_multidimensional_index(i);
          const uint c_l = uint(coord[0]);
          const uint r_l = uint(coord[1]);
          if (r_l < p.rows && c_l < rem_rows) {
            acc[i] = fma(tg_mem.kloop.tg_sc[sg][c_l], prod[i], acc[i]);
          }
        }
      }
    }
    if constexpr (NSG_N == 1u) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if constexpr (SK_SG == 1u) {
    if (sg_n_live) {
      auto lay = op.template get_destination_cooperative_tensor<
          decltype(tA), decltype(tB), float>();
      const uint elems = lay.get_capacity();
      for (uint i = 0u; i < elems; ++i) {
        if (lay.is_valid_element(i)) {
          const auto coord = lay.get_multidimensional_index(i);
          const uint c_l = uint(coord[0]);
          const uint r_l = uint(coord[1]);
          if (r_l < p.rows && c_l < rem_rows) {
            y[y_sk_off + ulong(r_l) * ulong(p.n) + ulong(row0 + c_l)] = acc[i];
          }
        }
      }
    }
  } else {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_n_live) {
      auto lay = op.template get_destination_cooperative_tensor<
          decltype(tA), decltype(tB), float>();
      const uint elems = lay.get_capacity();
      for (uint i = 0u; i < elems; ++i) {
        if (lay.is_valid_element(i)) {
          const auto coord = lay.get_multidimensional_index(i);
          const uint c_l = uint(coord[0]);
          const uint r_l = uint(coord[1]);
          if (r_l < p.rows && c_l < 16u) {
            tg_mem.tg_red[sg_n][sg_k][r_l * 16u + c_l] = acc[i];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_k == 0u && sg_n_live) {
      for (uint idx = lane; idx < p.rows * 16u; idx += 32u) {
        const uint r = idx >> 4u;
        const uint c = idx & 15u;
        if (c < rem_rows) {
          float s = tg_mem.tg_red[sg_n][0][idx];
          for (uint k = 1u; k < SK_SG; ++k) {
            s += tg_mem.tg_red[sg_n][k][idx];
          }
          y[y_sk_off + ulong(r) * ulong(p.n) + ulong(row0 + c)] = s;
        }
      }
    }
  }
}

} // namespace

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_splitk_reduce_f32(
    device const float *part [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant Dsv41SplitKReduceParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint idx4 = gid * 4u;
  if (idx4 + 3u < p.count) {
    float4 sum = float4(0.0f);
    for (uint sk = 0u; sk < p.split_k; ++sk) {
      sum += *reinterpret_cast<device const float4 *>(
          part + ulong(sk) * ulong(p.count) + ulong(idx4));
    }
    *reinterpret_cast<device float4 *>(y + ulong(idx4)) = sum;
  } else {
    for (uint i = idx4; i < p.count; ++i) {
      float sum = 0.0f;
      for (uint sk = 0u; sk < p.split_k; ++sk) {
        sum += part[ulong(sk) * ulong(p.count) + ulong(i)];
      }
      y[i] = sum;
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_splitk_reduce_swiglu_f32(
    device const float *part_g [[buffer(0)]],
    device const float *part_u [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant Dsv41SplitKReduceSwigluParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const uint idx4 = gid * 4u;
  if (idx4 + 3u < p.count) {
    float4 sg = float4(0.0f);
    float4 su = float4(0.0f);
    for (uint sk = 0u; sk < p.split_k; ++sk) {
      const ulong off = ulong(sk) * ulong(p.count) + ulong(idx4);
      sg += *reinterpret_cast<device const float4 *>(part_g + off);
      su += *reinterpret_cast<device const float4 *>(part_u + off);
    }
    *reinterpret_cast<device float4 *>(y + ulong(idx4)) = float4(
        mivt_dsv41_clamped_swiglu(sg.x, su.x, p.swiglu_limit),
        mivt_dsv41_clamped_swiglu(sg.y, su.y, p.swiglu_limit),
        mivt_dsv41_clamped_swiglu(sg.z, su.z, p.swiglu_limit),
        mivt_dsv41_clamped_swiglu(sg.w, su.w, p.swiglu_limit));
  } else {
    for (uint i = idx4; i < p.count; ++i) {
      float sg = 0.0f;
      float su = 0.0f;
      for (uint sk = 0u; sk < p.split_k; ++sk) {
        const ulong off = ulong(sk) * ulong(p.count) + ulong(i);
        sg += part_g[off];
        su += part_u[off];
      }
      y[i] = mivt_dsv41_clamped_swiglu(sg, su, p.swiglu_limit);
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_q8_g64_nax_smallm_f32(
    device const float *x [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]],
    device const bfloat *biases [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Dsv41Q8SmallMNaxParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint n0_sg = tg.x * 16u;
  const uint g_idx = tg.y;
  const uint sk_id = tg.z;
  if (p.rows == 0u || p.rows > 8u || p.split_k == 0u ||
      g_idx >= p.o_groups || n0_sg >= p.n_per_group || sk_id >= p.split_k) {
    return;
  }
  threadgroup Dsv41Q8NaxSmallMTg tg_mem;

  const uint rem_rows = min(16u, p.n_per_group - n0_sg);
  const uint w_row0 = g_idx * p.n_per_group + n0_sg;
  const uint k_groups = p.group_in >> 6u;
  const uint g_begin = (sk_id * k_groups) / p.split_k;
  const uint g_end = ((sk_id + 1u) * k_groups) / p.split_k;
  const uint k_row_stride = p.o_groups * p.group_in;
  const ulong x_base = ulong(g_idx) * ulong(p.group_in);
  const ulong y_sk_off = ulong(sk_id) * ulong(p.rows) * ulong(p.y_stride);

  for (uint r = p.rows; r < 8u; ++r) {
    *reinterpret_cast<threadgroup half2 *>(
        tg_mem.kloop.As[sg] + r * 64u + lane * 2u) = half2(0.0h);
  }

  constexpr auto desc = matmul2d_descriptor(
      8, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(
      tg_mem.kloop.As[sg], dextents<int32_t, 2>(64, 8));
  tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> tB_full(
      (device uchar *)(codes + ulong(w_row0) * ulong(p.q8_out_k)),
      dextents<int32_t, 2>(int(p.q8_out_k), int(rem_rows)));

  for (uint g = g_begin + sg; g < g_end; g += 4u) {
    const uint k0 = g * 64u;
    for (uint r = 0u; r < p.rows; ++r) {
      const float2 xv = *reinterpret_cast<device const float2 *>(
          x + ulong(r) * ulong(k_row_stride) + x_base + ulong(k0 + lane * 2u));
      const half2 ah = half2(xv);
      *reinterpret_cast<threadgroup half2 *>(
          tg_mem.kloop.As[sg] + r * 64u + lane * 2u) = ah;
      const float xs = simd_sum(float(ah.x) + float(ah.y));
      if (lane == 0u) {
        tg_mem.kloop.tg_xsum[sg][r] = xs;
      }
    }
    if (lane < 16u) {
      if (lane < rem_rows) {
        const ulong sb_off =
            ulong(w_row0 + lane) * ulong(p.groups_per_row) + ulong(g);
        tg_mem.kloop.tg_sc[sg][lane] = float(scales[sb_off]);
        tg_mem.kloop.tg_bi[sg][lane] = float(biases[sb_off]);
      } else {
        tg_mem.kloop.tg_sc[sg][lane] = 0.0f;
        tg_mem.kloop.tg_bi[sg][lane] = 0.0f;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto tB = tB_full.slice(int(k0), 0);
    auto prod = op.template get_destination_cooperative_tensor<
        decltype(tA), decltype(tB), float>();
    op.run(tA, tB, prod);
    const uint elems = prod.get_capacity();
    for (uint i = 0u; i < elems; ++i) {
      if (prod.is_valid_element(i)) {
        const auto coord = prod.get_multidimensional_index(i);
        const uint c_l = uint(coord[0]);
        const uint r_l = uint(coord[1]);
        if (r_l < p.rows && c_l < rem_rows) {
          const float sc = tg_mem.kloop.tg_sc[sg][c_l];
          const float bi = tg_mem.kloop.tg_bi[sg][c_l];
          const float xs = tg_mem.kloop.tg_xsum[sg][r_l];
          acc[i] = fma(sc, prod[i], fma(bi, xs, acc[i]));
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto tB_lay = tB_full.slice(0, 0);
  auto lay = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(tB_lay), float>();
  const uint elems = lay.get_capacity();
  for (uint i = 0u; i < elems; ++i) {
    if (lay.is_valid_element(i)) {
      const auto coord = lay.get_multidimensional_index(i);
      const uint c_l = uint(coord[0]);
      const uint r_l = uint(coord[1]);
      if (r_l < p.rows && c_l < 16u) {
        tg_mem.tg_red[sg][r_l * 16u + c_l] = acc[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    for (uint idx = lane; idx < p.rows * 16u; idx += 32u) {
      const uint r = idx >> 4u;
      const uint c = idx & 15u;
      if (c < rem_rows) {
        const float s = tg_mem.tg_red[0][idx] + tg_mem.tg_red[1][idx] +
                        tg_mem.tg_red[2][idx] + tg_mem.tg_red[3][idx];
        y[y_sk_off + ulong(r) * ulong(p.y_stride) + ulong(w_row0 + c)] = s;
      }
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_q8_g64_nax_m32_bn64_smallm_f32(
    device const float *x [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]],
    device const bfloat *biases [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Dsv41Q8SmallMNaxParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint TILE_N = 32u;
  constexpr uint NSG_N = 2u;
  constexpr uint SK_SG = 2u;
  constexpr uint BN = NSG_N * TILE_N;
  const uint sg_n = sg % NSG_N;
  const uint sg_k = sg / NSG_N;
  const uint n0_tg = tg.x * BN;
  const uint n0_sg = n0_tg + sg_n * TILE_N;
  const uint g_idx = tg.y;
  const uint sk_id = tg.z;
  if (p.rows == 0u || p.rows > 8u || p.split_k == 0u ||
      g_idx >= p.o_groups || n0_tg >= p.n_per_group || sk_id >= p.split_k) {
    return;
  }
  threadgroup Dsv41Q8NaxM32Bn64Tg tg_mem;

  const bool sg_n_live = (n0_sg < p.n_per_group);
  const uint rem_rows = sg_n_live ? min(TILE_N, p.n_per_group - n0_sg) : 0u;
  const uint w_row0 = g_idx * p.n_per_group + n0_sg;
  const uint k_groups = p.group_in >> 6u;
  const uint g_begin = (sk_id * k_groups) / p.split_k;
  const uint g_end = ((sk_id + 1u) * k_groups) / p.split_k;
  const uint k_row_stride = p.o_groups * p.group_in;
  const ulong x_base = ulong(g_idx) * ulong(p.group_in);
  const ulong y_sk_off = ulong(sk_id) * ulong(p.rows) * ulong(p.y_stride);

  for (uint r = p.rows + sg_n; r < 8u; r += NSG_N) {
    *reinterpret_cast<threadgroup half2 *>(
        tg_mem.kloop.As[sg_k] + r * 64u + lane * 2u) = half2(0.0h);
  }

  constexpr auto desc = matmul2d_descriptor(
      8, TILE_N, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  float acc[16];
  for (uint i = 0u; i < 16u; ++i) acc[i] = 0.0f;

  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(
      tg_mem.kloop.As[sg_k], dextents<int32_t, 2>(64, 8));
  tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> tB_full(
      (device uchar *)(codes + ulong(sg_n_live ? w_row0 : 0u) * ulong(p.q8_out_k)),
      dextents<int32_t, 2>(int(p.q8_out_k), int(sg_n_live ? rem_rows : TILE_N)));

  for (uint g_base = g_begin; g_base < g_end; g_base += SK_SG) {
    const uint g = g_base + sg_k;
    const bool g_live = (g < g_end);
    if (g_live) {
      const uint k0 = g * 64u;
      for (uint r = sg_n; r < p.rows; r += NSG_N) {
        const float2 xv = *reinterpret_cast<device const float2 *>(
            x + ulong(r) * ulong(k_row_stride) + x_base + ulong(k0 + lane * 2u));
        const half2 ah = half2(xv);
        *reinterpret_cast<threadgroup half2 *>(
            tg_mem.kloop.As[sg_k] + r * 64u + lane * 2u) = ah;
        const float xs = simd_sum(float(ah.x) + float(ah.y));
        if (lane == 0u) tg_mem.kloop.tg_xsum[sg_k][r] = xs;
      }
      if (sg_n_live && lane < rem_rows) {
        const ulong sb_off =
            ulong(w_row0 + lane) * ulong(p.groups_per_row) + ulong(g);
        tg_mem.kloop.tg_sc[sg][lane] = float(scales[sb_off]);
        tg_mem.kloop.tg_bi[sg][lane] = float(biases[sb_off]);
      } else {
        tg_mem.kloop.tg_sc[sg][lane] = 0.0f;
        tg_mem.kloop.tg_bi[sg][lane] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g_live && sg_n_live) {
      const uint k0 = g * 64u;
      auto tB = tB_full.slice(int(k0), 0);
      auto prod = op.template get_destination_cooperative_tensor<
          decltype(tA), decltype(tB), float>();
      op.run(tA, tB, prod);
      const uint elems = prod.get_capacity();
      for (uint i = 0u; i < elems; ++i) {
        if (prod.is_valid_element(i)) {
          const auto coord = prod.get_multidimensional_index(i);
          const uint c_l = uint(coord[0]);
          const uint r_l = uint(coord[1]);
          if (r_l < p.rows && c_l < rem_rows) {
            const float sc = tg_mem.kloop.tg_sc[sg][c_l];
            const float bi = tg_mem.kloop.tg_bi[sg][c_l];
            const float xs = tg_mem.kloop.tg_xsum[sg_k][r_l];
            acc[i] = fma(sc, prod[i], fma(bi, xs, acc[i]));
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_n_live) {
    auto tB_lay = tB_full.slice(0, 0);
    auto lay = op.template get_destination_cooperative_tensor<
        decltype(tA), decltype(tB_lay), float>();
    const uint elems = lay.get_capacity();
    for (uint i = 0u; i < elems; ++i) {
      if (lay.is_valid_element(i)) {
        const auto coord = lay.get_multidimensional_index(i);
        const uint c_l = uint(coord[0]);
        const uint r_l = uint(coord[1]);
        if (r_l < p.rows && c_l < TILE_N) {
          tg_mem.tg_red[sg_n][sg_k][r_l * TILE_N + c_l] = acc[i];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_k == 0u && sg_n_live) {
    for (uint idx = lane; idx < p.rows * TILE_N; idx += 32u) {
      const uint r = idx / TILE_N;
      const uint c = idx % TILE_N;
      if (c < rem_rows) {
        const float s = tg_mem.tg_red[sg_n][0][idx] +
                        tg_mem.tg_red[sg_n][1][idx];
        y[y_sk_off + ulong(r) * ulong(p.y_stride) + ulong(w_row0 + c)] = s;
      }
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_smallm_nax_f32(
    device const float *x_rot [[buffer(0)]],
    device const uchar *nax_codes [[buffer(1)]],
    device const uint *nax_ms [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Dsv41Mivfp4SmallMNaxParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup Dsv41Mivfp4SwarI8SmallMTg<1u, 4u> tg_mem;
  dsv41_mivfp4_swar_i8_smallm_impl<1u, 4u>(
      x_rot, nax_codes, nax_ms, y, p, tg_mem, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_smallm_nax_bn64_f32(
    device const float *x_rot [[buffer(0)]],
    device const uchar *nax_codes [[buffer(1)]],
    device const uint *nax_ms [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Dsv41Mivfp4SmallMNaxParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup Dsv41Mivfp4SwarI8SmallMTg<4u, 1u> tg_mem;
  dsv41_mivfp4_swar_i8_smallm_impl<4u, 1u>(
      x_rot, nax_codes, nax_ms, y, p, tg_mem, tid, lane, sg, tg);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_gate_up_swiglu_smallm_nax_f32(
    device const float *x_rot [[buffer(0)]],
    device const uchar *w1_codes [[buffer(1)]],
    device const uint *w1_ms [[buffer(2)]],
    device const uchar *w3_codes [[buffer(3)]],
    device const uint *w3_ms [[buffer(4)]],
    device float *y_out [[buffer(5)]],
    device float *part_u [[buffer(6)]],
    constant Dsv41Mivfp4SwigluSmallMNaxParams &p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = tg.x * 16u;
  const uint sk_id = tg.z;
  if (p.rows == 0u || p.rows > 8u || p.split_k == 0u ||
      row0 >= p.n || sk_id >= p.split_k) {
    return;
  }
  threadgroup Dsv41Mivfp4SwSwarI8SmallMTg tg_mem;
  dsv41_init_swar_gauss_lut(tg_mem.tg_lut, tid, 128u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint rem_rows = min(16u, p.n - row0);
  const uint groups = p.padded_k >> 6u;
  const uint g_begin = (sk_id * groups) / p.split_k;
  const uint g_end = ((sk_id + 1u) * groups) / p.split_k;
  const uint pi_k = dsv41_pi64(lane * 2u);
  const uint rn16 = lane >> 1u;
  const uint half16 = lane & 1u;
  const uint row = row0 + rn16;
  const bool row_ok = (row < p.n);
  const uint tile_row = row0 / p.bn;
  const uint rn_in_tile = (row0 % p.bn) + rn16;
  const uint w_dst = rn16 * 64u + half16 * 32u;
  const ulong y_sk_off = ulong(sk_id) * ulong(p.rows) * ulong(p.n);

  for (uint r = p.rows; r < 8u; ++r) {
    *reinterpret_cast<threadgroup half2 *>(
        tg_mem.kloop.As_f16[sg] + r * 64u + lane * 2u) = half2(0.0h);
  }
  constexpr auto desc = matmul2d_descriptor(
      8, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(
      tg_mem.kloop.As_f16[sg], dextents<int32_t, 2>(64, 8));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
      tg_mem.kloop.Ws_i8[sg], dextents<int32_t, 2>(64, 16));
  float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (uint g = g_begin + sg; g < g_end; g += 4u) {
    const uint col0 = g * 64u + pi_k;
    for (uint r = 0u; r < p.rows; ++r) {
      device const float *xr = x_rot + ulong(r) * ulong(p.padded_k);
      const float2 fv = (col0 + 1u < p.k)
          ? *reinterpret_cast<device const float2 *>(xr + col0)
          : float2((col0 < p.k) ? xr[col0] : 0.0f, 0.0f);
      *reinterpret_cast<threadgroup half2 *>(
          tg_mem.kloop.As_f16[sg] + r * 64u + lane * 2u) = half2(fv);
    }
    const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
    const ulong c_off = tile_idx * (ulong(p.bn) * 32ul) +
                        ulong(rn_in_tile) * 32ul + ulong(half16 * 16u);
    const ulong ms_off = ulong(g) * ulong(p.padded_n) + ulong(row);
    if (row_ok) {
      const uint4 cw = *reinterpret_cast<device const uint4 *>(w1_codes + c_off);
      const uint ms_u = w1_ms[ms_off];
      uint4 wu0, wu1;
      dsv41_unpack_mivfp4_swar_i8_u4(cw, ms_u, tg_mem.tg_lut, wu0, wu1);
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Ws_i8[sg] + w_dst + 0u) = wu0;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Ws_i8[sg] + w_dst + 16u) = wu1;
      if (half16 == 0u) {
        tg_mem.kloop.tg_sc[sg][rn16] = omlx_m5_mivfp4_super_scale_f32(ms_u);
      }
    } else {
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Ws_i8[sg] + w_dst + 0u) = uint4(0u);
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Ws_i8[sg] + w_dst + 16u) = uint4(0u);
      if (half16 == 0u) {
        tg_mem.kloop.tg_sc[sg][rn16] = 0.0f;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto prod = op.template get_destination_cooperative_tensor<
          decltype(tA), decltype(tB), float>();
      op.run(tA, tB, prod);
      const uint elems = prod.get_capacity();
      for (uint i = 0u; i < elems; ++i) {
        if (prod.is_valid_element(i)) {
          const auto coord = prod.get_multidimensional_index(i);
          const uint c_l = uint(coord[0]);
          const uint r_l = uint(coord[1]);
          if (r_l < p.rows && c_l < rem_rows) {
            acc_g[i] = fma(tg_mem.kloop.tg_sc[sg][c_l], prod[i], acc_g[i]);
          }
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row_ok) {
      const uint4 cw = *reinterpret_cast<device const uint4 *>(w3_codes + c_off);
      const uint ms_u = w3_ms[ms_off];
      uint4 wu0, wu1;
      dsv41_unpack_mivfp4_swar_i8_u4(cw, ms_u, tg_mem.tg_lut, wu0, wu1);
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Ws_i8[sg] + w_dst + 0u) = wu0;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Ws_i8[sg] + w_dst + 16u) = wu1;
      if (half16 == 0u) {
        tg_mem.kloop.tg_sc[sg][rn16] = omlx_m5_mivfp4_super_scale_f32(ms_u);
      }
    } else {
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Ws_i8[sg] + w_dst + 0u) = uint4(0u);
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Ws_i8[sg] + w_dst + 16u) = uint4(0u);
      if (half16 == 0u) {
        tg_mem.kloop.tg_sc[sg][rn16] = 0.0f;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto prod = op.template get_destination_cooperative_tensor<
          decltype(tA), decltype(tB), float>();
      op.run(tA, tB, prod);
      const uint elems = prod.get_capacity();
      for (uint i = 0u; i < elems; ++i) {
        if (prod.is_valid_element(i)) {
          const auto coord = prod.get_multidimensional_index(i);
          const uint c_l = uint(coord[0]);
          const uint r_l = uint(coord[1]);
          if (r_l < p.rows && c_l < rem_rows) {
            acc_u[i] = fma(tg_mem.kloop.tg_sc[sg][c_l], prod[i], acc_u[i]);
          }
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto lay = op.template get_destination_cooperative_tensor<
      decltype(tA), decltype(tB), float>();
  const uint elems = lay.get_capacity();
  for (uint i = 0u; i < elems; ++i) {
    if (lay.is_valid_element(i)) {
      const auto coord = lay.get_multidimensional_index(i);
      const uint c_l = uint(coord[0]);
      const uint r_l = uint(coord[1]);
      if (r_l < p.rows && c_l < 16u) {
        tg_mem.red.g[sg][r_l * 16u + c_l] = acc_g[i];
        tg_mem.red.u[sg][r_l * 16u + c_l] = acc_u[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    for (uint idx = lane; idx < p.rows * 16u; idx += 32u) {
      const uint r = idx >> 4u;
      const uint c = idx & 15u;
      if (c < rem_rows) {
        const float gv = tg_mem.red.g[0][idx] + tg_mem.red.g[1][idx] +
                         tg_mem.red.g[2][idx] + tg_mem.red.g[3][idx];
        const float uv = tg_mem.red.u[0][idx] + tg_mem.red.u[1][idx] +
                         tg_mem.red.u[2][idx] + tg_mem.red.u[3][idx];
        const ulong off = y_sk_off + ulong(r) * ulong(p.n) + ulong(row0 + c);
        if (p.split_k == 1u) {
          y_out[off] = mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit);
        } else {
          y_out[off] = gv;
          part_u[off] = uv;
        }
      }
    }
  }
}

// ============================================================================
// Stage S3-D-3: Prefill-Tiled Zero-TG-SRAM HC Mix-Proj & Direct Linear Kernels
// ============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_hc_mix_proj_prefill_f32(
    device const float *h_stream [[buffer(0)]],
    device const float *hc_fn [[buffer(1)]],
    device float2 *part_out [[buffer(2)]],
    constant Dsv41HcMixProjParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x;
  const uint split = tg.y;
  if (row >= p.rows || split >= 4u) {
    return;
  }
  const uint vec4_n = p.hc_dim >> 2u;
  const uint i0 = (vec4_n * split) >> 2u;
  const uint i1 = (vec4_n * (split + 1u)) >> 2u;
  device const float4 *h4 =
      reinterpret_cast<device const float4 *>(h_stream + ulong(row) * ulong(p.hc_dim));
  device const float4 *w4 = reinterpret_cast<device const float4 *>(hc_fn);

  if (p.mix_hc == 24u) {
    const uint m0 = sg * 6u;
    float sum_h2 = 0.0f;
    float dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f, dt3 = 0.0f, dt4 = 0.0f, dt5 = 0.0f;
    device const float4 *w0 = w4 + ulong(m0 + 0u) * ulong(vec4_n);
    device const float4 *w1 = w4 + ulong(m0 + 1u) * ulong(vec4_n);
    device const float4 *w2 = w4 + ulong(m0 + 2u) * ulong(vec4_n);
    device const float4 *w3 = w4 + ulong(m0 + 3u) * ulong(vec4_n);
    device const float4 *w4p = w4 + ulong(m0 + 4u) * ulong(vec4_n);
    device const float4 *w5 = w4 + ulong(m0 + 5u) * ulong(vec4_n);
    for (uint i = i0 + lane; i < i1; i += 32u) {
      const float4 hv = h4[i];
      sum_h2 += dot(hv, hv);
      dt0 += dot(hv, w0[i]);
      dt1 += dot(hv, w1[i]);
      dt2 += dot(hv, w2[i]);
      dt3 += dot(hv, w3[i]);
      dt4 += dot(hv, w4p[i]);
      dt5 += dot(hv, w5[i]);
    }
    const float tot_h2 = simd_sum(sum_h2);
    const float t0 = simd_sum(dt0);
    const float t1 = simd_sum(dt1);
    const float t2 = simd_sum(dt2);
    const float t3 = simd_sum(dt3);
    const float t4 = simd_sum(dt4);
    const float t5 = simd_sum(dt5);
    if (lane == 0u) {
      const ulong base = ulong(row) * 24ul;
      part_out[(base + ulong(m0 + 0u)) * 4ul + ulong(split)] = float2(tot_h2, t0);
      part_out[(base + ulong(m0 + 1u)) * 4ul + ulong(split)] = float2(tot_h2, t1);
      part_out[(base + ulong(m0 + 2u)) * 4ul + ulong(split)] = float2(tot_h2, t2);
      part_out[(base + ulong(m0 + 3u)) * 4ul + ulong(split)] = float2(tot_h2, t3);
      part_out[(base + ulong(m0 + 4u)) * 4ul + ulong(split)] = float2(tot_h2, t4);
      part_out[(base + ulong(m0 + 5u)) * 4ul + ulong(split)] = float2(tot_h2, t5);
    }
    return;
  }

  for (uint m = sg; m < p.mix_hc; m += 4u) {
    device const float4 *wm = w4 + ulong(m) * ulong(vec4_n);
    float sum_h2 = 0.0f;
    float sum_dt = 0.0f;
    for (uint i = i0 + lane; i < i1; i += 32u) {
      const float4 hv = h4[i];
      sum_h2 += dot(hv, hv);
      sum_dt += dot(hv, wm[i]);
    }
    const float tot_h2 = simd_sum(sum_h2);
    const float tot_dt = simd_sum(sum_dt);
    if (lane == 0u) {
      part_out[(ulong(row) * ulong(p.mix_hc) + ulong(m)) * 4ul + ulong(split)] =
          float2(tot_h2, tot_dt);
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_direct_linear_prefill_f32(
    device const float *x [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant Dsv41DirectLinearParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint out0 = tg.x * 8u + sg * 2u;
  const uint row0 = tg.y * 8u;
  if (row0 >= p.rows || out0 >= p.n) {
    return;
  }
  const uint valid_r = min(8u, p.rows - row0);
  const uint valid_c = min(2u, p.n - out0);
  const uint k4 = p.k >> 2u;
  device const float4 *x4 = reinterpret_cast<device const float4 *>(x);

  float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
  float a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;
  float a40 = 0.0f, a41 = 0.0f, a50 = 0.0f, a51 = 0.0f;
  float a60 = 0.0f, a61 = 0.0f, a70 = 0.0f, a71 = 0.0f;

  if (p.is_f32 != 0u) {
    device const float4 *wf4 =
        reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(weights));
    for (uint c4 = lane; c4 < k4; c4 += 32u) {
      const float4 w0 = wf4[ulong(out0) * ulong(k4) + ulong(c4)];
      const float4 w1 = (valid_c > 1u) ? wf4[ulong(out0 + 1u) * ulong(k4) + ulong(c4)] : float4(0.0f);
      if (0u < valid_r) { const float4 xv = x4[ulong(row0 + 0u) * ulong(k4) + ulong(c4)]; a00 += dot(xv, w0); a01 += dot(xv, w1); }
      if (1u < valid_r) { const float4 xv = x4[ulong(row0 + 1u) * ulong(k4) + ulong(c4)]; a10 += dot(xv, w0); a11 += dot(xv, w1); }
      if (2u < valid_r) { const float4 xv = x4[ulong(row0 + 2u) * ulong(k4) + ulong(c4)]; a20 += dot(xv, w0); a21 += dot(xv, w1); }
      if (3u < valid_r) { const float4 xv = x4[ulong(row0 + 3u) * ulong(k4) + ulong(c4)]; a30 += dot(xv, w0); a31 += dot(xv, w1); }
      if (4u < valid_r) { const float4 xv = x4[ulong(row0 + 4u) * ulong(k4) + ulong(c4)]; a40 += dot(xv, w0); a41 += dot(xv, w1); }
      if (5u < valid_r) { const float4 xv = x4[ulong(row0 + 5u) * ulong(k4) + ulong(c4)]; a50 += dot(xv, w0); a51 += dot(xv, w1); }
      if (6u < valid_r) { const float4 xv = x4[ulong(row0 + 6u) * ulong(k4) + ulong(c4)]; a60 += dot(xv, w0); a61 += dot(xv, w1); }
      if (7u < valid_r) { const float4 xv = x4[ulong(row0 + 7u) * ulong(k4) + ulong(c4)]; a70 += dot(xv, w0); a71 += dot(xv, w1); }
    }
  } else {
    device const bfloat *wb = reinterpret_cast<device const bfloat *>(weights);
    for (uint c4 = lane; c4 < k4; c4 += 32u) {
      const ulong c = ulong(c4) * 4ul;
      const ulong off0 = ulong(out0) * ulong(p.k) + c;
      const float4 w0 = float4(float(wb[off0]), float(wb[off0 + 1ul]),
                               float(wb[off0 + 2ul]), float(wb[off0 + 3ul]));
      float4 w1 = float4(0.0f);
      if (valid_c > 1u) {
        const ulong off1 = ulong(out0 + 1u) * ulong(p.k) + c;
        w1 = float4(float(wb[off1]), float(wb[off1 + 1ul]),
                    float(wb[off1 + 2ul]), float(wb[off1 + 3ul]));
      }
      if (0u < valid_r) { const float4 xv = x4[ulong(row0 + 0u) * ulong(k4) + ulong(c4)]; a00 += dot(xv, w0); a01 += dot(xv, w1); }
      if (1u < valid_r) { const float4 xv = x4[ulong(row0 + 1u) * ulong(k4) + ulong(c4)]; a10 += dot(xv, w0); a11 += dot(xv, w1); }
      if (2u < valid_r) { const float4 xv = x4[ulong(row0 + 2u) * ulong(k4) + ulong(c4)]; a20 += dot(xv, w0); a21 += dot(xv, w1); }
      if (3u < valid_r) { const float4 xv = x4[ulong(row0 + 3u) * ulong(k4) + ulong(c4)]; a30 += dot(xv, w0); a31 += dot(xv, w1); }
      if (4u < valid_r) { const float4 xv = x4[ulong(row0 + 4u) * ulong(k4) + ulong(c4)]; a40 += dot(xv, w0); a41 += dot(xv, w1); }
      if (5u < valid_r) { const float4 xv = x4[ulong(row0 + 5u) * ulong(k4) + ulong(c4)]; a50 += dot(xv, w0); a51 += dot(xv, w1); }
      if (6u < valid_r) { const float4 xv = x4[ulong(row0 + 6u) * ulong(k4) + ulong(c4)]; a60 += dot(xv, w0); a61 += dot(xv, w1); }
      if (7u < valid_r) { const float4 xv = x4[ulong(row0 + 7u) * ulong(k4) + ulong(c4)]; a70 += dot(xv, w0); a71 += dot(xv, w1); }
    }
  }

  #define EMIT_ROW(R_IDX, V0, V1)                                              \
    if (R_IDX < valid_r) {                                                     \
      const float s0 = simd_sum(V0);                                           \
      const float s1 = simd_sum(V1);                                           \
      if (lane == 0u) {                                                        \
        const ulong y_off = ulong(row0 + R_IDX) * ulong(p.n) + ulong(out0);    \
        y[y_off] = s0 * p.out_scale;                                           \
        if (valid_c > 1u) {                                                    \
          y[y_off + 1ul] = s1 * p.out_scale;                                   \
        }                                                                      \
      }                                                                        \
    }
  EMIT_ROW(0u, a00, a01)
  EMIT_ROW(1u, a10, a11)
  EMIT_ROW(2u, a20, a21)
  EMIT_ROW(3u, a30, a31)
  EMIT_ROW(4u, a40, a41)
  EMIT_ROW(5u, a50, a51)
  EMIT_ROW(6u, a60, a61)
  EMIT_ROW(7u, a70, a71)
  #undef EMIT_ROW
}

// ============================================================================
// 8. Stage S3-E Kernels: FP16 NAX Indexer, Radix-256 Compact, CSA2 K16,
//    and Verify Split Bucketizer
// ============================================================================

inline half4 dsv41_bf16_ptr_to_h4(device const bfloat *p) {
  const ushort4 u = *reinterpret_cast<device const ushort4 *>(p);
  return half4(clamp(float4(float(as_type<bfloat>(u.x)),
                            float(as_type<bfloat>(u.y)),
                            float(as_type<bfloat>(u.z)),
                            float(as_type<bfloat>(u.w))),
                     float4(-65504.0f), float4(65504.0f)));
}

struct Dsv41IndexerNaxBt2Tg {
  union {
    struct {
      alignas(16) half Qs[64u * 32u]; // 4,096 B (2 tokens x 32 heads x 32 dim)
      alignas(16) half Ks[64u * 32u]; // 4,096 B (64 keys x 32 dim)
    } kl;                             // 8,192 B
    alignas(16) float D[32u * 64u];   // 8,192 B
  };
  float W[2u * 32u];                  //   256 B
};
static_assert(sizeof(Dsv41IndexerNaxBt2Tg) == 8448ul,
              "Dsv41IndexerNaxBt2Tg must be 8,448 B (<= 10 KiB)");

// Dense FP16 Apple10 NAX Indexer Score: BT=2 tokens x BN=64 keys, C_LOOP=4 (256 keys/TG).
[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_indexer_score_nax_fp16_bt2(
    device const half *q_idx_f16 [[buffer(0)]],
    device const bfloat *index_k_cache [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *scores_out [[buffer(3)]],
    constant Dsv41IndexerScoreNaxParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint c_base_tg = tg.x * 256u;
  const uint tok0 = tg.y * 2u;
  const uint rows = p.bsz * p.seq_len;
  if (c_base_tg >= p.score_cols || tok0 >= rows || p.inh != 32u || p.ihd != 128u) {
    return;
  }
  const uint tok1 = tok0 + 1u;
  const bool has_t1 = (tok1 < rows);
  const uint b0 = tok0 / p.seq_len;
  const uint t0 = tok0 % p.seq_len;
  const uint pos0 = p.start_pos + t0;
  const uint clen0 = (pos0 + 1u) / p.ratio;
  const uint clen1 = has_t1 ? ((p.start_pos + (tok1 % p.seq_len) + 1u) / p.ratio) : 0u;
  const uint max_clen = has_t1 ? max(clen0, clen1) : clen0;

  // All 2-token pairs in a single-batch strip share batch index b0.
  const ulong k_b_base = ulong(b0) * ulong(p.max_compress_len);
  const ulong q_tok0_base = ulong(tok0) * 32ul * 128ul;
  const ulong q_tok1_base = ulong(tok1) * 32ul * 128ul;
  const ulong out0_base = ulong(tok0) * ulong(p.score_cols);
  const ulong out1_base = ulong(tok1) * ulong(p.score_cols);

  threadgroup Dsv41IndexerNaxBt2Tg tg_mem;
  if (tid < 32u) {
    tg_mem.W[tid] = weights[ulong(tok0) * 32ul + ulong(tid)];
  } else if (tid < 64u && has_t1) {
    const uint h = tid - 32u;
    tg_mem.W[32u + h] = weights[ulong(tok1) * 32ul + ulong(h)];
  }

  constexpr auto desc_idx_m = matmul2d_descriptor(
      16, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply);
  constexpr auto desc_idx_a = matmul2d_descriptor(
      16, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_idx_m, execution_simdgroup> op_idx_m;
  matmul2d<desc_idx_a, execution_simdgroup> op_idx_a;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(
      tg_mem.kl.Qs, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(
      tg_mem.kl.Ks, dextents<int32_t, 2>(32, 64));

  const uint sg_t = sg >> 2u;          // 0 or 1
  const uint sg_h = (sg >> 1u) & 1u;   // 0 or 1
  const uint sg_c = sg & 1u;           // 0 or 1
  auto q_sl = tQ.slice(0, int(sg_t * 32u + sg_h * 16u));
  auto k_sl = tK.slice(0, int(sg_c * 32u));

  const uint r_base = tid >> 3u;       // 0..31
  const uint c4 = (tid & 7u) * 4u;     // 0, 4, ..., 28

  for (uint c_sub = 0u; c_sub < 4u; ++c_sub) {
    const uint c0 = c_base_tg + c_sub * 64u;
    if (c0 >= p.score_cols) {
      break;
    }
    if (c0 >= max_clen) {
      if (tid < 64u && (c0 + tid) < p.score_cols) {
        scores_out[out0_base + ulong(c0 + tid)] = -INFINITY;
        if (has_t1) {
          scores_out[out1_base + ulong(c0 + tid)] = -INFINITY;
        }
      }
      continue;
    }

    auto acc = op_idx_m.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(q_sl)>,
        remove_addrspace_t<decltype(k_sl)>, float>();

    for (uint kd = 0u; kd < 128u; kd += 32u) {
      const uint d0 = kd + c4;
      // Load Q[tok0, r_base, d0..d0+3] and Q[tok1, r_base, d0..d0+3]
      *reinterpret_cast<threadgroup half4 *>(tg_mem.kl.Qs + r_base * 32u + c4) =
          *reinterpret_cast<device const half4 *>(
              q_idx_f16 + q_tok0_base + ulong(r_base) * 128ul + ulong(d0));
      if (has_t1) {
        *reinterpret_cast<threadgroup half4 *>(tg_mem.kl.Qs + (32u + r_base) * 32u + c4) =
            *reinterpret_cast<device const half4 *>(
                q_idx_f16 + q_tok1_base + ulong(r_base) * 128ul + ulong(d0));
      } else {
        *reinterpret_cast<threadgroup half4 *>(tg_mem.kl.Qs + (32u + r_base) * 32u + c4) =
            half4(0.0h);
      }
      // Load K[c0 + r_base, d0..d0+3] and K[c0 + r_base + 32, d0..d0+3]
      {
        const uint c_idx0 = c0 + r_base;
        half4 kv0 = half4(0.0h);
        if (c_idx0 < max_clen && c_idx0 < p.total_c) {
          kv0 = dsv41_bf16_ptr_to_h4(
              index_k_cache + (k_b_base + ulong(c_idx0)) * 128ul + ulong(d0));
        }
        *reinterpret_cast<threadgroup half4 *>(tg_mem.kl.Ks + r_base * 32u + c4) = kv0;
      }
      {
        const uint c_idx1 = c0 + r_base + 32u;
        half4 kv1 = half4(0.0h);
        if (c_idx1 < max_clen && c_idx1 < p.total_c) {
          kv1 = dsv41_bf16_ptr_to_h4(
              index_k_cache + (k_b_base + ulong(c_idx1)) * 128ul + ulong(d0));
        }
        *reinterpret_cast<threadgroup half4 *>(tg_mem.kl.Ks + (r_base + 32u) * 32u + c4) = kv1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (kd == 0u) {
        op_idx_m.run(q_sl, k_sl, acc);
      } else {
        op_idx_a.run(q_sl, k_sl, acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tD(
        tg_mem.D, dextents<int32_t, 2>(64, 32));
    // Token 0 store & reduce
    if (sg_t == 0u) {
      acc.store(tD.slice(int(sg_c * 32u), int(sg_h * 16u)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u && (c0 + tid) < p.score_cols) {
      if ((c0 + tid) >= clen0 || (c0 + tid) >= p.total_c) {
        scores_out[out0_base + ulong(c0 + tid)] = -INFINITY;
      } else {
        float sum = 0.0f;
        for (uint h = 0u; h < 32u; ++h) {
          sum += max(0.0f, tg_mem.D[h * 64u + tid]) * tg_mem.W[h];
        }
        scores_out[out0_base + ulong(c0 + tid)] = sum;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Token 1 store & reduce
    if (has_t1) {
      if (sg_t == 1u) {
        acc.store(tD.slice(int(sg_c * 32u), int(sg_h * 16u)));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 64u && (c0 + tid) < p.score_cols) {
        if ((c0 + tid) >= clen1 || (c0 + tid) >= p.total_c) {
          scores_out[out1_base + ulong(c0 + tid)] = -INFINITY;
        } else {
          float sum = 0.0f;
          for (uint h = 0u; h < 32u; ++h) {
            sum += max(0.0f, tg_mem.D[h * 64u + tid]) * tg_mem.W[32u + h];
          }
          scores_out[out1_base + ulong(c0 + tid)] = sum;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

struct Dsv41IndexerNaxCandTg {
  union {
    struct {
      alignas(16) half Qs[32u * 32u]; // 2,048 B
      alignas(16) half Ks[64u * 32u]; // 4,096 B
    } kl;                             // 6,144 B
    alignas(16) float D[32u * 64u];   // 8,192 B
  };
  float W[32u];                       //   128 B
  uint blk_ids[8u];                   //    32 B
  uint c_real[64u];                   //   256 B
};
static_assert(sizeof(Dsv41IndexerNaxCandTg) == 8608ul,
              "Dsv41IndexerNaxCandTg must be 8,608 B (<= 10 KiB)");

// Compact-Candidate Gather (or seq_len=1 dense) FP16 Apple10 NAX Indexer Score.
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_indexer_score_nax_fp16_cand(
    device const half *q_idx_f16 [[buffer(0)]],
    device const bfloat *index_k_cache [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device const uint *cand_block_ids [[buffer(3)]],
    device const uint *cand_block_counts [[buffer(4)]],
    device float *scores_out [[buffer(5)]],
    constant Dsv41IndexerScoreNaxParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint c_base_tg = tg.x * 256u;
  const uint tok = tg.y;
  const uint rows = p.bsz * p.seq_len;
  if (c_base_tg >= p.score_cols || tok >= rows || p.inh != 32u || p.ihd != 128u) {
    return;
  }
  const uint b = tok / p.seq_len;
  const uint t = tok % p.seq_len;
  const uint pos = p.start_pos + t;
  const uint clen = (pos + 1u) / p.ratio;
  const bool compact = (p.use_cand_ids != 0u);
  const uint n_blks = compact ? cand_block_counts[tok] : 0u;
  const uint n_valid = compact ? min(p.score_cols, n_blks * p.block_size) : clen;
  const ulong out_tok_base = ulong(tok) * ulong(p.score_cols);

  threadgroup Dsv41IndexerNaxCandTg tg_mem;
  if (tid < 32u) {
    tg_mem.W[tid] = weights[ulong(tok) * 32ul + ulong(tid)];
  }

  constexpr auto desc_idx_m = matmul2d_descriptor(
      16, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply);
  constexpr auto desc_idx_a = matmul2d_descriptor(
      16, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_idx_m, execution_simdgroup> op_idx_m;
  matmul2d<desc_idx_a, execution_simdgroup> op_idx_a;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(
      tg_mem.kl.Qs, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(
      tg_mem.kl.Ks, dextents<int32_t, 2>(32, 64));

  const uint sg_h = sg >> 1u;
  const uint sg_c = sg & 1u;
  auto q_sl = tQ.slice(0, int(sg_h * 16u));
  auto k_sl = tK.slice(0, int(sg_c * 32u));

  const ulong q_tok_base = ulong(tok) * 32ul * 128ul;
  const ulong k_b_base = ulong(b) * ulong(p.max_compress_len);
  const ulong cb_base = ulong(tok) * ulong(p.topk_blocks);
  const uint r_base = tid >> 3u;     // 0..15
  const uint c4 = (tid & 7u) * 4u;   // 0, 4, ..., 28

  for (uint c_sub = 0u; c_sub < 4u; ++c_sub) {
    const uint c0 = c_base_tg + c_sub * 64u;
    if (c0 >= p.score_cols) {
      break;
    }
    if (c0 >= n_valid) {
      if (tid < 64u && (c0 + tid) < p.score_cols) {
        scores_out[out_tok_base + ulong(c0 + tid)] = -INFINITY;
      }
      continue;
    }

    if (compact) {
      if (p.block_size == 8u) {
        if (tid < 8u) {
          const uint b_idx = (c0 >> 3u) + tid;
          tg_mem.blk_ids[tid] =
              (b_idx < n_blks) ? cand_block_ids[cb_base + ulong(b_idx)] : 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
          const uint blk = tg_mem.blk_ids[tid >> 3u];
          const uint pos_r = (blk != 0xFFFFFFFFu && (c0 + tid) < n_valid)
                                 ? (blk * 8u + (tid & 7u))
                                 : 0xFFFFFFFFu;
          tg_mem.c_real[tid] =
              (pos_r < clen && pos_r < p.total_c) ? pos_r : 0xFFFFFFFFu;
        }
      } else {
        if (tid < 64u) {
          const uint ci = c0 + tid;
          if (ci < n_valid) {
            const uint b_idx = ci / p.block_size;
            const uint b_off = ci % p.block_size;
            const uint blk = (b_idx < n_blks) ? cand_block_ids[cb_base + ulong(b_idx)] : 0xFFFFFFFFu;
            const uint pos_r = (blk != 0xFFFFFFFFu) ? (blk * p.block_size + b_off) : 0xFFFFFFFFu;
            tg_mem.c_real[tid] =
                (pos_r < clen && pos_r < p.total_c) ? pos_r : 0xFFFFFFFFu;
          } else {
            tg_mem.c_real[tid] = 0xFFFFFFFFu;
          }
        }
      }
    } else if (tid < 64u) {
      const uint pos_r = c0 + tid;
      tg_mem.c_real[tid] = (pos_r < clen && pos_r < p.total_c) ? pos_r : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc = op_idx_m.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(q_sl)>,
        remove_addrspace_t<decltype(k_sl)>, float>();

    for (uint kd = 0u; kd < 128u; kd += 32u) {
      const uint d0 = kd + c4;
      *reinterpret_cast<threadgroup half4 *>(tg_mem.kl.Qs + r_base * 32u + c4) =
          *reinterpret_cast<device const half4 *>(
              q_idx_f16 + q_tok_base + ulong(r_base) * 128ul + ulong(d0));
      *reinterpret_cast<threadgroup half4 *>(tg_mem.kl.Qs + (r_base + 16u) * 32u + c4) =
          *reinterpret_cast<device const half4 *>(
              q_idx_f16 + q_tok_base + ulong(r_base + 16u) * 128ul + ulong(d0));
      #pragma clang loop unroll(full)
      for (uint ri = 0u; ri < 4u; ++ri) {
        const uint kr = r_base + ri * 16u;
        const uint pos_r = tg_mem.c_real[kr];
        half4 kv = half4(0.0h);
        if (pos_r != 0xFFFFFFFFu) {
          kv = dsv41_bf16_ptr_to_h4(
              index_k_cache + (k_b_base + ulong(pos_r)) * 128ul + ulong(d0));
        }
        *reinterpret_cast<threadgroup half4 *>(tg_mem.kl.Ks + kr * 32u + c4) = kv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (kd == 0u) {
        op_idx_m.run(q_sl, k_sl, acc);
      } else {
        op_idx_a.run(q_sl, k_sl, acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tD(
        tg_mem.D, dextents<int32_t, 2>(64, 32));
    acc.store(tD.slice(int(sg_c * 32u), int(sg_h * 16u)));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u && (c0 + tid) < p.score_cols) {
      if (tg_mem.c_real[tid] == 0xFFFFFFFFu) {
        scores_out[out_tok_base + ulong(c0 + tid)] = -INFINITY;
      } else {
        float sum = 0.0f;
        for (uint h = 0u; h < 32u; ++h) {
          sum += max(0.0f, tg_mem.D[h * 64u + tid]) * tg_mem.W[h];
        }
        scores_out[out_tok_base + ulong(c0 + tid)] = sum;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 4-pass parallel Radix-256 candidate block selection -> compact ascending uint32 IDs.
// Canonical -0.0f handling, fused tot_fin count, zero redundant gt_cnt pass.
[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_indexer_cand_blocks_r256_f32(
    device const float *row_scores [[buffer(0)]],
    device uint *cand_block_ids [[buffer(1)]],
    device uint *cand_block_counts [[buffer(2)]],
    constant Dsv41IndexerCandParams &p [[buffer(3)]],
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
  device const float *sc_row = row_scores + ulong(tok) * ulong(p.cand_stride);
  device uint *out_ids = cand_block_ids + ulong(tok) * ulong(p.topk_blocks);

  if (clen == 0u) {
    if (tid == 0u) {
      cand_block_counts[tok] = 0u;
    }
    return;
  }
  if (num_valid_blocks <= p.topk_blocks) {
    for (uint blk = tid; blk < num_valid_blocks; blk += 256u) {
      out_ids[blk] = blk;
    }
    if (tid == 0u) {
      cand_block_counts[tok] = num_valid_blocks;
    }
    return;
  }

  threadgroup atomic_uint tg_hist[256];
  threadgroup uint tg_gt[8];
  threadgroup uint tg_meta[4]; // {thresh_ord, eq_budget, rem_k, tot_fin}
  const uint last_blk = (clen - 1u) / p.block_size;

  if (tid == 0u) {
    tg_meta[0] = 0u;
    tg_meta[1] = 0u;
    tg_meta[2] = p.topk_blocks;
    tg_meta[3] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto load_bmax = [&](uint blk) -> float {
    if (blk == last_blk) {
      return INFINITY;
    }
    const uint j0 = blk * p.block_size;
    if (p.block_size == 8u && j0 + 8u <= clen) {
      const float4 v0 = *reinterpret_cast<device const float4 *>(sc_row + j0);
      const float4 v1 = *reinterpret_cast<device const float4 *>(sc_row + j0 + 4u);
      const float4 vm = max(v0, v1);
      return max(max(vm.x, vm.y), max(vm.z, vm.w));
    }
    float bmax = -INFINITY;
    const uint j1 = min(clen, j0 + p.block_size);
    for (uint j = j0; j < j1; ++j) {
      bmax = max(bmax, sc_row[j]);
    }
    return bmax;
  };

  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint prefix_val = tg_meta[0];
    const uint rem = tg_meta[2];
    const uint prefix_mask = (shift == 24) ? 0u : (~((1u << uint(shift + 8)) - 1u));
    for (uint blk = tid; blk < num_valid_blocks; blk += 256u) {
      const float bmax = load_bmax(blk);
      if (bmax > -INFINITY) {
        const uint ok = dsv41_float_to_ordered_u32_canon(bmax);
        if ((ok & prefix_mask) == prefix_val) {
          atomic_fetch_add_explicit(&tg_hist[(ok >> uint(shift)) & 0xFFu], 1u,
                                    memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rev = 255u - tid;
    const uint cnt = atomic_load_explicit(&tg_hist[rev], memory_order_relaxed);
    const uint sg_p = simd_prefix_exclusive_sum(cnt);
    const uint sg_t = simd_sum(cnt);
    if (lane == 0u) {
      tg_gt[sg] = sg_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint sv = (lane < 8u) ? tg_gt[lane] : 0u;
      const uint sp = simd_prefix_exclusive_sum(sv);
      if (lane < 8u) {
        tg_gt[lane] = sp;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pre = tg_gt[sg] + sg_p;
    if (shift == 24 && tid == 255u) {
      tg_meta[3] = pre + cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shift == 24 && tg_meta[3] <= p.topk_blocks) {
      break;
    }
    if (pre < rem && (pre + cnt) >= rem) {
      tg_meta[0] = prefix_val | (rev << uint(shift));
      tg_meta[2] = rem - pre;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint tot_fin = tg_meta[3];
  if (tid == 0u) {
    atomic_store_explicit(&tg_hist[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_hist[1], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tot_fin <= p.topk_blocks) {
    const uint blk_chunks = (num_valid_blocks + 255u) >> 8u;
    for (uint ch = 0u; ch < blk_chunks; ++ch) {
      const uint blk = ch * 256u + tid;
      const float bmax = (blk < num_valid_blocks) ? load_bmax(blk) : -INFINITY;
      const uint keep = (blk < num_valid_blocks && bmax > -INFINITY) ? 1u : 0u;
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
        if (out_p < p.topk_blocks) {
          out_ids[out_p] = blk;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      cand_block_counts[tok] = min(tot_fin, p.topk_blocks);
    }
    return;
  }

  const uint thresh_ord = tg_meta[0];
  const uint eq_budget = tg_meta[2]; // Exact: topk_blocks - tot_gt
  const uint blk_chunks = (num_valid_blocks + 255u) >> 8u;
  for (uint ch = 0u; ch < blk_chunks; ++ch) {
    const uint blk = ch * 256u + tid;
    const float bmax = (blk < num_valid_blocks) ? load_bmax(blk) : -INFINITY;
    const bool fin = (blk < num_valid_blocks && bmax > -INFINITY);
    const uint ord = fin ? dsv41_float_to_ordered_u32_canon(bmax) : 0u;
    const uint is_gt = (fin && ord > thresh_ord) ? 1u : 0u;
    const uint is_eq = (fin && ord == thresh_ord) ? 1u : 0u;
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
    if (is_eq != 0u && (tg_gt[sg] + eq_pre) < eq_budget) {
      keep = 1u;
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
      if (out_p < p.topk_blocks) {
        out_ids[out_p] = blk;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    cand_block_counts[tok] = min(atomic_load_explicit(&tg_hist[0], memory_order_relaxed),
                                 p.topk_blocks);
  }
}

// 5-pass parallel Radix-256 top-K selection (fused tot_fin, zero redundant gt_cnt,
// supports both dense / cand_mask AND compact candidate block IDs).
[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_indexer_topk_r256_f32(
    device const float *scores [[buffer(0)]],
    device const uchar *cand_mask [[buffer(1)]],
    device const uint *cand_block_ids [[buffer(2)]],
    device const uint *cand_block_counts [[buffer(3)]],
    device int *topk_out [[buffer(4)]],
    constant Dsv41IndexerTopkParams &p [[buffer(5)]],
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
  const bool compact = (p.use_compact_cands != 0u);
  const uint n_blks = compact ? cand_block_counts[tok] : 0u;
  const uint avail = compact ? min(p.score_cols, n_blks * p.block_size)
                             : min(clen, p.total_c);
  device int *dst = topk_out + ulong(tok) * ulong(p.topk);

  if (!compact && avail <= p.topk) {
    for (uint k = tid; k < p.topk; k += 256u) {
      dst[k] = (k < avail) ? int(k) : -1;
    }
    return;
  }
  if (avail == 0u) {
    for (uint k = tid; k < p.topk; k += 256u) {
      dst[k] = -1;
    }
    return;
  }

  device const float *sc_row = scores + ulong(tok) * ulong(p.score_cols);
  device const uchar *cm_row = cand_mask + ulong(tok) * ulong(p.cand_stride);
  device const uint *cb_row = cand_block_ids + ulong(tok) * ulong(p.topk_blocks);

  auto load_val = [&](uint ci) -> float {
    if (!compact && p.use_cand_mask != 0u && cm_row[ci] == 0u) {
      return -INFINITY;
    }
    return sc_row[ci];
  };
  auto map_real = [&](uint ci) -> int {
    if (!compact) {
      return int(ci);
    }
    if (p.block_size == 8u) {
      return int(cb_row[ci >> 3u] * 8u + (ci & 7u));
    }
    return int(cb_row[ci / p.block_size] * p.block_size + (ci % p.block_size));
  };

  threadgroup atomic_uint tg_hist[256];
  threadgroup uint tg_meta[4]; // {thresh_ord, eq_budget, rem_k, tot_fin}
  threadgroup uint tg_gt[8];

  if (tid == 0u) {
    tg_meta[0] = 0u;
    tg_meta[1] = 0u;
    tg_meta[2] = p.topk;
    tg_meta[3] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint prefix_val = tg_meta[0];
    const uint rem = tg_meta[2];
    const uint prefix_mask = (shift == 24) ? 0u : (~((1u << uint(shift + 8)) - 1u));
    for (uint ci = tid; ci < avail; ci += 256u) {
      const float v = load_val(ci);
      if (v > -INFINITY) {
        const uint ok = dsv41_float_to_ordered_u32_canon(v);
        if ((ok & prefix_mask) == prefix_val) {
          atomic_fetch_add_explicit(&tg_hist[(ok >> uint(shift)) & 0xFFu], 1u,
                                    memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rev = 255u - tid;
    const uint cnt = atomic_load_explicit(&tg_hist[rev], memory_order_relaxed);
    const uint sg_p = simd_prefix_exclusive_sum(cnt);
    const uint sg_t = simd_sum(cnt);
    if (lane == 0u) {
      tg_gt[sg] = sg_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint sv = (lane < 8u) ? tg_gt[lane] : 0u;
      const uint sp = simd_prefix_exclusive_sum(sv);
      if (lane < 8u) {
        tg_gt[lane] = sp;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pre = tg_gt[sg] + sg_p;
    if (shift == 24 && tid == 255u) {
      tg_meta[3] = pre + cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shift == 24 && tg_meta[3] <= p.topk) {
      break;
    }
    if (pre < rem && (pre + cnt) >= rem) {
      tg_meta[0] = prefix_val | (rev << uint(shift));
      tg_meta[2] = rem - pre;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint tot_fin = tg_meta[3];
  if (tot_fin == 0u) {
    for (uint k = tid; k < p.topk; k += 256u) {
      dst[k] = -1;
    }
    return;
  }

  if (tid == 0u) {
    atomic_store_explicit(&tg_hist[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_hist[1], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tot_fin <= p.topk) {
    const uint chunks = (avail + 255u) >> 8u;
    for (uint ch = 0u; ch < chunks; ++ch) {
      const uint ci = ch * 256u + tid;
      const float v = (ci < avail) ? load_val(ci) : -INFINITY;
      const uint keep = (ci < avail && v > -INFINITY) ? 1u : 0u;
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
          dst[out_p] = map_real(ci);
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

  const uint thresh_ord = tg_meta[0];
  const uint eq_budget = tg_meta[2]; // Exact: p.topk - tot_gt
  const uint k_target = p.topk;
  const uint chunks = (avail + 255u) >> 8u;
  for (uint ch = 0u; ch < chunks; ++ch) {
    const uint ci = ch * 256u + tid;
    const float v = (ci < avail) ? load_val(ci) : -INFINITY;
    const bool fin = (ci < avail && v > -INFINITY);
    const uint ord = fin ? dsv41_float_to_ordered_u32_canon(v) : 0u;
    const uint is_gt = (fin && ord > thresh_ord) ? 1u : 0u;
    const uint is_eq = (fin && ord == thresh_ord) ? 1u : 0u;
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
    if (is_eq != 0u && (tg_gt[sg] + eq_pre) < eq_budget) {
      keep = 1u;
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
        dst[out_p] = map_real(ci);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint filled = atomic_load_explicit(&tg_hist[0], memory_order_relaxed);
  for (uint k = filled + tid; k < p.topk; k += 256u) {
    dst[k] = -1;
  }
}

template <bool TransposeB>
__attribute__((always_inline))
inline void dsv41_csa2_mma_1x1_k32_f16(
    thread vec<float, 8> &c,
    const thread vec<half, 8> &a0,
    const thread vec<half, 8> &a1,
    const thread vec<half, 8> &b0,
    const thread vec<half, 8> &b1) {
  constexpr auto desc = matmul2d_descriptor(
      16, 16, 32, false, TransposeB, false,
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
    ct_a[i] = a0[i];
    ct_a[8 + i] = a1[i];
    ct_b[i] = b0[i];
    ct_b[8 + i] = b1[i];
    ct_c[i] = c[i];
  }
  op.run(ct_a, ct_b, ct_c);
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) {
    c[i] = ct_c[i];
  }
}

struct Csa2NaxPrefillK16Tg {
  union {
    alignas(16) float xchg[4u][32u * 8u]; // 4,096 B
    alignas(16) float Tail[16u * 64u];    // 4,096 B
  };
  int k_cpos[16];
  uchar k_valid[16];
};
static_assert(sizeof(Csa2NaxPrefillK16Tg) == 4176ul,
              "Csa2NaxPrefillK16Tg must be exactly 4,176 B");

// Apple10 NAX MQA Flash-Prefill CSA2 with K_BLK=16 single-load KV reuse + grid swizzle (hg on x).
[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_csa2_nax_prefill_k16_f32(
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

  // Grid swizzle: hg on x so all 4 head-groups of the same token share KV in L2/SLC.
  const uint hg = tg_pos.x;
  const uint s = tg_pos.y;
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
  const uint w_base = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint w_start = max(w_base, min(p.win_floor_pos, pos));
  const uint win_len = pos - w_start + 1u;
  const uint total_keys = win_len + p.comp_k;
  const ulong idx_base = ulong(tok) * ulong(p.comp_k);
  const float scale2 = p.softmax_scale * kLog2e;
  const short2 sc = dsv41_csa2_frag16_coord(ushort(lane));

  threadgroup Csa2NaxPrefillK16Tg tg_mem;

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

  for (uint k0 = 0u; k0 < total_keys; k0 += 16u) {
    const uint n_blk = min(16u, total_keys - k0);
    if (tid < 16u) {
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

    // Load KV[16, 64] ONCE into registers and reuse for Q@K^T and P@V.
    const H8 KV0 = dsv41_csa2_load_kv_frag_h8(
        k0, 0u, d_sg + 0u + uint(sc.x), win_len, w_start, p.start_pos, p.seq_len, b,
        p.win_size, p.max_compress_len, p.is_fp4, p.record_bytes, sc,
        tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
    const H8 KV1 = dsv41_csa2_load_kv_frag_h8(
        k0, 0u, d_sg + 16u + uint(sc.x), win_len, w_start, p.start_pos, p.seq_len, b,
        p.win_size, p.max_compress_len, p.is_fp4, p.record_bytes, sc,
        tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
    const H8 KV2 = dsv41_csa2_load_kv_frag_h8(
        k0, 0u, d_sg + 32u + uint(sc.x), win_len, w_start, p.start_pos, p.seq_len, b,
        p.win_size, p.max_compress_len, p.is_fp4, p.record_bytes, sc,
        tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
    const H8 KV3 = dsv41_csa2_load_kv_frag_h8(
        k0, 0u, d_sg + 48u + uint(sc.x), win_len, w_start, p.start_pos, p.seq_len, b,
        p.win_size, p.max_compress_len, p.is_fp4, p.record_bytes, sc,
        tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);

    F8 S0(0.0f);
    dsv41_csa2_mma_1x1_k32_f16<true>(S0, load_q_h8(0u), load_q_h8(16u), KV0, KV1);
    dsv41_csa2_mma_1x1_k32_f16<true>(S0, load_q_h8(32u), load_q_h8(48u), KV2, KV3);

    if (sg >= 4u) {
      threadgroup float4 *slot = reinterpret_cast<threadgroup float4 *>(
          tg_mem.xchg[sg - 4u] + lane * 8u);
      slot[0] = float4(S0[0], S0[1], S0[2], S0[3]);
      slot[1] = float4(S0[4], S0[5], S0[6], S0[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 4u) {
      threadgroup float4 *slot = reinterpret_cast<threadgroup float4 *>(
          tg_mem.xchg[sg] + lane * 8u);
      const float4 p0 = slot[0], p1 = slot[1];
      S0 += F8(p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w);
      slot[0] = float4(S0[0], S0[1], S0[2], S0[3]);
      slot[1] = float4(S0[4], S0[5], S0[6], S0[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    S0 = F8(0.0f);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
      threadgroup const float4 *slot = reinterpret_cast<threadgroup const float4 *>(
          tg_mem.xchg[r] + lane * 8u);
      const float4 p0 = slot[0], p1 = slot[1];
      S0 += F8(p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w);
    }

    const uint c0_l = uint(sc.x);
    const bool4 ok0 = bool4(tg_mem.k_valid[c0_l + 0u] != 0u,
                            tg_mem.k_valid[c0_l + 1u] != 0u,
                            tg_mem.k_valid[c0_l + 2u] != 0u,
                            tg_mem.k_valid[c0_l + 3u] != 0u);
    const float4 s00 = select(float4(kNegInf), float4(S0[0], S0[1], S0[2], S0[3]) * scale2, ok0);
    const float4 s01 = select(float4(kNegInf), float4(S0[4], S0[5], S0[6], S0[7]) * scale2, ok0);

    float m0 = max(max(s00.x, s00.y), max(s00.z, s00.w));
    m0 = max(m0, simd_shuffle_xor(m0, ushort(1)));
    m0 = max(m0, simd_shuffle_xor(m0, ushort(8)));
    const float new_m0 = max(max_s0, m0);

    float m1 = max(max(s01.x, s01.y), max(s01.z, s01.w));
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

    float tsum0 = (p00.x + p00.y) + (p00.z + p00.w);
    tsum0 += simd_shuffle_xor(tsum0, ushort(1));
    tsum0 += simd_shuffle_xor(tsum0, ushort(8));
    sum_s0 += tsum0;

    float tsum1 = (p01.x + p01.y) + (p01.z + p01.w);
    tsum1 += simd_shuffle_xor(tsum1, ushort(1));
    tsum1 += simd_shuffle_xor(tsum1, ushort(8));
    sum_s1 += tsum1;

    const half4 hp00 = half4(p00), hp01 = half4(p01);
    const H8 P0(hp00.x, hp00.y, hp00.z, hp00.w, hp01.x, hp01.y, hp01.z, hp01.w);

    const F8 fac_vec(fac0, fac0, fac0, fac0, fac1, fac1, fac1, fac1);
    O0 *= fac_vec;
    O1 *= fac_vec;
    O2 *= fac_vec;
    O3 *= fac_vec;

    dsv41_csa2_mma_1x2_f16<false>(O0, O1, P0, KV0, KV1);
    dsv41_csa2_mma_1x2_f16<false>(O2, O3, P0, KV2, KV3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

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

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_mivt_verify_bucketize_split_u32(
    device const int *topk_indices [[buffer(0)]],
    device const float *route_weights [[buffer(1)]],
    device uint *multi_tile_expert [[buffer(2)]],
    device uint *multi_tile_valid_rows [[buffer(3)]],
    device uint *single_tile_expert [[buffer(4)]],
    device uint *single_tile_valid_rows [[buffer(5)]],
    device uint *tile_assign [[buffer(6)]],
    device float *sorted_route_weights [[buffer(7)]],
    device uint *assign_to_pos [[buffer(8)]],
    device uint *indirect_meta [[buffer(9)]], // 4x3: multi_gu, multi_dn, single_gu, single_dn
    constant Dsv41VerifyBucketParams &p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (p.num_experts == 0u || p.num_experts > 512u) {
    return;
  }
  threadgroup atomic_uint tg_hist[512];
  threadgroup uint tg_off8[512];
  threadgroup uint tg_multi_off[512];
  threadgroup uint tg_single_off[512];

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
    uint cur_multi = 0u;
    uint cur_single = 0u;
    uint cur_unique = 0u;
    for (uint e = 0u; e < p.num_experts; ++e) {
      const uint cnt = atomic_load_explicit(&tg_hist[e], memory_order_relaxed);
      tg_off8[e] = cur_off8;
      tg_multi_off[e] = cur_multi;
      tg_single_off[e] = cur_single;
      cur_off8 += (cnt + 7u) & ~7u;
      if (cnt > 0u) {
        cur_unique += 1u;
      }
      if (cnt == 1u) {
        cur_single += 1u;
      } else if (cnt >= 2u) {
        cur_multi += (cnt + p.bm - 1u) / p.bm;
      }
    }
    indirect_meta[0] = p.gu_grid_x;
    indirect_meta[1] = max(cur_multi, 1u);
    indirect_meta[2] = 1u;
    indirect_meta[3] = (p.multi_dn_grid_x > 0u) ? p.multi_dn_grid_x : p.dn_grid_x;
    indirect_meta[4] = max(cur_multi, 1u);
    indirect_meta[5] = 1u;
    indirect_meta[6] = p.gu_grid_x;
    indirect_meta[7] = max(cur_single, 1u);
    indirect_meta[8] = 1u;
    indirect_meta[9] = p.dn_grid_x;
    indirect_meta[10] = max(cur_single, 1u);
    indirect_meta[11] = 1u;
    indirect_meta[12] = cur_unique;
    if (cur_multi == 0u) {
      multi_tile_expert[0] = 0u;
      multi_tile_valid_rows[0] = 0u;
    }
    if (cur_single == 0u) {
      single_tile_expert[0] = 0u;
      single_tile_valid_rows[0] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < p.num_experts; e += 256u) {
    const uint cnt = atomic_load_explicit(&tg_hist[e], memory_order_relaxed);
    const uint rb = tg_off8[e];
    if (cnt == 1u) {
      const uint t0 = tg_single_off[e];
      single_tile_expert[t0] = (e & 0xFFFFu) | ((rb >> 3u) << 16u);
      single_tile_valid_rows[t0] = 1u;
    } else if (cnt >= 2u) {
      const uint t0 = tg_multi_off[e];
      const uint nt_e = (cnt + p.bm - 1u) / p.bm;
      for (uint k = 0u; k < nt_e; ++k) {
        const uint row0 = rb + k * p.bm;
        multi_tile_expert[t0 + k] = (e & 0xFFFFu) | ((row0 >> 3u) << 16u);
        multi_tile_valid_rows[t0 + k] = min(p.bm, cnt - k * p.bm);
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

// ============================================================================
// Stage S6-C-1: GEMV_V5 Decode Kernels (M5U Cold-DRAM Arbitrage Winners)
// All kernels verified 0 B Apple10 register spill & max_abs <= 6.7e-8 vs ref.
// ============================================================================

inline float dsv41_q8_sg_accum_v5(
    device const float *x, ulong x_base,
    device const uchar *codes, ulong w_base,
    device const bfloat *scales, device const bfloat *biases, ulong sb_base,
    uint k_groups, uint g_start, uint g_step, uint lane) {
  const uint quad = lane >> 2u;
  const uint sub = lane & 3u;
  float acc = 0.0f;
  for (uint g_base = g_start; g_base < k_groups; g_base += g_step) {
    const uint g = g_base + quad;
    const bool active = (g < k_groups);
    float l_xsum = 0.0f;
    float l_qdot = 0.0f;
    if (active) {
      const ulong c0 = ulong(g) * 64ul + ulong(sub) * 16ul;
      const uint4 cw = *reinterpret_cast<device const uint4 *>(codes + w_base + c0);
      const device float4 *xp = reinterpret_cast<device const float4 *>(x + x_base + c0);
      const float4 xv0 = xp[0];
      const float4 xv1 = xp[1];
      const float4 xv2 = xp[2];
      const float4 xv3 = xp[3];
      const float4 w0 = float4(float(cw.x & 0xFFu), float((cw.x >> 8u) & 0xFFu),
                               float((cw.x >> 16u) & 0xFFu), float(cw.x >> 24u));
      const float4 w1 = float4(float(cw.y & 0xFFu), float((cw.y >> 8u) & 0xFFu),
                               float((cw.y >> 16u) & 0xFFu), float(cw.y >> 24u));
      const float4 w2 = float4(float(cw.z & 0xFFu), float((cw.z >> 8u) & 0xFFu),
                               float((cw.z >> 16u) & 0xFFu), float(cw.z >> 24u));
      const float4 w3 = float4(float(cw.w & 0xFFu), float((cw.w >> 8u) & 0xFFu),
                               float((cw.w >> 16u) & 0xFFu), float(cw.w >> 24u));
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
  return simd_sum(acc);
}

// Winner for small-N Q8 (wkv: 302.1 -> 466.9 GB/s, 1.54x faster, 49 GPR, 16 B TG).
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_q8_g64_gemv_v5_1row_128t_f32(
    device const float *x [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]],
    device const bfloat *biases [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Dsv41Q8GemvParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row_in_group = tg.x;
  const uint g_idx = tg.y;
  if (row_in_group >= p.n_per_group || g_idx >= p.o_groups) {
    return;
  }
  const uint w_row = g_idx * p.n_per_group + row_in_group;
  const uint k_groups = p.group_in >> 6u;
  const float sg_tot = dsv41_q8_sg_accum_v5(
      x, ulong(g_idx) * ulong(p.group_in),
      codes, ulong(w_row) * ulong(p.q8_out_k),
      scales, biases, ulong(w_row) * ulong(p.groups_per_row),
      k_groups, sg * 8u, 32u, lane);
  threadgroup float tg_red[4];
  if (lane == 0u) {
    tg_red[sg] = sg_tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    y[w_row] = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3];
  }
}

// Winner for medium-N Q8 (wo_a: 873.6 -> 1018.1 GB/s, wq_a: 667.6 -> 737.3 GB/s, 50 GPR, 16 B TG).
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_q8_g64_gemv_v5_2row_128t_f32(
    device const float *x [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]],
    device const bfloat *biases [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Dsv41Q8GemvParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint r_local = sg >> 1u;
  const uint k_part = sg & 1u;
  const uint row_in_group = tg.x * 2u + r_local;
  const uint g_idx = tg.y;
  if (row_in_group >= p.n_per_group || g_idx >= p.o_groups) {
    return;
  }
  const uint w_row = g_idx * p.n_per_group + row_in_group;
  const uint k_groups = p.group_in >> 6u;
  const float sg_tot = dsv41_q8_sg_accum_v5(
      x, ulong(g_idx) * ulong(p.group_in),
      codes, ulong(w_row) * ulong(p.q8_out_k),
      scales, biases, ulong(w_row) * ulong(p.groups_per_row),
      k_groups, k_part * 8u, 16u, lane);
  threadgroup float tg_red[2][2];
  if (lane == 0u) {
    tg_red[r_local][k_part] = sg_tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_part == 0u && lane == 0u) {
    y[w_row] = tg_red[r_local][0] + tg_red[r_local][1];
  }
}

inline void dsv41_load_x_fwht64_to_tg_v5(
    device const float *x_raw, uint k_in, uint g, uint lane,
    threadgroup float *tx_sg) {
  const uint k0 = g * 64u + lane * 2u;
  float v0 = (k0 < k_in) ? x_raw[k0] : 0.0f;
  float v1 = (k0 + 1u < k_in) ? x_raw[k0 + 1u] : 0.0f;
  omlx_m5_fwht64_sg32(v0, v1, lane);
  *reinterpret_cast<threadgroup float2 *>(tx_sg + dsv41_pi64(lane * 2u)) = float2(v0, v1);
}

inline float dsv41_mivfp4_dot_u32_tg_v5(
    uint cw, float u_lo, float u_hi, threadgroup const float *tx) {
  const uint b0 = cw & 0xFFu;
  const uint b1 = (cw >> 8u) & 0xFFu;
  const uint b2 = (cw >> 16u) & 0xFFu;
  const uint b3 = cw >> 24u;
  const float4 w0 = float4(kDsv41GaussF32[b0 & 0x0Fu], kDsv41GaussF32[b0 >> 4u],
                           kDsv41GaussF32[b1 & 0x0Fu], kDsv41GaussF32[b1 >> 4u]);
  const float4 w1 = float4(kDsv41GaussF32[b2 & 0x0Fu], kDsv41GaussF32[b2 >> 4u],
                           kDsv41GaussF32[b3 & 0x0Fu], kDsv41GaussF32[b3 >> 4u]);
  const float4 x0 = *reinterpret_cast<threadgroup const float4 *>(tx);
  const float4 x1 = *reinterpret_cast<threadgroup const float4 *>(tx + 4u);
  return fma(u_lo, dot(w0, x0), u_hi * dot(w1, x1));
}

// Winner for MIVFP4 M=1 GEMV w/ inline fwht64 (wq_b: 888.6, wo_b: 730.6, shared_w2: 570.1 GB/s, 49 GPR).
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_gemv_v5_coal8_fwht_f32(
    device const float *x_raw [[buffer(0)]],
    device const uchar *nax_codes [[buffer(1)]],
    device const uint *nax_ms [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Dsv41Mivfp4GemvParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = tg.x * 8u;
  if (row0 >= p.n) {
    return;
  }
  threadgroup union {
    alignas(16) float tg_x[4][64];
    float tg_red[4][8];
  } tg_mem;
  const uint rn = lane >> 2u;
  const uint wl = lane & 3u;
  const uint row = row0 + rn;
  const bool row_ok = (row < p.n);
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row0 / p.bn;
  const uint rn_in_tile = (row0 % p.bn) + rn;

  float partial = 0.0f;
  for (uint g = sg; g < groups; g += 4u) {
    dsv41_load_x_fwht64_to_tg_v5(x_raw, p.k, g, lane, tg_mem.tg_x[sg]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row_ok) {
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
      const ulong c_off = tile_idx * (ulong(p.bn) * 32ul) + ulong(rn_in_tile) * 32ul + ulong(wl * 8u);
      const uint2 cw = *reinterpret_cast<device const uint2 *>(nax_codes + c_off);
      const uint ms_u = nax_ms[ulong(g) * ulong(p.padded_n) + ulong(row)];
      const float sc = omlx_m5_mivfp4_super_scale_f32(ms_u);
      threadgroup const float *tx = tg_mem.tg_x[sg] + wl * 16u;
      partial += dsv41_mivfp4_dot_u32_tg_v5(
          cw.x, sc * float((ms_u >> 16u) & 0x0Fu), sc * float((ms_u >> 20u) & 0x0Fu), tx);
      partial += dsv41_mivfp4_dot_u32_tg_v5(
          cw.y, sc * float((ms_u >> 24u) & 0x0Fu), sc * float((ms_u >> 28u) & 0x0Fu), tx + 8u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  partial += simd_shuffle_xor(partial, 1u);
  partial += simd_shuffle_xor(partial, 2u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (wl == 0u) {
    tg_mem.tg_red[sg][rn] = partial;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u && (row0 + lane) < p.n) {
    y[row0 + lane] = tg_mem.tg_red[0][lane] + tg_mem.tg_red[1][lane] +
                     tg_mem.tg_red[2][lane] + tg_mem.tg_red[3][lane];
  }
}

// Winner for shared_w13 fused SwiGLU w/ inline fwht64 (494.3 -> 598.9 GB/s, GPR 105 -> 49).
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_swiglu_v5_coal4_fwht_f32(
    device const float *x_raw [[buffer(0)]],
    device const uchar *w1_codes [[buffer(1)]],
    device const uint *w1_ms [[buffer(2)]],
    device const uchar *w3_codes [[buffer(3)]],
    device const uint *w3_ms [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant Dsv41Mivfp4SwigluGemvParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = tg.x * 4u;
  if (row0 >= p.n) {
    return;
  }
  threadgroup union {
    alignas(16) float tg_x[4][64];
    struct {
      float tg_g[4][4];
      float tg_u[4][4];
    } red;
  } tg_mem;
  const uint rn = lane >> 3u;
  const uint wl = lane & 7u;
  const uint row = row0 + rn;
  const bool row_ok = (row < p.n);
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row0 / p.bn;
  const uint rn_in_tile = (row0 % p.bn) + rn;

  float g_acc = 0.0f;
  float u_acc = 0.0f;
  for (uint g = sg; g < groups; g += 4u) {
    dsv41_load_x_fwht64_to_tg_v5(x_raw, p.k, g, lane, tg_mem.tg_x[sg]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row_ok) {
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
      const ulong c_off = tile_idx * (ulong(p.bn) * 32ul) + ulong(rn_in_tile) * 32ul + ulong(wl * 4u);
      const ulong ms_off = ulong(g) * ulong(p.padded_n) + ulong(row);
      threadgroup const float *tx = tg_mem.tg_x[sg] + wl * 8u;
      const uint cw1 = *reinterpret_cast<device const uint *>(w1_codes + c_off);
      const uint ms1 = w1_ms[ms_off];
      const float sc1 = omlx_m5_mivfp4_super_scale_f32(ms1);
      g_acc += dsv41_mivfp4_dot_u32_tg_v5(
          cw1,
          sc1 * float(((wl & 1u) == 0u) ? ((ms1 >> 16u) & 0x0Fu) : ((ms1 >> 24u) & 0x0Fu)),
          sc1 * float(((wl & 1u) == 0u) ? ((ms1 >> 20u) & 0x0Fu) : ((ms1 >> 28u) & 0x0Fu)),
          tx);
      const uint cw3 = *reinterpret_cast<device const uint *>(w3_codes + c_off);
      const uint ms3 = w3_ms[ms_off];
      const float sc3 = omlx_m5_mivfp4_super_scale_f32(ms3);
      u_acc += dsv41_mivfp4_dot_u32_tg_v5(
          cw3,
          sc3 * float(((wl & 1u) == 0u) ? ((ms3 >> 16u) & 0x0Fu) : ((ms3 >> 24u) & 0x0Fu)),
          sc3 * float(((wl & 1u) == 0u) ? ((ms3 >> 20u) & 0x0Fu) : ((ms3 >> 28u) & 0x0Fu)),
          tx);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  g_acc += simd_shuffle_xor(g_acc, 1u);
  g_acc += simd_shuffle_xor(g_acc, 2u);
  g_acc += simd_shuffle_xor(g_acc, 4u);
  u_acc += simd_shuffle_xor(u_acc, 1u);
  u_acc += simd_shuffle_xor(u_acc, 2u);
  u_acc += simd_shuffle_xor(u_acc, 4u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (wl == 0u) {
    tg_mem.red.tg_g[sg][rn] = g_acc;
    tg_mem.red.tg_u[sg][rn] = u_acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 4u && (row0 + lane) < p.n) {
    const float gv = tg_mem.red.tg_g[0][lane] + tg_mem.red.tg_g[1][lane] +
                     tg_mem.red.tg_g[2][lane] + tg_mem.red.tg_g[3][lane];
    const float uv = tg_mem.red.tg_u[0][lane] + tg_mem.red.tg_u[1][lane] +
                     tg_mem.red.tg_u[2][lane] + tg_mem.red.tg_u[3][lane];
    y[row0 + lane] = mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit);
  }
}

// Winner for direct BF16 M=1 GEMV (ffn_gate: 257.7 -> 659.0 GB/s, 2.56x faster, 22 GPR).
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_direct_bf16_gemv_v5_1row_128t_f32(
    device const float *x [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant Dsv41DirectLinearParams &p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint out_r = tg.x;
  if (out_r >= p.n) {
    return;
  }
  const uint k8 = p.k >> 3u;
  device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
  device const ushort4 *w_u4 = reinterpret_cast<device const ushort4 *>(
      reinterpret_cast<device const bfloat *>(weights) + ulong(out_r) * ulong(p.k));
  float acc = 0.0f;
  for (uint i = sg * 32u + lane; i < k8; i += 128u) {
    const uint4 wraw = *reinterpret_cast<device const uint4 *>(w_u4 + i * 2u);
    const bfloat4 wb0 = as_type<bfloat4>(wraw.xy);
    const bfloat4 wb1 = as_type<bfloat4>(wraw.zw);
    acc += dot(x4[i * 2u + 0u], float4(wb0)) + dot(x4[i * 2u + 1u], float4(wb1));
  }
  const float sg_tot = simd_sum(acc);
  threadgroup float tg_red[4];
  if (lane == 0u) {
    tg_red[sg] = sg_tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    y[out_r] = (tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]) * p.out_scale;
  }
}

// ============================================================================
// Stage S6-C-2b: MEGA_HC Decode Kernels (OMLX_M5_DISABLE_DSV41_MEGA_HC)
// Verified 0 B Apple10 spill, cos=1.0000000, max_abs<=5.96e-8 on M5 Ultra.
// ============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_hc_post_collapse_rmsnorm_v5_p1_16tg_f32(
    device const float *x_sub [[buffer(0)]],
    device const float *x_sub_add [[buffer(1)]],
    device const float *residual [[buffer(2)]],
    device const float *post [[buffer(3)]],
    device const float *comb [[buffer(4)]],
    device const float *pre_mix [[buffer(5)]],
    device float *h_out [[buffer(6)]],
    device float *col_tmp [[buffer(7)]],
    device float *part_ss [[buffer(8)]],
    constant Dsv41HcPostCollapseParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint blk_x = tg.x;
  const uint row = tg.y;
  if (row >= p.rows) {
    return;
  }
  const ulong r_dim = ulong(row) * ulong(p.dim);
  const ulong r_hcdim = ulong(row) * 4ul * ulong(p.dim);
  const ulong r_4 = ulong(row) * 4ul;
  const ulong r_16 = ulong(row) * 16ul;
  const uint dim4 = p.dim >> 2u;
  const uint b0 = (dim4 * blk_x) >> 4u;
  const uint b1 = (dim4 * (blk_x + 1u)) >> 4u;
  const float p0 = post[r_4 + 0ul], p1 = post[r_4 + 1ul], p2 = post[r_4 + 2ul], p3 = post[r_4 + 3ul];
  const float q0 = pre_mix[r_4 + 0ul], q1 = pre_mix[r_4 + 1ul], q2 = pre_mix[r_4 + 2ul], q3 = pre_mix[r_4 + 3ul];
  device const float *cb = comb + r_16;
  float ss = 0.0f;
  for (uint d4 = b0 + tid; d4 < b1; d4 += 128u) {
    const ulong off = ulong(d4) * 4ul;
    float4 xv = *reinterpret_cast<const device float4 *>(x_sub + r_dim + off);
    if (p.has_x_sub_add != 0u) {
      xv += *reinterpret_cast<const device float4 *>(x_sub_add + r_dim + off);
    }
    const float4 r0 = *reinterpret_cast<const device float4 *>(residual + r_hcdim + 0ul * ulong(p.dim) + off);
    const float4 r1 = *reinterpret_cast<const device float4 *>(residual + r_hcdim + 1ul * ulong(p.dim) + off);
    const float4 r2 = *reinterpret_cast<const device float4 *>(residual + r_hcdim + 2ul * ulong(p.dim) + off);
    const float4 r3 = *reinterpret_cast<const device float4 *>(residual + r_hcdim + 3ul * ulong(p.dim) + off);
    const float4 h0 = p0 * xv + cb[0] * r0 + cb[4] * r1 + cb[8]  * r2 + cb[12] * r3;
    const float4 h1 = p1 * xv + cb[1] * r0 + cb[5] * r1 + cb[9]  * r2 + cb[13] * r3;
    const float4 h2 = p2 * xv + cb[2] * r0 + cb[6] * r1 + cb[10] * r2 + cb[14] * r3;
    const float4 h3 = p3 * xv + cb[3] * r0 + cb[7] * r1 + cb[11] * r2 + cb[15] * r3;
    *reinterpret_cast<device float4 *>(h_out + r_hcdim + 0ul * ulong(p.dim) + off) = h0;
    *reinterpret_cast<device float4 *>(h_out + r_hcdim + 1ul * ulong(p.dim) + off) = h1;
    *reinterpret_cast<device float4 *>(h_out + r_hcdim + 2ul * ulong(p.dim) + off) = h2;
    *reinterpret_cast<device float4 *>(h_out + r_hcdim + 3ul * ulong(p.dim) + off) = h3;
    const float4 c4 = q0 * h0 + q1 * h1 + q2 * h2 + q3 * h3;
    *reinterpret_cast<device float4 *>(col_tmp + r_dim + off) = c4;
    ss += dot(c4, c4);
  }
  threadgroup float tg_ss[4];
  const float sg_ss = simd_sum(ss);
  if (lane == 0u) {
    tg_ss[sg] = sg_ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot = simd_sum((lane < 4u) ? tg_ss[lane] : 0.0f);
    if (lane == 0u) {
      part_ss[r_16 + blk_x] = tot;
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_hc_post_collapse_rmsnorm_v5_p2_16tg_f32(
    device const float *col_tmp [[buffer(0)]],
    device const float *part_ss [[buffer(1)]],
    device const bfloat *norm_w [[buffer(2)]],
    device float *x_norm_out [[buffer(3)]],
    constant Dsv41HcPostCollapseParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint blk_x = tg.x;
  const uint row = tg.y;
  if (row >= p.rows) {
    return;
  }
  const ulong r_dim = ulong(row) * ulong(p.dim);
  const ulong r_16 = ulong(row) * 16ul;
  float tot = (lane < 16u) ? part_ss[r_16 + lane] : 0.0f;
  tot = simd_sum(tot);
  const float rstd = rsqrt(tot / float(p.dim) + p.eps);
  const uint dim4 = p.dim >> 2u;
  const uint b0 = (dim4 * blk_x) >> 4u;
  const uint b1 = (dim4 * (blk_x + 1u)) >> 4u;
  for (uint d4 = b0 + tid; d4 < b1; d4 += 128u) {
    const ulong off = ulong(d4) * 4ul;
    const uint2 wr = *reinterpret_cast<const device uint2 *>(norm_w + off);
    const float4 w4 = float4(
        float(as_type<bfloat2>(wr.x).x), float(as_type<bfloat2>(wr.x).y),
        float(as_type<bfloat2>(wr.y).x), float(as_type<bfloat2>(wr.y).y));
    *reinterpret_cast<device float4 *>(x_norm_out + r_dim + off) =
        *reinterpret_cast<const device float4 *>(col_tmp + r_dim + off) * rstd * w4;
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_hc_mix_proj_v5_4out_f32(
    device const float *h_stream [[buffer(0)]],
    device const float *hc_fn [[buffer(1)]],
    device float2 *part_out [[buffer(2)]],
    constant Dsv41HcMixProjParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint m0 = tg.x * 4u;
  const uint row = tg.y;
  const uint split = tg.z;
  const uint splits = 8u;
  if (m0 >= p.mix_hc || row >= p.rows || split >= splits) {
    return;
  }
  const uint vec4_n = p.hc_dim >> 2u;
  const uint i0 = (vec4_n * split) / splits;
  const uint i1 = (vec4_n * (split + 1u)) / splits;
  device const float4 *h4 =
      reinterpret_cast<device const float4 *>(h_stream + ulong(row) * ulong(p.hc_dim));
  float sh2 = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  for (uint i = i0 + tid; i < i1; i += 128u) {
    const float4 hv = h4[i];
    sh2 += dot(hv, hv);
    d0 += dot(hv, *reinterpret_cast<device const float4 *>(hc_fn + ulong(m0 + 0u) * ulong(p.hc_dim) + ulong(i) * 4ul));
    d1 += dot(hv, *reinterpret_cast<device const float4 *>(hc_fn + ulong(m0 + 1u) * ulong(p.hc_dim) + ulong(i) * 4ul));
    d2 += dot(hv, *reinterpret_cast<device const float4 *>(hc_fn + ulong(m0 + 2u) * ulong(p.hc_dim) + ulong(i) * 4ul));
    d3 += dot(hv, *reinterpret_cast<device const float4 *>(hc_fn + ulong(m0 + 3u) * ulong(p.hc_dim) + ulong(i) * 4ul));
  }
  threadgroup float tg_s[5][4];
  const float sh2_s = simd_sum(sh2);
  const float d0_s = simd_sum(d0), d1_s = simd_sum(d1), d2_s = simd_sum(d2), d3_s = simd_sum(d3);
  if (lane == 0u) {
    tg_s[0][sg] = sh2_s;
    tg_s[1][sg] = d0_s;
    tg_s[2][sg] = d1_s;
    tg_s[3][sg] = d2_s;
    tg_s[4][sg] = d3_s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 4u) {
    const float tot_h2 = tg_s[0][0] + tg_s[0][1] + tg_s[0][2] + tg_s[0][3];
    const float tot_d = tg_s[lane + 1u][0] + tg_s[lane + 1u][1] + tg_s[lane + 1u][2] + tg_s[lane + 1u][3];
    part_out[(ulong(row) * ulong(p.mix_hc) + ulong(m0 + lane)) * ulong(splits) + ulong(split)] =
        float2(tot_h2, tot_d);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void dsv41_hc_split_sinkhorn_v5_sk8_f32(
    device const float2 *part_in [[buffer(0)]],
    device const float *hc_scale [[buffer(1)]],
    device const float *hc_base [[buffer(2)]],
    device float *pre [[buffer(3)]],
    device float *post [[buffer(4)]],
    device float *comb [[buffer(5)]],
    constant Dsv41HcSplitSinkhornSplitKParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x;
  if (row >= p.n) {
    return;
  }
  threadgroup float tg_mix[64];
  const ulong row_bm = ulong(row) * ulong(p.mix_hc);
  if (lane < p.mix_hc) {
    const ulong bm = (row_bm + ulong(lane)) * 8ul;
    float tot_h2 = 0.0f, tot_dt = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 8u; ++s) {
      const float2 ps = part_in[bm + ulong(s)];
      tot_h2 += ps.x;
      tot_dt += ps.y;
    }
    tg_mix[lane] = tot_dt * rsqrt(tot_h2 / float(p.hc_dim) + p.norm_eps);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const ulong r_4 = ulong(row) * 4ul;
  const ulong r_16 = ulong(row) * 16ul;
  if (lane < 4u) {
    pre[r_4 + lane] = fast::divide(1.0f, 1.0f + fast::exp(-(tg_mix[lane] * hc_scale[0] + hc_base[lane]))) + p.eps;
    post[r_4 + lane] = fast::divide(2.0f, 1.0f + fast::exp(-(tg_mix[4u + lane] * hc_scale[1] + hc_base[4u + lane])));
  }
  float v = (lane < 16u) ? (tg_mix[8u + lane] * hc_scale[2] + hc_base[8u + lane]) : 0.0f;
  float rmax = max(v, simd_shuffle_xor(v, 1u));
  rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
  v = fast::exp(v - rmax);
  float rsum = v + simd_shuffle_xor(v, 1u);
  rsum += simd_shuffle_xor(rsum, 2u);
  v = v * fast::divide(1.0f, rsum) + p.eps;
  float csum = v + simd_shuffle_xor(v, 4u);
  csum += simd_shuffle_xor(csum, 8u);
  v *= fast::divide(1.0f, csum + p.eps);
  for (uint it = 1u; it < p.sinkhorn_iters; ++it) {
    float rs = v + simd_shuffle_xor(v, 1u);
    rs += simd_shuffle_xor(rs, 2u);
    v *= fast::divide(1.0f, rs + p.eps);
    float cs = v + simd_shuffle_xor(v, 4u);
    cs += simd_shuffle_xor(cs, 8u);
    v *= fast::divide(1.0f, cs + p.eps);
  }
  if (lane < 16u) {
    comb[r_16 + lane] = v;
  }
}

// ============================================================================
// Stage S6-C-2c: MLA + CSA2 V5 Decode Kernels (OMLX_M5_DISABLE_DSV41_MLA_CSA2_V5)
// Verified 0 B Apple10 spill, cos=1.0000000, max_abs<=2.98e-8 on M5 Ultra.
// ============================================================================

struct Dsv41Mivfp4RopeParams {
  uint n, k, padded_k, bn, padded_n, head_dim, rope_dim, pos;
};

struct Dsv41RmsNormRopeParams {
  uint rows, dim, rope_dim, start_pos;
  float eps;
  uint use_pos_buf;
};

inline float4 dsv41_csa2_v5_load_kv_f4(
    uint ki, uint win_len, uint w_start, uint start_pos, uint seq_len, uint b,
    uint win_size, uint max_comp_len, uint is_fp4, uint rec_b, int c_pos, uint col4,
    device const float *win_cache, device const float *kv_chunk, device const uchar *comp_kv) {
  if (ki < win_len) {
    const uint k_pos = w_start + ki;
    device const float *kv = (k_pos >= start_pos)
        ? (kv_chunk + (ulong(b) * ulong(seq_len) + ulong(k_pos - start_pos)) * 512ul)
        : (win_cache + (ulong(b) * ulong(win_size) + ulong(k_pos % win_size)) * 512ul);
    return *reinterpret_cast<device const float4 *>(kv + col4);
  }
  if (c_pos < 0 || uint(c_pos) >= max_comp_len) {
    return float4(0.0f);
  }
  const ulong c_idx = ulong(b) * ulong(max_comp_len) + ulong(c_pos);
  if (is_fp4 != 0u) {
    device const uchar *rec = comp_kv + c_idx * ulong(rec_b);
    const float sc = dsv41_decode_e4m3fn(uint(rec[256u + (col4 >> 4u)]));
    const uchar b0 = rec[(col4 >> 1u) + 0u];
    const uchar b1 = rec[(col4 >> 1u) + 1u];
    return float4(fp4_nibble_to_float(uint(b0) & 0x0Fu),
                  fp4_nibble_to_float(uint(b0) >> 4u),
                  fp4_nibble_to_float(uint(b1) & 0x0Fu),
                  fp4_nibble_to_float(uint(b1) >> 4u)) * sc;
  }
  device const bfloat *bk = reinterpret_cast<device const bfloat *>(comp_kv) + c_idx * 512ul + ulong(col4);
  return float4(float(bk[0]), float(bk[1]), float(bk[2]), float(bk[3]));
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_gemv_v5_coal8_fwht_rope_f32(
    device const float *x_raw [[buffer(0)]],
    device const uchar *nax_codes [[buffer(1)]],
    device const uint *nax_ms [[buffer(2)]],
    device const float *inv_freq [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Dsv41Mivfp4RopeParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = tg.x * 8u;
  if (row0 >= p.n) {
    return;
  }
  threadgroup union {
    alignas(16) float tg_x[4][64];
    float tg_red[4][8];
  } tg_mem;
  const uint rn = lane >> 2u;
  const uint wl = lane & 3u;
  const uint row = row0 + rn;
  const bool row_ok = (row < p.n);
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row0 / p.bn;
  const uint rn_in_tile = (row0 % p.bn) + rn;

  float partial = 0.0f;
  for (uint g = sg; g < groups; g += 4u) {
    dsv41_load_x_fwht64_to_tg_v5(x_raw, p.k, g, lane, tg_mem.tg_x[sg]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row_ok) {
      const ulong c_off =
          (ulong(tile_row) * ulong(groups) + ulong(g)) * (ulong(p.bn) * 32ul) +
          ulong(rn_in_tile) * 32ul + ulong(wl * 8u);
      const uint2 cw = *reinterpret_cast<device const uint2 *>(nax_codes + c_off);
      const uint ms_u = nax_ms[ulong(g) * ulong(p.padded_n) + ulong(row)];
      const float sc = omlx_m5_mivfp4_super_scale_f32(ms_u);
      threadgroup const float *tx = tg_mem.tg_x[sg] + wl * 16u;
      partial += dsv41_mivfp4_dot_u32_tg_v5(
          cw.x, sc * float((ms_u >> 16u) & 0x0Fu), sc * float((ms_u >> 20u) & 0x0Fu), tx);
      partial += dsv41_mivfp4_dot_u32_tg_v5(
          cw.y, sc * float((ms_u >> 24u) & 0x0Fu), sc * float((ms_u >> 28u) & 0x0Fu), tx + 8u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  partial += simd_shuffle_xor(partial, 1u);
  partial += simd_shuffle_xor(partial, 2u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (wl == 0u) {
    tg_mem.tg_red[sg][rn] = partial;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u && (row0 + lane) < p.n) {
    float val = tg_mem.tg_red[0][lane] + tg_mem.tg_red[1][lane] +
                tg_mem.tg_red[2][lane] + tg_mem.tg_red[3][lane];
    const uint r = row0 + lane;
    const uint col_in_h = r % p.head_dim;
    const uint rope_start = p.head_dim - p.rope_dim;
    const float partner = simd_shuffle_xor(val, 1u);
    if (col_in_h >= rope_start) {
      const float ang = float(p.pos) * inv_freq[(col_in_h - rope_start) >> 1u];
      const float cs = cos(ang);
      const float sn = sin(ang);
      val = ((lane & 1u) == 0u) ? (val * cs - partner * sn) : (val * cs + partner * sn);
    }
    y[r] = val;
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_rmsnorm_rope_bf16w_f32(
    device const float *x [[buffer(0)]],
    device const bfloat *norm_w [[buffer(1)]],
    device const float *inv_freq [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    constant Dsv41RmsNormRopeParams &p [[buffer(4)]],
    device const int *pos_buf [[buffer(5)]],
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
    const float v = x[base + d];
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
  const uint rope_start = p.dim - p.rope_dim;
  const uint half_r = p.rope_dim >> 1u;
  const float pos_f = (p.use_pos_buf != 0u) ? float(pos_buf[row]) : float(p.start_pos + row);
  for (uint d = tid; d < rope_start; d += 256u) {
    out_f32[base + d] = x[base + d] * rstd * float(norm_w[d]);
  }
  for (uint pair = tid; pair < half_r; pair += 256u) {
    const uint d0 = rope_start + pair * 2u;
    const float y0 = x[base + d0] * rstd * float(norm_w[d0]);
    const float y1 = x[base + d0 + 1u] * rstd * float(norm_w[d0 + 1u]);
    const float ang = pos_f * inv_freq[pair];
    const float cs = cos(ang);
    const float sn = sin(ang);
    out_f32[base + d0] = y0 * cs - y1 * sn;
    out_f32[base + d0 + 1u] = y1 * cs + y0 * sn;
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_csa2_mqa_reduce_v5_128t_f32(
    device const float *part_max_lse [[buffer(0)]],
    device const float *part_acc [[buffer(1)]],
    device const float *attn_sink [[buffer(2)]],
    device const float *inv_freq [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Dsv41Csa2SplitKvParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint q_row = tg_pos.x;
  if (q_row >= p.bsz * p.seq_len * p.heads) {
    return;
  }
  const uint h = q_row % p.heads;
  const uint tok = q_row / p.heads;
  const uint pos = p.start_pos + (tok % p.seq_len);
  const ulong base_slot = ulong(q_row) * ulong(p.num_splits);
  float gmax = (p.disable_sink == 0u) ? attn_sink[h] : -1e30f;
  bool has = (p.disable_sink == 0u);
  for (uint sp = 0u; sp < p.num_splits; ++sp) {
    const float ms = part_max_lse[(base_slot + sp) * 2ul + 0ul];
    const float es = part_max_lse[(base_slot + sp) * 2ul + 1ul];
    if (es > 0.0f) {
      gmax = has ? max(gmax, ms) : ms;
      has = true;
    }
  }
  const uint c0 = sg * 128u + lane * 4u;
  float4 acc = float4(0.0f);
  float tsum = (p.disable_sink == 0u) ? exp(attn_sink[h] - gmax) : 0.0f;
  for (uint sp = 0u; sp < p.num_splits; ++sp) {
    const ulong si = base_slot + sp;
    const float ms = part_max_lse[si * 2ul + 0ul];
    const float es = part_max_lse[si * 2ul + 1ul];
    if (es > 0.0f) {
      const float a = exp(ms - gmax);
      tsum += es * a;
      acc = fma(a, *reinterpret_cast<device const float4 *>(part_acc + si * 512ul + c0), acc);
    }
  }
  const float inv = (tsum > 0.0f && isfinite(tsum)) ? (1.0f / tsum) : 0.0f;
  const ulong qb = ulong(q_row) * 512ul;
  if (sg == 3u && p.inverse_rope != 0u && p.rope_dim > 0u) {
    threadgroup float tg_tail[128];
    *reinterpret_cast<threadgroup float4 *>(tg_tail + lane * 4u) = acc * inv;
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
    *reinterpret_cast<device float4 *>(out + qb + c0) =
        *reinterpret_cast<threadgroup float4 *>(tg_tail + lane * 4u);
  } else {
    *reinterpret_cast<device float4 *>(out + qb + c0) = acc * inv;
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_csa2_mqa_singlepass_v5_4h_f32(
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
  const uint h_groups = p.heads >> 2u;
  const uint g_idx = tg_pos.x;
  if (g_idx >= p.bsz * p.seq_len * h_groups) {
    return;
  }
  const uint hg = g_idx % h_groups;
  const uint tok = g_idx / h_groups;
  const uint b = tok / p.seq_len;
  const uint s = tok % p.seq_len;
  const uint pos = p.start_pos + s;
  const uint h = hg * 4u + sg;
  const uint q_row = tok * p.heads + h;
  const ulong qb = ulong(q_row) * 512ul;
  const uint c0 = lane * 4u;
  const float4 q0 = *reinterpret_cast<device const float4 *>(q + qb + c0 + 0u);
  const float4 q1 = *reinterpret_cast<device const float4 *>(q + qb + c0 + 128u);
  const float4 q2 = *reinterpret_cast<device const float4 *>(q + qb + c0 + 256u);
  const float4 q3 = *reinterpret_cast<device const float4 *>(q + qb + c0 + 384u);
  alignas(16) threadgroup float tg_kv[2][512];
  threadgroup uchar tg_valid[2];
  const uint w_base = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint w_start = max(w_base, min(p.win_floor_pos, pos));
  const uint win_len = pos - w_start + 1u;
  const uint total_keys = win_len + p.comp_k;
  const ulong idx_base = ulong(tok) * ulong(p.comp_k);
  const float log2e_sc = p.softmax_scale * 1.4426950408889634f;
  float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  float max_l = -1e30f;
  float sum_e = 0.0f;
  for (uint ki = 0u; ki < total_keys; ki += 2u) {
    const uint nb = min(2u, total_keys - ki);
    for (uint bi = 0u; bi < nb; ++bi) {
      const uint k_idx = ki + bi;
      int c_pos = -1;
      bool valid = true;
      if (k_idx >= win_len) {
        c_pos = comp_topk_idxs[idx_base + ulong(k_idx - win_len)];
        valid = (c_pos >= 0 && uint(c_pos) < p.max_compress_len);
      }
      if (tid == 0u) {
        tg_valid[bi] = valid ? 1u : 0u;
      }
      const float4 kv = valid
          ? dsv41_csa2_v5_load_kv_f4(
                k_idx, win_len, w_start, p.start_pos, p.seq_len, b,
                p.win_size, p.max_compress_len, p.is_fp4, p.record_bytes,
                c_pos, tid * 4u, win_cache, kv_chunk, compress_kv_cache)
          : float4(0.0f);
      *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + tid * 4u) = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lg[2] = {-1e30f, -1e30f};
    float bmax = -1e30f;
    bool any = false;
    #pragma clang loop unroll(full)
    for (uint bi = 0u; bi < 2u; ++bi) {
      if (bi < nb && tg_valid[bi] != 0u) {
        const float4 k0 = *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 0u);
        const float4 k1 = *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 128u);
        const float4 k2 = *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 256u);
        const float4 k3 = *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 384u);
        const float lv = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) * log2e_sc;
        lg[bi] = lv;
        bmax = any ? max(bmax, lv) : lv;
        any = true;
      }
    }
    if (any) {
      const float nmax = (sum_e > 0.0f) ? max(max_l, bmax) : bmax;
      const float rsc = (sum_e > 0.0f) ? fast::exp2(max_l - nmax) : 0.0f;
      a0 *= rsc; a1 *= rsc; a2 *= rsc; a3 *= rsc;
      sum_e *= rsc;
      max_l = nmax;
      #pragma clang loop unroll(full)
      for (uint bi = 0u; bi < 2u; ++bi) {
        if (bi < nb && tg_valid[bi] != 0u) {
          const float w = fast::exp2(lg[bi] - max_l);
          sum_e += w;
          a0 = fma(w, *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 0u), a0);
          a1 = fma(w, *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 128u), a1);
          a2 = fma(w, *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 256u), a2);
          a3 = fma(w, *reinterpret_cast<threadgroup float4 *>(tg_kv[bi] + c0 + 384u), a3);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float sr = 1.0f;
  if (p.disable_sink == 0u) {
    const float sl = attn_sink[h] * 1.4426950408889634f;
    const float fm = (sum_e > 0.0f) ? max(max_l, sl) : sl;
    sr = (sum_e > 0.0f) ? fast::exp2(max_l - fm) : 0.0f;
    sum_e = sum_e * sr + fast::exp2(sl - fm);
  }
  const float inv = (sum_e > 0.0f && isfinite(sum_e)) ? (sr / sum_e) : 0.0f;
  *reinterpret_cast<device float4 *>(out + qb + c0 + 0u) = a0 * inv;
  *reinterpret_cast<device float4 *>(out + qb + c0 + 128u) = a1 * inv;
  *reinterpret_cast<device float4 *>(out + qb + c0 + 256u) = a2 * inv;
  if (p.inverse_rope != 0u && p.rope_dim > 0u) {
    *reinterpret_cast<threadgroup float4 *>(tg_kv[0] + sg * 128u + c0) = a3 * inv;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_r = p.rope_dim >> 1u;
    const uint t_off = sg * 128u + (128u - p.rope_dim);
    for (uint pair = lane; pair < half_r; pair += 32u) {
      const float ang = float(pos) * inv_freq[pair];
      const float cs = cos(ang);
      const float sn = -sin(ang);
      const float x0 = tg_kv[0][t_off + pair * 2u];
      const float x1 = tg_kv[0][t_off + pair * 2u + 1u];
      tg_kv[0][t_off + pair * 2u] = x0 * cs - x1 * sn;
      tg_kv[0][t_off + pair * 2u + 1u] = x1 * cs + x0 * sn;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    *reinterpret_cast<device float4 *>(out + qb + c0 + 384u) =
        *reinterpret_cast<threadgroup float4 *>(tg_kv[0] + sg * 128u + c0);
  } else {
    *reinterpret_cast<device float4 *>(out + qb + c0 + 384u) = a3 * inv;
  }
}

// ============================================================================
// 9. Stage S6-E-2a Kernels: Indexer Prefill V2 (All 0 B Apple10 spill, TG<=8.6 KiB)
//    Switch: OMLX_M5_DISABLE_DSV41_INDEXER_V2
// ============================================================================

// BM=64, BN=32, BK=32, 128t (4 SGs), 8,192 B TG, gpr=52, 0 B spill.
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_direct_linear_bf16_nax_bn32_f32(
    device const float *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant Dsv41DirectLinearParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint n0_tg = tg.x * 32u;
  const uint m0_tg = tg.y * 64u;
  if (n0_tg >= p.n || m0_tg >= p.rows) {
    return;
  }

  struct DirectBf16Bn32Tg {
    union {
      struct {
        alignas(16) bfloat Xs[64u * 32u]; // 4,096 B
        alignas(16) bfloat Ws[32u * 32u]; // 2,048 B
      } kl;                               // 6,144 B
      alignas(16) float D[64u * 32u];     // 8,192 B
    };
  };
  threadgroup DirectBf16Bn32Tg tg_mem;

  constexpr auto desc_m = matmul2d_descriptor(
      16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_a = matmul2d_descriptor(
      16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_m, execution_simdgroup> op_m;
  matmul2d<desc_a, execution_simdgroup> op_a;

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tX(
      tg_mem.kl.Xs, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tW(
      tg_mem.kl.Ws, dextents<int32_t, 2>(32, 32));
  auto x_sl = tX.slice(0, int(sg * 16u));
  auto w_sl = tW.slice(0, 0);
  auto acc = op_m.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(x_sl)>,
      remove_addrspace_t<decltype(w_sl)>, float>();

  const uint r_base = tid >> 3u;   // 0..15
  const uint c4 = (tid & 7u) * 4u; // 0..28
  for (uint kd = 0u; kd < p.k; kd += 32u) {
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 4u; ++ri) {
      const uint r = r_base + ri * 16u;
      const uint gr = m0_tg + r;
      vec<bfloat, 4> xv(0.0bf);
      if (gr < p.rows && (kd + c4) < p.k) {
        xv = vec<bfloat, 4>(*reinterpret_cast<device const float4 *>(
            x + ulong(gr) * ulong(p.k) + ulong(kd + c4)));
      }
      *reinterpret_cast<threadgroup vec<bfloat, 4> *>(tg_mem.kl.Xs + r * 32u + c4) = xv;
    }
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 2u; ++ri) {
      const uint r = r_base + ri * 16u;
      const uint wn = n0_tg + r;
      ushort4 wv(0u);
      if (wn < p.n && (kd + c4) < p.k) {
        wv = *reinterpret_cast<device const ushort4 *>(
            w + ulong(wn) * ulong(p.k) + ulong(kd + c4));
      }
      *reinterpret_cast<threadgroup ushort4 *>(tg_mem.kl.Ws + r * 32u + c4) = wv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kd == 0u) {
      op_m.run(x_sl, w_sl, acc);
    } else {
      op_a.run(x_sl, w_sl, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tD(
      tg_mem.D, dextents<int32_t, 2>(32, 64));
  acc.store(tD.slice(0, int(sg * 16u)));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint dc = (tid & 7u) * 4u;
  const uint dr = tid >> 3u; // 0..15
  const float os = p.out_scale;
  #pragma clang loop unroll(full)
  for (uint ri = 0u; ri < 4u; ++ri) {
    const uint lr = dr + ri * 16u;
    const uint gr = m0_tg + lr;
    if (gr < p.rows) {
      const uint gn = n0_tg + dc;
      if ((gn + 3u) < p.n) {
        const float4 v = *reinterpret_cast<threadgroup const float4 *>(
            tg_mem.D + lr * 32u + dc);
        *reinterpret_cast<device float4 *>(
            y + ulong(gr) * ulong(p.n) + ulong(gn)) = v * os;
      } else {
        for (uint c = 0u; c < 4u; ++c) {
          if ((gn + c) < p.n) {
            y[ulong(gr) * ulong(p.n) + ulong(gn + c)] =
                tg_mem.D[lr * 32u + dc + c] * os;
          }
        }
      }
    }
  }
}

// Race-free 2-stage parallel compressor pool for ratio=2 (180x vs serial 2-TG loop).
kernel void dsv41_compressor_pool_r2_par_f32(
    device const float *c_kv [[buffer(0)]],
    device const float *c_sc [[buffer(1)]],
    device const float *kv_state [[buffer(2)]],
    device const float *sc_state [[buffer(3)]],
    device float *latents_out [[buffer(4)]],
    constant Dsv41CompressorPoolParams &p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint d = gid.x;
  const uint j = gid.y;
  const uint b = gid.z;
  if (d >= p.head_dim || j >= p.new_latents || b >= p.bsz || p.ratio != 2u) {
    return;
  }
  const uint prev_c = p.start_pos >> 1u;
  const uint pos_end = (prev_c + j) * 2u + 1u;
  const uint pos_beg = pos_end - 1u;
  const ulong st_base = ulong(b) * 2ul * ulong(p.head_dim);
  const ulong src_b = ulong(b) * ulong(p.seq_len) * ulong(p.head_dim);

  float v0, s0;
  if (pos_beg < p.start_pos) {
    const uint sl = pos_beg & 1u;
    v0 = kv_state[st_base + ulong(sl) * ulong(p.head_dim) + ulong(d)];
    s0 = sc_state[st_base + ulong(sl) * ulong(p.head_dim) + ulong(d)];
  } else {
    const ulong off = src_b + ulong(pos_beg - p.start_pos) * ulong(p.head_dim) + ulong(d);
    v0 = c_kv[off];
    s0 = c_sc[off];
  }
  const ulong off1 = src_b + ulong(pos_end - p.start_pos) * ulong(p.head_dim) + ulong(d);
  const float v1 = c_kv[off1];
  const float s1 = c_sc[off1];
  const float smax = max(s0, s1);
  const float e0 = exp(s0 - smax);
  const float e1 = exp(s1 - smax);
  const float inv = 1.0f / (e0 + e1);
  latents_out[(ulong(b) * ulong(p.new_latents) + ulong(j)) * ulong(p.head_dim) + ulong(d)] =
      (e0 * v0 + e1 * v1) * inv;
}

kernel void dsv41_compressor_pool_r2_tail_f32(
    device const float *c_kv [[buffer(0)]],
    device const float *c_sc [[buffer(1)]],
    device float *kv_state [[buffer(2)]],
    device float *sc_state [[buffer(3)]],
    constant Dsv41CompressorPoolParams &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint d = gid.x;
  const uint b = gid.y;
  if (d >= p.head_dim || b >= p.bsz || p.ratio != 2u) {
    return;
  }
  const uint n_keep = min(p.seq_len, 2u);
  const ulong st_base = ulong(b) * 2ul * ulong(p.head_dim);
  const ulong src_b = ulong(b) * ulong(p.seq_len) * ulong(p.head_dim);
  for (uint k = 0u; k < n_keep; ++k) {
    const uint t = p.seq_len - n_keep + k;
    const uint sl = (p.start_pos + t) & 1u;
    const ulong src_o = src_b + ulong(t) * ulong(p.head_dim) + ulong(d);
    const ulong dst_o = st_base + ulong(sl) * ulong(p.head_dim) + ulong(d);
    kv_state[dst_o] = c_kv[src_o];
    sc_state[dst_o] = c_sc[src_o];
  }
}

// Prefill interleaved RoPE: computes cos/sin ONCE per (bs, pair) across all heads.
kernel void dsv41_rope_interleaved_prefill_f32(
    device float *x [[buffer(0)]],
    device const float *inv_freq [[buffer(1)]],
    constant Dsv41RopePosParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint half_r = p.rope_dim >> 1u;
  const uint total = p.bsz * p.seq_len * half_r;
  if (gid >= total || half_r == 0u) {
    return;
  }
  const uint pair = gid % half_r;
  const uint bs = gid / half_r;
  const uint pos = p.start_pos + (bs % p.seq_len);
  const float ang = float(pos) * inv_freq[pair];
  const float cs = cos(ang);
  const float sn_raw = sin(ang);
  const float sn = (p.inverse != 0u) ? -sn_raw : sn_raw;
  const ulong base = ulong(bs) * ulong(p.heads) * ulong(p.stride) +
                     ulong(p.stride - p.rope_dim) + ulong(pair * 2u);
  const ulong st = ulong(p.stride);
  for (uint h = 0u; h < p.heads; ++h) {
    const ulong off = base + ulong(h) * st;
    const float2 v = *reinterpret_cast<device float2 *>(x + off);
    *reinterpret_cast<device float2 *>(x + off) =
        float2(v.x * cs - v.y * sn, v.y * cs + v.x * sn);
  }
}

// Coalesced 4-lane/group FP4 E8M0 activation quant -> bfloat output only (no dead f32 writeback).
kernel void dsv41_fp4_act_quant_e8m0_coal_bf16(
    device const float *data [[buffer(0)]],
    device bfloat *out_bf16 [[buffer(1)]],
    constant uint &total_groups_32 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint g = gid >> 2u;
  const uint sub = gid & 3u;
  if (g >= total_groups_32) {
    return;
  }
  const ulong base = ulong(g) * 32ul + ulong(sub) * 8ul;
  const float4 v0 = *reinterpret_cast<device const float4 *>(data + base);
  const float4 v1 = *reinterpret_cast<device const float4 *>(data + base + 4ul);
  const float4 av = max(fabs(v0), fabs(v1));
  float amax = max(6.0f * exp2(-126.0f), max(max(av.x, av.y), max(av.z, av.w)));
  amax = max(amax, simd_shuffle_xor(amax, 1u));
  amax = max(amax, simd_shuffle_xor(amax, 2u));
  const float sc = nax_decode_e8m0(nax_encode_e8m0_round_up(amax / 6.0f));
  const float inv = 1.0f / sc;
  const float4 u0 = clamp(v0 * inv, -6.0f, 6.0f);
  const float4 u1 = clamp(v1 * inv, -6.0f, 6.0f);
  const float4 q0 = float4(fp4_nibble_to_float(nax_encode_e2m1(u0.x)),
                           fp4_nibble_to_float(nax_encode_e2m1(u0.y)),
                           fp4_nibble_to_float(nax_encode_e2m1(u0.z)),
                           fp4_nibble_to_float(nax_encode_e2m1(u0.w))) * sc;
  const float4 q1 = float4(fp4_nibble_to_float(nax_encode_e2m1(u1.x)),
                           fp4_nibble_to_float(nax_encode_e2m1(u1.y)),
                           fp4_nibble_to_float(nax_encode_e2m1(u1.z)),
                           fp4_nibble_to_float(nax_encode_e2m1(u1.w))) * sc;
  *reinterpret_cast<device vec<bfloat, 4> *>(out_bf16 + base) = vec<bfloat, 4>(q0);
  *reinterpret_cast<device vec<bfloat, 4> *>(out_bf16 + base + 4ul) = vec<bfloat, 4>(q1);
}

// Native BF16 Apple10 NAX Indexer Score (BT=2, 8,448 B TG, gpr=76, 0 B spill).
[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_indexer_score_nax_bf16_bt2(
    device const bfloat *q_idx_bf16 [[buffer(0)]],
    device const bfloat *index_k_cache [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *scores_out [[buffer(3)]],
    constant Dsv41IndexerScoreNaxParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint c_base_tg = tg.x * 256u;
  const uint tok0 = tg.y * 2u;
  const uint rows = p.bsz * p.seq_len;
  if (c_base_tg >= p.score_cols || tok0 >= rows || p.inh != 32u || p.ihd != 128u) {
    return;
  }
  const uint tok1 = tok0 + 1u;
  const bool has_t1 = (tok1 < rows);
  const uint b0 = tok0 / p.seq_len;
  const uint clen0 = (p.start_pos + (tok0 % p.seq_len) + 1u) / p.ratio;
  const uint clen1 = has_t1 ? ((p.start_pos + (tok1 % p.seq_len) + 1u) / p.ratio) : 0u;
  const uint max_clen = has_t1 ? max(clen0, clen1) : clen0;
  const ulong k_b_base = ulong(b0) * ulong(p.max_compress_len);
  const ulong q_tok0_base = ulong(tok0) * 32ul * 128ul;
  const ulong q_tok1_base = ulong(tok1) * 32ul * 128ul;
  const ulong out0_base = ulong(tok0) * ulong(p.score_cols);
  const ulong out1_base = ulong(tok1) * ulong(p.score_cols);

  struct IdxBt2Bf16Tg {
    union {
      struct {
        alignas(16) bfloat Qs[64u * 32u];
        alignas(16) bfloat Ks[64u * 32u];
      } kl;
      alignas(16) float D[32u * 64u];
    };
    float W[64u];
  };
  threadgroup IdxBt2Bf16Tg tg_mem;
  if (tid < 32u) {
    tg_mem.W[tid] = weights[ulong(tok0) * 32ul + ulong(tid)];
  } else if (tid < 64u && has_t1) {
    tg_mem.W[32u + (tid - 32u)] = weights[ulong(tok1) * 32ul + ulong(tid - 32u)];
  }

  constexpr auto desc_m = matmul2d_descriptor(
      16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_a = matmul2d_descriptor(
      16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_m, execution_simdgroup> op_m;
  matmul2d<desc_a, execution_simdgroup> op_a;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
      tg_mem.kl.Qs, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK(
      tg_mem.kl.Ks, dextents<int32_t, 2>(32, 64));

  const uint sg_t = sg >> 2u;
  const uint sg_h = (sg >> 1u) & 1u;
  const uint sg_c = sg & 1u;
  auto q_sl = tQ.slice(0, int(sg_t * 32u + sg_h * 16u));
  auto k_sl = tK.slice(0, int(sg_c * 32u));
  const uint r_base = tid >> 3u;
  const uint c4 = (tid & 7u) * 4u;

  for (uint c_sub = 0u; c_sub < 4u; ++c_sub) {
    const uint c0 = c_base_tg + c_sub * 64u;
    if (c0 >= p.score_cols) {
      break;
    }
    if (c0 >= max_clen) {
      if (tid < 64u && (c0 + tid) < p.score_cols) {
        scores_out[out0_base + ulong(c0 + tid)] = -INFINITY;
        if (has_t1) {
          scores_out[out1_base + ulong(c0 + tid)] = -INFINITY;
        }
      }
      continue;
    }
    auto acc = op_m.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(q_sl)>,
        remove_addrspace_t<decltype(k_sl)>, float>();
    for (uint kd = 0u; kd < 128u; kd += 32u) {
      const uint d0 = kd + c4;
      *reinterpret_cast<threadgroup ushort4 *>(tg_mem.kl.Qs + r_base * 32u + c4) =
          *reinterpret_cast<device const ushort4 *>(
              q_idx_bf16 + q_tok0_base + ulong(r_base) * 128ul + ulong(d0));
      *reinterpret_cast<threadgroup ushort4 *>(tg_mem.kl.Qs + (32u + r_base) * 32u + c4) =
          has_t1 ? *reinterpret_cast<device const ushort4 *>(
                       q_idx_bf16 + q_tok1_base + ulong(r_base) * 128ul + ulong(d0))
                 : ushort4(0u);
      const uint c_idx0 = c0 + r_base;
      const uint c_idx1 = c0 + r_base + 32u;
      *reinterpret_cast<threadgroup ushort4 *>(tg_mem.kl.Ks + r_base * 32u + c4) =
          (c_idx0 < max_clen && c_idx0 < p.total_c)
              ? *reinterpret_cast<device const ushort4 *>(
                    index_k_cache + (k_b_base + ulong(c_idx0)) * 128ul + ulong(d0))
              : ushort4(0u);
      *reinterpret_cast<threadgroup ushort4 *>(tg_mem.kl.Ks + (r_base + 32u) * 32u + c4) =
          (c_idx1 < max_clen && c_idx1 < p.total_c)
              ? *reinterpret_cast<device const ushort4 *>(
                    index_k_cache + (k_b_base + ulong(c_idx1)) * 128ul + ulong(d0))
              : ushort4(0u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (kd == 0u) {
        op_m.run(q_sl, k_sl, acc);
      } else {
        op_a.run(q_sl, k_sl, acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tD(
        tg_mem.D, dextents<int32_t, 2>(64, 32));
    if (sg_t == 0u) {
      acc.store(tD.slice(int(sg_c * 32u), int(sg_h * 16u)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u && (c0 + tid) < p.score_cols) {
      if ((c0 + tid) >= clen0 || (c0 + tid) >= p.total_c) {
        scores_out[out0_base + ulong(c0 + tid)] = -INFINITY;
      } else {
        float sum = 0.0f;
        for (uint h = 0u; h < 32u; ++h) {
          sum += max(0.0f, tg_mem.D[h * 64u + tid]) * tg_mem.W[h];
        }
        scores_out[out0_base + ulong(c0 + tid)] = sum;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (has_t1) {
      if (sg_t == 1u) {
        acc.store(tD.slice(int(sg_c * 32u), int(sg_h * 16u)));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 64u && (c0 + tid) < p.score_cols) {
        if ((c0 + tid) >= clen1 || (c0 + tid) >= p.total_c) {
          scores_out[out1_base + ulong(c0 + tid)] = -INFINITY;
        } else {
          float sum = 0.0f;
          for (uint h = 0u; h < 32u; ++h) {
            sum += max(0.0f, tg_mem.D[h * 64u + tid]) * tg_mem.W[32u + h];
          }
          scores_out[out1_base + ulong(c0 + tid)] = sum;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Native BF16 Apple10 NAX Compact-Candidate Indexer Score (8,608 B TG, gpr=72, 0 B spill).
[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_indexer_score_nax_bf16_cand(
    device const bfloat *q_idx_bf16 [[buffer(0)]],
    device const bfloat *index_k_cache [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device const uint *cand_block_ids [[buffer(3)]],
    device const uint *cand_block_counts [[buffer(4)]],
    device float *scores_out [[buffer(5)]],
    constant Dsv41IndexerScoreNaxParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint c_base_tg = tg.x * 256u;
  const uint tok = tg.y;
  const uint rows = p.bsz * p.seq_len;
  if (c_base_tg >= p.score_cols || tok >= rows || p.inh != 32u || p.ihd != 128u) {
    return;
  }
  const uint b = tok / p.seq_len;
  const uint clen = (p.start_pos + (tok % p.seq_len) + 1u) / p.ratio;
  const bool compact = (p.use_cand_ids != 0u);
  const uint n_blks = compact ? cand_block_counts[tok] : 0u;
  const uint n_valid = compact ? min(p.score_cols, n_blks * p.block_size) : clen;
  const ulong out_tok_base = ulong(tok) * ulong(p.score_cols);

  struct IdxCandBf16Tg {
    union {
      struct {
        alignas(16) bfloat Qs[32u * 32u];
        alignas(16) bfloat Ks[64u * 32u];
      } kl;
      alignas(16) float D[32u * 64u];
    };
    float W[32u];
    uint blk_ids[8u];
    uint c_real[64u];
  };
  threadgroup IdxCandBf16Tg tg_mem;
  if (tid < 32u) {
    tg_mem.W[tid] = weights[ulong(tok) * 32ul + ulong(tid)];
  }

  constexpr auto desc_m = matmul2d_descriptor(
      16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_a = matmul2d_descriptor(
      16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_m, execution_simdgroup> op_m;
  matmul2d<desc_a, execution_simdgroup> op_a;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
      tg_mem.kl.Qs, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK(
      tg_mem.kl.Ks, dextents<int32_t, 2>(32, 64));

  const uint sg_h = sg >> 1u;
  const uint sg_c = sg & 1u;
  auto q_sl = tQ.slice(0, int(sg_h * 16u));
  auto k_sl = tK.slice(0, int(sg_c * 32u));
  const ulong q_tok_base = ulong(tok) * 32ul * 128ul;
  const ulong k_b_base = ulong(b) * ulong(p.max_compress_len);
  const ulong cb_base = ulong(tok) * ulong(p.topk_blocks);
  const uint r_base = tid >> 3u;
  const uint c4 = (tid & 7u) * 4u;

  for (uint c_sub = 0u; c_sub < 4u; ++c_sub) {
    const uint c0 = c_base_tg + c_sub * 64u;
    if (c0 >= p.score_cols) {
      break;
    }
    if (c0 >= n_valid) {
      if (tid < 64u && (c0 + tid) < p.score_cols) {
        scores_out[out_tok_base + ulong(c0 + tid)] = -INFINITY;
      }
      continue;
    }
    if (compact) {
      if (p.block_size == 8u) {
        if (tid < 8u) {
          const uint b_idx = (c0 >> 3u) + tid;
          tg_mem.blk_ids[tid] =
              (b_idx < n_blks) ? cand_block_ids[cb_base + ulong(b_idx)] : 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
          const uint blk = tg_mem.blk_ids[tid >> 3u];
          const uint pos_r = (blk != 0xFFFFFFFFu && (c0 + tid) < n_valid)
                                 ? (blk * 8u + (tid & 7u))
                                 : 0xFFFFFFFFu;
          tg_mem.c_real[tid] = (pos_r < clen && pos_r < p.total_c) ? pos_r : 0xFFFFFFFFu;
        }
      } else if (tid < 64u) {
        const uint ci = c0 + tid;
        if (ci < n_valid) {
          const uint b_idx = ci / p.block_size;
          const uint b_off = ci % p.block_size;
          const uint blk = (b_idx < n_blks) ? cand_block_ids[cb_base + ulong(b_idx)] : 0xFFFFFFFFu;
          const uint pos_r = (blk != 0xFFFFFFFFu) ? (blk * p.block_size + b_off) : 0xFFFFFFFFu;
          tg_mem.c_real[tid] = (pos_r < clen && pos_r < p.total_c) ? pos_r : 0xFFFFFFFFu;
        } else {
          tg_mem.c_real[tid] = 0xFFFFFFFFu;
        }
      }
    } else if (tid < 64u) {
      const uint pos_r = c0 + tid;
      tg_mem.c_real[tid] = (pos_r < clen && pos_r < p.total_c) ? pos_r : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc = op_m.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(q_sl)>,
        remove_addrspace_t<decltype(k_sl)>, float>();
    for (uint kd = 0u; kd < 128u; kd += 32u) {
      const uint d0 = kd + c4;
      *reinterpret_cast<threadgroup ushort4 *>(tg_mem.kl.Qs + r_base * 32u + c4) =
          *reinterpret_cast<device const ushort4 *>(
              q_idx_bf16 + q_tok_base + ulong(r_base) * 128ul + ulong(d0));
      *reinterpret_cast<threadgroup ushort4 *>(tg_mem.kl.Qs + (r_base + 16u) * 32u + c4) =
          *reinterpret_cast<device const ushort4 *>(
              q_idx_bf16 + q_tok_base + ulong(r_base + 16u) * 128ul + ulong(d0));
      #pragma clang loop unroll(full)
      for (uint ri = 0u; ri < 4u; ++ri) {
        const uint kr = r_base + ri * 16u;
        const uint pos_r = tg_mem.c_real[kr];
        *reinterpret_cast<threadgroup ushort4 *>(tg_mem.kl.Ks + kr * 32u + c4) =
            (pos_r != 0xFFFFFFFFu)
                ? *reinterpret_cast<device const ushort4 *>(
                      index_k_cache + (k_b_base + ulong(pos_r)) * 128ul + ulong(d0))
                : ushort4(0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (kd == 0u) {
        op_m.run(q_sl, k_sl, acc);
      } else {
        op_a.run(q_sl, k_sl, acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tD(
        tg_mem.D, dextents<int32_t, 2>(64, 32));
    acc.store(tD.slice(int(sg_c * 32u), int(sg_h * 16u)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u && (c0 + tid) < p.score_cols) {
      if (tg_mem.c_real[tid] == 0xFFFFFFFFu) {
        scores_out[out_tok_base + ulong(c0 + tid)] = -INFINITY;
      } else {
        float sum = 0.0f;
        for (uint h = 0u; h < 32u; ++h) {
          sum += max(0.0f, tg_mem.D[h * 64u + tid]) * tg_mem.W[h];
        }
        scores_out[out_tok_base + ulong(c0 + tid)] = sum;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 2-pass 11-bit Radix-2048 + conditional 3rd 10-bit pass (100% exact on ties, 0 B spill, 8,256 B TG).
[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_indexer_cand_blocks_r2048_f32(
    device const float *row_scores [[buffer(0)]],
    device uint *cand_block_ids [[buffer(1)]],
    device uint *cand_block_counts [[buffer(2)]],
    constant Dsv41IndexerCandParams &p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint tok = tg.x;
  if (tok >= p.bsz * p.seq_len || p.block_size == 0u) {
    return;
  }
  const uint t = tok % p.seq_len;
  const uint clen = (p.start_pos + t + 1u) / p.ratio;
  const uint num_valid_blocks = (clen == 0u) ? 0u : ((clen - 1u) / p.block_size + 1u);
  device const float *sc_row = row_scores + ulong(tok) * ulong(p.cand_stride);
  device uint *out_ids = cand_block_ids + ulong(tok) * ulong(p.topk_blocks);
  if (clen == 0u) {
    if (tid == 0u) cand_block_counts[tok] = 0u;
    return;
  }
  if (num_valid_blocks <= p.topk_blocks) {
    for (uint blk = tid; blk < num_valid_blocks; blk += 256u) out_ids[blk] = blk;
    if (tid == 0u) cand_block_counts[tok] = num_valid_blocks;
    return;
  }

  threadgroup atomic_uint tg_hist[2048];
  threadgroup uint tg_gt[8];
  threadgroup uint tg_meta[5]; // {prefix_val, bucket_cnt, rem_k, tot_fin, pass_mask}
  const uint last_blk = (clen - 1u) / p.block_size;
  if (tid == 0u) {
    tg_meta[0] = 0u; tg_meta[1] = 2u; tg_meta[2] = p.topk_blocks;
    tg_meta[3] = 0u; tg_meta[4] = 0xFFFFFC00u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto load_bmax = [&](uint blk) -> float {
    if (blk == last_blk) return INFINITY;
    const uint j0 = blk * p.block_size;
    if (p.block_size == 8u && j0 + 8u <= clen) {
      const float4 v0 = *reinterpret_cast<device const float4 *>(sc_row + j0);
      const float4 v1 = *reinterpret_cast<device const float4 *>(sc_row + j0 + 4u);
      const float4 vm = max(v0, v1);
      return max(max(vm.x, vm.y), max(vm.z, vm.w));
    }
    float bmax = -INFINITY;
    const uint j1 = min(clen, j0 + p.block_size);
    for (uint j = j0; j < j1; ++j) bmax = max(bmax, sc_row[j]);
    return bmax;
  };

  for (int pass = 0; pass < 3; ++pass) {
    if (pass == 2 && tg_meta[1] <= 1u) break;
    if (pass == 2 && tid == 0u) tg_meta[4] = 0xFFFFFFFFu;
    const uint bins = (pass < 2) ? 2048u : 1024u;
    const uint shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
    const uint mask = bins - 1u;
    const uint prefix_mask = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
    for (uint b = tid; b < bins; b += 256u) {
      atomic_store_explicit(&tg_hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint prefix_val = tg_meta[0];
    const uint rem = tg_meta[2];
    for (uint blk = tid; blk < num_valid_blocks; blk += 256u) {
      const float bmax = load_bmax(blk);
      if (bmax > -INFINITY) {
        const uint ok = dsv41_float_to_ordered_u32_canon(bmax);
        if ((ok & prefix_mask) == prefix_val) {
          atomic_fetch_add_explicit(&tg_hist[(ok >> shift) & mask], 1u, memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_chunks = bins >> 8u;
    if (tid == 0u) tg_meta[1] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint running = 0u;
    bool found = false;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
      const uint rev = (bins - 1u) - (ch * 256u + tid);
      const uint cnt = atomic_load_explicit(&tg_hist[rev], memory_order_relaxed);
      const uint sg_p = simd_prefix_exclusive_sum(cnt);
      const uint sg_t = simd_sum(cnt);
      if (lane == 0u) tg_gt[sg] = sg_t;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const uint sv = (lane < 8u) ? tg_gt[lane] : 0u;
        const uint sp = simd_prefix_exclusive_sum(sv);
        if (lane < 8u) tg_gt[lane] = sp;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint pre = running + tg_gt[sg] + sg_p;
      if (!found && pre < rem && (pre + cnt) >= rem) {
        tg_meta[0] = prefix_val | (rev << shift);
        tg_meta[1] = cnt;
        tg_meta[2] = rem - pre;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 255u) tg_gt[0] = pre + cnt;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      running = tg_gt[0];
      if (running >= rem) found = true;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (pass == 0) {
      if (tid == 0u) tg_meta[3] = running;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tg_meta[3] <= p.topk_blocks) break;
    }
  }

  const uint tot_fin = tg_meta[3];
  if (tid == 0u) {
    atomic_store_explicit(&tg_hist[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_hist[1], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint thresh_ord = tg_meta[0];
  const uint pass_mask = tg_meta[4];
  const uint thresh_masked = thresh_ord & pass_mask;
  const uint eq_budget = tg_meta[2];
  const bool need_eq = (tot_fin > p.topk_blocks && eq_budget > 0u);
  const uint blk_chunks = (num_valid_blocks + 255u) >> 8u;
  for (uint ch = 0u; ch < blk_chunks; ++ch) {
    const uint blk = ch * 256u + tid;
    const float bmax = (blk < num_valid_blocks) ? load_bmax(blk) : -INFINITY;
    const bool fin = (blk < num_valid_blocks && bmax > -INFINITY);
    const uint ord = fin ? (dsv41_float_to_ordered_u32_canon(bmax) & pass_mask) : 0u;
    const uint is_gt = (tot_fin <= p.topk_blocks)
                           ? (fin ? 1u : 0u)
                           : ((fin && ord > thresh_masked) ? 1u : 0u);
    const uint is_eq = (need_eq && fin && ord == thresh_masked) ? 1u : 0u;
    uint keep = is_gt;
    if (need_eq) {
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
      if (is_eq != 0u && (tg_gt[sg] + eq_pre) < eq_budget) keep = 1u;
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
      if (out_p < p.topk_blocks) out_ids[out_p] = blk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    cand_block_counts[tok] = min(
        atomic_load_explicit(&tg_hist[0], memory_order_relaxed), p.topk_blocks);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_indexer_topk_r2048_f32(
    device const float *scores [[buffer(0)]],
    device const uint *cand_block_ids [[buffer(1)]],
    device const uint *cand_block_counts [[buffer(2)]],
    device int *topk_out [[buffer(3)]],
    constant Dsv41IndexerTopkParams &p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint tok = tg.x;
  if (tok >= p.rows || p.topk == 0u) {
    return;
  }
  const uint t = tok % p.seq_len;
  const uint clen = (p.start_pos + t + 1u) / p.ratio;
  const bool compact = (p.use_compact_cands != 0u);
  const uint n_blks = compact ? cand_block_counts[tok] : 0u;
  const uint avail = compact ? min(p.score_cols, n_blks * p.block_size)
                             : min(clen, p.total_c);
  device int *dst = topk_out + ulong(tok) * ulong(p.topk);
  if (!compact && avail <= p.topk) {
    for (uint k = tid; k < p.topk; k += 256u) {
      dst[k] = (k < avail) ? int(k) : -1;
    }
    return;
  }
  if (avail == 0u) {
    for (uint k = tid; k < p.topk; k += 256u) dst[k] = -1;
    return;
  }
  device const float *sc_row = scores + ulong(tok) * ulong(p.score_cols);
  device const uint *cb_row = cand_block_ids + ulong(tok) * ulong(p.topk_blocks);
  auto map_real = [&](uint ci) -> int {
    if (!compact) return int(ci);
    if (p.block_size == 8u) return int(cb_row[ci >> 3u] * 8u + (ci & 7u));
    return int(cb_row[ci / p.block_size] * p.block_size + (ci % p.block_size));
  };

  threadgroup atomic_uint tg_hist[2048];
  threadgroup uint tg_gt[8];
  threadgroup uint tg_meta[5]; // {prefix_val, bucket_cnt, rem_k, tot_fin, pass_mask}
  if (tid == 0u) {
    tg_meta[0] = 0u; tg_meta[1] = 2u; tg_meta[2] = p.topk;
    tg_meta[3] = 0u; tg_meta[4] = 0xFFFFFC00u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool row_aligned4 = ((p.score_cols & 3u) == 0u);
  const uint avail4 = row_aligned4 ? (avail >> 2u) : 0u;
  for (int pass = 0; pass < 3; ++pass) {
    if (pass == 2 && tg_meta[1] <= 1u) break;
    if (pass == 2 && tid == 0u) tg_meta[4] = 0xFFFFFFFFu;
    const uint bins = (pass < 2) ? 2048u : 1024u;
    const uint shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
    const uint mask = bins - 1u;
    const uint prefix_mask = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
    for (uint b = tid; b < bins; b += 256u) {
      atomic_store_explicit(&tg_hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint prefix_val = tg_meta[0];
    const uint rem = tg_meta[2];
    if (row_aligned4) {
      device const float4 *sc4 = reinterpret_cast<device const float4 *>(sc_row);
      for (uint c4 = tid; c4 < avail4; c4 += 256u) {
        const float4 fv = sc4[c4];
        if (fv.x > -INFINITY) { const uint ok = dsv41_float_to_ordered_u32_canon(fv.x); if ((ok & prefix_mask) == prefix_val) atomic_fetch_add_explicit(&tg_hist[(ok >> shift) & mask], 1u, memory_order_relaxed); }
        if (fv.y > -INFINITY) { const uint ok = dsv41_float_to_ordered_u32_canon(fv.y); if ((ok & prefix_mask) == prefix_val) atomic_fetch_add_explicit(&tg_hist[(ok >> shift) & mask], 1u, memory_order_relaxed); }
        if (fv.z > -INFINITY) { const uint ok = dsv41_float_to_ordered_u32_canon(fv.z); if ((ok & prefix_mask) == prefix_val) atomic_fetch_add_explicit(&tg_hist[(ok >> shift) & mask], 1u, memory_order_relaxed); }
        if (fv.w > -INFINITY) { const uint ok = dsv41_float_to_ordered_u32_canon(fv.w); if ((ok & prefix_mask) == prefix_val) atomic_fetch_add_explicit(&tg_hist[(ok >> shift) & mask], 1u, memory_order_relaxed); }
      }
      const uint tail_ci = (avail4 << 2u) + tid;
      if (tail_ci < avail) {
        const float v = sc_row[tail_ci];
        if (v > -INFINITY) {
          const uint ok = dsv41_float_to_ordered_u32_canon(v);
          if ((ok & prefix_mask) == prefix_val) atomic_fetch_add_explicit(&tg_hist[(ok >> shift) & mask], 1u, memory_order_relaxed);
        }
      }
    } else {
      for (uint ci = tid; ci < avail; ci += 256u) {
        const float v = sc_row[ci];
        if (v > -INFINITY) {
          const uint ok = dsv41_float_to_ordered_u32_canon(v);
          if ((ok & prefix_mask) == prefix_val) atomic_fetch_add_explicit(&tg_hist[(ok >> shift) & mask], 1u, memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_chunks = bins >> 8u;
    if (tid == 0u) tg_meta[1] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint running = 0u;
    bool found = false;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
      const uint rev = (bins - 1u) - (ch * 256u + tid);
      const uint cnt = atomic_load_explicit(&tg_hist[rev], memory_order_relaxed);
      const uint sg_p = simd_prefix_exclusive_sum(cnt);
      const uint sg_t = simd_sum(cnt);
      if (lane == 0u) tg_gt[sg] = sg_t;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const uint sv = (lane < 8u) ? tg_gt[lane] : 0u;
        const uint sp = simd_prefix_exclusive_sum(sv);
        if (lane < 8u) tg_gt[lane] = sp;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint pre = running + tg_gt[sg] + sg_p;
      if (!found && pre < rem && (pre + cnt) >= rem) {
        tg_meta[0] = prefix_val | (rev << shift);
        tg_meta[1] = cnt;
        tg_meta[2] = rem - pre;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 255u) tg_gt[0] = pre + cnt;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      running = tg_gt[0];
      if (running >= rem) found = true;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (pass == 0) {
      if (tid == 0u) tg_meta[3] = running;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tg_meta[3] <= p.topk) break;
    }
  }

  const uint tot_fin = tg_meta[3];
  if (tot_fin == 0u) {
    for (uint k = tid; k < p.topk; k += 256u) dst[k] = -1;
    return;
  }
  if (tid == 0u) {
    atomic_store_explicit(&tg_hist[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_hist[1], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint thresh_ord = tg_meta[0];
  const uint pass_mask = tg_meta[4];
  const uint thresh_masked = thresh_ord & pass_mask;
  const uint eq_budget = tg_meta[2];
  const bool need_eq = (tot_fin > p.topk && eq_budget > 0u);
  const uint chunks = (avail + 255u) >> 8u;
  for (uint ch = 0u; ch < chunks; ++ch) {
    const uint ci = ch * 256u + tid;
    const float v = (ci < avail) ? sc_row[ci] : -INFINITY;
    const bool fin = (ci < avail && v > -INFINITY);
    const uint ord = fin ? (dsv41_float_to_ordered_u32_canon(v) & pass_mask) : 0u;
    const uint is_gt = (tot_fin <= p.topk)
                           ? (fin ? 1u : 0u)
                           : ((fin && ord > thresh_masked) ? 1u : 0u);
    const uint is_eq = (need_eq && fin && ord == thresh_masked) ? 1u : 0u;
    uint keep = is_gt;
    if (need_eq) {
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
      if (is_eq != 0u && (tg_gt[sg] + eq_pre) < eq_budget) keep = 1u;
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
      if (out_p < p.topk) dst[out_p] = map_real(ci);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint filled = atomic_load_explicit(&tg_hist[0], memory_order_relaxed);
  for (uint k = filled + tid; k < p.topk; k += 256u) dst[k] = -1;
}

// ============================================================================
// 10. Stage S6-E-2b: Compile-Time Specialized 0-Spill CSA2 Prefill V2 Kernels
//   - dsv41_csa2_nax_prefill_v2_bf16_f32: H=16, 256t, Q-in-regs, half NAX,
//     tg=4,176 B, gpr=122, 0 B spill (1.43x-1.45x vs k16 on 128K BF16 KV,
//     cos=1.0000000; avoids bfloat Q/KV truncation KL spikes).
//   - dsv41_csa2_nax_prefill_v2_fp4_f32: H=32, 512t direct (no KV_tg), half NAX,
//     fast bit-exact E4M3FN decode, tg=8,272 B, gpr=112, 0 B spill
//     (1.36x-1.37x vs k16 on 128K FP4 KV, cos=1.0000000).
// ============================================================================
inline float dsv41_csa2_v2_dec_e4m3(uint code) {
  const uint sbit = (code & 0x80u) << 24u;
  const uint mag7 = code & 0x7Fu;
  const uint e = mag7 >> 3u;
  const uint m = mag7 & 0x07u;
  const float norm_v = as_type<float>(sbit | ((e + 120u) << 23u) | (m << 20u));
  const float sub_v = as_type<float>(sbit | as_type<uint>(float(m) * 0.001953125f));
  const float v = (e == 0u) ? sub_v : norm_v;
  return (mag7 == 0x7Fu) ? NAN : v;
}

template <typename T>
inline vec<T, 4> dsv41_csa2_v2_f4_to_t4(float4 v) {
  return vec<T, 4>(T(v.x), T(v.y), T(v.z), T(v.w));
}

template <typename T, bool TransposeB>
__attribute__((always_inline))
inline void dsv41_csa2_v2_mma_1x1_k32(
    thread vec<float, 8> &c,
    const thread vec<T, 8> &a0, const thread vec<T, 8> &a1,
    const thread vec<T, 8> &b0, const thread vec<T, 8> &b1) {
  constexpr auto desc = matmul2d_descriptor(
      16, 16, 32, false, TransposeB, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) {
    ct_a[i] = a0[i]; ct_a[8 + i] = a1[i];
    ct_b[i] = b0[i]; ct_b[8 + i] = b1[i];
    ct_c[i] = c[i];
  }
  op.run(ct_a, ct_b, ct_c);
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) c[i] = ct_c[i];
}

template <typename T, bool TransposeB>
__attribute__((always_inline))
inline void dsv41_csa2_v2_mma_1x2_k16(
    thread vec<float, 8> &c0, thread vec<float, 8> &c1,
    const thread vec<T, 8> &a,
    const thread vec<T, 8> &b0, const thread vec<T, 8> &b1) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, TransposeB, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) {
    ct_a[i] = a[i];
    ct_b[i] = b0[i]; ct_b[8 + i] = b1[i];
    ct_c[i] = c0[i]; ct_c[8 + i] = c1[i];
  }
  op.run(ct_a, ct_b, ct_c);
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) { c0[i] = ct_c[i]; c1[i] = ct_c[8 + i]; }
}

template <typename T>
inline vec<T, 4> dsv41_csa2_v2_load_win_t4(
    uint k_pos, uint start_pos, uint seq_len, uint b, uint win_size, uint col4,
    device const float *win_cache, device const float *kv_chunk) {
  device const float *kv = (k_pos >= start_pos)
      ? (kv_chunk + (ulong(b) * ulong(seq_len) + ulong(k_pos - start_pos)) * 512ul)
      : (win_cache + (ulong(b) * ulong(win_size) + ulong(k_pos % win_size)) * 512ul);
  return dsv41_csa2_v2_f4_to_t4<T>(*reinterpret_cast<device const float4 *>(kv + col4));
}

template <typename T, uint CompMode>
inline vec<T, 4> dsv41_csa2_v2_load_comp_t4(
    int c_pos, uint b, uint max_comp, uint rec_bytes, uint col4,
    device const uchar *compress_kv_cache) {
  if (c_pos < 0 || uint(c_pos) >= max_comp) return vec<T, 4>(0);
  const ulong c_idx = ulong(b) * ulong(max_comp) + ulong(c_pos);
  if (CompMode == 1u) {
    device const bfloat *kv =
        reinterpret_cast<device const bfloat *>(compress_kv_cache) + c_idx * 512ul + ulong(col4);
    const ushort4 u = *reinterpret_cast<device const ushort4 *>(kv);
    return vec<T, 4>(T(as_type<bfloat>(u.x)), T(as_type<bfloat>(u.y)),
                     T(as_type<bfloat>(u.z)), T(as_type<bfloat>(u.w)));
  } else {
    device const uchar *rec = compress_kv_cache + c_idx * ulong(rec_bytes);
    const float sc = dsv41_csa2_v2_dec_e4m3(uint(rec[256ul + (col4 >> 4u)]));
    const uchar b0 = rec[(col4 >> 1u) + 0u];
    const uchar b1 = rec[(col4 >> 1u) + 1u];
    return dsv41_csa2_v2_f4_to_t4<T>(
        float4(fp4_nibble_to_float(uint(b0) & 0x0Fu),
               fp4_nibble_to_float(uint(b0) >> 4u),
               fp4_nibble_to_float(uint(b1) & 0x0Fu),
               fp4_nibble_to_float(uint(b1) >> 4u)) * sc);
  }
}

template <typename T, uint CompMode>
inline vec<T, 8> dsv41_csa2_v2_load_kv_frag_ct(
    uint is_comp, uint k0, uint col4, uint w_start, uint start_pos, uint seq_len, uint b,
    uint win_size, uint max_comp, uint rec_bytes, short2 sc,
    threadgroup const int *k_cpos, threadgroup const uchar *k_valid,
    device const float *win_cache, device const float *kv_chunk,
    device const uchar *comp_cache) {
  const uint l0 = uint(sc.y);
  const uint l1 = l0 + 8u;
  vec<T, 4> v0(0), v1(0);
  if (is_comp == 0u) {
    if (k_valid[l0]) v0 = dsv41_csa2_v2_load_win_t4<T>(w_start + k0 + l0, start_pos, seq_len, b, win_size, col4, win_cache, kv_chunk);
    if (k_valid[l1]) v1 = dsv41_csa2_v2_load_win_t4<T>(w_start + k0 + l1, start_pos, seq_len, b, win_size, col4, win_cache, kv_chunk);
  } else {
    if (k_valid[l0]) v0 = dsv41_csa2_v2_load_comp_t4<T, CompMode>(k_cpos[l0], b, max_comp, rec_bytes, col4, comp_cache);
    if (k_valid[l1]) v1 = dsv41_csa2_v2_load_comp_t4<T, CompMode>(k_cpos[l1], b, max_comp, rec_bytes, col4, comp_cache);
  }
  return vec<T, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}

template <typename T>
__attribute__((always_inline))
inline void dsv41_csa2_v2_online_softmax_update(
    thread vec<float, 8> &S0, thread float &m0, thread float &m1,
    thread float &sum0, thread float &sum1, float scale2, bool4 ok,
    thread vec<float, 8> &O0, thread vec<float, 8> &O1,
    thread vec<float, 8> &O2, thread vec<float, 8> &O3,
    const thread vec<T, 8> &KV0, const thread vec<T, 8> &KV1,
    const thread vec<T, 8> &KV2, const thread vec<T, 8> &KV3) {
  constexpr float kNegInf = -3.402823466e+38f;
  constexpr float kNegInfHalf = -1.701411733e+38f;
  const float4 s00 = select(float4(kNegInf), float4(S0[0], S0[1], S0[2], S0[3]) * scale2, ok);
  const float4 s01 = select(float4(kNegInf), float4(S0[4], S0[5], S0[6], S0[7]) * scale2, ok);
  float bm0 = max(max(s00.x, s00.y), max(s00.z, s00.w));
  bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(1)));
  bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(8)));
  float bm1 = max(max(s01.x, s01.y), max(s01.z, s01.w));
  bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(1)));
  bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(8)));
  const float nm0 = max(m0, bm0), nm1 = max(m1, bm1);
  const float f0 = (m0 <= kNegInfHalf) ? 0.0f : fast::exp2(m0 - nm0);
  const float f1 = (m1 <= kNegInfHalf) ? 0.0f : fast::exp2(m1 - nm1);
  m0 = nm0; m1 = nm1; sum0 *= f0; sum1 *= f1;
  const float4 p00 = select(fast::exp2(s00 - nm0), float4(0.0f), (nm0 <= kNegInfHalf) || (s00 <= kNegInfHalf));
  const float4 p01 = select(fast::exp2(s01 - nm1), float4(0.0f), (nm1 <= kNegInfHalf) || (s01 <= kNegInfHalf));
  float ts0 = (p00.x + p00.y) + (p00.z + p00.w);
  ts0 += simd_shuffle_xor(ts0, ushort(1));
  ts0 += simd_shuffle_xor(ts0, ushort(8));
  sum0 += ts0;
  float ts1 = (p01.x + p01.y) + (p01.z + p01.w);
  ts1 += simd_shuffle_xor(ts1, ushort(1));
  ts1 += simd_shuffle_xor(ts1, ushort(8));
  sum1 += ts1;
  const vec<T, 4> hp0 = dsv41_csa2_v2_f4_to_t4<T>(p00);
  const vec<T, 4> hp1 = dsv41_csa2_v2_f4_to_t4<T>(p01);
  const vec<T, 8> P0(hp0.x, hp0.y, hp0.z, hp0.w, hp1.x, hp1.y, hp1.z, hp1.w);
  const vec<float, 8> fv(f0, f0, f0, f0, f1, f1, f1, f1);
  O0 *= fv; O1 *= fv; O2 *= fv; O3 *= fv;
  dsv41_csa2_v2_mma_1x2_k16<T, false>(O0, O1, P0, KV0, KV1);
  dsv41_csa2_v2_mma_1x2_k16<T, false>(O2, O3, P0, KV2, KV3);
}

inline void dsv41_csa2_v2_store_h16(
    device float *out, device const float *attn_sink, device const float *inv_freq,
    threadgroup float *Tail, uint tok, uint pos, uint heads, uint hb, uint d_sg, uint sg_d,
    uint rope_dim, uint disable_sink, uint inverse_rope, uint lane, short2 sc,
    float m0, float m1, float sum0, float sum1,
    thread vec<float, 8> &O0, thread vec<float, 8> &O1,
    thread vec<float, 8> &O2, thread vec<float, 8> &O3) {
  constexpr float kLog2e = 1.4426950408889634f;
  const uint r0 = hb + uint(sc.y), r1 = r0 + 8u;
  float iv0, iv1;
  if (disable_sink == 0u) {
    const float sk0 = attn_sink[r0] * kLog2e, sk1 = attn_sink[r1] * kLog2e;
    const float fm0 = (sum0 > 0.0f) ? max(m0, sk0) : sk0;
    const float fm1 = (sum1 > 0.0f) ? max(m1, sk1) : sk1;
    const float rs0 = (sum0 > 0.0f) ? fast::exp2(m0 - fm0) : 0.0f;
    const float rs1 = (sum1 > 0.0f) ? fast::exp2(m1 - fm1) : 0.0f;
    const float ts0 = sum0 * rs0 + fast::exp2(sk0 - fm0);
    const float ts1 = sum1 * rs1 + fast::exp2(sk1 - fm1);
    iv0 = (ts0 > 0.0f && isfinite(ts0)) ? (rs0 / ts0) : 0.0f;
    iv1 = (ts1 > 0.0f && isfinite(ts1)) ? (rs1 / ts1) : 0.0f;
  } else {
    iv0 = (sum0 > 0.0f && isfinite(sum0)) ? (1.0f / sum0) : 0.0f;
    iv1 = (sum1 > 0.0f && isfinite(sum1)) ? (1.0f / sum1) : 0.0f;
  }
  const vec<float, 8> iv(iv0, iv0, iv0, iv0, iv1, iv1, iv1, iv1);
  O0 *= iv; O1 *= iv; O2 *= iv; O3 *= iv;
  if (sg_d == 7u && inverse_rope != 0u && rope_dim > 0u) {
    const uint y0 = uint(sc.y), y1 = y0 + 8u, xc = uint(sc.x);
    *reinterpret_cast<threadgroup float4 *>(Tail + y0 * 64u + xc + 0u) = float4(O0[0], O0[1], O0[2], O0[3]);
    *reinterpret_cast<threadgroup float4 *>(Tail + y1 * 64u + xc + 0u) = float4(O0[4], O0[5], O0[6], O0[7]);
    *reinterpret_cast<threadgroup float4 *>(Tail + y0 * 64u + xc + 16u) = float4(O1[0], O1[1], O1[2], O1[3]);
    *reinterpret_cast<threadgroup float4 *>(Tail + y1 * 64u + xc + 16u) = float4(O1[4], O1[5], O1[6], O1[7]);
    *reinterpret_cast<threadgroup float4 *>(Tail + y0 * 64u + xc + 32u) = float4(O2[0], O2[1], O2[2], O2[3]);
    *reinterpret_cast<threadgroup float4 *>(Tail + y1 * 64u + xc + 32u) = float4(O2[4], O2[5], O2[6], O2[7]);
    *reinterpret_cast<threadgroup float4 *>(Tail + y0 * 64u + xc + 48u) = float4(O3[0], O3[1], O3[2], O3[3]);
    *reinterpret_cast<threadgroup float4 *>(Tail + y1 * 64u + xc + 48u) = float4(O3[4], O3[5], O3[6], O3[7]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_r = rope_dim >> 1u, t_off = 64u - rope_dim;
    if (lane < half_r) {
      const float ang = float(pos) * inv_freq[lane];
      const float cs = cos(ang), sn = -sin(ang);
      const uint c_pair = t_off + lane * 2u;
      for (uint r = 0u; r < 16u; ++r) {
        const float x0 = Tail[r * 64u + c_pair], x1 = Tail[r * 64u + c_pair + 1u];
        Tail[r * 64u + c_pair] = x0 * cs - x1 * sn;
        Tail[r * 64u + c_pair + 1u] = x1 * cs + x0 * sn;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 16u; ++r) {
      const ulong out_base = ulong(tok * heads + hb + r) * 512ul + 448ul;
      out[out_base + ulong(lane * 2u + 0u)] = Tail[r * 64u + lane * 2u + 0u];
      out[out_base + ulong(lane * 2u + 1u)] = Tail[r * 64u + lane * 2u + 1u];
    }
  } else {
    const ulong b0 = ulong(tok * heads + r0) * 512ul + ulong(d_sg + uint(sc.x));
    const ulong b1 = ulong(tok * heads + r1) * 512ul + ulong(d_sg + uint(sc.x));
    *reinterpret_cast<device float4 *>(out + b0 + 0ul) = float4(O0[0], O0[1], O0[2], O0[3]);
    *reinterpret_cast<device float4 *>(out + b1 + 0ul) = float4(O0[4], O0[5], O0[6], O0[7]);
    *reinterpret_cast<device float4 *>(out + b0 + 16ul) = float4(O1[0], O1[1], O1[2], O1[3]);
    *reinterpret_cast<device float4 *>(out + b1 + 16ul) = float4(O1[4], O1[5], O1[6], O1[7]);
    *reinterpret_cast<device float4 *>(out + b0 + 32ul) = float4(O2[0], O2[1], O2[2], O2[3]);
    *reinterpret_cast<device float4 *>(out + b1 + 32ul) = float4(O2[4], O2[5], O2[6], O2[7]);
    *reinterpret_cast<device float4 *>(out + b0 + 48ul) = float4(O3[0], O3[1], O3[2], O3[3]);
    *reinterpret_cast<device float4 *>(out + b1 + 48ul) = float4(O3[4], O3[5], O3[6], O3[7]);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void dsv41_csa2_nax_prefill_v2_bf16_f32(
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
  const uint hg = tg_pos.x, s = tg_pos.y, b = tg_pos.z;
  const uint h_groups = p.heads >> 4u;
  if (b >= p.bsz || s >= p.seq_len || hg >= h_groups ||
      p.head_dim != 512u || (p.heads & 15u) != 0u || p.rope_dim > 64u || p.is_fp4 != 0u) {
    return;
  }
  constexpr float kNegInf = -3.402823466e+38f;
  constexpr float kLog2e = 1.4426950408889634f;
  const uint tok = b * p.seq_len + s, pos = p.start_pos + s, h_base = hg * 16u, d_sg = sg * 64u;
  const uint w_base = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint w_start = max(w_base, min(p.win_floor_pos, pos));
  const uint win_len = pos - w_start + 1u, total_keys = win_len + p.comp_k;
  const ulong idx_base = ulong(tok) * ulong(p.comp_k);
  const float scale2 = p.softmax_scale * kLog2e;
  const short2 sc = dsv41_csa2_frag16_coord(ushort(lane));
  using H8 = vec<half, 8>;
  using F8 = vec<float, 8>;

  struct TgBf16 {
    union {
      alignas(16) float xchg[4u][256u];
      alignas(16) float Tail[1024u];
    };
    int k_cpos[16];
    uchar k_valid[16];
  };
  threadgroup TgBf16 tg_mem;

  auto load_q = [&](uint off_c) -> H8 {
    const ulong q0 = ulong(tok * p.heads + h_base + uint(sc.y)) * 512ul + ulong(d_sg + off_c + uint(sc.x));
    const half4 v0 = half4(*reinterpret_cast<device const float4 *>(q + q0));
    const half4 v1 = half4(*reinterpret_cast<device const float4 *>(q + q0 + 8ul * 512ul));
    return H8(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
  };
  const H8 Q0 = load_q(0u), Q1 = load_q(16u), Q2 = load_q(32u), Q3 = load_q(48u);
  F8 O0(0.0f), O1(0.0f), O2(0.0f), O3(0.0f);
  float m0 = kNegInf, m1 = kNegInf, sum0 = 0.0f, sum1 = 0.0f;

  auto run_phase = [&](uint is_comp, uint k_beg, uint k_end) {
    for (uint k0 = k_beg; k0 < k_end; k0 += 16u) {
      const uint nb = min(16u, k_end - k0);
      if (tid < 16u) {
        if (tid < nb) {
          if (is_comp == 0u) {
            tg_mem.k_cpos[tid] = -1;
            tg_mem.k_valid[tid] = 1u;
          } else {
            const int cp = comp_topk_idxs[idx_base + ulong(k0 + tid - win_len)];
            tg_mem.k_cpos[tid] = cp;
            tg_mem.k_valid[tid] = (cp >= 0 && uint(cp) < p.max_compress_len) ? 1u : 0u;
          }
        } else {
          tg_mem.k_cpos[tid] = -1;
          tg_mem.k_valid[tid] = 0u;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const H8 KV0 = dsv41_csa2_v2_load_kv_frag_ct<half, 1u>(is_comp, k0, d_sg + 0u + uint(sc.x), w_start, p.start_pos, p.seq_len, b, p.win_size, p.max_compress_len, p.record_bytes, sc, tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
      const H8 KV1 = dsv41_csa2_v2_load_kv_frag_ct<half, 1u>(is_comp, k0, d_sg + 16u + uint(sc.x), w_start, p.start_pos, p.seq_len, b, p.win_size, p.max_compress_len, p.record_bytes, sc, tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
      const H8 KV2 = dsv41_csa2_v2_load_kv_frag_ct<half, 1u>(is_comp, k0, d_sg + 32u + uint(sc.x), w_start, p.start_pos, p.seq_len, b, p.win_size, p.max_compress_len, p.record_bytes, sc, tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
      const H8 KV3 = dsv41_csa2_v2_load_kv_frag_ct<half, 1u>(is_comp, k0, d_sg + 48u + uint(sc.x), w_start, p.start_pos, p.seq_len, b, p.win_size, p.max_compress_len, p.record_bytes, sc, tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
      F8 S0(0.0f);
      dsv41_csa2_v2_mma_1x1_k32<half, true>(S0, Q0, Q1, KV0, KV1);
      dsv41_csa2_v2_mma_1x1_k32<half, true>(S0, Q2, Q3, KV2, KV3);
      if (sg >= 4u) {
        threadgroup float4 *sl = reinterpret_cast<threadgroup float4 *>(tg_mem.xchg[sg - 4u] + lane * 8u);
        sl[0] = float4(S0[0], S0[1], S0[2], S0[3]);
        sl[1] = float4(S0[4], S0[5], S0[6], S0[7]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < 4u) {
        threadgroup float4 *sl = reinterpret_cast<threadgroup float4 *>(tg_mem.xchg[sg] + lane * 8u);
        const float4 p0 = sl[0], p1 = sl[1];
        S0 += F8(p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w);
        sl[0] = float4(S0[0], S0[1], S0[2], S0[3]);
        sl[1] = float4(S0[4], S0[5], S0[6], S0[7]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      S0 = F8(0.0f);
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 4u; ++r) {
        threadgroup const float4 *sl = reinterpret_cast<threadgroup const float4 *>(tg_mem.xchg[r] + lane * 8u);
        const float4 p0 = sl[0], p1 = sl[1];
        S0 += F8(p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w);
      }
      const uint c0l = uint(sc.x);
      const bool4 ok = bool4(tg_mem.k_valid[c0l] != 0u, tg_mem.k_valid[c0l + 1u] != 0u,
                             tg_mem.k_valid[c0l + 2u] != 0u, tg_mem.k_valid[c0l + 3u] != 0u);
      dsv41_csa2_v2_online_softmax_update<half>(S0, m0, m1, sum0, sum1, scale2, ok, O0, O1, O2, O3, KV0, KV1, KV2, KV3);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  };
  run_phase(0u, 0u, win_len);
  run_phase(1u, win_len, total_keys);
  dsv41_csa2_v2_store_h16(out, attn_sink, inv_freq, tg_mem.Tail, tok, pos, p.heads, h_base, d_sg, sg,
                          p.rope_dim, p.disable_sink, p.inverse_rope, lane, sc, m0, m1, sum0, sum1, O0, O1, O2, O3);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void dsv41_csa2_nax_prefill_v2_fp4_f32(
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
  const uint hg = tg_pos.x, s = tg_pos.y, b = tg_pos.z;
  const uint h_groups = p.heads >> 5u;
  if (b >= p.bsz || s >= p.seq_len || hg >= h_groups ||
      p.head_dim != 512u || (p.heads & 31u) != 0u || p.rope_dim > 64u || p.is_fp4 == 0u) {
    return;
  }
  constexpr float kNegInf = -3.402823466e+38f;
  constexpr float kLog2e = 1.4426950408889634f;
  const uint tok = b * p.seq_len + s, pos = p.start_pos + s;
  const uint sg_h = sg >> 3u, sg_d = sg & 7u;
  const uint h_base = hg * 32u + sg_h * 16u, d_sg = sg_d * 64u;
  const uint w_base = (pos + 1u > p.win_size) ? (pos + 1u - p.win_size) : 0u;
  const uint w_start = max(w_base, min(p.win_floor_pos, pos));
  const uint win_len = pos - w_start + 1u, total_keys = win_len + p.comp_k;
  const ulong idx_base = ulong(tok) * ulong(p.comp_k);
  const float scale2 = p.softmax_scale * kLog2e;
  const short2 sc = dsv41_csa2_frag16_coord(ushort(lane));
  using H8 = vec<half, 8>;
  using F8 = vec<float, 8>;

  struct TgFp4 {
    union {
      alignas(16) float xchg[2u][4u][256u];
      alignas(16) float Tail[2u][1024u];
    };
    int k_cpos[16];
    uchar k_valid[16];
  };
  threadgroup TgFp4 tg_mem;

  auto load_q = [&](uint off_c) -> H8 {
    const ulong q0 = ulong(tok * p.heads + h_base + uint(sc.y)) * 512ul + ulong(d_sg + off_c + uint(sc.x));
    const half4 v0 = half4(*reinterpret_cast<device const float4 *>(q + q0));
    const half4 v1 = half4(*reinterpret_cast<device const float4 *>(q + q0 + 8ul * 512ul));
    return H8(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
  };
  F8 O0(0.0f), O1(0.0f), O2(0.0f), O3(0.0f);
  float m0 = kNegInf, m1 = kNegInf, sum0 = 0.0f, sum1 = 0.0f;

  auto run_phase = [&](uint is_comp, uint k_beg, uint k_end) {
    for (uint k0 = k_beg; k0 < k_end; k0 += 16u) {
      const uint nb = min(16u, k_end - k0);
      if (tid < 16u) {
        if (tid < nb) {
          if (is_comp == 0u) {
            tg_mem.k_cpos[tid] = -1;
            tg_mem.k_valid[tid] = 1u;
          } else {
            const int cp = comp_topk_idxs[idx_base + ulong(k0 + tid - win_len)];
            tg_mem.k_cpos[tid] = cp;
            tg_mem.k_valid[tid] = (cp >= 0 && uint(cp) < p.max_compress_len) ? 1u : 0u;
          }
        } else {
          tg_mem.k_cpos[tid] = -1;
          tg_mem.k_valid[tid] = 0u;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const H8 KV0 = dsv41_csa2_v2_load_kv_frag_ct<half, 2u>(is_comp, k0, d_sg + 0u + uint(sc.x), w_start, p.start_pos, p.seq_len, b, p.win_size, p.max_compress_len, p.record_bytes, sc, tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
      const H8 KV1 = dsv41_csa2_v2_load_kv_frag_ct<half, 2u>(is_comp, k0, d_sg + 16u + uint(sc.x), w_start, p.start_pos, p.seq_len, b, p.win_size, p.max_compress_len, p.record_bytes, sc, tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
      const H8 KV2 = dsv41_csa2_v2_load_kv_frag_ct<half, 2u>(is_comp, k0, d_sg + 32u + uint(sc.x), w_start, p.start_pos, p.seq_len, b, p.win_size, p.max_compress_len, p.record_bytes, sc, tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
      const H8 KV3 = dsv41_csa2_v2_load_kv_frag_ct<half, 2u>(is_comp, k0, d_sg + 48u + uint(sc.x), w_start, p.start_pos, p.seq_len, b, p.win_size, p.max_compress_len, p.record_bytes, sc, tg_mem.k_cpos, tg_mem.k_valid, win_cache, kv_chunk, compress_kv_cache);
      F8 S0(0.0f);
      dsv41_csa2_v2_mma_1x1_k32<half, true>(S0, load_q(0u), load_q(16u), KV0, KV1);
      dsv41_csa2_v2_mma_1x1_k32<half, true>(S0, load_q(32u), load_q(48u), KV2, KV3);
      if (sg_d >= 4u) {
        threadgroup float4 *sl = reinterpret_cast<threadgroup float4 *>(tg_mem.xchg[sg_h][sg_d - 4u] + lane * 8u);
        sl[0] = float4(S0[0], S0[1], S0[2], S0[3]);
        sl[1] = float4(S0[4], S0[5], S0[6], S0[7]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_d < 4u) {
        threadgroup float4 *sl = reinterpret_cast<threadgroup float4 *>(tg_mem.xchg[sg_h][sg_d] + lane * 8u);
        const float4 p0 = sl[0], p1 = sl[1];
        S0 += F8(p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w);
        sl[0] = float4(S0[0], S0[1], S0[2], S0[3]);
        sl[1] = float4(S0[4], S0[5], S0[6], S0[7]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      S0 = F8(0.0f);
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 4u; ++r) {
        threadgroup const float4 *sl = reinterpret_cast<threadgroup const float4 *>(tg_mem.xchg[sg_h][r] + lane * 8u);
        const float4 p0 = sl[0], p1 = sl[1];
        S0 += F8(p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w);
      }
      const uint c0l = uint(sc.x);
      const bool4 ok = bool4(tg_mem.k_valid[c0l] != 0u, tg_mem.k_valid[c0l + 1u] != 0u,
                             tg_mem.k_valid[c0l + 2u] != 0u, tg_mem.k_valid[c0l + 3u] != 0u);
      dsv41_csa2_v2_online_softmax_update<half>(S0, m0, m1, sum0, sum1, scale2, ok, O0, O1, O2, O3, KV0, KV1, KV2, KV3);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  };
  run_phase(0u, 0u, win_len);
  run_phase(1u, win_len, total_keys);
  dsv41_csa2_v2_store_h16(out, attn_sink, inv_freq, tg_mem.Tail[sg_h], tok, pos, p.heads, h_base, d_sg, sg_d,
                          p.rope_dim, p.disable_sink, p.inverse_rope, lane, sc, m0, m1, sum0, sum1, O0, O1, O2, O3);
}

// ============================================================================
// Stage S6-D-2: Multi-Row GEMV_V5 Kernels (OMLX_M5_DISABLE_DSV41_BATCH_GEMV_V5)
// Probe-A verified winners ONLY: 0 B Apple10 spill, <= 4 KiB TG, cos=1.000000.
// ============================================================================

template <uint M>
inline void dsv41_q8_sg_accum_v5_m(
    device const float *x, ulong x_row_stride, ulong x_g_base,
    device const uchar *codes, ulong w_base,
    device const bfloat *scales, device const bfloat *biases, ulong sb_base,
    uint k_groups, uint g_start, uint g_step, uint lane,
    thread float (&acc)[M]) {
  const uint quad = lane >> 2u;
  const uint sub = lane & 3u;
  #pragma clang loop unroll(full)
  for (uint m = 0u; m < M; ++m) acc[m] = 0.0f;
  for (uint g_base = g_start; g_base < k_groups; g_base += g_step) {
    const uint g = g_base + quad;
    const bool active = (g < k_groups);
    float l_xsum[M];
    float l_qdot[M];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M; ++m) { l_xsum[m] = 0.0f; l_qdot[m] = 0.0f; }
    if (active) {
      const ulong c0 = ulong(g) * 64ul + ulong(sub) * 16ul;
      const uint4 cw = *reinterpret_cast<device const uint4 *>(codes + w_base + c0);
      const float4 w0 = float4(float(cw.x & 0xFFu), float((cw.x >> 8u) & 0xFFu),
                               float((cw.x >> 16u) & 0xFFu), float(cw.x >> 24u));
      const float4 w1 = float4(float(cw.y & 0xFFu), float((cw.y >> 8u) & 0xFFu),
                               float((cw.y >> 16u) & 0xFFu), float(cw.y >> 24u));
      const float4 w2 = float4(float(cw.z & 0xFFu), float((cw.z >> 8u) & 0xFFu),
                               float((cw.z >> 16u) & 0xFFu), float(cw.z >> 24u));
      const float4 w3 = float4(float(cw.w & 0xFFu), float((cw.w >> 8u) & 0xFFu),
                               float((cw.w >> 16u) & 0xFFu), float(cw.w >> 24u));
      #pragma clang loop unroll(full)
      for (uint m = 0u; m < M; ++m) {
        const device float4 *xp = reinterpret_cast<device const float4 *>(
            x + ulong(m) * x_row_stride + x_g_base + c0);
        const float4 xv0 = xp[0];
        const float4 xv1 = xp[1];
        const float4 xv2 = xp[2];
        const float4 xv3 = xp[3];
        const float4 xs4 = xv0 + xv1 + xv2 + xv3;
        l_xsum[m] = xs4.x + xs4.y + xs4.z + xs4.w;
        l_qdot[m] = dot(xv0, w0) + dot(xv1, w1) + dot(xv2, w2) + dot(xv3, w3);
      }
    }
    const float sc = active ? float(scales[sb_base + ulong(g)]) : 0.0f;
    const float bi = active ? float(biases[sb_base + ulong(g)]) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < M; ++m) {
      l_xsum[m] += simd_shuffle_xor(l_xsum[m], 1u);
      l_xsum[m] += simd_shuffle_xor(l_xsum[m], 2u);
      l_qdot[m] += simd_shuffle_xor(l_qdot[m], 1u);
      l_qdot[m] += simd_shuffle_xor(l_qdot[m], 2u);
      if (sub == 0u && active) {
        acc[m] = fma(sc, l_qdot[m], fma(bi, l_xsum[m], acc[m]));
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint m = 0u; m < M; ++m) acc[m] = simd_sum(acc[m]);
}

#define DEFINE_DSV41_Q8_V5_1ROW(M) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void dsv41_q8_g64_gemv_v5_1row_m##M##_f32( \
    device const float *x [[buffer(0)]], \
    device const uchar *codes [[buffer(1)]], \
    device const bfloat *scales [[buffer(2)]], \
    device const bfloat *biases [[buffer(3)]], \
    device float *y [[buffer(4)]], \
    constant Dsv41Q8SmallMParams &p [[buffer(5)]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
  const uint row_in_group = tg.x; \
  const uint g_idx = tg.y; \
  if (row_in_group >= p.n_per_group || g_idx >= p.o_groups) return; \
  const uint w_row = g_idx * p.n_per_group + row_in_group; \
  const uint k_groups = p.group_in >> 6u; \
  const ulong x_stride = ulong(p.group_in) * ulong(p.o_groups); \
  float acc[M]; \
  dsv41_q8_sg_accum_v5_m<M>(x, x_stride, ulong(g_idx) * ulong(p.group_in), \
      codes, ulong(w_row) * ulong(p.q8_out_k), \
      scales, biases, ulong(w_row) * ulong(p.groups_per_row), \
      k_groups, sg * 8u, 32u, lane, acc); \
  threadgroup float tg_red[4][M]; \
  if (lane == 0u) { \
    _Pragma("clang loop unroll(full)") \
    for (uint m = 0u; m < M; ++m) tg_red[sg][m] = acc[m]; \
  } \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  if (sg == 0u && lane < M) { \
    y[ulong(lane) * ulong(p.y_stride) + ulong(w_row)] = \
        tg_red[0][lane] + tg_red[1][lane] + tg_red[2][lane] + tg_red[3][lane]; \
  } \
}

#define DEFINE_DSV41_Q8_V5_2ROW(M) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void dsv41_q8_g64_gemv_v5_2row_m##M##_f32( \
    device const float *x [[buffer(0)]], \
    device const uchar *codes [[buffer(1)]], \
    device const bfloat *scales [[buffer(2)]], \
    device const bfloat *biases [[buffer(3)]], \
    device float *y [[buffer(4)]], \
    constant Dsv41Q8SmallMParams &p [[buffer(5)]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
  const uint r_local = sg >> 1u; \
  const uint k_part = sg & 1u; \
  const uint row_in_group = tg.x * 2u + r_local; \
  const uint g_idx = tg.y; \
  if (row_in_group >= p.n_per_group || g_idx >= p.o_groups) return; \
  const uint w_row = g_idx * p.n_per_group + row_in_group; \
  const uint k_groups = p.group_in >> 6u; \
  const ulong x_stride = ulong(p.group_in) * ulong(p.o_groups); \
  float acc[M]; \
  dsv41_q8_sg_accum_v5_m<M>(x, x_stride, ulong(g_idx) * ulong(p.group_in), \
      codes, ulong(w_row) * ulong(p.q8_out_k), \
      scales, biases, ulong(w_row) * ulong(p.groups_per_row), \
      k_groups, k_part * 8u, 16u, lane, acc); \
  threadgroup float tg_red[2][2][M]; \
  if (lane == 0u) { \
    _Pragma("clang loop unroll(full)") \
    for (uint m = 0u; m < M; ++m) tg_red[r_local][k_part][m] = acc[m]; \
  } \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  if (k_part == 0u && lane < M) { \
    y[ulong(lane) * ulong(p.y_stride) + ulong(w_row)] = \
        tg_red[r_local][0][lane] + tg_red[r_local][1][lane]; \
  } \
}

DEFINE_DSV41_Q8_V5_1ROW(2)
DEFINE_DSV41_Q8_V5_1ROW(3)
DEFINE_DSV41_Q8_V5_1ROW(4)
DEFINE_DSV41_Q8_V5_1ROW(6)
DEFINE_DSV41_Q8_V5_2ROW(2)
DEFINE_DSV41_Q8_V5_2ROW(3)
DEFINE_DSV41_Q8_V5_2ROW(4)
DEFINE_DSV41_Q8_V5_2ROW(6)

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_q8_g64_gemv_v5_4row_m3_f32(
    device const float *x [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]],
    device const bfloat *biases [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant Dsv41Q8SmallMParams &p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row_in_group = tg.x * 4u + sg;
  const uint g_idx = tg.y;
  if (row_in_group >= p.n_per_group || g_idx >= p.o_groups) return;
  const uint w_row = g_idx * p.n_per_group + row_in_group;
  const uint k_groups = p.group_in >> 6u;
  const ulong x_stride = ulong(p.group_in) * ulong(p.o_groups);
  float acc[3];
  dsv41_q8_sg_accum_v5_m<3u>(x, x_stride, ulong(g_idx) * ulong(p.group_in),
      codes, ulong(w_row) * ulong(p.q8_out_k),
      scales, biases, ulong(w_row) * ulong(p.groups_per_row),
      k_groups, 0u, 8u, lane, acc);
  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 3u; ++m)
      y[ulong(m) * ulong(p.y_stride) + ulong(w_row)] = acc[m];
  }
}

inline void dsv41_unpack_mivfp4_u32_v5(uint cw, thread float4 &w0, thread float4 &w1) {
  const uint b0 = cw & 0xFFu;
  const uint b1 = (cw >> 8u) & 0xFFu;
  const uint b2 = (cw >> 16u) & 0xFFu;
  const uint b3 = cw >> 24u;
  w0 = float4(kDsv41GaussF32[b0 & 0x0Fu], kDsv41GaussF32[b0 >> 4u],
              kDsv41GaussF32[b1 & 0x0Fu], kDsv41GaussF32[b1 >> 4u]);
  w1 = float4(kDsv41GaussF32[b2 & 0x0Fu], kDsv41GaussF32[b2 >> 4u],
              kDsv41GaussF32[b3 & 0x0Fu], kDsv41GaussF32[b3 >> 4u]);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_gemv_v5_coal4_fwht_m2_f32(
    device const float *x_raw [[buffer(0)]],
    device const uchar *nax_codes [[buffer(1)]],
    device const uint *nax_ms [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Dsv41Mivfp4SmallMParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = tg.x * 4u;
  if (row0 >= p.n) return;
  threadgroup union {
    alignas(16) float tg_x[4][2][64];
    float tg_red[4][2][4];
  } tg_mem;
  const uint rn = lane >> 3u;
  const uint wl = lane & 7u;
  const uint row = row0 + rn;
  const bool row_ok = (row < p.n);
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row0 / p.bn;
  const uint rn_in_tile = (row0 % p.bn) + rn;
  float partial[2] = {0.0f, 0.0f};
  for (uint g = sg; g < groups; g += 4u) {
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 2u; ++m) {
      dsv41_load_x_fwht64_to_tg_v5(x_raw + ulong(m) * ulong(p.k), p.k, g, lane, tg_mem.tg_x[sg][m]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row_ok) {
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
      const ulong c_off = tile_idx * (ulong(p.bn) * 32ul) + ulong(rn_in_tile) * 32ul + ulong(wl * 4u);
      const uint cw = *reinterpret_cast<device const uint *>(nax_codes + c_off);
      const uint ms_u = nax_ms[ulong(g) * ulong(p.padded_n) + ulong(row)];
      const float sc = omlx_m5_mivfp4_super_scale_f32(ms_u);
      const float u0 = sc * float(((wl & 1u) == 0u) ? ((ms_u >> 16u) & 0x0Fu) : ((ms_u >> 24u) & 0x0Fu));
      const float u1 = sc * float(((wl & 1u) == 0u) ? ((ms_u >> 20u) & 0x0Fu) : ((ms_u >> 28u) & 0x0Fu));
      float4 w0, w1;
      dsv41_unpack_mivfp4_u32_v5(cw, w0, w1);
      #pragma clang loop unroll(full)
      for (uint m = 0u; m < 2u; ++m) {
        threadgroup const float *tx = tg_mem.tg_x[sg][m] + wl * 8u;
        const float4 x0 = *reinterpret_cast<threadgroup const float4 *>(tx);
        const float4 x1 = *reinterpret_cast<threadgroup const float4 *>(tx + 4u);
        partial[m] += fma(u0, dot(w0, x0), u1 * dot(w1, x1));
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma clang loop unroll(full)
  for (uint m = 0u; m < 2u; ++m) {
    partial[m] += simd_shuffle_xor(partial[m], 1u);
    partial[m] += simd_shuffle_xor(partial[m], 2u);
    partial[m] += simd_shuffle_xor(partial[m], 4u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (wl == 0u) {
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 2u; ++m) tg_mem.tg_red[sg][m][rn] = partial[m];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 4u && (row0 + lane) < p.n) {
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 2u; ++m) {
      y[ulong(m) * ulong(p.n) + ulong(row0 + lane)] =
          tg_mem.tg_red[0][m][lane] + tg_mem.tg_red[1][m][lane] +
          tg_mem.tg_red[2][m][lane] + tg_mem.tg_red[3][m][lane];
    }
  }
}

#define DEFINE_DSV41_M4_V5_COAL8_M(M) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void dsv41_mivfp4_nax_v2_gemv_v5_coal8_fwht_m##M##_f32( \
    device const float *x_raw [[buffer(0)]], \
    device const uchar *nax_codes [[buffer(1)]], \
    device const uint *nax_ms [[buffer(2)]], \
    device float *y [[buffer(3)]], \
    constant Dsv41Mivfp4SmallMParams &p [[buffer(4)]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
  const uint row0 = tg.x * 8u; \
  if (row0 >= p.n) return; \
  threadgroup union { \
    alignas(16) float tg_x[4][M][64]; \
    float tg_red[4][M][8]; \
  } tg_mem; \
  const uint rn = lane >> 2u; \
  const uint wl = lane & 3u; \
  const uint row = row0 + rn; \
  const bool row_ok = (row < p.n); \
  const uint groups = p.padded_k >> 6u; \
  const uint tile_row = row0 / p.bn; \
  const uint rn_in_tile = (row0 % p.bn) + rn; \
  float partial[M]; \
  _Pragma("clang loop unroll(full)") \
  for (uint m = 0u; m < M; ++m) partial[m] = 0.0f; \
  for (uint g = sg; g < groups; g += 4u) { \
    _Pragma("clang loop unroll(full)") \
    for (uint m = 0u; m < M; ++m) { \
      dsv41_load_x_fwht64_to_tg_v5(x_raw + ulong(m) * ulong(p.k), p.k, g, lane, tg_mem.tg_x[sg][m]); \
    } \
    simdgroup_barrier(mem_flags::mem_threadgroup); \
    if (row_ok) { \
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g); \
      const ulong c_off = tile_idx * (ulong(p.bn) * 32ul) + ulong(rn_in_tile) * 32ul + ulong(wl * 8u); \
      const uint2 cw = *reinterpret_cast<device const uint2 *>(nax_codes + c_off); \
      const uint ms_u = nax_ms[ulong(g) * ulong(p.padded_n) + ulong(row)]; \
      const float sc = omlx_m5_mivfp4_super_scale_f32(ms_u); \
      const float u0 = sc * float((ms_u >> 16u) & 0x0Fu); \
      const float u1 = sc * float((ms_u >> 20u) & 0x0Fu); \
      const float u2 = sc * float((ms_u >> 24u) & 0x0Fu); \
      const float u3 = sc * float((ms_u >> 28u) & 0x0Fu); \
      float4 wa0, wa1, wb0, wb1; \
      dsv41_unpack_mivfp4_u32_v5(cw.x, wa0, wa1); \
      dsv41_unpack_mivfp4_u32_v5(cw.y, wb0, wb1); \
      _Pragma("clang loop unroll(full)") \
      for (uint m = 0u; m < M; ++m) { \
        threadgroup const float *tx = tg_mem.tg_x[sg][m] + wl * 16u; \
        const float4 xa0 = *reinterpret_cast<threadgroup const float4 *>(tx); \
        const float4 xa1 = *reinterpret_cast<threadgroup const float4 *>(tx + 4u); \
        const float4 xb0 = *reinterpret_cast<threadgroup const float4 *>(tx + 8u); \
        const float4 xb1 = *reinterpret_cast<threadgroup const float4 *>(tx + 12u); \
        partial[m] += fma(u0, dot(wa0, xa0), fma(u1, dot(wa1, xa1), fma(u2, dot(wb0, xb0), u3 * dot(wb1, xb1)))); \
      } \
    } \
    simdgroup_barrier(mem_flags::mem_threadgroup); \
  } \
  _Pragma("clang loop unroll(full)") \
  for (uint m = 0u; m < M; ++m) { \
    partial[m] += simd_shuffle_xor(partial[m], 1u); \
    partial[m] += simd_shuffle_xor(partial[m], 2u); \
  } \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  if (wl == 0u) { \
    _Pragma("clang loop unroll(full)") \
    for (uint m = 0u; m < M; ++m) tg_mem.tg_red[sg][m][rn] = partial[m]; \
  } \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  if (sg == 0u && lane < 8u && (row0 + lane) < p.n) { \
    _Pragma("clang loop unroll(full)") \
    for (uint m = 0u; m < M; ++m) { \
      y[ulong(m) * ulong(p.n) + ulong(row0 + lane)] = \
          tg_mem.tg_red[0][m][lane] + tg_mem.tg_red[1][m][lane] + \
          tg_mem.tg_red[2][m][lane] + tg_mem.tg_red[3][m][lane]; \
    } \
  } \
}

DEFINE_DSV41_M4_V5_COAL8_M(3)
DEFINE_DSV41_M4_V5_COAL8_M(4)

[[max_total_threads_per_threadgroup(128)]]
kernel void dsv41_mivfp4_nax_v2_swiglu_v5_coal4_fwht_m2_f32(
    device const float *x_raw [[buffer(0)]],
    device const uchar *w1_codes [[buffer(1)]],
    device const uint *w1_ms [[buffer(2)]],
    device const uchar *w3_codes [[buffer(3)]],
    device const uint *w3_ms [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant Dsv41Mivfp4SwigluSmallMParams &p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = tg.x * 4u;
  if (row0 >= p.n) return;
  threadgroup union {
    alignas(16) float tg_x[4][2][64];
    struct { float tg_g[4][2][4]; float tg_u[4][2][4]; } red;
  } tg_mem;
  const uint rn = lane >> 3u;
  const uint wl = lane & 7u;
  const uint row = row0 + rn;
  const bool row_ok = (row < p.n);
  const uint groups = p.padded_k >> 6u;
  const uint tile_row = row0 / p.bn;
  const uint rn_in_tile = (row0 % p.bn) + rn;
  float g_acc[2] = {0.0f, 0.0f};
  float u_acc[2] = {0.0f, 0.0f};
  for (uint g = sg; g < groups; g += 4u) {
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 2u; ++m) {
      dsv41_load_x_fwht64_to_tg_v5(x_raw + ulong(m) * ulong(p.k), p.k, g, lane, tg_mem.tg_x[sg][m]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (row_ok) {
      const ulong tile_idx = ulong(tile_row) * ulong(groups) + ulong(g);
      const ulong c_off = tile_idx * (ulong(p.bn) * 32ul) + ulong(rn_in_tile) * 32ul + ulong(wl * 4u);
      const ulong ms_off = ulong(g) * ulong(p.padded_n) + ulong(row);
      const uint cw1 = *reinterpret_cast<device const uint *>(w1_codes + c_off);
      const uint ms1 = w1_ms[ms_off];
      const float sc1 = omlx_m5_mivfp4_super_scale_f32(ms1);
      const float a1 = sc1 * float(((wl & 1u) == 0u) ? ((ms1 >> 16u) & 0x0Fu) : ((ms1 >> 24u) & 0x0Fu));
      const float b1 = sc1 * float(((wl & 1u) == 0u) ? ((ms1 >> 20u) & 0x0Fu) : ((ms1 >> 28u) & 0x0Fu));
      float4 w10, w11; dsv41_unpack_mivfp4_u32_v5(cw1, w10, w11);
      const uint cw3 = *reinterpret_cast<device const uint *>(w3_codes + c_off);
      const uint ms3 = w3_ms[ms_off];
      const float sc3 = omlx_m5_mivfp4_super_scale_f32(ms3);
      const float a3 = sc3 * float(((wl & 1u) == 0u) ? ((ms3 >> 16u) & 0x0Fu) : ((ms3 >> 24u) & 0x0Fu));
      const float b3 = sc3 * float(((wl & 1u) == 0u) ? ((ms3 >> 20u) & 0x0Fu) : ((ms3 >> 28u) & 0x0Fu));
      float4 w30, w31; dsv41_unpack_mivfp4_u32_v5(cw3, w30, w31);
      #pragma clang loop unroll(full)
      for (uint m = 0u; m < 2u; ++m) {
        threadgroup const float *tx = tg_mem.tg_x[sg][m] + wl * 8u;
        const float4 x0 = *reinterpret_cast<threadgroup const float4 *>(tx);
        const float4 x1 = *reinterpret_cast<threadgroup const float4 *>(tx + 4u);
        g_acc[m] += fma(a1, dot(w10, x0), b1 * dot(w11, x1));
        u_acc[m] += fma(a3, dot(w30, x0), b3 * dot(w31, x1));
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma clang loop unroll(full)
  for (uint m = 0u; m < 2u; ++m) {
    g_acc[m] += simd_shuffle_xor(g_acc[m], 1u);
    g_acc[m] += simd_shuffle_xor(g_acc[m], 2u);
    g_acc[m] += simd_shuffle_xor(g_acc[m], 4u);
    u_acc[m] += simd_shuffle_xor(u_acc[m], 1u);
    u_acc[m] += simd_shuffle_xor(u_acc[m], 2u);
    u_acc[m] += simd_shuffle_xor(u_acc[m], 4u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (wl == 0u) {
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 2u; ++m) {
      tg_mem.red.tg_g[sg][m][rn] = g_acc[m];
      tg_mem.red.tg_u[sg][m][rn] = u_acc[m];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 4u && (row0 + lane) < p.n) {
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 2u; ++m) {
      const float gv = tg_mem.red.tg_g[0][m][lane] + tg_mem.red.tg_g[1][m][lane] +
                       tg_mem.red.tg_g[2][m][lane] + tg_mem.red.tg_g[3][m][lane];
      const float uv = tg_mem.red.tg_u[0][m][lane] + tg_mem.red.tg_u[1][m][lane] +
                       tg_mem.red.tg_u[2][m][lane] + tg_mem.red.tg_u[3][m][lane];
      y[ulong(m) * ulong(p.n) + ulong(row0 + lane)] = mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit);
    }
  }
}
