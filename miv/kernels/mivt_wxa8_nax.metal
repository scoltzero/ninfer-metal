// [MODEL:DeepSeek-V4.1-Flash] Stage 5 Prefill INT8xINT8 NAX MIVT2.5e Kernels (WI5.3).
// Exact MivtWxA8TgStorage == 8,448 B (8.25 KiB <= 10.0 KiB -> 3 TGs/core, 0 B spill).
// Includes Apple10 `2x matmul2d(32,32,32)` fast path + Apple9 portable fallback.

#include "mivt_common.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct MivtWxA8BucketParams {
  uint rows;
  uint num_experts;
  uint top_k;
  uint hot_threshold;  // experts with count <= hot_threshold -> BM=16 tail (when hetero=1)
  uint hetero_enabled; // 0 -> all BM=64 (OMLX_M5_DISABLE_MIVT_HETERO_BM=1)
};

struct MivtWxA8GemmParams {
  uint n;                     // output features (inter for Gate+Up, hidden for Down)
  uint k;                     // input features  (hidden for Gate+Up, inter for Down)
  uint padded_k;
  uint mp;                    // sa/ra row stride
  uint mid_mp;                // Gate+Up: mid_sa/mid_ra stride
  uint n_tiles_n;             // n / 64
  uint kt_groups;             // padded_k / 64
  ulong expert_stride_u32;    // per-expert uint32 stride
  uint osign_stride_bytes;    // padded_n / 8
  uint w2_isign_stride_bytes; // padded_inter / 8 (0 => shared per layer)
  uint total_tiles;           // hot or tail tile count
  uint has_route_weights;     // Down: multiply by route_weights[assign]
  float swiglu_limit;         // Gate+Up: 10.0f
};

struct MivtRhtToA8Params {
  uint rows;
  uint k_dim;
  uint padded_k;
  uint mp;
  uint has_norm;
  uint has_isign;
  uint isign_stride_bytes;
  float eps;
};

struct MivtReduceTokensParams {
  uint rows;
  uint top_k;
  uint n_dim;
  uint has_shared;
  uint has_residual;
};

struct MivtWxA8TgStorage {
  union {
    struct {
      alignas(16) int8_t As_i8[64u * 64u];  // 4,096 B
      alignas(16) int8_t Ws_i8[64u * 64u];  // 4,096 B
      float Sa_s[64u];                      //   256 B
    } kloop;                                // = 8,448 B
    struct {
      alignas(16) float Work[1024u];        // 4,096 B (2 SGs x 16x16 x Gate/Up)
      alignas(16) bfloat Hn1[64u * 32u];    // 4,096 B (64 rows x 32 cols from hn=1)
      float Xsum[64u];                      //   256 B
    } epi_swi;                              // = 8,448 B
    struct {
      alignas(16) bfloat Hn0[64u * 32u];    // 4,096 B
      alignas(16) bfloat Hn1[64u * 32u];    // 4,096 B
    } epi_a8;                               // = 8,192 B
    struct {
      alignas(16) float Out[4u * 16u * 16u]; // 4,096 B (4 SGs x 16 rows x 16 cols)
      alignas(16) bfloat Pad[2048u];         // 4,096 B
      float Xsum[64u];                       //   256 B
    } epi_down;                              // = 8,448 B
  };
  uint tg_meta[4];                           //    16 B {expert, rb, valid_rows, tg_n0}
  uint tg_tok[64];                           //   256 B
};
static_assert(sizeof(MivtWxA8TgStorage) == 8720ul,
              "MivtWxA8TgStorage must be exactly 8,720 B (8.52 KiB)");
static_assert(sizeof(MivtWxA8TgStorage) <= kApple10HighOccTgSramBytes,
              "MivtWxA8TgStorage exceeds 10.0 KiB budget");

struct MivtWxA8Bm16TgStorage {
  union {
    struct {
      alignas(16) int8_t As_i8[16u * 64u];  // 1,024 B
      alignas(16) int8_t Ws_i8[64u * 64u];  // 4,096 B
      float Sa_s[16u];                      //    64 B
    } kloop;                                // = 5,184 B
    struct {
      alignas(16) float Work[1024u];        // 4,096 B
      alignas(16) bfloat Hn1[16u * 32u];    // 1,024 B
      alignas(16) bfloat Hn0[16u * 32u];    // 1,024 B
      float Xsum[16u];                      //    64 B
    } epi;                                  // = 6,208 B
  };
};
static_assert(sizeof(MivtWxA8Bm16TgStorage) == 6208ul,
              "MivtWxA8Bm16TgStorage must be 6,208 B (<= 10.0 KiB)");
static_assert(sizeof(MivtWxA8Bm16TgStorage) <= kApple10HighOccTgSramBytes,
              "MivtWxA8Bm16TgStorage exceeds 10.0 KiB budget");

// ============================================================================
// 1. Pre-Bucketing RMSNorm (optional) + isign + FWHT64 + GS64 INT8 + xsum_a8
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_mivt_rht64_to_a8_f32(
    const device float *x [[buffer(0)]],
    const device float *norm_w [[buffer(1)]],
    const device uchar *tq_isign [[buffer(2)]],
    device int8_t *qa_out [[buffer(3)]],
    device float *sa_out [[buffer(4)]],
    device float *ra_out [[buffer(5)]],
    device float *xsum_out [[buffer(6)]],
    constant MivtRhtToA8Params &p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (tg_id >= p.rows) {
    return;
  }
  threadgroup float tg_scratch[8];
  const uint row = tg_id;
  const ulong x_base = ulong(row) * ulong(p.k_dim);
  const ulong q_base = ulong(row) * ulong(p.padded_k);
  const ulong isign_base =
      (p.has_isign != 0u && p.isign_stride_bytes != 0u)
          ? ulong(row) * ulong(p.isign_stride_bytes)
          : 0ul;

  float rstd = 1.0f;
  if (p.has_norm != 0u) {
    float ss = 0.0f;
    for (uint col = tid; col < p.k_dim; col += 256u) {
      const float v = x[x_base + col];
      ss += v * v;
    }
    const float sg_ss = simd_sum(ss);
    if (lane == 0u) {
      tg_scratch[sg] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float tot = (lane < 8u) ? tg_scratch[lane] : 0.0f;
      tot = simd_sum(tot);
      if (lane == 0u) {
        tg_scratch[0] = rsqrt(tot / float(p.k_dim) + p.eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rstd = tg_scratch[0];
  }

  const uint n_blocks = p.padded_k / 64u;
  float local_xsum = 0.0f;
  for (uint g = sg; g < n_blocks; g += 8u) {
    const uint k0 = g * 64u + lane * 2u;
    const uint k1 = k0 + 1u;
    float v0 = (k0 < p.k_dim) ? x[x_base + k0] : 0.0f;
    float v1 = (k1 < p.k_dim) ? x[x_base + k1] : 0.0f;
    if (p.has_norm != 0u) {
      v0 *= rstd * ((k0 < p.k_dim) ? norm_w[k0] : 0.0f);
      v1 *= rstd * ((k1 < p.k_dim) ? norm_w[k1] : 0.0f);
    }
    if (p.has_isign != 0u) {
      v0 *= mivt_read_bitmask_sign(tq_isign, isign_base, k0);
      v1 *= mivt_read_bitmask_sign(tq_isign, isign_base, k1);
    }
    omlx_m5_fwht64_sg32(v0, v1, lane);
    const ulong s_off = ulong(g) * ulong(p.mp) + ulong(row);
    omlx_m5_quantize_pair_g64_f32(
        v0, v1, lane, qa_out + q_base + ulong(g * 64u),
        sa_out + s_off, ra_out + s_off);
    if (lane == 0u) {
      local_xsum += sa_out[s_off] * ra_out[s_off];
    }
  }
  const float sg_x = simd_sum(local_xsum);
  if (lane == 0u) {
    tg_scratch[sg] = sg_x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float tot = (lane < 8u) ? tg_scratch[lane] : 0.0f;
    tot = simd_sum(tot);
    if (lane == 0u) {
      xsum_out[row] = tot;
    }
  }
}

// ============================================================================
// 2. Parallel 384-Expert Heterogeneous Bucketing (Hot BM=64 + Tail BM=16)
// TG SRAM = 8,192 B (<= 10.0 KiB), 0 B spill.
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void omlx_m5_mivt_bucket_384_hetero(
    const device int *topk_indices [[buffer(0)]],
    const device float *route_weights [[buffer(1)]],
    device uint *hot_tile_expert [[buffer(2)]],
    device uint *hot_tile_valid_rows [[buffer(3)]],
    device uint *tail_tile_expert [[buffer(4)]],
    device uint *tail_tile_valid_rows [[buffer(5)]],
    device uint *tile_assign [[buffer(6)]],
    device float *sorted_route_weights [[buffer(7)]],
    device uint *assign_to_pos [[buffer(8)]],
    device uint *total_tiles [[buffer(9)]], // [0]=hot_count, [1]=tail_count, [2]=padded_assigns
    constant MivtWxA8BucketParams &p [[buffer(10)]],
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
    total_tiles[0] = cur_hot;
    total_tiles[1] = cur_tail;
    total_tiles[2] = cur_off8;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < p.num_experts; e += 256u) {
    const uint cnt = atomic_load_explicit(&tg_hist[e], memory_order_relaxed);
    const uint rb = tg_off8[e];
    if (cnt > 0u) {
      if (p.hetero_enabled != 0u && cnt <= p.hot_threshold) {
        const uint t0 = tg_tail_off[e];
        const uint nt_e = (cnt + 15u) >> 4u;
        for (uint k = 0u; k < nt_e; ++k) {
          const uint row0 = rb + k * 16u;
          tail_tile_expert[t0 + k] = (e & 0xFFFFu) | ((row0 >> 3u) << 16u);
          tail_tile_valid_rows[t0 + k] = min(16u, cnt - k * 16u);
        }
      } else {
        const uint h0 = tg_hot_off[e];
        const uint nh_e = (cnt + 63u) >> 6u;
        for (uint k = 0u; k < nh_e; ++k) {
          const uint row0 = rb + k * 64u;
          hot_tile_expert[h0 + k] = (e & 0xFFFFu) | ((row0 >> 3u) << 16u);
          hot_tile_valid_rows[h0 + k] = min(64u, cnt - k * 64u);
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

// ============================================================================
// 3. Shared L0 Unpack Helper -> Direct int8_t Ws_i8[64 * 64]
// ============================================================================
template <uint WGroups, uint KS, uint WWords>
inline void mivt_wxa8_decode_w_gate_up_ptr_to_tg(
    const device uint *w_ptr,
    ulong expert_stride_u32,
    uint nt,
    uint kt_groups,
    uint expert,
    uint col_tile,
    uint hn,
    uint g,
    threadgroup int8_t *Ws_i8,
    uint tid) {
  // 128 threads: sn = w_row >> 5 (0 or 1), w_ptr already pre-selected per thread (Gate vs Up)
  const uint w_row = tid >> 1u;
  const uint half_k = tid & 1u;
  const uint sn = w_row >> 5u;
  const uint tn = col_tile * 4u + hn * 2u + sn;
  const uint rl = w_row & 15u;

  #pragma clang loop unroll(disable)
  for (uint s = 0u; s < 2u; ++s) {
    const uint sub = half_k * 2u + s;
    const uint k_off = half_k * 32u + s * 16u;
    #pragma clang loop unroll(disable)
    for (uint ql = 0u; ql < 4u; ++ql) {
      const uint st = mivt_extract_row_state16<KS, WWords>(
          w_ptr, expert_stride_u32, nt, kt_groups, WGroups, expert, tn, g, sub,
          rl, ql);
      *reinterpret_cast<threadgroup uint *>(Ws_i8 + w_row * 64u + k_off + ql * 4u) =
          mivt_syav_decode_quad_i8_packed(st, ql);
    }
  }
}

template <uint WGroups, uint KS, uint WWords>
inline void mivt_wxa8_decode_w_gate_up_to_tg(
    const device uint *w1_words,
    const device uint *w3_words,
    ulong expert_stride_u32,
    uint nt,
    uint kt_groups,
    uint expert,
    uint col_tile,
    uint hn,
    uint g,
    threadgroup int8_t *Ws_i8,
    uint tid) {
  const device uint *w_ptr = ((tid & 32u) != 0u) ? w3_words : w1_words;
  mivt_wxa8_decode_w_gate_up_ptr_to_tg<WGroups, KS, WWords>(
      w_ptr, expert_stride_u32, nt, kt_groups, expert, col_tile, hn, g, Ws_i8, tid);
}

template <uint WGroups, uint KS, uint WWords>
inline void mivt_wxa8_decode_w_down_to_tg(
    const device uint *w2_words,
    ulong expert_stride_u32,
    uint nt,
    uint kt_groups,
    uint expert,
    uint col_tile,
    uint g,
    threadgroup int8_t *Ws_i8,
    uint tid) {
  const uint w_row = tid >> 1u; // 0..63 -> 4 tiles (0..3) x 16 rows
  const uint half_k = tid & 1u;
  const uint tn = col_tile * 4u + (w_row >> 4u);
  const uint rl = w_row & 15u;

  #pragma clang loop unroll(disable)
  for (uint s = 0u; s < 2u; ++s) {
    const uint sub = half_k * 2u + s;
    const uint k_off = half_k * 32u + s * 16u;
    #pragma clang loop unroll(disable)
    for (uint ql = 0u; ql < 4u; ++ql) {
      const uint st = mivt_extract_row_state16<KS, WWords>(
          w2_words, expert_stride_u32, nt, kt_groups, WGroups, expert, tn, g,
          sub, rl, ql);
      *reinterpret_cast<threadgroup uint *>(Ws_i8 + w_row * 64u + k_off + ql * 4u) =
          mivt_syav_decode_quad_i8_packed(st, ql);
    }
  }
}

inline bool mivt_wxa8_has_apple10_i8_layout() {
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

// Shared BM<=64 Mode-B Finalize (Hn0 in mid_qa [64,32 bf] + Hn1 in epi [64,32 bf] -> mid_qa/sa/ra)
template <uint MAX_ROWS>
inline void mivt_wxa8_finalize_mode_b(
    threadgroup bfloat *hn0_buf,
    threadgroup bfloat *hn1_buf,
    device int8_t *mid_qa,
    device float *mid_sa,
    device float *mid_ra,
    const device uchar *tq_isign_w2,
    uint rb,
    uint valid_rows,
    uint tg_n0,
    uint n_inter,
    uint mid_mp,
    uint expert,
    uint w2_isign_stride_bytes,
    uint tid,
    uint lane,
    uint sg) {
  const ulong w2_is_off =
      (w2_isign_stride_bytes == 0u)
          ? 0ul
          : ulong(expert) * ulong(w2_isign_stride_bytes);
  // Step 1: Copy all hn=0 bfloats from mid_qa -> hn0_buf before writing int8 back
  for (uint r = sg; r < valid_rows; r += 4u) {
    const ulong st_off = ulong(rb + r) * ulong(n_inter) + ulong(tg_n0);
    hn0_buf[r * 32u + lane] =
        *reinterpret_cast<const device bfloat *>(mid_qa + st_off + ulong(lane * 2u));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 2: 4 SGs process rows in parallel: assemble 64 cols -> w2_isign -> FWHT64 -> GS64 INT8
  const uint g_blk = tg_n0 / 64u;
  for (uint r = sg; r < valid_rows; r += 4u) {
    const uint c0 = lane * 2u;
    float v0, v1;
    if (lane < 16u) {
      v0 = float(hn0_buf[r * 32u + lane * 2u + 0u]);
      v1 = float(hn0_buf[r * 32u + lane * 2u + 1u]);
    } else {
      const uint j = (lane - 16u) * 2u;
      v0 = float(hn1_buf[r * 32u + j + 0u]);
      v1 = float(hn1_buf[r * 32u + j + 1u]);
    }
    v0 *= mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, tg_n0 + c0 + 0u);
    v1 *= mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, tg_n0 + c0 + 1u);
    omlx_m5_fwht64_sg32(v0, v1, lane);
    const ulong s_off = ulong(g_blk) * ulong(mid_mp) + ulong(rb + r);
    const ulong q_off = ulong(rb + r) * ulong(n_inter) + ulong(tg_n0);
    omlx_m5_quantize_pair_g64_f32(
        v0, v1, lane, mid_qa + q_off, mid_sa + s_off, mid_ra + s_off);
  }
  (void)tid;
  (void)MAX_ROWS;
}

// ============================================================================
// 4. Hot BM=64 Gate+Up+H16+osign+SwiGLU+w2_isign+FWHT64+A8 (8,448 B SRAM)
// ============================================================================
template <uint FMT_ID>
inline void mivt_wxa8_gate_up_bm64_impl(
    const device int8_t *qa,
    const device float *sa,
    const device float *xsum_buf,
    const device uint *tq_words_w1,
    const device half *tq_rscale_w1,
    const device uchar *tq_osign_w1,
    const device uint *tq_words_w3,
    const device half *tq_rscale_w3,
    const device uchar *tq_osign_w3,
    const device uchar *tq_isign_w2,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    const device uint *tile_assign,
    device int8_t *mid_qa,
    device float *mid_sa,
    device float *mid_ra,
    constant MivtWxA8GemmParams &p,
    threadgroup MivtWxA8TgStorage &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  const uint m_tile = tg.y;
  const uint col_tile = tg.x;
  if (m_tile >= p.total_tiles || col_tile >= p.n_tiles_n) {
    return;
  }
  if (tid == 0u) {
    const uint packed = tile_expert[m_tile];
    const uint vr0 = min(tile_valid_rows[m_tile], 64u);
    tg_mem.tg_meta[0] = packed & 0xFFFFu;
    tg_mem.tg_meta[1] = (packed >> 16u) * 8u;
    tg_mem.tg_meta[2] = vr0;
    tg_mem.tg_meta[3] = col_tile * 64u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_mem.tg_meta[2] == 0u) {
    return;
  }
  if (tid < 64u) {
    const uint vr = tg_mem.tg_meta[2];
    const uint rb0 = tg_mem.tg_meta[1];
    tg_mem.tg_tok[tid] = (tid < vr) ? tile_assign[rb0 + tid] : 0xFFFFFFFFu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (mivt_wxa8_has_apple10_i8_layout()) {
    #pragma clang loop unroll(disable)
    for (uint hn = 0u; hn < 2u; ++hn) {
      float acc0[16];
      float acc1[16];
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
      }
      constexpr auto desc_i8 = matmul2d_descriptor(
          16, 32, 32, false, true, false,
          matmul2d_descriptor::mode::multiply_accumulate);
      matmul2d<desc_i8, execution_simdgroup> op_i8;

      for (uint g = 0u; g < p.kt_groups; ++g) {
        if (g > 0u || hn > 0u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint k0 = g * 64u;
        const uint ac16 = (tid & 3u) * 16u;
        const uint ar0 = tid >> 2u;
        const uint ar1 = ar0 + 32u;
        {
          const uint tk0 = tg_mem.tg_tok[ar0];
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar0 * 64u + ac16) =
              (tk0 != 0xFFFFFFFFu)
                  ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk0) * p.padded_k + k0 + ac16)
                  : uint4(0u);
        }
        {
          const uint tk1 = tg_mem.tg_tok[ar1];
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar1 * 64u + ac16) =
              (tk1 != 0xFFFFFFFFu)
                  ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk1) * p.padded_k + k0 + ac16)
                  : uint4(0u);
        }
        if (tid < 64u) {
          const uint tk = tg_mem.tg_tok[tid];
          tg_mem.kloop.Sa_s[tid] =
              (tk != 0xFFFFFFFFu) ? sa[ulong(g) * p.mp + tk] : 0.0f;
        }
        mivt_wxa8_decode_w_gate_up_to_tg<kWG, kKs, kWW>(
            tq_words_w1, tq_words_w3, p.expert_stride_u32, p.n >> 4u, p.kt_groups,
            tg_mem.tg_meta[0], tg.x, hn, g, tg_mem.kloop.Ws_i8, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
            tg_mem.kloop.As_i8, dextents<int32_t, 2>(64, 64));
        tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
            tg_mem.kloop.Ws_i8, dextents<int32_t, 2>(64, 64));
        const uint qid = lane >> 2u;
        const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
        const uint m_off_l = (sg >> 1u) * 32u;
        const uint sg_n_l = sg & 1u;
        // mm = 0
        {
          auto a0 = tA.slice(0, int(m_off_l));
          auto b0 = tB.slice(0, int(sg_n_l * 32u));
          auto ci = op_i8.template get_destination_cooperative_tensor<
              remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            ci[i] = 0;
          }
          op_i8.run(a0, b0, ci);
          {
            auto a1 = tA.slice(32, int(m_off_l));
            auto b1 = tB.slice(32, int(sg_n_l * 32u));
            op_i8.run(a1, b1, ci);
          }
          const uint r0 = m_off_l + fm;
          const float sa0 = tg_mem.kloop.Sa_s[r0 + 0u];
          const float sa1 = tg_mem.kloop.Sa_s[r0 + 8u];
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            acc0[0u + c]  = fma(sa0, float(ci[0u + c]),  acc0[0u + c]);
            acc0[4u + c]  = fma(sa1, float(ci[4u + c]),  acc0[4u + c]);
            acc0[8u + c]  = fma(sa0, float(ci[8u + c]),  acc0[8u + c]);
            acc0[12u + c] = fma(sa1, float(ci[12u + c]), acc0[12u + c]);
          }
        }
        // mm = 1
        {
          auto a0 = tA.slice(0, int(m_off_l + 16u));
          auto b0 = tB.slice(0, int(sg_n_l * 32u));
          auto ci = op_i8.template get_destination_cooperative_tensor<
              remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            ci[i] = 0;
          }
          op_i8.run(a0, b0, ci);
          {
            auto a1 = tA.slice(32, int(m_off_l + 16u));
            auto b1 = tB.slice(32, int(sg_n_l * 32u));
            op_i8.run(a1, b1, ci);
          }
          const uint r0 = m_off_l + 16u + fm;
          const float sa0 = tg_mem.kloop.Sa_s[r0 + 0u];
          const float sa1 = tg_mem.kloop.Sa_s[r0 + 8u];
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            acc1[0u + c]  = fma(sa0, float(ci[0u + c]),  acc1[0u + c]);
            acc1[4u + c]  = fma(sa1, float(ci[4u + c]),  acc1[4u + c]);
            acc1[8u + c]  = fma(sa0, float(ci[8u + c]),  acc1[8u + c]);
            acc1[12u + c] = fma(sa1, float(ci[12u + c]), acc1[12u + c]);
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 64u) {
        const uint tk = tg_mem.tg_tok[tid];
        tg_mem.epi_swi.Xsum[tid] =
            (tk != 0xFFFFFFFFu) ? xsum_buf[tk] : 0.0f;
      }
      const uint valid_r = tg_mem.tg_meta[2];
      #pragma clang loop unroll(disable)
      for (uint m_half = 0u; m_half < 2u; ++m_half) {
        if (m_half * 32u >= valid_r) {
          continue;
        }
        const uint rows_h = min(32u, valid_r - m_half * 32u);
        #pragma clang loop unroll(disable)
        for (uint mm = 0u; mm < 2u; ++mm) {
          const uint mm_rows = (rows_h > mm * 16u) ? min(16u, rows_h - mm * 16u) : 0u;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if ((sg >> 1u) == m_half && mm_rows > 0u) {
            const uint qid_e = lane >> 2u;
            const uint fm_e = ((qid_e & 4u) | ((lane >> 1u) & 3u));
            const uint fn_e = ((qid_e & 2u) | (lane & 1u)) * 4u;
            threadgroup float *my_w = tg_mem.epi_swi.Work + (sg & 1u) * 512u;
            if (mm == 0u) {
              #pragma clang loop unroll(full)
              for (uint h = 0u; h < 2u; ++h) {
                const uint rm16 = fm_e + h * 8u;
                if (rm16 < mm_rows) {
                  const uint e = h * 4u;
                  #pragma clang loop unroll(full)
                  for (uint j = 0u; j < 4u; ++j) {
                    my_w[rm16 * 16u + fn_e + j] = acc0[e + j];
                    my_w[256u + rm16 * 16u + fn_e + j] = acc0[8u + e + j];
                  }
                }
              }
            } else {
              #pragma clang loop unroll(full)
              for (uint h = 0u; h < 2u; ++h) {
                const uint rm16 = fm_e + h * 8u;
                if (rm16 < mm_rows) {
                  const uint e = h * 4u;
                  #pragma clang loop unroll(full)
                  for (uint j = 0u; j < 4u; ++j) {
                    my_w[rm16 * 16u + fn_e + j] = acc1[e + j];
                    my_w[256u + rm16 * 16u + fn_e + j] = acc1[8u + e + j];
                  }
                }
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const uint exp_e = tg_mem.tg_meta[0];
          const uint rb_e = tg_mem.tg_meta[1];
          const uint tg_n0_e = tg_mem.tg_meta[3];
          const ulong rs_base = ulong(exp_e) * ulong(p.n);
          const ulong os_off = ulong(exp_e) * ulong(p.osign_stride_bytes);
          const uint team = tid >> 4u;
          const uint lane16 = tid & 15u;
          for (uint item = team; item < mm_rows * 2u; item += 8u) {
            const uint rm16 = item >> 1u;
            const uint sn = item & 1u;
            const uint r_global = m_half * 32u + mm * 16u + rm16;
            const uint out_r = tg_n0_e + hn * 32u + sn * 16u + lane16;
            const float xsum = tg_mem.epi_swi.Xsum[r_global];
            const threadgroup float *w_slice = tg_mem.epi_swi.Work + sn * 512u;
            float gv = float(tq_rscale_w1[rs_base + out_r]) * kUnit *
                       fma(kMivtSyAvDeltaC, xsum, w_slice[rm16 * 16u + lane16]);
            gv = mivt_fwht16_lane16(gv, lane16);
            gv *= mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);
            float uv = float(tq_rscale_w3[rs_base + out_r]) * kUnit *
                       fma(kMivtSyAvDeltaC, xsum, w_slice[256u + rm16 * 16u + lane16]);
            uv = mivt_fwht16_lane16(uv, lane16);
            uv *= mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);
            const bfloat swi_b =
                bfloat(mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit));
            if (hn == 0u) {
              *reinterpret_cast<device bfloat *>(
                  mid_qa + ulong(rb_e + r_global) * ulong(p.n) +
                  ulong(tg_n0_e) + ulong((sn * 16u + lane16) * 2u)) = swi_b;
            } else {
              tg_mem.epi_swi.Hn1[r_global * 32u + sn * 16u + lane16] = swi_b;
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    mivt_wxa8_finalize_mode_b<64u>(
        tg_mem.epi_a8.Hn0, tg_mem.epi_a8.Hn1, mid_qa, mid_sa, mid_ra,
        tq_isign_w2, tg_mem.tg_meta[1], tg_mem.tg_meta[2], tg_mem.tg_meta[3],
        p.n, p.mid_mp, tg_mem.tg_meta[0], p.w2_isign_stride_bytes, tid, lane, sg);
    return;
  }

  // Zero-stack-alloca portable Apple9 fallback (4 rows/pass via float4 + direct simd_shuffle Mode B)
  const uint expert = tg_mem.tg_meta[0];
  const uint rb = tg_mem.tg_meta[1];
  const uint valid_rows = tg_mem.tg_meta[2];
  const uint tg_n0 = tg_mem.tg_meta[3];
  const uint nt = p.n / 16u;
  const uint a_col16 = (tid & 3u) * 16u;
  const uint a_r0 = tid >> 2u;
  const uint a_r1 = a_r0 + 32u;
  const uint sn_a9 = lane >> 4u;
  const uint lane16_a9 = lane & 15u;
  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);
  const ulong w2_is_off =
      (p.w2_isign_stride_bytes == 0u)
          ? 0ul
          : ulong(expert) * ulong(p.w2_isign_stride_bytes);
  const uint p2 = lane16_a9 * 2u;

  for (uint hn = 0u; hn < 2u; ++hn) {
    const uint out_r = tg_n0 + hn * 32u + lane;
    for (uint r4 = 0u; r4 < 4u; ++r4) {
      float4 g_acc = float4(0.0f);
      float4 u_acc = float4(0.0f);

      for (uint g = 0u; g < p.kt_groups; ++g) {
        if (g > 0u || r4 > 0u || hn > 0u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint k0 = g * 64u;
        {
          const uint tk0 = (a_r0 < valid_rows) ? tile_assign[rb + a_r0] : 0xFFFFFFFFu;
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r0 * 64u + a_col16) =
              (tk0 != 0xFFFFFFFFu)
                  ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk0) * p.padded_k + k0 + a_col16)
                  : uint4(0u);
        }
        {
          const uint tk1 = (a_r1 < valid_rows) ? tile_assign[rb + a_r1] : 0xFFFFFFFFu;
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r1 * 64u + a_col16) =
              (tk1 != 0xFFFFFFFFu)
                  ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk1) * p.padded_k + k0 + a_col16)
                  : uint4(0u);
        }
        if (tid < 64u) {
          const uint tk = (tid < valid_rows) ? tile_assign[rb + tid] : 0xFFFFFFFFu;
          tg_mem.kloop.Sa_s[tid] =
              (tk != 0xFFFFFFFFu) ? sa[ulong(g) * p.mp + tk] : 0.0f;
        }
        mivt_wxa8_decode_w_gate_up_to_tg<kWG, kKs, kWW>(
            tq_words_w1, tq_words_w3, p.expert_stride_u32, nt, p.kt_groups,
            expert, col_tile, hn, g, tg_mem.kloop.Ws_i8, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup int8_t *wg_ptr =
            tg_mem.kloop.Ws_i8 + (sn_a9 * 32u + lane16_a9) * 64u;
        const threadgroup int8_t *wu_ptr =
            tg_mem.kloop.Ws_i8 + (sn_a9 * 32u + 16u + lane16_a9) * 64u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
          const uint r_row = sg * 16u + r4 * 4u + k;
          if (r_row < valid_rows) {
            int ig = 0;
            int iu = 0;
            const threadgroup int8_t *ar = tg_mem.kloop.As_i8 + r_row * 64u;
            for (uint kk = 0u; kk < 64u; ++kk) {
              const int av = int(ar[kk]);
              ig += av * int(wg_ptr[kk]);
              iu += av * int(wu_ptr[kk]);
            }
            const float sa_r = tg_mem.kloop.Sa_s[r_row];
            g_acc[k] += sa_r * float(ig);
            u_acc[k] += sa_r * float(iu);
          }
        }
      }

      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        const uint r_row = sg * 16u + r4 * 4u + k;
        if (r_row < valid_rows) {
          const uint tok = tile_assign[rb + r_row];
          const float xsum = xsum_buf[tok];
          float gv = float(tq_rscale_w1[rs_base + out_r]) * kUnit *
                     fma(kMivtSyAvDeltaC, xsum, g_acc[k]);
          float uv = float(tq_rscale_w3[rs_base + out_r]) * kUnit *
                     fma(kMivtSyAvDeltaC, xsum, u_acc[k]);
          gv = mivt_fwht16_lane16(gv, lane16_a9);
          uv = mivt_fwht16_lane16(uv, lane16_a9);
          gv *= mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);
          uv *= mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);
          const bfloat swi_b =
              bfloat(mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit));
          const ulong row_q = ulong(rb + r_row) * ulong(p.n) + ulong(tg_n0);
          if (hn == 0u) {
            *reinterpret_cast<device bfloat *>(mid_qa + row_q + ulong(lane * 2u)) =
                swi_b;
          } else {
            const float h0 = float(
                *reinterpret_cast<const device bfloat *>(mid_qa + row_q + ulong(lane * 2u)));
            const float h1 = float(swi_b);
            const float a0 = simd_shuffle(h0, p2);
            const float a1 = simd_shuffle(h0, p2 + 1u);
            const float b0 = simd_shuffle(h1, p2);
            const float b1 = simd_shuffle(h1, p2 + 1u);
            float v0 = (lane < 16u) ? a0 : b0;
            float v1 = (lane < 16u) ? a1 : b1;
            const uint c0 = lane * 2u;
            v0 *= mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, tg_n0 + c0 + 0u);
            v1 *= mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, tg_n0 + c0 + 1u);
            omlx_m5_fwht64_sg32(v0, v1, lane);
            const ulong s_off = ulong(col_tile) * ulong(p.mid_mp) + ulong(rb + r_row);
            omlx_m5_quantize_pair_g64_f32(
                v0, v1, lane, mid_qa + row_q, mid_sa + s_off, mid_ra + s_off);
          }
        }
      }
    }
  }
}

// ============================================================================
// 5. Hot BM=64 Down Scatter (8,448 B SRAM)
// ============================================================================
template <uint FMT_ID>
inline void mivt_wxa8_down_bm64_impl(
    const device int8_t *mid_qa,
    const device float *mid_sa,
    const device float *mid_ra,
    const device float *route_weights,
    const device uint *tq_words_w2,
    const device half *tq_rscale_w2,
    const device uchar *tq_osign_w2,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    device float *expert_output,
    constant MivtWxA8GemmParams &p,
    threadgroup MivtWxA8TgStorage &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  const uint m_tile = tg.y;
  const uint col_tile = tg.x;
  if (m_tile >= p.total_tiles || col_tile >= p.n_tiles_n) {
    return;
  }
  const uint valid_rows = min(tile_valid_rows[m_tile], 64u);
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;
  const uint tg_n0 = col_tile * 64u;
  const uint nt = p.n / 16u;

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const uint m_off = sg_m * 32u;
  const uint a_col16 = (tid & 3u) * 16u;
  const uint a_r0 = tid >> 2u;
  const uint a_r1 = a_r0 + 32u;

  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);

  if (mivt_wxa8_has_apple10_i8_layout()) {
    float acc_f32[2][16];
    #pragma clang loop unroll(full)
    for (ushort m = 0u; m < 2u; ++m) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        acc_f32[m][i] = 0.0f;
      }
    }
    constexpr auto desc_i8 = matmul2d_descriptor(
        16, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_i8, execution_simdgroup> op_i8;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        tg_mem.kloop.As_i8, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        tg_mem.kloop.Ws_i8, dextents<int32_t, 2>(64, 64));

    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

    for (uint g = 0u; g < p.kt_groups; ++g) {
      if (g > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const uint k0 = g * 64u;
      const uint4 qa0 =
          (a_r0 < valid_rows)
              ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r0) * p.padded_k + k0 + a_col16)
              : uint4(0u);
      const uint4 qa1 =
          (a_r1 < valid_rows)
              ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r1) * p.padded_k + k0 + a_col16)
              : uint4(0u);
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r0 * 64u + a_col16) = qa0;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r1 * 64u + a_col16) = qa1;
      if (tid < 64u) {
        tg_mem.kloop.Sa_s[tid] =
            (tid < valid_rows) ? mid_sa[ulong(g) * p.mp + rb + tid] : 0.0f;
      }
      mivt_wxa8_decode_w_down_to_tg<kWG, kKs, kWW>(
          tq_words_w2, p.expert_stride_u32, nt, p.kt_groups, expert, col_tile, g,
          tg_mem.kloop.Ws_i8, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto b0 = tB.slice(0, int(sg_n * 32u));
      auto b1 = tB.slice(32, int(sg_n * 32u));
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < 2u; ++mm) {
        auto a0 = tA.slice(0, int(m_off + mm * 16u));
        auto a1 = tA.slice(32, int(m_off + mm * 16u));
        auto ci = op_i8.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          ci[i] = 0;
        }
        op_i8.run(a0, b0, ci);
        op_i8.run(a1, b1, ci);

        const uint r0 = m_off + mm * 16u + fm;
        const float sa0 = tg_mem.kloop.Sa_s[r0 + 0u];
        const float sa1 = tg_mem.kloop.Sa_s[r0 + 8u];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          acc_f32[mm][0u + c]  = fma(sa0, float(ci[0u + c]),  acc_f32[mm][0u + c]);
          acc_f32[mm][4u + c]  = fma(sa1, float(ci[4u + c]),  acc_f32[mm][4u + c]);
          acc_f32[mm][8u + c]  = fma(sa0, float(ci[8u + c]),  acc_f32[mm][8u + c]);
          acc_f32[mm][12u + c] = fma(sa1, float(ci[12u + c]), acc_f32[mm][12u + c]);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < valid_rows) {
      float xs = 0.0f;
      for (uint g = 0u; g < p.kt_groups; ++g) {
        const ulong s_off = ulong(g) * ulong(p.mp) + ulong(rb + tid);
        xs += mid_sa[s_off] * mid_ra[s_off];
      }
      tg_mem.epi_down.Xsum[tid] = xs;
    }

    // 4 SGs process 16 rows at a time across u={0,1} (cols 0..15 and 16..31)
    for (uint m_half = 0u; m_half < 2u; ++m_half) {
      if (m_half * 32u >= valid_rows) {
        continue;
      }
      const uint rows_h = min(32u, valid_rows - m_half * 32u);
      for (uint mm = 0u; mm < 2u; ++mm) {
        const uint mm_rows = (rows_h > mm * 16u) ? min(16u, rows_h - mm * 16u) : 0u;
        if (mm_rows == 0u) {
          continue;
        }
        for (uint u = 0u; u < 2u; ++u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg_m == m_half) {
            threadgroup float *my_out = tg_mem.epi_down.Out + (sg_n * 2u + u) * 256u;
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 2u; ++h) {
              const uint rm16 = fm + h * 8u;
              if (rm16 < mm_rows) {
                const uint base_c = u * 8u + h * 4u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                  my_out[rm16 * 16u + fn + c] = acc_f32[mm][base_c + c];
                }
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const uint team = tid >> 4u;
          const uint lane16 = tid & 15u;
          for (uint item = team; item < mm_rows * 2u; item += 8u) {
            const uint rm16 = item >> 1u;
            const uint sn = item & 1u;
            const uint tn_l = sn * 2u + u;
            const uint r_global = m_half * 32u + mm * 16u + rm16;
            const uint out_r = tg_n0 + tn_l * 16u + lane16;
            const uint slice_idx = tn_l;
            const float xsum = tg_mem.epi_down.Xsum[r_global];
            float z = float(tq_rscale_w2[rs_base + out_r]) * kUnit *
                      fma(kMivtSyAvDeltaC, xsum,
                          tg_mem.epi_down.Out[slice_idx * 256u + rm16 * 16u + lane16]);
            z = mivt_fwht16_lane16(z, lane16);
            z *= mivt_read_bitmask_sign(tq_osign_w2, os_off, out_r);
            if (p.has_route_weights != 0u) {
              z *= route_weights[rb + r_global];
            }
            expert_output[ulong(rb + r_global) * ulong(p.n) + ulong(out_r)] = z;
          }
        }
      }
    }
  } else {
    float acc_f32[32];
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 32u; ++i) {
      acc_f32[i] = 0.0f;
    }
    // Portable fallback for non-Apple10 bringup testing
    for (uint g = 0u; g < p.kt_groups; ++g) {
      if (g > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const uint k0 = g * 64u;
      const uint4 qa0 =
          (a_r0 < valid_rows)
              ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r0) * p.padded_k + k0 + a_col16)
              : uint4(0u);
      const uint4 qa1 =
          (a_r1 < valid_rows)
              ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r1) * p.padded_k + k0 + a_col16)
              : uint4(0u);
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r0 * 64u + a_col16) = qa0;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r1 * 64u + a_col16) = qa1;
      if (tid < 64u) {
        tg_mem.kloop.Sa_s[tid] =
            (tid < valid_rows) ? mid_sa[ulong(g) * p.mp + rb + tid] : 0.0f;
      }
      mivt_wxa8_decode_w_down_to_tg<kWG, kKs, kWW>(
          tq_words_w2, p.expert_stride_u32, nt, p.kt_groups, expert, col_tile, g,
          tg_mem.kloop.Ws_i8, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint c16 = lane & 15u;
      const uint row_half = lane >> 4u;
      const threadgroup int8_t *w_ptr =
          tg_mem.kloop.Ws_i8 + (sg_n * 32u + row_half * 16u + c16) * 64u;
      for (uint ri = 0u; ri < 32u; ++ri) {
        const uint r_row = m_off + ri;
        if (r_row < valid_rows) {
          int acc_i = 0;
          const threadgroup int8_t *ar = tg_mem.kloop.As_i8 + r_row * 64u;
          for (uint kk = 0u; kk < 64u; ++kk) {
            acc_i += int(ar[kk]) * int(w_ptr[kk]);
          }
          acc_f32[ri] += tg_mem.kloop.Sa_s[r_row] * float(acc_i);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < valid_rows) {
      float xs = 0.0f;
      for (uint g = 0u; g < p.kt_groups; ++g) {
        const ulong s_off = ulong(g) * ulong(p.mp) + ulong(rb + tid);
        xs += mid_sa[s_off] * mid_ra[s_off];
      }
      tg_mem.epi_down.Xsum[tid] = xs;
    }
    for (uint m_half = 0u; m_half < 2u; ++m_half) {
      if (m_half * 32u >= valid_rows) {
        continue;
      }
      const uint rows_h = min(32u, valid_rows - m_half * 32u);
      for (uint mm = 0u; mm < 2u; ++mm) {
        const uint mm_rows = (rows_h > mm * 16u) ? min(16u, rows_h - mm * 16u) : 0u;
        if (mm_rows == 0u) {
          continue;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_m == m_half) {
          const uint c16 = lane & 15u;
          const uint row_half = lane >> 4u;
          threadgroup float *my_out = tg_mem.epi_down.Out + (sg_n * 2u + row_half) * 256u;
          for (uint rm16 = 0u; rm16 < mm_rows; ++rm16) {
            my_out[rm16 * 16u + c16] = acc_f32[mm * 16u + rm16];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint team = tid >> 4u;
        const uint lane16 = tid & 15u;
        for (uint item = team; item < mm_rows * 4u; item += 8u) {
          const uint rm16 = item >> 2u;
          const uint tn_l = item & 3u;
          const uint r_global = m_half * 32u + mm * 16u + rm16;
          const uint out_r = tg_n0 + tn_l * 16u + lane16;
          const float xsum = tg_mem.epi_down.Xsum[r_global];
          float z = float(tq_rscale_w2[rs_base + out_r]) * kUnit *
                    fma(kMivtSyAvDeltaC, xsum,
                        tg_mem.epi_down.Out[tn_l * 256u + rm16 * 16u + lane16]);
          z = mivt_fwht16_lane16(z, lane16);
          z *= mivt_read_bitmask_sign(tq_osign_w2, os_off, out_r);
          if (p.has_route_weights != 0u) {
            z *= route_weights[rb + r_global];
          }
          expert_output[ulong(rb + r_global) * ulong(p.n) + ulong(out_r)] = z;
        }
      }
    }
  }
}

// ============================================================================
// 6. Tail BM=16 Heterogeneous W(2.5-3)A8 Kernels (6,208 B SRAM <= 10.0 KiB)
// Avoids 64-row padding waste on cold-tail experts (count <= 16).
// ============================================================================
template <uint FMT_ID>
inline void mivt_wxa8_gate_up_bm16_impl(
    const device int8_t *qa,
    const device float *sa,
    const device float *xsum_buf,
    const device uint *tq_words_w1,
    const device half *tq_rscale_w1,
    const device uchar *tq_osign_w1,
    const device uint *tq_words_w3,
    const device half *tq_rscale_w3,
    const device uchar *tq_osign_w3,
    const device uchar *tq_isign_w2,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    const device uint *tile_assign,
    device int8_t *mid_qa,
    device float *mid_sa,
    device float *mid_ra,
    constant MivtWxA8GemmParams &p,
    threadgroup MivtWxA8Bm16TgStorage &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  const uint m_tile = tg.y;
  const uint col_tile = tg.x;
  if (m_tile >= p.total_tiles || col_tile >= p.n_tiles_n) {
    return;
  }
  const uint valid_rows = min(tile_valid_rows[m_tile], 16u);
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;
  const uint tg_n0 = col_tile * 64u;
  const uint nt = p.n / 16u;
  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);

  const uint a_r = tid >> 2u;
  const uint a_col16 = (tid & 3u) * 16u;
  const uint tok_tid = (tid < valid_rows) ? tile_assign[rb + tid] : 0xFFFFFFFFu;
  const uint tok_ar = (a_r < valid_rows) ? tile_assign[rb + a_r] : 0xFFFFFFFFu;

  const bool is_a10 = mivt_wxa8_has_apple10_i8_layout();
  const device uint *w_ptr = ((tid & 32u) != 0u) ? tq_words_w3 : tq_words_w1;

  #pragma clang loop unroll(full)
  for (uint hn = 0u; hn < 2u; ++hn) {
    if (is_a10) {
      float acc16[16];
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 16u; ++i) {
        acc16[i] = 0.0f;
      }
      constexpr auto desc16 = matmul2d_descriptor(
          16, 32, 32, false, true, false,
          matmul2d_descriptor::mode::multiply_accumulate);
      matmul2d<desc16, execution_simdgroup> op16;
      tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
          tg_mem.kloop.As_i8, dextents<int32_t, 2>(64, 16));
      tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
          tg_mem.kloop.Ws_i8, dextents<int32_t, 2>(64, 64));

      const uint qid = lane >> 2u;
      const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
      const uint sg_n = sg & 1u;

      for (uint g = 0u; g < p.kt_groups; ++g) {
        if (g > 0u || hn > 0u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint k0 = g * 64u;
        if (a_r < 16u) {
          const uint4 qa0 =
              (tok_ar != 0xFFFFFFFFu)
                  ? *reinterpret_cast<const device uint4 *>(qa + ulong(tok_ar) * p.padded_k + k0 + a_col16)
                  : uint4(0u);
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r * 64u + a_col16) = qa0;
        }
        if (tid < 16u) {
          tg_mem.kloop.Sa_s[tid] =
              (tok_tid != 0xFFFFFFFFu) ? sa[ulong(g) * p.mp + tok_tid] : 0.0f;
        }
        mivt_wxa8_decode_w_gate_up_ptr_to_tg<kWG, kKs, kWW>(
            w_ptr, p.expert_stride_u32, nt, p.kt_groups,
            expert, col_tile, hn, g, tg_mem.kloop.Ws_i8, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 2u) {
          auto a0 = tA.slice(0, 0);
          auto a1 = tA.slice(32, 0);
          auto b0 = tB.slice(0, int(sg_n * 32u));
          auto b1 = tB.slice(32, int(sg_n * 32u));
          auto ci = op16.template get_destination_cooperative_tensor<
              remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            ci[i] = 0;
          }
          op16.run(a0, b0, ci);
          op16.run(a1, b1, ci);

          const float sa0 = tg_mem.kloop.Sa_s[fm + 0u];
          const float sa1 = tg_mem.kloop.Sa_s[fm + 8u];
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            acc16[0u + c]  = fma(sa0, float(ci[0u + c]),  acc16[0u + c]);
            acc16[4u + c]  = fma(sa1, float(ci[4u + c]),  acc16[4u + c]);
            acc16[8u + c]  = fma(sa0, float(ci[8u + c]),  acc16[8u + c]);
            acc16[12u + c] = fma(sa1, float(ci[12u + c]), acc16[12u + c]);
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 16u) {
        tg_mem.epi.Xsum[tid] =
            (tok_tid != 0xFFFFFFFFu) ? xsum_buf[tok_tid] : 0.0f;
      }
      if (sg < 2u) {
        threadgroup float *my_w = tg_mem.epi.Work + sg_n * 512u;
        const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
          const uint rm = fm + h * 8u;
          if (rm < valid_rows) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
              my_w[rm * 16u + fn + j] = acc16[h * 4u + j];
              my_w[256u + rm * 16u + fn + j] = acc16[8u + h * 4u + j];
            }
          }
        }
      }
    } else {
      float acc_g[16];
      float acc_u[16];
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 16u; ++i) {
        acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
      }
      // Portable fallback with uniform TG barriers for non-Apple10 bringup testing
      for (uint g = 0u; g < p.kt_groups; ++g) {
        if (g > 0u || hn > 0u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint k0 = g * 64u;
        if (a_r < 16u) {
          const uint4 qa0 =
              (tok_ar != 0xFFFFFFFFu)
                  ? *reinterpret_cast<const device uint4 *>(qa + ulong(tok_ar) * p.padded_k + k0 + a_col16)
                  : uint4(0u);
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r * 64u + a_col16) = qa0;
        }
        if (tid < 16u) {
          tg_mem.kloop.Sa_s[tid] =
              (tok_tid != 0xFFFFFFFFu) ? sa[ulong(g) * p.mp + tok_tid] : 0.0f;
        }
        mivt_wxa8_decode_w_gate_up_ptr_to_tg<kWG, kKs, kWW>(
            w_ptr, p.expert_stride_u32, nt, p.kt_groups,
            expert, col_tile, hn, g, tg_mem.kloop.Ws_i8, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2u && lane < 16u) {
          const uint c16 = lane;
          const threadgroup int8_t *wg_ptr = tg_mem.kloop.Ws_i8 + (sg * 32u + c16) * 64u;
          const threadgroup int8_t *wu_ptr = tg_mem.kloop.Ws_i8 + (sg * 32u + 16u + c16) * 64u;
          for (uint rm = 0u; rm < valid_rows; ++rm) {
            int ig = 0;
            int iu = 0;
            const threadgroup int8_t *ar = tg_mem.kloop.As_i8 + rm * 64u;
            for (uint kk = 0u; kk < 64u; ++kk) {
              const int av = int(ar[kk]);
              ig += av * int(wg_ptr[kk]);
              iu += av * int(wu_ptr[kk]);
            }
            const float sa_r = tg_mem.kloop.Sa_s[rm];
            acc_g[rm] += sa_r * float(ig);
            acc_u[rm] += sa_r * float(iu);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 16u) {
        tg_mem.epi.Xsum[tid] =
            (tok_tid != 0xFFFFFFFFu) ? xsum_buf[tok_tid] : 0.0f;
      }
      if (sg < 2u && lane < 16u) {
        threadgroup float *my_w = tg_mem.epi.Work + sg * 512u;
        for (uint rm = 0u; rm < valid_rows; ++rm) {
          my_w[rm * 16u + lane] = acc_g[rm];
          my_w[256u + rm * 16u + lane] = acc_u[rm];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint team = tid >> 4u;
    const uint lane16 = tid & 15u;
    for (uint item = team; item < valid_rows * 2u; item += 8u) {
      const uint r = item >> 1u;
      const uint sn = item & 1u;
      const uint out_r = tg_n0 + hn * 32u + sn * 16u + lane16;
      const float xsum = tg_mem.epi.Xsum[r];
      const threadgroup float *w_slice = tg_mem.epi.Work + sn * 512u;
      float gv = float(tq_rscale_w1[rs_base + out_r]) * kUnit *
                 fma(kMivtSyAvDeltaC, xsum, w_slice[r * 16u + lane16]);
      float uv = float(tq_rscale_w3[rs_base + out_r]) * kUnit *
                 fma(kMivtSyAvDeltaC, xsum, w_slice[256u + r * 16u + lane16]);
      gv = mivt_fwht16_lane16(gv, lane16);
      uv = mivt_fwht16_lane16(uv, lane16);
      gv *= mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);
      uv *= mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);
      const bfloat swi_b =
          bfloat(mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit));
      if (hn == 0u) {
        *reinterpret_cast<device bfloat *>(
            mid_qa + ulong(rb + r) * ulong(p.n) + ulong(tg_n0) +
            ulong((sn * 16u + lane16) * 2u)) = swi_b;
      } else {
        tg_mem.epi.Hn1[r * 32u + sn * 16u + lane16] = swi_b;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  mivt_wxa8_finalize_mode_b<16u>(
      tg_mem.epi.Hn0, tg_mem.epi.Hn1, mid_qa, mid_sa, mid_ra,
      tq_isign_w2, rb, valid_rows, tg_n0, p.n, p.mid_mp, expert,
      p.w2_isign_stride_bytes, tid, lane, sg);
}

template <uint FMT_ID>
inline void mivt_wxa8_down_bm16_impl(
    const device int8_t *mid_qa,
    const device float *mid_sa,
    const device float *mid_ra,
    const device float *route_weights,
    const device uint *tq_words_w2,
    const device half *tq_rscale_w2,
    const device uchar *tq_osign_w2,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    device float *expert_output,
    constant MivtWxA8GemmParams &p,
    threadgroup MivtWxA8Bm16TgStorage &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  const uint m_tile = tg.y;
  const uint col_tile = tg.x;
  if (m_tile >= p.total_tiles || col_tile >= p.n_tiles_n) {
    return;
  }
  const uint valid_rows = min(tile_valid_rows[m_tile], 16u);
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;
  const uint tg_n0 = col_tile * 64u;
  const uint nt = p.n / 16u;
  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);

  const uint a_r = tid >> 2u;
  const uint a_col16 = (tid & 3u) * 16u;

  float acc[16];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 16u; ++i) {
    acc[i] = 0.0f;
  }

  if (mivt_wxa8_has_apple10_i8_layout()) {
    constexpr auto desc16 = matmul2d_descriptor(
        16, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc16, execution_simdgroup> op16;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        tg_mem.kloop.As_i8, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        tg_mem.kloop.Ws_i8, dextents<int32_t, 2>(64, 64));

    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

    for (uint g = 0u; g < p.kt_groups; ++g) {
      if (g > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const uint k0 = g * 64u;
      if (a_r < 16u) {
        const uint4 qa0 =
            (a_r < valid_rows)
                ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r) * p.padded_k + k0 + a_col16)
                : uint4(0u);
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r * 64u + a_col16) = qa0;
      }
      if (tid < 16u) {
        tg_mem.kloop.Sa_s[tid] =
            (tid < valid_rows) ? mid_sa[ulong(g) * p.mp + rb + tid] : 0.0f;
      }
      mivt_wxa8_decode_w_down_to_tg<kWG, kKs, kWW>(
          tq_words_w2, p.expert_stride_u32, nt, p.kt_groups, expert, col_tile, g,
          tg_mem.kloop.Ws_i8, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg < 2u) {
        auto a0 = tA.slice(0, 0);
        auto a1 = tA.slice(32, 0);
        auto b0 = tB.slice(0, int(sg * 32u));
        auto b1 = tB.slice(32, int(sg * 32u));
        auto ci = op16.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          ci[i] = 0;
        }
        op16.run(a0, b0, ci);
        op16.run(a1, b1, ci);

        const float sa0 = tg_mem.kloop.Sa_s[fm + 0u];
        const float sa1 = tg_mem.kloop.Sa_s[fm + 8u];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          acc[0u + c]  = fma(sa0, float(ci[0u + c]),  acc[0u + c]);
          acc[4u + c]  = fma(sa1, float(ci[4u + c]),  acc[4u + c]);
          acc[8u + c]  = fma(sa0, float(ci[8u + c]),  acc[8u + c]);
          acc[12u + c] = fma(sa1, float(ci[12u + c]), acc[12u + c]);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < valid_rows) {
      float xs = 0.0f;
      for (uint g = 0u; g < p.kt_groups; ++g) {
        const ulong s_off = ulong(g) * ulong(p.mp) + ulong(rb + tid);
        xs += mid_sa[s_off] * mid_ra[s_off];
      }
      tg_mem.epi.Xsum[tid] = xs;
    }
    if (sg < 2u) {
      threadgroup float *my_out0 = tg_mem.epi.Work + (sg * 2u + 0u) * 256u;
      threadgroup float *my_out1 = tg_mem.epi.Work + (sg * 2u + 1u) * 256u;
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 2u; ++h) {
        const uint rm = fm + h * 8u;
        if (rm < valid_rows) {
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            my_out0[rm * 16u + fn + c] = acc[h * 4u + c];
            my_out1[rm * 16u + fn + c] = acc[8u + h * 4u + c];
          }
        }
      }
    }
  } else {
    for (uint g = 0u; g < p.kt_groups; ++g) {
      if (g > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const uint k0 = g * 64u;
      if (a_r < 16u) {
        const uint4 qa0 =
            (a_r < valid_rows)
                ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r) * p.padded_k + k0 + a_col16)
                : uint4(0u);
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r * 64u + a_col16) = qa0;
      }
      if (tid < 16u) {
        tg_mem.kloop.Sa_s[tid] =
            (tid < valid_rows) ? mid_sa[ulong(g) * p.mp + rb + tid] : 0.0f;
      }
      mivt_wxa8_decode_w_down_to_tg<kWG, kKs, kWW>(
          tq_words_w2, p.expert_stride_u32, nt, p.kt_groups, expert, col_tile, g,
          tg_mem.kloop.Ws_i8, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < 16u) {
        const threadgroup int8_t *w_ptr =
            tg_mem.kloop.Ws_i8 + (sg * 16u + lane) * 64u;
        for (uint rm = 0u; rm < valid_rows; ++rm) {
          int acc_i = 0;
          const threadgroup int8_t *ar = tg_mem.kloop.As_i8 + rm * 64u;
          for (uint kk = 0u; kk < 64u; ++kk) {
            acc_i += int(ar[kk]) * int(w_ptr[kk]);
          }
          acc[rm] += tg_mem.kloop.Sa_s[rm] * float(acc_i);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < valid_rows) {
      float xs = 0.0f;
      for (uint g = 0u; g < p.kt_groups; ++g) {
        const ulong s_off = ulong(g) * ulong(p.mp) + ulong(rb + tid);
        xs += mid_sa[s_off] * mid_ra[s_off];
      }
      tg_mem.epi.Xsum[tid] = xs;
    }
    if (lane < 16u) {
      threadgroup float *my_out = tg_mem.epi.Work + sg * 256u;
      for (uint rm = 0u; rm < valid_rows; ++rm) {
        my_out[rm * 16u + lane] = acc[rm];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint team = tid >> 4u;
  const uint lane16 = tid & 15u;
  for (uint item = team; item < valid_rows * 4u; item += 8u) {
    const uint r = item >> 2u;
    const uint tn_l = item & 3u;
    const uint out_r = tg_n0 + tn_l * 16u + lane16;
    const float xsum = tg_mem.epi.Xsum[r];
    float z = float(tq_rscale_w2[rs_base + out_r]) * kUnit *
              fma(kMivtSyAvDeltaC, xsum,
                  tg_mem.epi.Work[tn_l * 256u + r * 16u + lane16]);
    z = mivt_fwht16_lane16(z, lane16);
    z *= mivt_read_bitmask_sign(tq_osign_w2, os_off, out_r);
    if (p.has_route_weights != 0u) {
      z *= route_weights[rb + r];
    }
    expert_output[ulong(rb + r) * ulong(p.n) + ulong(out_r)] = z;
  }
}

// Deterministic scatter-gather token reduction across top-k routed slots
kernel void omlx_m5_mivt_moe_reduce_tokens_f32(
    const device float *expert_output [[buffer(0)]],
    const device uint *assign_to_bucket_pos [[buffer(1)]],
    const device float *shared_out [[buffer(2)]],
    const device float *residual [[buffer(3)]],
    device float *y_out [[buffer(4)]],
    constant MivtReduceTokensParams &p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total = p.rows * p.n_dim;
  if (gid >= total) {
    return;
  }
  const uint tok = gid / p.n_dim;
  const uint col = gid % p.n_dim;
  float acc = 0.0f;
  const ulong a_base = ulong(tok) * ulong(p.top_k);
  for (uint k = 0u; k < p.top_k; ++k) {
    const uint pos = assign_to_bucket_pos[a_base + k];
    acc += expert_output[ulong(pos) * ulong(p.n_dim) + ulong(col)];
  }
  if (p.has_shared != 0u) {
    acc += shared_out[gid];
  }
  if (p.has_residual != 0u) {
    acc += residual[gid];
  }
  y_out[gid] = acc;
}

#define DEFINE_MIVT_WXA8_KERNELS(SFX, FMT_ID)                                  \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_mivt_wxa8_nax_gate_up_swiglu_bm64_##SFX(                 \
      const device int8_t *qa [[buffer(0)]],                                   \
      const device float *sa [[buffer(1)]],                                    \
      const device float *xsum_buf [[buffer(2)]],                              \
      const device uint *tq_words_w1 [[buffer(3)]],                            \
      const device half *tq_rscale_w1 [[buffer(4)]],                           \
      const device uchar *tq_osign_w1 [[buffer(5)]],                           \
      const device uint *tq_words_w3 [[buffer(6)]],                            \
      const device half *tq_rscale_w3 [[buffer(7)]],                           \
      const device uchar *tq_osign_w3 [[buffer(8)]],                           \
      const device uchar *tq_isign_w2 [[buffer(9)]],                           \
      const device uint *tile_expert [[buffer(10)]],                           \
      const device uint *tile_valid_rows [[buffer(11)]],                       \
      const device uint *tile_assign [[buffer(12)]],                           \
      device int8_t *mid_qa [[buffer(13)]],                                    \
      device float *mid_sa [[buffer(14)]],                                     \
      device float *mid_ra [[buffer(15)]],                                     \
      constant MivtWxA8GemmParams &p [[buffer(16)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtWxA8TgStorage tg_mem;                                      \
    mivt_wxa8_gate_up_bm64_impl<FMT_ID>(                                       \
        qa, sa, xsum_buf, tq_words_w1, tq_rscale_w1, tq_osign_w1,              \
        tq_words_w3, tq_rscale_w3, tq_osign_w3, tq_isign_w2, tile_expert,      \
        tile_valid_rows, tile_assign, mid_qa, mid_sa, mid_ra, p, tg_mem,       \
        tid, lane, sg, tg);                                                    \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_mivt_wxa8_nax_down_scatter_bm64_##SFX(                   \
      const device int8_t *mid_qa [[buffer(0)]],                               \
      const device float *mid_sa [[buffer(1)]],                                \
      const device float *mid_ra [[buffer(2)]],                                \
      const device float *route_weights [[buffer(3)]],                         \
      const device uint *tq_words_w2 [[buffer(4)]],                            \
      const device half *tq_rscale_w2 [[buffer(5)]],                           \
      const device uchar *tq_osign_w2 [[buffer(6)]],                           \
      const device uint *tile_expert [[buffer(7)]],                            \
      const device uint *tile_valid_rows [[buffer(8)]],                        \
      device float *expert_output [[buffer(9)]],                               \
      constant MivtWxA8GemmParams &p [[buffer(10)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtWxA8TgStorage tg_mem;                                      \
    mivt_wxa8_down_bm64_impl<FMT_ID>(                                          \
        mid_qa, mid_sa, mid_ra, route_weights, tq_words_w2, tq_rscale_w2,      \
        tq_osign_w2, tile_expert, tile_valid_rows, expert_output, p, tg_mem,   \
        tid, lane, sg, tg);                                                    \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_mivt_wxa8_nax_gate_up_swiglu_bm16_##SFX(                 \
      const device int8_t *qa [[buffer(0)]],                                   \
      const device float *sa [[buffer(1)]],                                    \
      const device float *xsum_buf [[buffer(2)]],                              \
      const device uint *tq_words_w1 [[buffer(3)]],                            \
      const device half *tq_rscale_w1 [[buffer(4)]],                           \
      const device uchar *tq_osign_w1 [[buffer(5)]],                           \
      const device uint *tq_words_w3 [[buffer(6)]],                            \
      const device half *tq_rscale_w3 [[buffer(7)]],                           \
      const device uchar *tq_osign_w3 [[buffer(8)]],                           \
      const device uchar *tq_isign_w2 [[buffer(9)]],                           \
      const device uint *tile_expert [[buffer(10)]],                           \
      const device uint *tile_valid_rows [[buffer(11)]],                       \
      const device uint *tile_assign [[buffer(12)]],                           \
      device int8_t *mid_qa [[buffer(13)]],                                    \
      device float *mid_sa [[buffer(14)]],                                     \
      device float *mid_ra [[buffer(15)]],                                     \
      constant MivtWxA8GemmParams &p [[buffer(16)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtWxA8Bm16TgStorage tg_mem;                                  \
    mivt_wxa8_gate_up_bm16_impl<FMT_ID>(                                       \
        qa, sa, xsum_buf, tq_words_w1, tq_rscale_w1, tq_osign_w1,              \
        tq_words_w3, tq_rscale_w3, tq_osign_w3, tq_isign_w2, tile_expert,      \
        tile_valid_rows, tile_assign, mid_qa, mid_sa, mid_ra, p, tg_mem,       \
        tid, lane, sg, tg);                                                    \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_mivt_wxa8_nax_down_scatter_bm16_##SFX(                   \
      const device int8_t *mid_qa [[buffer(0)]],                               \
      const device float *mid_sa [[buffer(1)]],                                \
      const device float *mid_ra [[buffer(2)]],                                \
      const device float *route_weights [[buffer(3)]],                         \
      const device uint *tq_words_w2 [[buffer(4)]],                            \
      const device half *tq_rscale_w2 [[buffer(5)]],                           \
      const device uchar *tq_osign_w2 [[buffer(6)]],                           \
      const device uint *tile_expert [[buffer(7)]],                            \
      const device uint *tile_valid_rows [[buffer(8)]],                        \
      device float *expert_output [[buffer(9)]],                               \
      constant MivtWxA8GemmParams &p [[buffer(10)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtWxA8Bm16TgStorage tg_mem;                                  \
    mivt_wxa8_down_bm16_impl<FMT_ID>(                                          \
        mid_qa, mid_sa, mid_ra, route_weights, tq_words_w2, tq_rscale_w2,      \
        tq_osign_w2, tile_expert, tile_valid_rows, expert_output, p, tg_mem,   \
        tid, lane, sg, tg);                                                    \
  }

DEFINE_MIVT_WXA8_KERNELS(t2, 0u)
DEFINE_MIVT_WXA8_KERNELS(t2p5, 1u)
DEFINE_MIVT_WXA8_KERNELS(t3, 2u)

// ============================================================================
// 7. Stage S3-D WxA8 v2 (10,128 B BM64 / 6,720 B BM16, coalesced Wpack +
//    BM16 bit-exact BM64 FP32 accumulation order). Kept alongside v1 for fallback.
// ============================================================================

struct MivtWxA8TgStorageV2 {
  union {
    struct {
      alignas(16) int8_t As_i8[64u * 64u];  // 4,096 B
      alignas(16) int8_t Ws_i8[64u * 64u];  // 4,096 B
      alignas(16) uint Wpack[4u][96u];      // 1,536 B
      float Sa_s[64u];                      //   256 B
    } kloop;                                // = 9,984 B
    struct {
      alignas(16) float Work[1024u];        // 4,096 B (2 SGs x 16x16 x Gate/Up)
      alignas(16) bfloat Hn1[64u * 32u];    // 4,096 B (64 rows x 32 cols from hn=1)
      float Xsum[64u];                      //   256 B
    } epi_swi;                              // = 8,448 B
    struct {
      alignas(16) bfloat Hn0[64u * 32u];    // 4,096 B
      alignas(16) bfloat Hn1[64u * 32u];    // 4,096 B
    } epi_a8;                               // = 8,192 B
    struct {
      alignas(16) float Out[4u * 16u * 16u]; // 4,096 B (4 SGs x 16 rows x 16 cols)
      alignas(16) bfloat Pad[2048u];         // 4,096 B
      float Xsum[64u];                       //   256 B
    } epi_down;                              // = 8,448 B
  };
  uint tg_meta[4];                           //    16 B {expert, rb, valid_rows, tg_n0}
  ushort tg_tok[64];                         //   128 B
};
static_assert(sizeof(MivtWxA8TgStorageV2) == 10128ul,
              "MivtWxA8TgStorageV2 must be exactly 10,128 B (<= 10.0 KiB)");
static_assert(sizeof(MivtWxA8TgStorageV2) <= kApple10HighOccTgSramBytes,
              "MivtWxA8TgStorageV2 exceeds 10.0 KiB budget");

struct MivtWxA8Bm16TgStorageV2 {
  union {
    struct {
      alignas(16) int8_t As_i8[16u * 64u];  // 1,024 B
      alignas(16) int8_t Ws_i8[64u * 64u];  // 4,096 B
      alignas(16) uint Wpack[4u][96u];      // 1,536 B
      float Sa_s[16u];                      //    64 B
    } kloop;                                // = 6,720 B
    struct {
      alignas(16) float Work[1024u];        // 4,096 B
      alignas(16) bfloat Hn1[16u * 32u];    // 1,024 B
      alignas(16) bfloat Hn0[16u * 32u];    // 1,024 B
      float Xsum[16u];                      //    64 B
    } epi;                                  // = 6,208 B
  };
};
static_assert(sizeof(MivtWxA8Bm16TgStorageV2) == 6720ul,
              "MivtWxA8Bm16TgStorageV2 must be 6,720 B (<= 10.0 KiB)");
static_assert(sizeof(MivtWxA8Bm16TgStorageV2) <= kApple10HighOccTgSramBytes,
              "MivtWxA8Bm16TgStorageV2 exceeds 10.0 KiB budget");

// ============================================================================
// 3. Shared L0 Coalesced 128B-burst TG-Staged Unpack -> int8_t Ws_i8[64 * 64]
// ============================================================================
template <uint WGroups, uint KS, uint WWords>
inline uint mivt_wxa8_extract_wpack(
    const threadgroup uint *wpack_sg,
    uint sub,
    uint rl,
    uint ql) {
  const uint bp = (rl * 4u + ql) * KS;
  const uint wi = bp >> 5u;
  const uint bo = bp & 31u;
  const uint idx0 = ((wi >> 2u) << 4u) + (sub << 2u) + (wi & 3u);
  const uint w0 = wpack_sg[idx0];
  if (bo == 0u) {
    return w0 & 0xFFFFu;
  }
  const uint wi1 = (wi + 1u == WWords) ? 0u : (wi + 1u);
  const uint idx1 = ((wi1 >> 2u) << 4u) + (sub << 2u) + (wi1 & 3u);
  return ((w0 >> bo) | (wpack_sg[idx1] << (32u - bo))) & 0xFFFFu;
}

template <uint WGroups, uint KS, uint WWords>
inline void mivt_wxa8_decode_w_gate_up_ptr_to_tg_v2(
    const device uint *w_ptr,
    ulong expert_stride_u32,
    uint nt,
    uint kt_groups,
    uint expert,
    uint col_tile,
    uint hn,
    uint g,
    threadgroup int8_t *Ws_i8,
    threadgroup uint (&Wpack)[4u][96u],
    uint sg,
    uint lane) {
  (void)nt;
  const uint sn = sg >> 1u;
  const uint tn = col_tile * 4u + hn * 2u + sn;
  const ulong base_g = ulong(expert) * expert_stride_u32 +
                       (ulong(tn) * ulong(kt_groups) + ulong(g)) * ulong(WGroups) * 16ul;
  for (uint i = lane; i < WGroups * 16u; i += 32u) {
    Wpack[sg][i] = w_ptr[base_g + ulong(i)];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const uint rl = lane >> 1u;
  const uint half_k = lane & 1u;
  const uint w_row = sg * 16u + rl;

  #pragma clang loop unroll(disable)
  for (uint s = 0u; s < 2u; ++s) {
    const uint sub = half_k * 2u + s;
    const uint k_off = half_k * 32u + s * 16u;
    #pragma clang loop unroll(disable)
    for (uint ql = 0u; ql < 4u; ++ql) {
      const uint st = mivt_wxa8_extract_wpack<WGroups, KS, WWords>(
          Wpack[sg], sub, rl, ql);
      *reinterpret_cast<threadgroup uint *>(Ws_i8 + w_row * 64u + k_off + ql * 4u) =
          mivt_syav_decode_quad_i8_packed(st, ql);
    }
  }
}

template <uint WGroups, uint KS, uint WWords>
inline void mivt_wxa8_decode_w_gate_up_to_tg_v2(
    const device uint *w1_words,
    const device uint *w3_words,
    ulong expert_stride_u32,
    uint nt,
    uint kt_groups,
    uint expert,
    uint col_tile,
    uint hn,
    uint g,
    threadgroup int8_t *Ws_i8,
    threadgroup uint (&Wpack)[4u][96u],
    uint sg,
    uint lane) {
  const device uint *w_ptr = ((sg & 1u) != 0u) ? w3_words : w1_words;
  mivt_wxa8_decode_w_gate_up_ptr_to_tg_v2<WGroups, KS, WWords>(
      w_ptr, expert_stride_u32, nt, kt_groups, expert, col_tile, hn, g, Ws_i8,
      Wpack, sg, lane);
}

template <uint WGroups, uint KS, uint WWords>
inline void mivt_wxa8_decode_w_down_to_tg_v2(
    const device uint *w2_words,
    ulong expert_stride_u32,
    uint nt,
    uint kt_groups,
    uint expert,
    uint col_tile,
    uint g,
    threadgroup int8_t *Ws_i8,
    threadgroup uint (&Wpack)[4u][96u],
    uint sg,
    uint lane) {
  (void)nt;
  const uint tn = col_tile * 4u + sg;
  const ulong base_g = ulong(expert) * expert_stride_u32 +
                       (ulong(tn) * ulong(kt_groups) + ulong(g)) * ulong(WGroups) * 16ul;
  for (uint i = lane; i < WGroups * 16u; i += 32u) {
    Wpack[sg][i] = w2_words[base_g + ulong(i)];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const uint rl = lane >> 1u;
  const uint half_k = lane & 1u;
  const uint w_row = sg * 16u + rl;

  #pragma clang loop unroll(disable)
  for (uint s = 0u; s < 2u; ++s) {
    const uint sub = half_k * 2u + s;
    const uint k_off = half_k * 32u + s * 16u;
    #pragma clang loop unroll(disable)
    for (uint ql = 0u; ql < 4u; ++ql) {
      const uint st = mivt_wxa8_extract_wpack<WGroups, KS, WWords>(
          Wpack[sg], sub, rl, ql);
      *reinterpret_cast<threadgroup uint *>(Ws_i8 + w_row * 64u + k_off + ql * 4u) =
          mivt_syav_decode_quad_i8_packed(st, ql);
    }
  }
}

// ============================================================================
// 7a. Hot BM=64 Gate+Up v2 (10,128 B SRAM, coalesced Wpack + ushort tg_tok)
// ============================================================================
template <uint FMT_ID>
inline void mivt_wxa8_gate_up_bm64_v2_impl(
    const device int8_t *qa,
    const device float *sa,
    const device float *xsum_buf,
    const device uint *tq_words_w1,
    const device half *tq_rscale_w1,
    const device uchar *tq_osign_w1,
    const device uint *tq_words_w3,
    const device half *tq_rscale_w3,
    const device uchar *tq_osign_w3,
    const device uchar *tq_isign_w2,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    const device uint *tile_assign,
    device int8_t *mid_qa,
    device float *mid_sa,
    device float *mid_ra,
    constant MivtWxA8GemmParams &p,
    threadgroup MivtWxA8TgStorageV2 &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  const uint m_tile = tg.y;
  const uint col_tile = tg.x;
  if (m_tile >= p.total_tiles || col_tile >= p.n_tiles_n) {
    return;
  }
  if (tid == 0u) {
    const uint packed = tile_expert[m_tile];
    const uint vr0 = min(tile_valid_rows[m_tile], 64u);
    tg_mem.tg_meta[0] = packed & 0xFFFFu;
    tg_mem.tg_meta[1] = (packed >> 16u) * 8u;
    tg_mem.tg_meta[2] = vr0;
    tg_mem.tg_meta[3] = col_tile * 64u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_mem.tg_meta[2] == 0u) {
    return;
  }
  if (tid < 64u) {
    const uint vr = tg_mem.tg_meta[2];
    const uint rb0 = tg_mem.tg_meta[1];
    tg_mem.tg_tok[tid] = (tid < vr) ? ushort(tile_assign[rb0 + tid]) : ushort(0xFFFFu);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (mivt_wxa8_has_apple10_i8_layout()) {
    #pragma clang loop unroll(disable)
    for (uint hn = 0u; hn < 2u; ++hn) {
      float acc0[16];
      float acc1[16];
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
      }
      constexpr auto desc_i8 = matmul2d_descriptor(
          16, 32, 32, false, true, false,
          matmul2d_descriptor::mode::multiply_accumulate);
      matmul2d<desc_i8, execution_simdgroup> op_i8;

      for (uint g = 0u; g < p.kt_groups; ++g) {
        if (g > 0u || hn > 0u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint k0 = g * 64u;
        const uint ac16 = (tid & 3u) * 16u;
        const uint ar0 = tid >> 2u;
        const uint ar1 = ar0 + 32u;
        {
          const uint tk0 = uint(tg_mem.tg_tok[ar0]);
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar0 * 64u + ac16) =
              (tk0 != 0xFFFFu)
                  ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk0) * p.padded_k + k0 + ac16)
                  : uint4(0u);
        }
        {
          const uint tk1 = uint(tg_mem.tg_tok[ar1]);
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar1 * 64u + ac16) =
              (tk1 != 0xFFFFu)
                  ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk1) * p.padded_k + k0 + ac16)
                  : uint4(0u);
        }
        if (tid < 64u) {
          const uint tk = uint(tg_mem.tg_tok[tid]);
          tg_mem.kloop.Sa_s[tid] =
              (tk != 0xFFFFu) ? sa[ulong(g) * p.mp + tk] : 0.0f;
        }
        mivt_wxa8_decode_w_gate_up_to_tg_v2<kWG, kKs, kWW>(
            tq_words_w1, tq_words_w3, p.expert_stride_u32, p.n >> 4u, p.kt_groups,
            tg_mem.tg_meta[0], tg.x, hn, g, tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack,
            sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
            tg_mem.kloop.As_i8, dextents<int32_t, 2>(64, 64));
        tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
            tg_mem.kloop.Ws_i8, dextents<int32_t, 2>(64, 64));
        const uint qid = lane >> 2u;
        const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
        const uint m_off_l = (sg >> 1u) * 32u;
        const uint sg_n_l = sg & 1u;
        // mm = 0
        {
          auto a0 = tA.slice(0, int(m_off_l));
          auto b0 = tB.slice(0, int(sg_n_l * 32u));
          auto ci = op_i8.template get_destination_cooperative_tensor<
              remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            ci[i] = 0;
          }
          op_i8.run(a0, b0, ci);
          {
            auto a1 = tA.slice(32, int(m_off_l));
            auto b1 = tB.slice(32, int(sg_n_l * 32u));
            op_i8.run(a1, b1, ci);
          }
          const uint r0 = m_off_l + fm;
          const float sa0 = tg_mem.kloop.Sa_s[r0 + 0u];
          const float sa1 = tg_mem.kloop.Sa_s[r0 + 8u];
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            acc0[0u + c]  = fma(sa0, float(ci[0u + c]),  acc0[0u + c]);
            acc0[4u + c]  = fma(sa1, float(ci[4u + c]),  acc0[4u + c]);
            acc0[8u + c]  = fma(sa0, float(ci[8u + c]),  acc0[8u + c]);
            acc0[12u + c] = fma(sa1, float(ci[12u + c]), acc0[12u + c]);
          }
        }
        // mm = 1
        {
          auto a0 = tA.slice(0, int(m_off_l + 16u));
          auto b0 = tB.slice(0, int(sg_n_l * 32u));
          auto ci = op_i8.template get_destination_cooperative_tensor<
              remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            ci[i] = 0;
          }
          op_i8.run(a0, b0, ci);
          {
            auto a1 = tA.slice(32, int(m_off_l + 16u));
            auto b1 = tB.slice(32, int(sg_n_l * 32u));
            op_i8.run(a1, b1, ci);
          }
          const uint r0 = m_off_l + 16u + fm;
          const float sa0 = tg_mem.kloop.Sa_s[r0 + 0u];
          const float sa1 = tg_mem.kloop.Sa_s[r0 + 8u];
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            acc1[0u + c]  = fma(sa0, float(ci[0u + c]),  acc1[0u + c]);
            acc1[4u + c]  = fma(sa1, float(ci[4u + c]),  acc1[4u + c]);
            acc1[8u + c]  = fma(sa0, float(ci[8u + c]),  acc1[8u + c]);
            acc1[12u + c] = fma(sa1, float(ci[12u + c]), acc1[12u + c]);
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 64u) {
        const uint tk = uint(tg_mem.tg_tok[tid]);
        tg_mem.epi_swi.Xsum[tid] =
            (tk != 0xFFFFu) ? xsum_buf[tk] : 0.0f;
      }
      const uint valid_r = tg_mem.tg_meta[2];
      #pragma clang loop unroll(disable)
      for (uint m_half = 0u; m_half < 2u; ++m_half) {
        if (m_half * 32u >= valid_r) {
          continue;
        }
        const uint rows_h = min(32u, valid_r - m_half * 32u);
        #pragma clang loop unroll(disable)
        for (uint mm = 0u; mm < 2u; ++mm) {
          const uint mm_rows = (rows_h > mm * 16u) ? min(16u, rows_h - mm * 16u) : 0u;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if ((sg >> 1u) == m_half && mm_rows > 0u) {
            const uint qid_e = lane >> 2u;
            const uint fm_e = ((qid_e & 4u) | ((lane >> 1u) & 3u));
            const uint fn_e = ((qid_e & 2u) | (lane & 1u)) * 4u;
            threadgroup float *my_w = tg_mem.epi_swi.Work + (sg & 1u) * 512u;
            if (mm == 0u) {
              #pragma clang loop unroll(full)
              for (uint h = 0u; h < 2u; ++h) {
                const uint rm16 = fm_e + h * 8u;
                if (rm16 < mm_rows) {
                  const uint e = h * 4u;
                  #pragma clang loop unroll(full)
                  for (uint j = 0u; j < 4u; ++j) {
                    my_w[rm16 * 16u + fn_e + j] = acc0[e + j];
                    my_w[256u + rm16 * 16u + fn_e + j] = acc0[8u + e + j];
                  }
                }
              }
            } else {
              #pragma clang loop unroll(full)
              for (uint h = 0u; h < 2u; ++h) {
                const uint rm16 = fm_e + h * 8u;
                if (rm16 < mm_rows) {
                  const uint e = h * 4u;
                  #pragma clang loop unroll(full)
                  for (uint j = 0u; j < 4u; ++j) {
                    my_w[rm16 * 16u + fn_e + j] = acc1[e + j];
                    my_w[256u + rm16 * 16u + fn_e + j] = acc1[8u + e + j];
                  }
                }
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const uint exp_e = tg_mem.tg_meta[0];
          const uint rb_e = tg_mem.tg_meta[1];
          const uint tg_n0_e = tg_mem.tg_meta[3];
          const ulong rs_base = ulong(exp_e) * ulong(p.n);
          const ulong os_off = ulong(exp_e) * ulong(p.osign_stride_bytes);
          const uint team = tid >> 4u;
          const uint lane16 = tid & 15u;
          for (uint item = team; item < mm_rows * 2u; item += 8u) {
            const uint rm16 = item >> 1u;
            const uint sn = item & 1u;
            const uint r_global = m_half * 32u + mm * 16u + rm16;
            const uint out_r = tg_n0_e + hn * 32u + sn * 16u + lane16;
            const float xsum = tg_mem.epi_swi.Xsum[r_global];
            const threadgroup float *w_slice = tg_mem.epi_swi.Work + sn * 512u;
            float gv = float(tq_rscale_w1[rs_base + out_r]) * kUnit *
                       fma(kMivtSyAvDeltaC, xsum, w_slice[rm16 * 16u + lane16]);
            gv = mivt_fwht16_lane16(gv, lane16);
            gv *= mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);
            float uv = float(tq_rscale_w3[rs_base + out_r]) * kUnit *
                       fma(kMivtSyAvDeltaC, xsum, w_slice[256u + rm16 * 16u + lane16]);
            uv = mivt_fwht16_lane16(uv, lane16);
            uv *= mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);
            const bfloat swi_b =
                bfloat(mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit));
            if (hn == 0u) {
              *reinterpret_cast<device bfloat *>(
                  mid_qa + ulong(rb_e + r_global) * ulong(p.n) +
                  ulong(tg_n0_e) + ulong((sn * 16u + lane16) * 2u)) = swi_b;
            } else {
              tg_mem.epi_swi.Hn1[r_global * 32u + sn * 16u + lane16] = swi_b;
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    mivt_wxa8_finalize_mode_b<64u>(
        tg_mem.epi_a8.Hn0, tg_mem.epi_a8.Hn1, mid_qa, mid_sa, mid_ra,
        tq_isign_w2, tg_mem.tg_meta[1], tg_mem.tg_meta[2], tg_mem.tg_meta[3],
        p.n, p.mid_mp, tg_mem.tg_meta[0], p.w2_isign_stride_bytes, tid, lane, sg);
    return;
  }

  // Zero-stack-alloca portable Apple9 fallback (4 rows/pass via float4 + direct simd_shuffle Mode B)
  const uint expert = tg_mem.tg_meta[0];
  const uint rb = tg_mem.tg_meta[1];
  const uint valid_rows = tg_mem.tg_meta[2];
  const uint tg_n0 = tg_mem.tg_meta[3];
  const uint nt = p.n / 16u;
  const uint a_col16 = (tid & 3u) * 16u;
  const uint a_r0 = tid >> 2u;
  const uint a_r1 = a_r0 + 32u;
  const uint sn_a9 = lane >> 4u;
  const uint lane16_a9 = lane & 15u;
  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);
  const ulong w2_is_off =
      (p.w2_isign_stride_bytes == 0u)
          ? 0ul
          : ulong(expert) * ulong(p.w2_isign_stride_bytes);
  const uint p2 = lane16_a9 * 2u;

  for (uint hn = 0u; hn < 2u; ++hn) {
    const uint out_r = tg_n0 + hn * 32u + lane;
    for (uint r4 = 0u; r4 < 4u; ++r4) {
      float4 g_acc = float4(0.0f);
      float4 u_acc = float4(0.0f);

      for (uint g = 0u; g < p.kt_groups; ++g) {
        if (g > 0u || r4 > 0u || hn > 0u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint k0 = g * 64u;
        {
          const uint tk0 = (a_r0 < valid_rows) ? tile_assign[rb + a_r0] : 0xFFFFFFFFu;
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r0 * 64u + a_col16) =
              (tk0 != 0xFFFFFFFFu)
                  ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk0) * p.padded_k + k0 + a_col16)
                  : uint4(0u);
        }
        {
          const uint tk1 = (a_r1 < valid_rows) ? tile_assign[rb + a_r1] : 0xFFFFFFFFu;
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r1 * 64u + a_col16) =
              (tk1 != 0xFFFFFFFFu)
                  ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk1) * p.padded_k + k0 + a_col16)
                  : uint4(0u);
        }
        if (tid < 64u) {
          const uint tk = (tid < valid_rows) ? tile_assign[rb + tid] : 0xFFFFFFFFu;
          tg_mem.kloop.Sa_s[tid] =
              (tk != 0xFFFFFFFFu) ? sa[ulong(g) * p.mp + tk] : 0.0f;
        }
        mivt_wxa8_decode_w_gate_up_to_tg_v2<kWG, kKs, kWW>(
            tq_words_w1, tq_words_w3, p.expert_stride_u32, nt, p.kt_groups,
            expert, col_tile, hn, g, tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack,
            sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup int8_t *wg_ptr =
            tg_mem.kloop.Ws_i8 + (sn_a9 * 32u + lane16_a9) * 64u;
        const threadgroup int8_t *wu_ptr =
            tg_mem.kloop.Ws_i8 + (sn_a9 * 32u + 16u + lane16_a9) * 64u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
          const uint r_row = sg * 16u + r4 * 4u + k;
          if (r_row < valid_rows) {
            int ig = 0;
            int iu = 0;
            const threadgroup int8_t *ar = tg_mem.kloop.As_i8 + r_row * 64u;
            for (uint kk = 0u; kk < 64u; ++kk) {
              const int av = int(ar[kk]);
              ig += av * int(wg_ptr[kk]);
              iu += av * int(wu_ptr[kk]);
            }
            const float sa_r = tg_mem.kloop.Sa_s[r_row];
            g_acc[k] += sa_r * float(ig);
            u_acc[k] += sa_r * float(iu);
          }
        }
      }

      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        const uint r_row = sg * 16u + r4 * 4u + k;
        if (r_row < valid_rows) {
          const uint tok = tile_assign[rb + r_row];
          const float xsum = xsum_buf[tok];
          float gv = float(tq_rscale_w1[rs_base + out_r]) * kUnit *
                     fma(kMivtSyAvDeltaC, xsum, g_acc[k]);
          float uv = float(tq_rscale_w3[rs_base + out_r]) * kUnit *
                     fma(kMivtSyAvDeltaC, xsum, u_acc[k]);
          gv = mivt_fwht16_lane16(gv, lane16_a9);
          uv = mivt_fwht16_lane16(uv, lane16_a9);
          gv *= mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);
          uv *= mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);
          const bfloat swi_b =
              bfloat(mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit));
          const ulong row_q = ulong(rb + r_row) * ulong(p.n) + ulong(tg_n0);
          if (hn == 0u) {
            *reinterpret_cast<device bfloat *>(mid_qa + row_q + ulong(lane * 2u)) =
                swi_b;
          } else {
            const float h0 = float(
                *reinterpret_cast<const device bfloat *>(mid_qa + row_q + ulong(lane * 2u)));
            const float h1 = float(swi_b);
            const float a0 = simd_shuffle(h0, p2);
            const float a1 = simd_shuffle(h0, p2 + 1u);
            const float b0 = simd_shuffle(h1, p2);
            const float b1 = simd_shuffle(h1, p2 + 1u);
            float v0 = (lane < 16u) ? a0 : b0;
            float v1 = (lane < 16u) ? a1 : b1;
            const uint c0 = lane * 2u;
            v0 *= mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, tg_n0 + c0 + 0u);
            v1 *= mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, tg_n0 + c0 + 1u);
            omlx_m5_fwht64_sg32(v0, v1, lane);
            const ulong s_off = ulong(col_tile) * ulong(p.mid_mp) + ulong(rb + r_row);
            omlx_m5_quantize_pair_g64_f32(
                v0, v1, lane, mid_qa + row_q, mid_sa + s_off, mid_ra + s_off);
          }
        }
      }
    }
  }
}

// ============================================================================
// 7b. Hot BM=64 Down Scatter v2 (10,128 B SRAM, coalesced Wpack + ushort tg_tok)
// ============================================================================
template <uint FMT_ID>
inline void mivt_wxa8_down_bm64_v2_impl(
    const device int8_t *mid_qa,
    const device float *mid_sa,
    const device float *mid_ra,
    const device float *route_weights,
    const device uint *tq_words_w2,
    const device half *tq_rscale_w2,
    const device uchar *tq_osign_w2,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    device float *expert_output,
    constant MivtWxA8GemmParams &p,
    threadgroup MivtWxA8TgStorageV2 &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  const uint m_tile = tg.y;
  const uint col_tile = tg.x;
  if (m_tile >= p.total_tiles || col_tile >= p.n_tiles_n) {
    return;
  }
  const uint valid_rows = min(tile_valid_rows[m_tile], 64u);
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;
  const uint tg_n0 = col_tile * 64u;
  const uint nt = p.n / 16u;

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const uint m_off = sg_m * 32u;
  const uint a_col16 = (tid & 3u) * 16u;
  const uint a_r0 = tid >> 2u;
  const uint a_r1 = a_r0 + 32u;

  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);

  if (mivt_wxa8_has_apple10_i8_layout()) {
    float acc_f32[2][16];
    #pragma clang loop unroll(full)
    for (ushort m = 0u; m < 2u; ++m) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 16u; ++i) {
        acc_f32[m][i] = 0.0f;
      }
    }
    constexpr auto desc_i8 = matmul2d_descriptor(
        16, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_i8, execution_simdgroup> op_i8;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        tg_mem.kloop.As_i8, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        tg_mem.kloop.Ws_i8, dextents<int32_t, 2>(64, 64));

    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

    for (uint g = 0u; g < p.kt_groups; ++g) {
      if (g > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const uint k0 = g * 64u;
      const uint4 qa0 =
          (a_r0 < valid_rows)
              ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r0) * p.padded_k + k0 + a_col16)
              : uint4(0u);
      const uint4 qa1 =
          (a_r1 < valid_rows)
              ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r1) * p.padded_k + k0 + a_col16)
              : uint4(0u);
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r0 * 64u + a_col16) = qa0;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r1 * 64u + a_col16) = qa1;
      if (tid < 64u) {
        tg_mem.kloop.Sa_s[tid] =
            (tid < valid_rows) ? mid_sa[ulong(g) * p.mp + rb + tid] : 0.0f;
      }
      mivt_wxa8_decode_w_down_to_tg_v2<kWG, kKs, kWW>(
          tq_words_w2, p.expert_stride_u32, nt, p.kt_groups, expert, col_tile, g,
          tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack, sg, lane);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto b0 = tB.slice(0, int(sg_n * 32u));
      auto b1 = tB.slice(32, int(sg_n * 32u));
      #pragma clang loop unroll(full)
      for (uint mm = 0u; mm < 2u; ++mm) {
        auto a0 = tA.slice(0, int(m_off + mm * 16u));
        auto a1 = tA.slice(32, int(m_off + mm * 16u));
        auto ci = op_i8.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          ci[i] = 0;
        }
        op_i8.run(a0, b0, ci);
        op_i8.run(a1, b1, ci);

        const uint r0 = m_off + mm * 16u + fm;
        const float sa0 = tg_mem.kloop.Sa_s[r0 + 0u];
        const float sa1 = tg_mem.kloop.Sa_s[r0 + 8u];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          acc_f32[mm][0u + c]  = fma(sa0, float(ci[0u + c]),  acc_f32[mm][0u + c]);
          acc_f32[mm][4u + c]  = fma(sa1, float(ci[4u + c]),  acc_f32[mm][4u + c]);
          acc_f32[mm][8u + c]  = fma(sa0, float(ci[8u + c]),  acc_f32[mm][8u + c]);
          acc_f32[mm][12u + c] = fma(sa1, float(ci[12u + c]), acc_f32[mm][12u + c]);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < valid_rows) {
      float xs = 0.0f;
      for (uint g = 0u; g < p.kt_groups; ++g) {
        const ulong s_off = ulong(g) * ulong(p.mp) + ulong(rb + tid);
        xs += mid_sa[s_off] * mid_ra[s_off];
      }
      tg_mem.epi_down.Xsum[tid] = xs;
    }

    // 4 SGs process 16 rows at a time across u={0,1} (cols 0..15 and 16..31)
    for (uint m_half = 0u; m_half < 2u; ++m_half) {
      if (m_half * 32u >= valid_rows) {
        continue;
      }
      const uint rows_h = min(32u, valid_rows - m_half * 32u);
      for (uint mm = 0u; mm < 2u; ++mm) {
        const uint mm_rows = (rows_h > mm * 16u) ? min(16u, rows_h - mm * 16u) : 0u;
        if (mm_rows == 0u) {
          continue;
        }
        for (uint u = 0u; u < 2u; ++u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg_m == m_half) {
            threadgroup float *my_out = tg_mem.epi_down.Out + (sg_n * 2u + u) * 256u;
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 2u; ++h) {
              const uint rm16 = fm + h * 8u;
              if (rm16 < mm_rows) {
                const uint base_c = u * 8u + h * 4u;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                  my_out[rm16 * 16u + fn + c] = acc_f32[mm][base_c + c];
                }
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const uint team = tid >> 4u;
          const uint lane16 = tid & 15u;
          for (uint item = team; item < mm_rows * 2u; item += 8u) {
            const uint rm16 = item >> 1u;
            const uint sn = item & 1u;
            const uint tn_l = sn * 2u + u;
            const uint r_global = m_half * 32u + mm * 16u + rm16;
            const uint out_r = tg_n0 + tn_l * 16u + lane16;
            const uint slice_idx = tn_l;
            const float xsum = tg_mem.epi_down.Xsum[r_global];
            float z = float(tq_rscale_w2[rs_base + out_r]) * kUnit *
                      fma(kMivtSyAvDeltaC, xsum,
                          tg_mem.epi_down.Out[slice_idx * 256u + rm16 * 16u + lane16]);
            z = mivt_fwht16_lane16(z, lane16);
            z *= mivt_read_bitmask_sign(tq_osign_w2, os_off, out_r);
            if (p.has_route_weights != 0u) {
              z *= route_weights[rb + r_global];
            }
            expert_output[ulong(rb + r_global) * ulong(p.n) + ulong(out_r)] = z;
          }
        }
      }
    }
  } else {
    float acc_f32[32];
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 32u; ++i) {
      acc_f32[i] = 0.0f;
    }
    // Portable fallback for non-Apple10 bringup testing
    for (uint g = 0u; g < p.kt_groups; ++g) {
      if (g > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const uint k0 = g * 64u;
      const uint4 qa0 =
          (a_r0 < valid_rows)
              ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r0) * p.padded_k + k0 + a_col16)
              : uint4(0u);
      const uint4 qa1 =
          (a_r1 < valid_rows)
              ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r1) * p.padded_k + k0 + a_col16)
              : uint4(0u);
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r0 * 64u + a_col16) = qa0;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r1 * 64u + a_col16) = qa1;
      if (tid < 64u) {
        tg_mem.kloop.Sa_s[tid] =
            (tid < valid_rows) ? mid_sa[ulong(g) * p.mp + rb + tid] : 0.0f;
      }
      mivt_wxa8_decode_w_down_to_tg_v2<kWG, kKs, kWW>(
          tq_words_w2, p.expert_stride_u32, nt, p.kt_groups, expert, col_tile, g,
          tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack, sg, lane);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint c16 = lane & 15u;
      const uint row_half = lane >> 4u;
      const threadgroup int8_t *w_ptr =
          tg_mem.kloop.Ws_i8 + (sg_n * 32u + row_half * 16u + c16) * 64u;
      for (uint ri = 0u; ri < 32u; ++ri) {
        const uint r_row = m_off + ri;
        if (r_row < valid_rows) {
          int acc_i = 0;
          const threadgroup int8_t *ar = tg_mem.kloop.As_i8 + r_row * 64u;
          for (uint kk = 0u; kk < 64u; ++kk) {
            acc_i += int(ar[kk]) * int(w_ptr[kk]);
          }
          acc_f32[ri] += tg_mem.kloop.Sa_s[r_row] * float(acc_i);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < valid_rows) {
      float xs = 0.0f;
      for (uint g = 0u; g < p.kt_groups; ++g) {
        const ulong s_off = ulong(g) * ulong(p.mp) + ulong(rb + tid);
        xs += mid_sa[s_off] * mid_ra[s_off];
      }
      tg_mem.epi_down.Xsum[tid] = xs;
    }
    for (uint m_half = 0u; m_half < 2u; ++m_half) {
      if (m_half * 32u >= valid_rows) {
        continue;
      }
      const uint rows_h = min(32u, valid_rows - m_half * 32u);
      for (uint mm = 0u; mm < 2u; ++mm) {
        const uint mm_rows = (rows_h > mm * 16u) ? min(16u, rows_h - mm * 16u) : 0u;
        if (mm_rows == 0u) {
          continue;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_m == m_half) {
          const uint c16 = lane & 15u;
          const uint row_half = lane >> 4u;
          threadgroup float *my_out = tg_mem.epi_down.Out + (sg_n * 2u + row_half) * 256u;
          for (uint rm16 = 0u; rm16 < mm_rows; ++rm16) {
            my_out[rm16 * 16u + c16] = acc_f32[mm * 16u + rm16];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint team = tid >> 4u;
        const uint lane16 = tid & 15u;
        for (uint item = team; item < mm_rows * 4u; item += 8u) {
          const uint rm16 = item >> 2u;
          const uint tn_l = item & 3u;
          const uint r_global = m_half * 32u + mm * 16u + rm16;
          const uint out_r = tg_n0 + tn_l * 16u + lane16;
          const float xsum = tg_mem.epi_down.Xsum[r_global];
          float z = float(tq_rscale_w2[rs_base + out_r]) * kUnit *
                    fma(kMivtSyAvDeltaC, xsum,
                        tg_mem.epi_down.Out[tn_l * 256u + rm16 * 16u + lane16]);
          z = mivt_fwht16_lane16(z, lane16);
          z *= mivt_read_bitmask_sign(tq_osign_w2, os_off, out_r);
          if (p.has_route_weights != 0u) {
            z *= route_weights[rb + r_global];
          }
          expert_output[ulong(rb + r_global) * ulong(p.n) + ulong(out_r)] = z;
        }
      }
    }
  }
}

// ============================================================================
// 7c. Tail BM=16 v2 (6,720 B SRAM, coalesced Wpack + bit-exact BM64 FP32 order)
// Avoids 64-row padding waste on cold-tail experts (count <= 16).
// ============================================================================
template <uint FMT_ID>
inline void mivt_wxa8_gate_up_bm16_v2_impl(
    const device int8_t *qa,
    const device float *sa,
    const device float *xsum_buf,
    const device uint *tq_words_w1,
    const device half *tq_rscale_w1,
    const device uchar *tq_osign_w1,
    const device uint *tq_words_w3,
    const device half *tq_rscale_w3,
    const device uchar *tq_osign_w3,
    const device uchar *tq_isign_w2,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    const device uint *tile_assign,
    device int8_t *mid_qa,
    device float *mid_sa,
    device float *mid_ra,
    constant MivtWxA8GemmParams &p,
    threadgroup MivtWxA8Bm16TgStorageV2 &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  const uint m_tile = tg.y;
  const uint col_tile = tg.x;
  if (m_tile >= p.total_tiles || col_tile >= p.n_tiles_n) {
    return;
  }
  const uint valid_rows = min(tile_valid_rows[m_tile], 16u);
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;
  const uint tg_n0 = col_tile * 64u;
  const uint nt = p.n / 16u;
  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);

  const uint a_r = tid >> 2u;
  const uint a_col16 = (tid & 3u) * 16u;
  const uint tok_tid = (tid < valid_rows) ? tile_assign[rb + tid] : 0xFFFFFFFFu;
  const uint tok_ar = (a_r < valid_rows) ? tile_assign[rb + a_r] : 0xFFFFFFFFu;

  const bool is_a10 = mivt_wxa8_has_apple10_i8_layout();
  const device uint *w_ptr = ((sg & 1u) != 0u) ? tq_words_w3 : tq_words_w1;

  #pragma clang loop unroll(full)
  for (uint hn = 0u; hn < 2u; ++hn) {
    if (is_a10) {
      float acc16[16];
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 16u; ++i) {
        acc16[i] = 0.0f;
      }
      constexpr auto desc16 = matmul2d_descriptor(
          16, 32, 32, false, true, false,
          matmul2d_descriptor::mode::multiply_accumulate);
      matmul2d<desc16, execution_simdgroup> op16;
      tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
          tg_mem.kloop.As_i8, dextents<int32_t, 2>(64, 16));
      tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
          tg_mem.kloop.Ws_i8, dextents<int32_t, 2>(64, 64));

      const uint qid = lane >> 2u;
      const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));

      for (uint g = 0u; g < p.kt_groups; ++g) {
        if (g > 0u || hn > 0u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint k0 = g * 64u;
        if (a_r < 16u) {
          const uint4 qa0 =
              (tok_ar != 0xFFFFFFFFu)
                  ? *reinterpret_cast<const device uint4 *>(qa + ulong(tok_ar) * p.padded_k + k0 + a_col16)
                  : uint4(0u);
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r * 64u + a_col16) = qa0;
        }
        if (tid < 16u) {
          tg_mem.kloop.Sa_s[tid] =
              (tok_tid != 0xFFFFFFFFu) ? sa[ulong(g) * p.mp + tok_tid] : 0.0f;
        }
        mivt_wxa8_decode_w_gate_up_ptr_to_tg_v2<kWG, kKs, kWW>(
            w_ptr, p.expert_stride_u32, nt, p.kt_groups,
            expert, col_tile, hn, g, tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack,
            sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 2u) {
          auto a0 = tA.slice(0, 0);
          auto b0 = tB.slice(0, int(sg * 32u));
          auto ci = op16.template get_destination_cooperative_tensor<
              remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
          #pragma clang loop unroll(full)
          for (ushort i = 0u; i < 16u; ++i) {
            ci[i] = 0;
          }
          op16.run(a0, b0, ci);
          {
            auto a1 = tA.slice(32, 0);
            auto b1 = tB.slice(32, int(sg * 32u));
            op16.run(a1, b1, ci);
          }

          const float sa0 = tg_mem.kloop.Sa_s[fm + 0u];
          const float sa1 = tg_mem.kloop.Sa_s[fm + 8u];
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            acc16[0u + c]  = fma(sa0, float(ci[0u + c]),  acc16[0u + c]);
            acc16[4u + c]  = fma(sa1, float(ci[4u + c]),  acc16[4u + c]);
            acc16[8u + c]  = fma(sa0, float(ci[8u + c]),  acc16[8u + c]);
            acc16[12u + c] = fma(sa1, float(ci[12u + c]), acc16[12u + c]);
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 16u) {
        tg_mem.epi.Xsum[tid] =
            (tok_tid != 0xFFFFFFFFu) ? xsum_buf[tok_tid] : 0.0f;
      }
      const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
      if (sg < 2u) {
        threadgroup float *my_w = tg_mem.epi.Work + sg * 512u;
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
          const uint rm = fm + h * 8u;
          if (rm < valid_rows) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
              my_w[rm * 16u + fn + j] = acc16[h * 4u + j];
              my_w[256u + rm * 16u + fn + j] = acc16[8u + h * 4u + j];
            }
          }
        }
      }
    } else {
      float acc_g[16];
      float acc_u[16];
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 16u; ++i) {
        acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
      }
      // Portable fallback with uniform TG barriers for non-Apple10 bringup testing
      for (uint g = 0u; g < p.kt_groups; ++g) {
        if (g > 0u || hn > 0u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint k0 = g * 64u;
        if (a_r < 16u) {
          const uint4 qa0 =
              (tok_ar != 0xFFFFFFFFu)
                  ? *reinterpret_cast<const device uint4 *>(qa + ulong(tok_ar) * p.padded_k + k0 + a_col16)
                  : uint4(0u);
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r * 64u + a_col16) = qa0;
        }
        if (tid < 16u) {
          tg_mem.kloop.Sa_s[tid] =
              (tok_tid != 0xFFFFFFFFu) ? sa[ulong(g) * p.mp + tok_tid] : 0.0f;
        }
        mivt_wxa8_decode_w_gate_up_ptr_to_tg_v2<kWG, kKs, kWW>(
            w_ptr, p.expert_stride_u32, nt, p.kt_groups,
            expert, col_tile, hn, g, tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack,
            sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2u && lane < 16u) {
          const uint c16 = lane;
          const threadgroup int8_t *wg_ptr = tg_mem.kloop.Ws_i8 + (sg * 32u + c16) * 64u;
          const threadgroup int8_t *wu_ptr = tg_mem.kloop.Ws_i8 + (sg * 32u + 16u + c16) * 64u;
          for (uint rm = 0u; rm < valid_rows; ++rm) {
            int ig = 0;
            int iu = 0;
            const threadgroup int8_t *ar = tg_mem.kloop.As_i8 + rm * 64u;
            for (uint kk = 0u; kk < 64u; ++kk) {
              const int av = int(ar[kk]);
              ig += av * int(wg_ptr[kk]);
              iu += av * int(wu_ptr[kk]);
            }
            const float sa_r = tg_mem.kloop.Sa_s[rm];
            acc_g[rm] += sa_r * float(ig);
            acc_u[rm] += sa_r * float(iu);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 16u) {
        tg_mem.epi.Xsum[tid] =
            (tok_tid != 0xFFFFFFFFu) ? xsum_buf[tok_tid] : 0.0f;
      }
      if (sg < 2u && lane < 16u) {
        threadgroup float *my_w = tg_mem.epi.Work + sg * 512u;
        for (uint rm = 0u; rm < valid_rows; ++rm) {
          my_w[rm * 16u + lane] = acc_g[rm];
          my_w[256u + rm * 16u + lane] = acc_u[rm];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint team = tid >> 4u;
    const uint lane16 = tid & 15u;
    for (uint item = team; item < valid_rows * 2u; item += 8u) {
      const uint r = item >> 1u;
      const uint sn = item & 1u;
      const uint out_r = tg_n0 + hn * 32u + sn * 16u + lane16;
      const float xsum = tg_mem.epi.Xsum[r];
      const threadgroup float *w_slice = tg_mem.epi.Work + sn * 512u;
      float gv = float(tq_rscale_w1[rs_base + out_r]) * kUnit *
                 fma(kMivtSyAvDeltaC, xsum, w_slice[r * 16u + lane16]);
      float uv = float(tq_rscale_w3[rs_base + out_r]) * kUnit *
                 fma(kMivtSyAvDeltaC, xsum, w_slice[256u + r * 16u + lane16]);
      gv = mivt_fwht16_lane16(gv, lane16);
      uv = mivt_fwht16_lane16(uv, lane16);
      gv *= mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);
      uv *= mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);
      const bfloat swi_b =
          bfloat(mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit));
      if (hn == 0u) {
        *reinterpret_cast<device bfloat *>(
            mid_qa + ulong(rb + r) * ulong(p.n) + ulong(tg_n0) +
            ulong((sn * 16u + lane16) * 2u)) = swi_b;
      } else {
        tg_mem.epi.Hn1[r * 32u + sn * 16u + lane16] = swi_b;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  mivt_wxa8_finalize_mode_b<16u>(
      tg_mem.epi.Hn0, tg_mem.epi.Hn1, mid_qa, mid_sa, mid_ra,
      tq_isign_w2, rb, valid_rows, tg_n0, p.n, p.mid_mp, expert,
      p.w2_isign_stride_bytes, tid, lane, sg);
}

template <uint FMT_ID>
inline void mivt_wxa8_down_bm16_v2_impl(
    const device int8_t *mid_qa,
    const device float *mid_sa,
    const device float *mid_ra,
    const device float *route_weights,
    const device uint *tq_words_w2,
    const device half *tq_rscale_w2,
    const device uchar *tq_osign_w2,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    device float *expert_output,
    constant MivtWxA8GemmParams &p,
    threadgroup MivtWxA8Bm16TgStorageV2 &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  const uint m_tile = tg.y;
  const uint col_tile = tg.x;
  if (m_tile >= p.total_tiles || col_tile >= p.n_tiles_n) {
    return;
  }
  const uint valid_rows = min(tile_valid_rows[m_tile], 16u);
  if (valid_rows == 0u) {
    return;
  }
  const uint packed = tile_expert[m_tile];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;
  const uint tg_n0 = col_tile * 64u;
  const uint nt = p.n / 16u;
  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);

  const uint a_r = tid >> 2u;
  const uint a_col16 = (tid & 3u) * 16u;

  float acc[16];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 16u; ++i) {
    acc[i] = 0.0f;
  }

  if (mivt_wxa8_has_apple10_i8_layout()) {
    constexpr auto desc16 = matmul2d_descriptor(
        16, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc16, execution_simdgroup> op16;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        tg_mem.kloop.As_i8, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        tg_mem.kloop.Ws_i8, dextents<int32_t, 2>(64, 64));

    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

    for (uint g = 0u; g < p.kt_groups; ++g) {
      if (g > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const uint k0 = g * 64u;
      if (a_r < 16u) {
        const uint4 qa0 =
            (a_r < valid_rows)
                ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r) * p.padded_k + k0 + a_col16)
                : uint4(0u);
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r * 64u + a_col16) = qa0;
      }
      if (tid < 16u) {
        tg_mem.kloop.Sa_s[tid] =
            (tid < valid_rows) ? mid_sa[ulong(g) * p.mp + rb + tid] : 0.0f;
      }
      mivt_wxa8_decode_w_down_to_tg_v2<kWG, kKs, kWW>(
          tq_words_w2, p.expert_stride_u32, nt, p.kt_groups, expert, col_tile, g,
          tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack, sg, lane);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg < 2u) {
        auto a0 = tA.slice(0, 0);
        auto b0 = tB.slice(0, int(sg * 32u));
        auto ci = op16.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 16u; ++i) {
          ci[i] = 0;
        }
        op16.run(a0, b0, ci);
        {
          auto a1 = tA.slice(32, 0);
          auto b1 = tB.slice(32, int(sg * 32u));
          op16.run(a1, b1, ci);
        }

        const float sa0 = tg_mem.kloop.Sa_s[fm + 0u];
        const float sa1 = tg_mem.kloop.Sa_s[fm + 8u];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          acc[0u + c]  = fma(sa0, float(ci[0u + c]),  acc[0u + c]);
          acc[4u + c]  = fma(sa1, float(ci[4u + c]),  acc[4u + c]);
          acc[8u + c]  = fma(sa0, float(ci[8u + c]),  acc[8u + c]);
          acc[12u + c] = fma(sa1, float(ci[12u + c]), acc[12u + c]);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < valid_rows) {
      float xs = 0.0f;
      for (uint g = 0u; g < p.kt_groups; ++g) {
        const ulong s_off = ulong(g) * ulong(p.mp) + ulong(rb + tid);
        xs += mid_sa[s_off] * mid_ra[s_off];
      }
      tg_mem.epi.Xsum[tid] = xs;
    }
    if (sg < 2u) {
      threadgroup float *my_out0 = tg_mem.epi.Work + (sg * 2u + 0u) * 256u;
      threadgroup float *my_out1 = tg_mem.epi.Work + (sg * 2u + 1u) * 256u;
      #pragma clang loop unroll(full)
      for (uint h = 0u; h < 2u; ++h) {
        const uint rm = fm + h * 8u;
        if (rm < valid_rows) {
          #pragma clang loop unroll(full)
          for (uint c = 0u; c < 4u; ++c) {
            my_out0[rm * 16u + fn + c] = acc[h * 4u + c];
            my_out1[rm * 16u + fn + c] = acc[8u + h * 4u + c];
          }
        }
      }
    }
  } else {
    for (uint g = 0u; g < p.kt_groups; ++g) {
      if (g > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const uint k0 = g * 64u;
      if (a_r < 16u) {
        const uint4 qa0 =
            (a_r < valid_rows)
                ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r) * p.padded_k + k0 + a_col16)
                : uint4(0u);
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r * 64u + a_col16) = qa0;
      }
      if (tid < 16u) {
        tg_mem.kloop.Sa_s[tid] =
            (tid < valid_rows) ? mid_sa[ulong(g) * p.mp + rb + tid] : 0.0f;
      }
      mivt_wxa8_decode_w_down_to_tg_v2<kWG, kKs, kWW>(
          tq_words_w2, p.expert_stride_u32, nt, p.kt_groups, expert, col_tile, g,
          tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack, sg, lane);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < 16u) {
        const threadgroup int8_t *w_ptr =
            tg_mem.kloop.Ws_i8 + (sg * 16u + lane) * 64u;
        for (uint rm = 0u; rm < valid_rows; ++rm) {
          int acc_i = 0;
          const threadgroup int8_t *ar = tg_mem.kloop.As_i8 + rm * 64u;
          for (uint kk = 0u; kk < 64u; ++kk) {
            acc_i += int(ar[kk]) * int(w_ptr[kk]);
          }
          acc[rm] += tg_mem.kloop.Sa_s[rm] * float(acc_i);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < valid_rows) {
      float xs = 0.0f;
      for (uint g = 0u; g < p.kt_groups; ++g) {
        const ulong s_off = ulong(g) * ulong(p.mp) + ulong(rb + tid);
        xs += mid_sa[s_off] * mid_ra[s_off];
      }
      tg_mem.epi.Xsum[tid] = xs;
    }
    if (lane < 16u) {
      threadgroup float *my_out = tg_mem.epi.Work + sg * 256u;
      for (uint rm = 0u; rm < valid_rows; ++rm) {
        my_out[rm * 16u + lane] = acc[rm];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint team = tid >> 4u;
  const uint lane16 = tid & 15u;
  for (uint item = team; item < valid_rows * 4u; item += 8u) {
    const uint r = item >> 2u;
    const uint tn_l = item & 3u;
    const uint out_r = tg_n0 + tn_l * 16u + lane16;
    const float xsum = tg_mem.epi.Xsum[r];
    float z = float(tq_rscale_w2[rs_base + out_r]) * kUnit *
              fma(kMivtSyAvDeltaC, xsum,
                  tg_mem.epi.Work[tn_l * 256u + r * 16u + lane16]);
    z = mivt_fwht16_lane16(z, lane16);
    z *= mivt_read_bitmask_sign(tq_osign_w2, os_off, out_r);
    if (p.has_route_weights != 0u) {
      z *= route_weights[rb + r];
    }
    expert_output[ulong(rb + r) * ulong(p.n) + ulong(out_r)] = z;
  }
}

#define DEFINE_MIVT_WXA8_V2_KERNELS(SFX, FMT_ID)                                  \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_mivt_wxa8_nax_v2_gate_up_swiglu_bm64_##SFX(                 \
      const device int8_t *qa [[buffer(0)]],                                   \
      const device float *sa [[buffer(1)]],                                    \
      const device float *xsum_buf [[buffer(2)]],                              \
      const device uint *tq_words_w1 [[buffer(3)]],                            \
      const device half *tq_rscale_w1 [[buffer(4)]],                           \
      const device uchar *tq_osign_w1 [[buffer(5)]],                           \
      const device uint *tq_words_w3 [[buffer(6)]],                            \
      const device half *tq_rscale_w3 [[buffer(7)]],                           \
      const device uchar *tq_osign_w3 [[buffer(8)]],                           \
      const device uchar *tq_isign_w2 [[buffer(9)]],                           \
      const device uint *tile_expert [[buffer(10)]],                           \
      const device uint *tile_valid_rows [[buffer(11)]],                       \
      const device uint *tile_assign [[buffer(12)]],                           \
      device int8_t *mid_qa [[buffer(13)]],                                    \
      device float *mid_sa [[buffer(14)]],                                     \
      device float *mid_ra [[buffer(15)]],                                     \
      constant MivtWxA8GemmParams &p [[buffer(16)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtWxA8TgStorageV2 tg_mem;                                      \
    mivt_wxa8_gate_up_bm64_v2_impl<FMT_ID>(                                       \
        qa, sa, xsum_buf, tq_words_w1, tq_rscale_w1, tq_osign_w1,              \
        tq_words_w3, tq_rscale_w3, tq_osign_w3, tq_isign_w2, tile_expert,      \
        tile_valid_rows, tile_assign, mid_qa, mid_sa, mid_ra, p, tg_mem,       \
        tid, lane, sg, tg);                                                    \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_mivt_wxa8_nax_v2_down_scatter_bm64_##SFX(                   \
      const device int8_t *mid_qa [[buffer(0)]],                               \
      const device float *mid_sa [[buffer(1)]],                                \
      const device float *mid_ra [[buffer(2)]],                                \
      const device float *route_weights [[buffer(3)]],                         \
      const device uint *tq_words_w2 [[buffer(4)]],                            \
      const device half *tq_rscale_w2 [[buffer(5)]],                           \
      const device uchar *tq_osign_w2 [[buffer(6)]],                           \
      const device uint *tile_expert [[buffer(7)]],                            \
      const device uint *tile_valid_rows [[buffer(8)]],                        \
      device float *expert_output [[buffer(9)]],                               \
      constant MivtWxA8GemmParams &p [[buffer(10)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtWxA8TgStorageV2 tg_mem;                                      \
    mivt_wxa8_down_bm64_v2_impl<FMT_ID>(                                          \
        mid_qa, mid_sa, mid_ra, route_weights, tq_words_w2, tq_rscale_w2,      \
        tq_osign_w2, tile_expert, tile_valid_rows, expert_output, p, tg_mem,   \
        tid, lane, sg, tg);                                                    \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_mivt_wxa8_nax_v2_gate_up_swiglu_bm16_##SFX(                 \
      const device int8_t *qa [[buffer(0)]],                                   \
      const device float *sa [[buffer(1)]],                                    \
      const device float *xsum_buf [[buffer(2)]],                              \
      const device uint *tq_words_w1 [[buffer(3)]],                            \
      const device half *tq_rscale_w1 [[buffer(4)]],                           \
      const device uchar *tq_osign_w1 [[buffer(5)]],                           \
      const device uint *tq_words_w3 [[buffer(6)]],                            \
      const device half *tq_rscale_w3 [[buffer(7)]],                           \
      const device uchar *tq_osign_w3 [[buffer(8)]],                           \
      const device uchar *tq_isign_w2 [[buffer(9)]],                           \
      const device uint *tile_expert [[buffer(10)]],                           \
      const device uint *tile_valid_rows [[buffer(11)]],                       \
      const device uint *tile_assign [[buffer(12)]],                           \
      device int8_t *mid_qa [[buffer(13)]],                                    \
      device float *mid_sa [[buffer(14)]],                                     \
      device float *mid_ra [[buffer(15)]],                                     \
      constant MivtWxA8GemmParams &p [[buffer(16)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtWxA8Bm16TgStorageV2 tg_mem;                                  \
    mivt_wxa8_gate_up_bm16_v2_impl<FMT_ID>(                                       \
        qa, sa, xsum_buf, tq_words_w1, tq_rscale_w1, tq_osign_w1,              \
        tq_words_w3, tq_rscale_w3, tq_osign_w3, tq_isign_w2, tile_expert,      \
        tile_valid_rows, tile_assign, mid_qa, mid_sa, mid_ra, p, tg_mem,       \
        tid, lane, sg, tg);                                                    \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_mivt_wxa8_nax_v2_down_scatter_bm16_##SFX(                   \
      const device int8_t *mid_qa [[buffer(0)]],                               \
      const device float *mid_sa [[buffer(1)]],                                \
      const device float *mid_ra [[buffer(2)]],                                \
      const device float *route_weights [[buffer(3)]],                         \
      const device uint *tq_words_w2 [[buffer(4)]],                            \
      const device half *tq_rscale_w2 [[buffer(5)]],                           \
      const device uchar *tq_osign_w2 [[buffer(6)]],                           \
      const device uint *tile_expert [[buffer(7)]],                            \
      const device uint *tile_valid_rows [[buffer(8)]],                        \
      device float *expert_output [[buffer(9)]],                               \
      constant MivtWxA8GemmParams &p [[buffer(10)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtWxA8Bm16TgStorageV2 tg_mem;                                  \
    mivt_wxa8_down_bm16_v2_impl<FMT_ID>(                                          \
        mid_qa, mid_sa, mid_ra, route_weights, tq_words_w2, tq_rscale_w2,      \
        tq_osign_w2, tile_expert, tile_valid_rows, expert_output, p, tg_mem,   \
        tid, lane, sg, tg);                                                    \
  }

DEFINE_MIVT_WXA8_V2_KERNELS(t2, 0u)
DEFINE_MIVT_WXA8_V2_KERNELS(t2p5, 1u)
DEFINE_MIVT_WXA8_V2_KERNELS(t3, 2u)

// ============================================================================
// 8. Stage S6-E-1 WxA8 v3 (2-tier: BM64_pf 128t + BM32 64t, 0 B spill, 0-ULP)
//    - 2x matmul2d(32,32,32) (op_m + op_a, zero ci init)
//    - Coalesced uint4 Wpack software-pipelined DRAM prefetch (BM64)
//    - In-register 16-pt FWHT + zero-DRAM-bounce Mode B / float4 DN epilogue
//    - BM32 64t (2 SGs, 0 K-split) eliminates partial-tile waste on rem <= 32
// ============================================================================

inline float4 mivt_wxa8_v3_fwht16_frag4(float4 v, uint lane) {
  const float a0 = v.x + v.y;
  const float a1 = v.x - v.y;
  const float a2 = v.z + v.w;
  const float a3 = v.z - v.w;
  v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
  {
    const float4 p = simd_shuffle_xor(v, ushort(1));
    v = ((lane & 1u) == 0u) ? (v + p) : (p - v);
  }
  {
    const float4 p = simd_shuffle_xor(v, ushort(8));
    v = ((lane & 8u) == 0u) ? (v + p) : (p - v);
  }
  return v * 0.25f;
}

inline float4 mivt_wxa8_v3_apply_osign4(
    float4 v, const device uchar *bits, ulong row_byte_off, uint idx4) {
  const uchar b = bits[row_byte_off + ulong(idx4 >> 3u)];
  const uint m = (uint(b) >> (idx4 & 4u)) & 0xFu;
  v.x = ((m & 1u) != 0u) ? -v.x : v.x;
  v.y = ((m & 2u) != 0u) ? -v.y : v.y;
  v.z = ((m & 4u) != 0u) ? -v.z : v.z;
  v.w = ((m & 8u) != 0u) ? -v.w : v.w;
  return v;
}

inline bfloat4 mivt_wxa8_v3_swiglu4(float4 g, float4 u, float limit) {
  return bfloat4(
      bfloat(mivt_dsv41_clamped_swiglu(g.x, u.x, limit)),
      bfloat(mivt_dsv41_clamped_swiglu(g.y, u.y, limit)),
      bfloat(mivt_dsv41_clamped_swiglu(g.z, u.z, limit)),
      bfloat(mivt_dsv41_clamped_swiglu(g.w, u.w, limit)));
}

template <uint WGroups>
inline void mivt_wxa8_v3_load_w_u4(
    const device uint *w_ptr, ulong base_g, threadgroup uint *wpack_sg, uint lane) {
  if (lane < WGroups * 4u) {
    *reinterpret_cast<threadgroup uint4 *>(wpack_sg + lane * 4u) =
        *reinterpret_cast<const device uint4 *>(w_ptr + base_g + ulong(lane * 4u));
  }
}

template <uint WGroups, uint KS, uint WWords>
inline void mivt_wxa8_v3_unpack_wpack(
    threadgroup int8_t *Ws_i8, threadgroup uint *wpack_sg, uint w_sg, uint lane) {
  const uint rl = lane >> 1u;
  const uint half_k = lane & 1u;
  const uint w_row = w_sg * 16u + rl;
  #pragma clang loop unroll(full)
  for (uint s = 0u; s < 2u; ++s) {
    const uint sub = half_k * 2u + s;
    const uint k_off = half_k * 32u + s * 16u;
    #pragma clang loop unroll(full)
    for (uint ql = 0u; ql < 4u; ++ql) {
      const uint st = mivt_wxa8_extract_wpack<WGroups, KS, WWords>(
          wpack_sg, sub, rl, ql);
      *reinterpret_cast<threadgroup uint *>(Ws_i8 + w_row * 64u + k_off + ql * 4u) =
          mivt_syav_decode_quad_i8_packed(st, ql);
    }
  }
}

inline void mivt_wxa8_v3_finalize_mode_b(
    threadgroup bfloat *SwiBuf,
    device int8_t *mid_qa,
    device float *mid_sa,
    device float *mid_ra,
    const device uchar *tq_isign_w2,
    uint rb,
    uint valid_rows,
    uint tg_n0,
    uint n_inter,
    uint mid_mp,
    uint expert,
    uint w2_isign_stride_bytes,
    uint lane,
    uint sg,
    uint sg_stride) {
  const ulong w2_is_off =
      (w2_isign_stride_bytes == 0u) ? 0ul : ulong(expert) * ulong(w2_isign_stride_bytes);
  const uint g_blk = tg_n0 / 64u;
  const uint c0 = lane * 2u;
  for (uint r = sg; r < valid_rows; r += sg_stride) {
    const bfloat2 pair =
        *reinterpret_cast<const threadgroup bfloat2 *>(SwiBuf + r * 64u + c0);
    float v0 = float(pair.x) * mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, tg_n0 + c0 + 0u);
    float v1 = float(pair.y) * mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, tg_n0 + c0 + 1u);
    omlx_m5_fwht64_sg32(v0, v1, lane);
    const ulong s_off = ulong(g_blk) * ulong(mid_mp) + ulong(rb + r);
    const ulong q_off = ulong(rb + r) * ulong(n_inter) + ulong(tg_n0);
    omlx_m5_quantize_pair_g64_f32(
        v0, v1, lane, mid_qa + q_off, mid_sa + s_off, mid_ra + s_off);
  }
}

struct MivtWxA8V3Bm64Tg {
  union {
    struct {
      alignas(16) int8_t As_i8[64u * 64u];  // 4,096 B
      alignas(16) int8_t Ws_i8[64u * 64u];  // 4,096 B
      alignas(16) uint Wpack[4u][96u];      // 1,536 B
      float Sa_s[64u];                      //   256 B
    } kloop;                                // = 9,984 B
    struct {
      alignas(16) bfloat SwiBuf[64u * 64u]; // 8,192 B
      float Xsum[64u];                      //   256 B
    } epi;                                  // = 8,448 B
  };
  uint tg_meta[4];                          //    16 B
  ushort tg_tok[64];                        //   128 B
};
static_assert(sizeof(MivtWxA8V3Bm64Tg) == 10128ul, "MivtWxA8V3Bm64Tg <= 10 KiB");
static_assert(sizeof(MivtWxA8V3Bm64Tg) <= kApple10HighOccTgSramBytes,
              "MivtWxA8V3Bm64Tg exceeds 10.0 KiB budget");

struct MivtWxA8V3Bm32Tg {
  union {
    struct {
      alignas(16) int8_t As_i8[32u * 64u];  // 2,048 B
      alignas(16) int8_t Ws_i8[64u * 64u];  // 4,096 B
      alignas(16) uint Wpack[4u][96u];      // 1,536 B
      float Sa_s[32u];                      //   128 B
    } kloop;                                // = 7,808 B
    struct {
      alignas(16) bfloat SwiBuf[32u * 64u]; // 4,096 B
      float Xsum[32u];                      //   128 B
    } epi;                                  // = 4,224 B
  };
  uint tg_meta[4];                          //    16 B
  ushort tg_tok[32];                        //    64 B
};
static_assert(sizeof(MivtWxA8V3Bm32Tg) == 7888ul, "MivtWxA8V3Bm32Tg <= 10 KiB");
static_assert(sizeof(MivtWxA8V3Bm32Tg) <= kApple10HighOccTgSramBytes,
              "MivtWxA8V3Bm32Tg exceeds 10.0 KiB budget");

template <uint FMT_ID>
inline void mivt_wxa8_gate_up_bm64_v3_impl(
    const device int8_t *qa,
    const device float *sa,
    const device float *xsum_buf,
    const device uint *tq_words_w1,
    const device half *tq_rscale_w1,
    const device uchar *tq_osign_w1,
    const device uint *tq_words_w3,
    const device half *tq_rscale_w3,
    const device uchar *tq_osign_w3,
    const device uchar *tq_isign_w2,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    const device uint *tile_assign,
    device int8_t *mid_qa,
    device float *mid_sa,
    device float *mid_ra,
    constant MivtWxA8GemmParams &p,
    threadgroup MivtWxA8V3Bm64Tg &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  if (tg.y >= p.total_tiles || tg.x >= p.n_tiles_n) return;
  if (tid == 0u) {
    const uint packed = tile_expert[tg.y];
    tg_mem.tg_meta[0] = packed & 0xFFFFu;
    tg_mem.tg_meta[1] = (packed >> 16u) * 8u;
    tg_mem.tg_meta[2] = min(tile_valid_rows[tg.y], 64u);
    tg_mem.tg_meta[3] = tg.x * 64u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_mem.tg_meta[2] == 0u) return;
  if (tid < 64u) {
    const uint rb0 = tg_mem.tg_meta[1];
    tg_mem.tg_tok[tid] =
        (tid < tg_mem.tg_meta[2]) ? ushort(tile_assign[rb0 + tid]) : ushort(0xFFFFu);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (mivt_wxa8_has_apple10_i8_layout()) {
    constexpr auto desc_m = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_a = matmul2d_descriptor(
        32, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_m, execution_simdgroup> op_m;
    matmul2d<desc_a, execution_simdgroup> op_a;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        tg_mem.kloop.As_i8, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        tg_mem.kloop.Ws_i8, dextents<int32_t, 2>(64, 64));

    bfloat4 s0_0 = bfloat4(bfloat(0.0f));
    bfloat4 s0_1 = bfloat4(bfloat(0.0f));
    bfloat4 s0_2 = bfloat4(bfloat(0.0f));
    bfloat4 s0_3 = bfloat4(bfloat(0.0f));

    #pragma clang loop unroll(disable)
    for (uint hn = 0u; hn < 2u; ++hn) {
      float acc[32];
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 32u; ++i) acc[i] = 0.0f;

      const device uint *w_ptr = ((sg & 1u) != 0u) ? tq_words_w3 : tq_words_w1;
      const uint tn = tg.x * 4u + hn * 2u + (sg >> 1u);
      ulong base_g = ulong(tg_mem.tg_meta[0]) * p.expert_stride_u32 +
                     ulong(tn) * ulong(p.kt_groups) * ulong(kWG) * 16ul;
      const uint ac16 = (tid & 3u) * 16u;
      const uint ar0 = tid >> 2u;
      const uint ar1 = ar0 + 32u;
      const uint tk0 = uint(tg_mem.tg_tok[ar0]);
      const uint tk1 = uint(tg_mem.tg_tok[ar1]);

      for (uint g = 0u; g < p.kt_groups; ++g) {
        const uint k0 = g * 64u;
        const uint4 qa0 = (tk0 != 0xFFFFu)
            ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk0) * p.padded_k + k0 + ac16)
            : uint4(0u);
        const uint4 qa1 = (tk1 != 0xFFFFu)
            ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk1) * p.padded_k + k0 + ac16)
            : uint4(0u);
        float sa_v = 0.0f;
        if (tid < 64u) {
          const uint tk = uint(tg_mem.tg_tok[tid]);
          sa_v = (tk != 0xFFFFu) ? sa[ulong(g) * p.mp + tk] : 0.0f;
        }
        uint4 wv = uint4(0u);
        if (lane < kWG * 4u) {
          wv = *reinterpret_cast<const device uint4 *>(w_ptr + base_g + ulong(lane * 4u));
        }
        base_g += ulong(kWG) * 16ul;
        if (g > 0u || hn > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar0 * 64u + ac16) = qa0;
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar1 * 64u + ac16) = qa1;
        if (tid < 64u) tg_mem.kloop.Sa_s[tid] = sa_v;
        if (lane < kWG * 4u) {
          *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Wpack[sg] + lane * 4u) = wv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        mivt_wxa8_v3_unpack_wpack<kWG, kKs, kWW>(
            tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack[sg], sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_m = sg >> 1u;
        const uint sg_n = sg & 1u;
        const uint qid = lane >> 2u;
        const uint r_base = sg_m * 32u + ((qid & 4u) | ((lane >> 1u) & 3u));
        auto a0 = tA.slice(0, int(sg_m * 32u));
        auto a1 = tA.slice(32, int(sg_m * 32u));
        auto b0 = tB.slice(0, int(sg_n * 32u));
        auto b1 = tB.slice(32, int(sg_n * 32u));
        auto ci = op_m.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
        op_m.run(a0, b0, ci);
        op_a.run(a1, b1, ci);

        const float sa0 = tg_mem.kloop.Sa_s[r_base + 0u];
        const float sa1 = tg_mem.kloop.Sa_s[r_base + 8u];
        const float sa2 = tg_mem.kloop.Sa_s[r_base + 16u];
        const float sa3 = tg_mem.kloop.Sa_s[r_base + 24u];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          acc[ 0u + c] = fma(sa0, float(ci[ 0u + c]), acc[ 0u + c]);
          acc[ 4u + c] = fma(sa1, float(ci[ 4u + c]), acc[ 4u + c]);
          acc[ 8u + c] = fma(sa0, float(ci[ 8u + c]), acc[ 8u + c]);
          acc[12u + c] = fma(sa1, float(ci[12u + c]), acc[12u + c]);
          acc[16u + c] = fma(sa2, float(ci[16u + c]), acc[16u + c]);
          acc[20u + c] = fma(sa3, float(ci[20u + c]), acc[20u + c]);
          acc[24u + c] = fma(sa2, float(ci[24u + c]), acc[24u + c]);
          acc[28u + c] = fma(sa3, float(ci[28u + c]), acc[28u + c]);
        }
      }

      const uint expert_e = tg_mem.tg_meta[0];
      const uint tg_n0_e = tg_mem.tg_meta[3];
      const uint sg_m_e = sg >> 1u;
      const uint sg_n_e = sg & 1u;
      const uint qid_e = lane >> 2u;
      const uint fm_e = ((qid_e & 4u) | ((lane >> 1u) & 3u));
      const uint fn_e = ((qid_e & 2u) | (lane & 1u)) * 4u;
      const uint r0 = sg_m_e * 32u + fm_e;
      const uint out_c = tg_n0_e + hn * 32u + sg_n_e * 16u + fn_e;
      const ulong rs_base = ulong(expert_e) * ulong(p.n);
      const ulong os_off = ulong(expert_e) * ulong(p.osign_stride_bytes);
      const float4 rs_g = float4(float(tq_rscale_w1[rs_base + out_c + 0u]),
                                 float(tq_rscale_w1[rs_base + out_c + 1u]),
                                 float(tq_rscale_w1[rs_base + out_c + 2u]),
                                 float(tq_rscale_w1[rs_base + out_c + 3u])) * kUnit;
      const float4 rs_u = float4(float(tq_rscale_w3[rs_base + out_c + 0u]),
                                 float(tq_rscale_w3[rs_base + out_c + 1u]),
                                 float(tq_rscale_w3[rs_base + out_c + 2u]),
                                 float(tq_rscale_w3[rs_base + out_c + 3u])) * kUnit;
      auto mk_swi = [&](uint row_l, uint e_off) -> bfloat4 {
        const uint tk = uint(tg_mem.tg_tok[row_l]);
        const float xs = (tk != 0xFFFFu) ? xsum_buf[tk] : 0.0f;
        float4 gv = rs_g * fma(float4(kMivtSyAvDeltaC), float4(xs),
                               float4(acc[e_off], acc[e_off+1], acc[e_off+2], acc[e_off+3]));
        float4 uv = rs_u * fma(float4(kMivtSyAvDeltaC), float4(xs),
                               float4(acc[e_off+8], acc[e_off+9], acc[e_off+10], acc[e_off+11]));
        gv = mivt_wxa8_v3_apply_osign4(mivt_wxa8_v3_fwht16_frag4(gv, lane), tq_osign_w1, os_off, out_c);
        uv = mivt_wxa8_v3_apply_osign4(mivt_wxa8_v3_fwht16_frag4(uv, lane), tq_osign_w3, os_off, out_c);
        return mivt_wxa8_v3_swiglu4(gv, uv, p.swiglu_limit);
      };
      if (hn == 0u) {
        s0_0 = mk_swi(r0 +  0u,  0u);
        s0_1 = mk_swi(r0 +  8u,  4u);
        s0_2 = mk_swi(r0 + 16u, 16u);
        s0_3 = mk_swi(r0 + 24u, 20u);
      } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c_l = sg_n_e * 16u + fn_e;
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 +  0u) * 64u + c_l) = s0_0;
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 +  8u) * 64u + c_l) = s0_1;
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 + 16u) * 64u + c_l) = s0_2;
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 + 24u) * 64u + c_l) = s0_3;
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 +  0u) * 64u + 32u + c_l) = mk_swi(r0 +  0u,  0u);
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 +  8u) * 64u + 32u + c_l) = mk_swi(r0 +  8u,  4u);
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 + 16u) * 64u + 32u + c_l) = mk_swi(r0 + 16u, 16u);
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 + 24u) * 64u + 32u + c_l) = mk_swi(r0 + 24u, 20u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mivt_wxa8_v3_finalize_mode_b(
        tg_mem.epi.SwiBuf, mid_qa, mid_sa, mid_ra, tq_isign_w2,
        tg_mem.tg_meta[1], tg_mem.tg_meta[2], tg_mem.tg_meta[3],
        p.n, p.mid_mp, tg_mem.tg_meta[0], p.w2_isign_stride_bytes, lane, sg, 4u);
    return;
  }

  // Portable Apple9 fallback
  const uint expert = tg_mem.tg_meta[0];
  const uint rb = tg_mem.tg_meta[1];
  const uint valid_rows = tg_mem.tg_meta[2];
  const uint tg_n0 = tg_mem.tg_meta[3];
  const uint nt = p.n / 16u;
  const uint a_col16 = (tid & 3u) * 16u;
  const uint a_r0 = tid >> 2u;
  const uint a_r1 = a_r0 + 32u;
  const uint sn_a9 = lane >> 4u;
  const uint lane16_a9 = lane & 15u;
  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);
  const ulong w2_is_off =
      (p.w2_isign_stride_bytes == 0u) ? 0ul : ulong(expert) * ulong(p.w2_isign_stride_bytes);
  const uint p2 = lane16_a9 * 2u;

  for (uint hn = 0u; hn < 2u; ++hn) {
    const uint out_r = tg_n0 + hn * 32u + lane;
    for (uint r4 = 0u; r4 < 4u; ++r4) {
      float4 g_acc = float4(0.0f);
      float4 u_acc = float4(0.0f);
      for (uint g = 0u; g < p.kt_groups; ++g) {
        if (g > 0u || r4 > 0u || hn > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k0 = g * 64u;
        const uint tk0 = (a_r0 < valid_rows) ? uint(tg_mem.tg_tok[a_r0]) : 0xFFFFu;
        const uint tk1 = (a_r1 < valid_rows) ? uint(tg_mem.tg_tok[a_r1]) : 0xFFFFu;
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r0 * 64u + a_col16) =
            (tk0 != 0xFFFFu) ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk0) * p.padded_k + k0 + a_col16) : uint4(0u);
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r1 * 64u + a_col16) =
            (tk1 != 0xFFFFu) ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk1) * p.padded_k + k0 + a_col16) : uint4(0u);
        if (tid < 64u) {
          const uint tk = uint(tg_mem.tg_tok[tid]);
          tg_mem.kloop.Sa_s[tid] = (tk != 0xFFFFu) ? sa[ulong(g) * p.mp + tk] : 0.0f;
        }
        mivt_wxa8_decode_w_gate_up_to_tg_v2<kWG, kKs, kWW>(
            tq_words_w1, tq_words_w3, p.expert_stride_u32, nt, p.kt_groups,
            expert, tg.x, hn, g, tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const threadgroup int8_t *wg_ptr = tg_mem.kloop.Ws_i8 + (sn_a9 * 32u + lane16_a9) * 64u;
        const threadgroup int8_t *wu_ptr = tg_mem.kloop.Ws_i8 + (sn_a9 * 32u + 16u + lane16_a9) * 64u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
          const uint r_row = sg * 16u + r4 * 4u + k;
          if (r_row < valid_rows) {
            int ig = 0, iu = 0;
            const threadgroup int8_t *ar = tg_mem.kloop.As_i8 + r_row * 64u;
            for (uint kk = 0u; kk < 64u; ++kk) {
              const int av = int(ar[kk]);
              ig += av * int(wg_ptr[kk]);
              iu += av * int(wu_ptr[kk]);
            }
            const float sa_r = tg_mem.kloop.Sa_s[r_row];
            g_acc[k] += sa_r * float(ig);
            u_acc[k] += sa_r * float(iu);
          }
        }
      }
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        const uint r_row = sg * 16u + r4 * 4u + k;
        if (r_row < valid_rows) {
          const uint tok = uint(tg_mem.tg_tok[r_row]);
          const float xsum = xsum_buf[tok];
          float gv = float(tq_rscale_w1[rs_base + out_r]) * kUnit * fma(kMivtSyAvDeltaC, xsum, g_acc[k]);
          float uv = float(tq_rscale_w3[rs_base + out_r]) * kUnit * fma(kMivtSyAvDeltaC, xsum, u_acc[k]);
          gv = mivt_fwht16_lane16(gv, lane16_a9) * mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);
          uv = mivt_fwht16_lane16(uv, lane16_a9) * mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);
          const bfloat swi_b = bfloat(mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit));
          const ulong row_q = ulong(rb + r_row) * ulong(p.n) + ulong(tg_n0);
          if (hn == 0u) {
            *reinterpret_cast<device bfloat *>(mid_qa + row_q + ulong(lane * 2u)) = swi_b;
          } else {
            const float h0 = float(*reinterpret_cast<const device bfloat *>(mid_qa + row_q + ulong(lane * 2u)));
            const float h1 = float(swi_b);
            const float a0 = simd_shuffle(h0, p2);
            const float a1 = simd_shuffle(h0, p2 + 1u);
            const float b0 = simd_shuffle(h1, p2);
            const float b1 = simd_shuffle(h1, p2 + 1u);
            float v0 = (lane < 16u) ? a0 : b0;
            float v1 = (lane < 16u) ? a1 : b1;
            const uint c0 = lane * 2u;
            v0 *= mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, tg_n0 + c0 + 0u);
            v1 *= mivt_read_bitmask_sign(tq_isign_w2, w2_is_off, tg_n0 + c0 + 1u);
            omlx_m5_fwht64_sg32(v0, v1, lane);
            const ulong s_off = ulong(tg.x) * ulong(p.mid_mp) + ulong(rb + r_row);
            omlx_m5_quantize_pair_g64_f32(v0, v1, lane, mid_qa + row_q, mid_sa + s_off, mid_ra + s_off);
          }
        }
      }
    }
  }
}

template <uint FMT_ID>
inline void mivt_wxa8_down_bm64_v3_impl(
    const device int8_t *mid_qa,
    const device float *mid_sa,
    const device float *mid_ra,
    const device float *route_weights,
    const device uint *tq_words_w2,
    const device half *tq_rscale_w2,
    const device uchar *tq_osign_w2,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    device float *expert_output,
    constant MivtWxA8GemmParams &p,
    threadgroup MivtWxA8V3Bm64Tg &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  if (tg.y >= p.total_tiles || tg.x >= p.n_tiles_n) return;
  const uint valid_rows = min(tile_valid_rows[tg.y], 64u);
  if (valid_rows == 0u) return;
  const uint packed = tile_expert[tg.y];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;
  const uint tg_n0 = tg.x * 64u;

  if (mivt_wxa8_has_apple10_i8_layout()) {
    constexpr auto desc_m = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_a = matmul2d_descriptor(
        32, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_m, execution_simdgroup> op_m;
    matmul2d<desc_a, execution_simdgroup> op_a;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        tg_mem.kloop.As_i8, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        tg_mem.kloop.Ws_i8, dextents<int32_t, 2>(64, 64));

    const uint ac16 = (tid & 3u) * 16u;
    const uint ar0 = tid >> 2u;
    const uint ar1 = ar0 + 32u;
    const uint tn = tg.x * 4u + sg;
    ulong base_g = ulong(expert) * p.expert_stride_u32 +
                   ulong(tn) * ulong(p.kt_groups) * ulong(kWG) * 16ul;

    float acc[32];
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 32u; ++i) acc[i] = 0.0f;

    for (uint g = 0u; g < p.kt_groups; ++g) {
      const uint k0 = g * 64u;
      const uint4 qa0 = (ar0 < valid_rows)
          ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + ar0) * p.padded_k + k0 + ac16)
          : uint4(0u);
      const uint4 qa1 = (ar1 < valid_rows)
          ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + ar1) * p.padded_k + k0 + ac16)
          : uint4(0u);
      const float sa_v = (tid < 64u && tid < valid_rows)
          ? mid_sa[ulong(g) * p.mp + rb + tid]
          : 0.0f;
      uint4 wv = uint4(0u);
      if (lane < kWG * 4u) {
        wv = *reinterpret_cast<const device uint4 *>(tq_words_w2 + base_g + ulong(lane * 4u));
      }
      base_g += ulong(kWG) * 16ul;
      if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar0 * 64u + ac16) = qa0;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar1 * 64u + ac16) = qa1;
      if (tid < 64u) tg_mem.kloop.Sa_s[tid] = sa_v;
      if (lane < kWG * 4u) {
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.Wpack[sg] + lane * 4u) = wv;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      mivt_wxa8_v3_unpack_wpack<kWG, kKs, kWW>(
          tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack[sg], sg, lane);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint sg_m = sg >> 1u;
      const uint sg_n = sg & 1u;
      const uint qid = lane >> 2u;
      const uint r_base = sg_m * 32u + ((qid & 4u) | ((lane >> 1u) & 3u));
      auto a0 = tA.slice(0, int(sg_m * 32u));
      auto a1 = tA.slice(32, int(sg_m * 32u));
      auto b0 = tB.slice(0, int(sg_n * 32u));
      auto b1 = tB.slice(32, int(sg_n * 32u));
      auto ci = op_m.template get_destination_cooperative_tensor<
          remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
      op_m.run(a0, b0, ci);
      op_a.run(a1, b1, ci);

      const float sa0 = tg_mem.kloop.Sa_s[r_base + 0u];
      const float sa1 = tg_mem.kloop.Sa_s[r_base + 8u];
      const float sa2 = tg_mem.kloop.Sa_s[r_base + 16u];
      const float sa3 = tg_mem.kloop.Sa_s[r_base + 24u];
      #pragma clang loop unroll(full)
      for (uint c = 0u; c < 4u; ++c) {
        acc[ 0u + c] = fma(sa0, float(ci[ 0u + c]), acc[ 0u + c]);
        acc[ 4u + c] = fma(sa1, float(ci[ 4u + c]), acc[ 4u + c]);
        acc[ 8u + c] = fma(sa0, float(ci[ 8u + c]), acc[ 8u + c]);
        acc[12u + c] = fma(sa1, float(ci[12u + c]), acc[12u + c]);
        acc[16u + c] = fma(sa2, float(ci[16u + c]), acc[16u + c]);
        acc[20u + c] = fma(sa3, float(ci[20u + c]), acc[20u + c]);
        acc[24u + c] = fma(sa2, float(ci[24u + c]), acc[24u + c]);
        acc[28u + c] = fma(sa3, float(ci[28u + c]), acc[28u + c]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < valid_rows) {
      float xs = 0.0f;
      for (uint g = 0u; g < p.kt_groups; ++g) {
        const ulong s_off = ulong(g) * ulong(p.mp) + ulong(rb + tid);
        xs += mid_sa[s_off] * mid_ra[s_off];
      }
      tg_mem.epi.Xsum[tid] = xs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint r_base = sg_m * 32u + fm;
    const ulong rs_base = ulong(expert) * ulong(p.n);
    const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);
    const uint out_c0 = tg_n0 + sg_n * 32u + fn;
    const uint out_c1 = out_c0 + 16u;
    const float4 rs0 = float4(float(tq_rscale_w2[rs_base + out_c0 + 0u]),
                              float(tq_rscale_w2[rs_base + out_c0 + 1u]),
                              float(tq_rscale_w2[rs_base + out_c0 + 2u]),
                              float(tq_rscale_w2[rs_base + out_c0 + 3u])) * kUnit;
    const float4 rs1 = float4(float(tq_rscale_w2[rs_base + out_c1 + 0u]),
                              float(tq_rscale_w2[rs_base + out_c1 + 1u]),
                              float(tq_rscale_w2[rs_base + out_c1 + 2u]),
                              float(tq_rscale_w2[rs_base + out_c1 + 3u])) * kUnit;
    const uint rows_l[4] = {r_base + 0u, r_base + 8u, r_base + 16u, r_base + 24u};
    const uint e0s[4] = {0u, 4u, 16u, 20u};
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 4u; ++h) {
      const uint rr = rows_l[h];
      if (rr < valid_rows) {
        const float xs = tg_mem.epi.Xsum[rr];
        const float rw = (p.has_route_weights != 0u) ? route_weights[rb + rr] : 1.0f;
        const uint e = e0s[h];
        float4 z0 = rs0 * fma(float4(kMivtSyAvDeltaC), float4(xs),
                              float4(acc[e], acc[e+1], acc[e+2], acc[e+3]));
        z0 = mivt_wxa8_v3_apply_osign4(mivt_wxa8_v3_fwht16_frag4(z0, lane), tq_osign_w2, os_off, out_c0) * rw;
        *reinterpret_cast<device float4 *>(expert_output + ulong(rb + rr) * ulong(p.n) + ulong(out_c0)) = z0;

        float4 z1 = rs1 * fma(float4(kMivtSyAvDeltaC), float4(xs),
                              float4(acc[e+8], acc[e+9], acc[e+10], acc[e+11]));
        z1 = mivt_wxa8_v3_apply_osign4(mivt_wxa8_v3_fwht16_frag4(z1, lane), tq_osign_w2, os_off, out_c1) * rw;
        *reinterpret_cast<device float4 *>(expert_output + ulong(rb + rr) * ulong(p.n) + ulong(out_c1)) = z1;
      }
    }
    return;
  }

  // Portable Apple9 fallback
  const uint nt = p.n / 16u;
  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const uint m_off = sg_m * 32u;
  const uint a_col16 = (tid & 3u) * 16u;
  const uint a_r0 = tid >> 2u;
  const uint a_r1 = a_r0 + 32u;
  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);
  float acc_f32[32];
  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < 32u; ++i) acc_f32[i] = 0.0f;
  for (uint g = 0u; g < p.kt_groups; ++g) {
    if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k0 = g * 64u;
    *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r0 * 64u + a_col16) =
        (a_r0 < valid_rows) ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r0) * p.padded_k + k0 + a_col16) : uint4(0u);
    *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + a_r1 * 64u + a_col16) =
        (a_r1 < valid_rows) ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + a_r1) * p.padded_k + k0 + a_col16) : uint4(0u);
    if (tid < 64u) tg_mem.kloop.Sa_s[tid] = (tid < valid_rows) ? mid_sa[ulong(g) * p.mp + rb + tid] : 0.0f;
    mivt_wxa8_decode_w_down_to_tg_v2<kWG, kKs, kWW>(
        tq_words_w2, p.expert_stride_u32, nt, p.kt_groups, expert, tg.x, g,
        tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c16 = lane & 15u;
    const uint row_half = lane >> 4u;
    const threadgroup int8_t *w_ptr = tg_mem.kloop.Ws_i8 + (sg_n * 32u + row_half * 16u + c16) * 64u;
    for (uint ri = 0u; ri < 32u; ++ri) {
      const uint r_row = m_off + ri;
      if (r_row < valid_rows) {
        int acc_i = 0;
        const threadgroup int8_t *ar = tg_mem.kloop.As_i8 + r_row * 64u;
        for (uint kk = 0u; kk < 64u; ++kk) acc_i += int(ar[kk]) * int(w_ptr[kk]);
        acc_f32[ri] += tg_mem.kloop.Sa_s[r_row] * float(acc_i);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < valid_rows) {
    float xs = 0.0f;
    for (uint g = 0u; g < p.kt_groups; ++g) {
      const ulong s_off = ulong(g) * ulong(p.mp) + ulong(rb + tid);
      xs += mid_sa[s_off] * mid_ra[s_off];
    }
    tg_mem.epi.Xsum[tid] = xs;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint c16 = lane & 15u;
  const uint row_half = lane >> 4u;
  const uint out_r = tg_n0 + (sg_n * 2u + row_half) * 16u + c16;
  const float rs = float(tq_rscale_w2[rs_base + out_r]) * kUnit;
  const float os = mivt_read_bitmask_sign(tq_osign_w2, os_off, out_r);
  for (uint ri = 0u; ri < 32u; ++ri) {
    const uint r_row = m_off + ri;
    if (r_row < valid_rows) {
      float z = rs * fma(kMivtSyAvDeltaC, tg_mem.epi.Xsum[r_row], acc_f32[ri]);
      z = mivt_fwht16_lane16(z, c16) * os;
      if (p.has_route_weights != 0u) z *= route_weights[rb + r_row];
      expert_output[ulong(rb + r_row) * ulong(p.n) + ulong(out_r)] = z;
    }
  }
}

template <uint FMT_ID>
inline void mivt_wxa8_gate_up_bm32_v3_impl(
    const device int8_t *qa,
    const device float *sa,
    const device float *xsum_buf,
    const device uint *tq_words_w1,
    const device half *tq_rscale_w1,
    const device uchar *tq_osign_w1,
    const device uint *tq_words_w3,
    const device half *tq_rscale_w3,
    const device uchar *tq_osign_w3,
    const device uchar *tq_isign_w2,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    const device uint *tile_assign,
    device int8_t *mid_qa,
    device float *mid_sa,
    device float *mid_ra,
    constant MivtWxA8GemmParams &p,
    threadgroup MivtWxA8V3Bm32Tg &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  if (tg.y >= p.total_tiles || tg.x >= p.n_tiles_n) return;
  if (tid == 0u) {
    const uint packed = tile_expert[tg.y];
    tg_mem.tg_meta[0] = packed & 0xFFFFu;
    tg_mem.tg_meta[1] = (packed >> 16u) * 8u;
    tg_mem.tg_meta[2] = min(tile_valid_rows[tg.y], 32u);
    tg_mem.tg_meta[3] = tg.x * 64u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_mem.tg_meta[2] == 0u) return;
  if (tid < 32u) {
    const uint rb0 = tg_mem.tg_meta[1];
    tg_mem.tg_tok[tid] =
        (tid < tg_mem.tg_meta[2]) ? ushort(tile_assign[rb0 + tid]) : ushort(0xFFFFu);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (mivt_wxa8_has_apple10_i8_layout()) {
    constexpr auto desc_m = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_a = matmul2d_descriptor(
        32, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_m, execution_simdgroup> op_m;
    matmul2d<desc_a, execution_simdgroup> op_a;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        tg_mem.kloop.As_i8, dextents<int32_t, 2>(64, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        tg_mem.kloop.Ws_i8, dextents<int32_t, 2>(64, 64));

    bfloat4 s0_0 = bfloat4(bfloat(0.0f));
    bfloat4 s0_1 = bfloat4(bfloat(0.0f));
    bfloat4 s0_2 = bfloat4(bfloat(0.0f));
    bfloat4 s0_3 = bfloat4(bfloat(0.0f));

    #pragma clang loop unroll(disable)
    for (uint hn = 0u; hn < 2u; ++hn) {
      float acc[32];
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < 32u; ++i) acc[i] = 0.0f;

      const uint tn_base = tg.x * 4u + hn * 2u;
      const uint expert = tg_mem.tg_meta[0];
      const uint ac16 = (tid & 3u) * 16u;
      const uint ar0 = tid >> 2u;
      const uint ar1 = ar0 + 16u;
      const uint tk0 = uint(tg_mem.tg_tok[ar0]);
      const uint tk1 = uint(tg_mem.tg_tok[ar1]);
      ulong bg0 = ulong(expert) * p.expert_stride_u32 + ulong(tn_base + 0u) * ulong(p.kt_groups) * ulong(kWG) * 16ul;
      ulong bg1 = ulong(expert) * p.expert_stride_u32 + ulong(tn_base + 1u) * ulong(p.kt_groups) * ulong(kWG) * 16ul;

      for (uint g = 0u; g < p.kt_groups; ++g) {
        if (g > 0u || hn > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k0 = g * 64u;
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar0 * 64u + ac16) =
            (tk0 != 0xFFFFu) ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk0) * p.padded_k + k0 + ac16) : uint4(0u);
        *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar1 * 64u + ac16) =
            (tk1 != 0xFFFFu) ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk1) * p.padded_k + k0 + ac16) : uint4(0u);
        if (tid < 32u) {
          const uint tk = uint(tg_mem.tg_tok[tid]);
          tg_mem.kloop.Sa_s[tid] = (tk != 0xFFFFu) ? sa[ulong(g) * p.mp + tk] : 0.0f;
        }
        const device uint *w_ptr = (sg == 0u) ? tq_words_w1 : tq_words_w3;
        mivt_wxa8_v3_load_w_u4<kWG>(w_ptr, bg0, tg_mem.kloop.Wpack[sg], lane);
        mivt_wxa8_v3_load_w_u4<kWG>(w_ptr, bg1, tg_mem.kloop.Wpack[sg + 2u], lane);
        bg0 += ulong(kWG) * 16ul;
        bg1 += ulong(kWG) * 16ul;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        mivt_wxa8_v3_unpack_wpack<kWG, kKs, kWW>(tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack[sg], sg, lane);
        mivt_wxa8_v3_unpack_wpack<kWG, kKs, kWW>(tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack[sg + 2u], sg + 2u, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint qid = lane >> 2u;
        const uint r_base = ((qid & 4u) | ((lane >> 1u) & 3u));
        auto a0 = tA.slice(0, 0);
        auto a1 = tA.slice(32, 0);
        auto b0 = tB.slice(0, int(sg * 32u));
        auto b1 = tB.slice(32, int(sg * 32u));
        auto ci = op_m.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
        op_m.run(a0, b0, ci);
        op_a.run(a1, b1, ci);

        const float sa0 = tg_mem.kloop.Sa_s[r_base + 0u];
        const float sa1 = tg_mem.kloop.Sa_s[r_base + 8u];
        const float sa2 = tg_mem.kloop.Sa_s[r_base + 16u];
        const float sa3 = tg_mem.kloop.Sa_s[r_base + 24u];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          acc[ 0u + c] = fma(sa0, float(ci[ 0u + c]), acc[ 0u + c]);
          acc[ 4u + c] = fma(sa1, float(ci[ 4u + c]), acc[ 4u + c]);
          acc[ 8u + c] = fma(sa0, float(ci[ 8u + c]), acc[ 8u + c]);
          acc[12u + c] = fma(sa1, float(ci[12u + c]), acc[12u + c]);
          acc[16u + c] = fma(sa2, float(ci[16u + c]), acc[16u + c]);
          acc[20u + c] = fma(sa3, float(ci[20u + c]), acc[20u + c]);
          acc[24u + c] = fma(sa2, float(ci[24u + c]), acc[24u + c]);
          acc[28u + c] = fma(sa3, float(ci[28u + c]), acc[28u + c]);
        }
      }

      const uint expert_e = tg_mem.tg_meta[0];
      const uint tg_n0_e = tg_mem.tg_meta[3];
      const uint qid_e = lane >> 2u;
      const uint r0 = ((qid_e & 4u) | ((lane >> 1u) & 3u));
      const uint fn_e = ((qid_e & 2u) | (lane & 1u)) * 4u;
      const uint out_c = tg_n0_e + hn * 32u + sg * 16u + fn_e;
      const ulong rs_base = ulong(expert_e) * ulong(p.n);
      const ulong os_off = ulong(expert_e) * ulong(p.osign_stride_bytes);
      const float4 rs_g = float4(float(tq_rscale_w1[rs_base + out_c + 0u]),
                                 float(tq_rscale_w1[rs_base + out_c + 1u]),
                                 float(tq_rscale_w1[rs_base + out_c + 2u]),
                                 float(tq_rscale_w1[rs_base + out_c + 3u])) * kUnit;
      const float4 rs_u = float4(float(tq_rscale_w3[rs_base + out_c + 0u]),
                                 float(tq_rscale_w3[rs_base + out_c + 1u]),
                                 float(tq_rscale_w3[rs_base + out_c + 2u]),
                                 float(tq_rscale_w3[rs_base + out_c + 3u])) * kUnit;
      auto mk_swi = [&](uint row_l, uint e_off) -> bfloat4 {
        const uint tk = uint(tg_mem.tg_tok[row_l]);
        const float xs = (tk != 0xFFFFu) ? xsum_buf[tk] : 0.0f;
        float4 gv = rs_g * fma(float4(kMivtSyAvDeltaC), float4(xs),
                               float4(acc[e_off], acc[e_off+1], acc[e_off+2], acc[e_off+3]));
        float4 uv = rs_u * fma(float4(kMivtSyAvDeltaC), float4(xs),
                               float4(acc[e_off+8], acc[e_off+9], acc[e_off+10], acc[e_off+11]));
        gv = mivt_wxa8_v3_apply_osign4(mivt_wxa8_v3_fwht16_frag4(gv, lane), tq_osign_w1, os_off, out_c);
        uv = mivt_wxa8_v3_apply_osign4(mivt_wxa8_v3_fwht16_frag4(uv, lane), tq_osign_w3, os_off, out_c);
        return mivt_wxa8_v3_swiglu4(gv, uv, p.swiglu_limit);
      };
      if (hn == 0u) {
        s0_0 = mk_swi(r0 +  0u,  0u);
        s0_1 = mk_swi(r0 +  8u,  4u);
        s0_2 = mk_swi(r0 + 16u, 16u);
        s0_3 = mk_swi(r0 + 24u, 20u);
      } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c_l = sg * 16u + fn_e;
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 +  0u) * 64u + c_l) = s0_0;
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 +  8u) * 64u + c_l) = s0_1;
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 + 16u) * 64u + c_l) = s0_2;
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 + 24u) * 64u + c_l) = s0_3;
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 +  0u) * 64u + 32u + c_l) = mk_swi(r0 +  0u,  0u);
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 +  8u) * 64u + 32u + c_l) = mk_swi(r0 +  8u,  4u);
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 + 16u) * 64u + 32u + c_l) = mk_swi(r0 + 16u, 16u);
        *reinterpret_cast<threadgroup bfloat4 *>(tg_mem.epi.SwiBuf + (r0 + 24u) * 64u + 32u + c_l) = mk_swi(r0 + 24u, 20u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mivt_wxa8_v3_finalize_mode_b(
        tg_mem.epi.SwiBuf, mid_qa, mid_sa, mid_ra, tq_isign_w2,
        tg_mem.tg_meta[1], tg_mem.tg_meta[2], tg_mem.tg_meta[3],
        p.n, p.mid_mp, tg_mem.tg_meta[0], p.w2_isign_stride_bytes, lane, sg, 2u);
    return;
  }

  // Portable Apple9 fallback (2 SGs = 64 threads, 32 rows x 64 cols)
  const uint expert = tg_mem.tg_meta[0];
  const uint rb = tg_mem.tg_meta[1];
  const uint valid_rows = tg_mem.tg_meta[2];
  const uint tg_n0 = tg_mem.tg_meta[3];
  const uint ac16 = (tid & 3u) * 16u;
  const uint ar0 = tid >> 2u;
  const uint ar1 = ar0 + 16u;
  const uint lane16 = lane & 15u;
  const uint sn = lane >> 4u;
  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);
  for (uint hn = 0u; hn < 2u; ++hn) {
    const uint out_r = tg_n0 + hn * 32u + lane;
    const uint tn_base = tg.x * 4u + hn * 2u;
    ulong bg0 = ulong(expert) * p.expert_stride_u32 + ulong(tn_base + 0u) * ulong(p.kt_groups) * ulong(kWG) * 16ul;
    ulong bg1 = ulong(expert) * p.expert_stride_u32 + ulong(tn_base + 1u) * ulong(p.kt_groups) * ulong(kWG) * 16ul;
    float g_acc[16];
    float u_acc[16];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) { g_acc[r] = 0.0f; u_acc[r] = 0.0f; }
    for (uint g = 0u; g < p.kt_groups; ++g) {
      if (g > 0u || hn > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint k0 = g * 64u;
      const uint tk0 = uint(tg_mem.tg_tok[ar0]);
      const uint tk1 = uint(tg_mem.tg_tok[ar1]);
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar0 * 64u + ac16) =
          (tk0 != 0xFFFFu) ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk0) * p.padded_k + k0 + ac16) : uint4(0u);
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar1 * 64u + ac16) =
          (tk1 != 0xFFFFu) ? *reinterpret_cast<const device uint4 *>(qa + ulong(tk1) * p.padded_k + k0 + ac16) : uint4(0u);
      if (tid < 32u) {
        const uint tk = uint(tg_mem.tg_tok[tid]);
        tg_mem.kloop.Sa_s[tid] = (tk != 0xFFFFu) ? sa[ulong(g) * p.mp + tk] : 0.0f;
      }
      const device uint *w_ptr = (sg == 0u) ? tq_words_w1 : tq_words_w3;
      mivt_wxa8_v3_load_w_u4<kWG>(w_ptr, bg0, tg_mem.kloop.Wpack[sg], lane);
      mivt_wxa8_v3_load_w_u4<kWG>(w_ptr, bg1, tg_mem.kloop.Wpack[sg + 2u], lane);
      bg0 += ulong(kWG) * 16ul;
      bg1 += ulong(kWG) * 16ul;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      mivt_wxa8_v3_unpack_wpack<kWG, kKs, kWW>(tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack[sg], sg, lane);
      mivt_wxa8_v3_unpack_wpack<kWG, kKs, kWW>(tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack[sg + 2u], sg + 2u, lane);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const threadgroup int8_t *wg_ptr = tg_mem.kloop.Ws_i8 + (sn * 32u + lane16) * 64u;
      const threadgroup int8_t *wu_ptr = tg_mem.kloop.Ws_i8 + (sn * 32u + 16u + lane16) * 64u;
      for (uint ri = 0u; ri < 16u; ++ri) {
        const uint r_row = sg * 16u + ri;
        if (r_row < valid_rows) {
          int ig = 0, iu = 0;
          const threadgroup int8_t *ar = tg_mem.kloop.As_i8 + r_row * 64u;
          for (uint kk = 0u; kk < 64u; ++kk) {
            const int av = int(ar[kk]);
            ig += av * int(wg_ptr[kk]);
            iu += av * int(wu_ptr[kk]);
          }
          const float sa_r = tg_mem.kloop.Sa_s[r_row];
          g_acc[ri] += sa_r * float(ig);
          u_acc[ri] += sa_r * float(iu);
        }
      }
    }
    if (hn == 1u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint r = sg; r < valid_rows; r += 2u) {
        const ulong row_q = ulong(rb + r) * ulong(p.n) + ulong(tg_n0);
        tg_mem.epi.SwiBuf[r * 64u + lane] =
            *reinterpret_cast<const device bfloat *>(mid_qa + row_q + ulong(lane * 2u));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint ri = 0u; ri < 16u; ++ri) {
      const uint r_row = sg * 16u + ri;
      if (r_row < valid_rows) {
        const uint tok = uint(tg_mem.tg_tok[r_row]);
        const float xsum = xsum_buf[tok];
        float gv = float(tq_rscale_w1[rs_base + out_r]) * kUnit * fma(kMivtSyAvDeltaC, xsum, g_acc[ri]);
        float uv = float(tq_rscale_w3[rs_base + out_r]) * kUnit * fma(kMivtSyAvDeltaC, xsum, u_acc[ri]);
        gv = mivt_fwht16_lane16(gv, lane16) * mivt_read_bitmask_sign(tq_osign_w1, os_off, out_r);
        uv = mivt_fwht16_lane16(uv, lane16) * mivt_read_bitmask_sign(tq_osign_w3, os_off, out_r);
        const bfloat swi_b = bfloat(mivt_dsv41_clamped_swiglu(gv, uv, p.swiglu_limit));
        if (hn == 0u) {
          const ulong row_q = ulong(rb + r_row) * ulong(p.n) + ulong(tg_n0);
          *reinterpret_cast<device bfloat *>(mid_qa + row_q + ulong(lane * 2u)) = swi_b;
        } else {
          tg_mem.epi.SwiBuf[r_row * 64u + 32u + lane] = swi_b;
        }
      }
    }
    if (hn == 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mivt_wxa8_v3_finalize_mode_b(
      tg_mem.epi.SwiBuf, mid_qa, mid_sa, mid_ra, tq_isign_w2,
      rb, valid_rows, tg_n0, p.n, p.mid_mp, expert, p.w2_isign_stride_bytes, lane, sg, 2u);
}

template <uint FMT_ID>
inline void mivt_wxa8_down_bm32_v3_impl(
    const device int8_t *mid_qa,
    const device float *mid_sa,
    const device float *mid_ra,
    const device float *route_weights,
    const device uint *tq_words_w2,
    const device half *tq_rscale_w2,
    const device uchar *tq_osign_w2,
    const device uint *tile_expert,
    const device uint *tile_valid_rows,
    device float *expert_output,
    constant MivtWxA8GemmParams &p,
    threadgroup MivtWxA8V3Bm32Tg &tg_mem,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg) {
  constexpr uint kKs = MivtFormatTraits<FMT_ID>::kKs;
  constexpr uint kWW = MivtFormatTraits<FMT_ID>::kWordsPerTile;
  constexpr uint kWG = MivtFormatTraits<FMT_ID>::kWordGroups;
  constexpr float kUnit = MivtFormatTraits<FMT_ID>::kUnit;

  if (tg.y >= p.total_tiles || tg.x >= p.n_tiles_n) return;
  const uint valid_rows = min(tile_valid_rows[tg.y], 32u);
  if (valid_rows == 0u) return;
  const uint packed = tile_expert[tg.y];
  const uint expert = packed & 0xFFFFu;
  const uint rb = (packed >> 16u) * 8u;
  const uint tg_n0 = tg.x * 64u;

  if (mivt_wxa8_has_apple10_i8_layout()) {
    constexpr auto desc_m = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_a = matmul2d_descriptor(
        32, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_m, execution_simdgroup> op_m;
    matmul2d<desc_a, execution_simdgroup> op_a;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        tg_mem.kloop.As_i8, dextents<int32_t, 2>(64, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        tg_mem.kloop.Ws_i8, dextents<int32_t, 2>(64, 64));

    const uint ac16 = (tid & 3u) * 16u;
    const uint ar0 = tid >> 2u;
    const uint ar1 = ar0 + 16u;
    const uint tn0 = tg.x * 4u + sg * 2u;
    ulong bg0 = ulong(expert) * p.expert_stride_u32 + ulong(tn0 + 0u) * ulong(p.kt_groups) * ulong(kWG) * 16ul;
    ulong bg1 = ulong(expert) * p.expert_stride_u32 + ulong(tn0 + 1u) * ulong(p.kt_groups) * ulong(kWG) * 16ul;

    float acc[32];
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 32u; ++i) acc[i] = 0.0f;

    for (uint g = 0u; g < p.kt_groups; ++g) {
      if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint k0 = g * 64u;
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar0 * 64u + ac16) =
          (ar0 < valid_rows) ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + ar0) * p.padded_k + k0 + ac16) : uint4(0u);
      *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar1 * 64u + ac16) =
          (ar1 < valid_rows) ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + ar1) * p.padded_k + k0 + ac16) : uint4(0u);
      if (tid < 32u) tg_mem.kloop.Sa_s[tid] = (tid < valid_rows) ? mid_sa[ulong(g) * p.mp + rb + tid] : 0.0f;
      mivt_wxa8_v3_load_w_u4<kWG>(tq_words_w2, bg0, tg_mem.kloop.Wpack[sg * 2u + 0u], lane);
      mivt_wxa8_v3_load_w_u4<kWG>(tq_words_w2, bg1, tg_mem.kloop.Wpack[sg * 2u + 1u], lane);
      bg0 += ulong(kWG) * 16ul;
      bg1 += ulong(kWG) * 16ul;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      mivt_wxa8_v3_unpack_wpack<kWG, kKs, kWW>(tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack[sg * 2u + 0u], sg * 2u + 0u, lane);
      mivt_wxa8_v3_unpack_wpack<kWG, kKs, kWW>(tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack[sg * 2u + 1u], sg * 2u + 1u, lane);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint qid = lane >> 2u;
      const uint r_base = ((qid & 4u) | ((lane >> 1u) & 3u));
      auto a0 = tA.slice(0, 0);
      auto a1 = tA.slice(32, 0);
      auto b0 = tB.slice(0, int(sg * 32u));
      auto b1 = tB.slice(32, int(sg * 32u));
      auto ci = op_m.template get_destination_cooperative_tensor<
          remove_addrspace_t<decltype(a0)>, remove_addrspace_t<decltype(b0)>, int32_t>();
      op_m.run(a0, b0, ci);
      op_a.run(a1, b1, ci);

      const float sa0 = tg_mem.kloop.Sa_s[r_base + 0u];
      const float sa1 = tg_mem.kloop.Sa_s[r_base + 8u];
      const float sa2 = tg_mem.kloop.Sa_s[r_base + 16u];
      const float sa3 = tg_mem.kloop.Sa_s[r_base + 24u];
      #pragma clang loop unroll(full)
      for (uint c = 0u; c < 4u; ++c) {
        acc[ 0u + c] = fma(sa0, float(ci[ 0u + c]), acc[ 0u + c]);
        acc[ 4u + c] = fma(sa1, float(ci[ 4u + c]), acc[ 4u + c]);
        acc[ 8u + c] = fma(sa0, float(ci[ 8u + c]), acc[ 8u + c]);
        acc[12u + c] = fma(sa1, float(ci[12u + c]), acc[12u + c]);
        acc[16u + c] = fma(sa2, float(ci[16u + c]), acc[16u + c]);
        acc[20u + c] = fma(sa3, float(ci[20u + c]), acc[20u + c]);
        acc[24u + c] = fma(sa2, float(ci[24u + c]), acc[24u + c]);
        acc[28u + c] = fma(sa3, float(ci[28u + c]), acc[28u + c]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < valid_rows) {
      float xs = 0.0f;
      for (uint g = 0u; g < p.kt_groups; ++g) {
        const ulong s_off = ulong(g) * ulong(p.mp) + ulong(rb + tid);
        xs += mid_sa[s_off] * mid_ra[s_off];
      }
      tg_mem.epi.Xsum[tid] = xs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qid = lane >> 2u;
    const uint r_base = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const ulong rs_base = ulong(expert) * ulong(p.n);
    const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);
    const uint out_c0 = tg_n0 + sg * 32u + fn;
    const uint out_c1 = out_c0 + 16u;
    const float4 rs0 = float4(float(tq_rscale_w2[rs_base + out_c0 + 0u]),
                              float(tq_rscale_w2[rs_base + out_c0 + 1u]),
                              float(tq_rscale_w2[rs_base + out_c0 + 2u]),
                              float(tq_rscale_w2[rs_base + out_c0 + 3u])) * kUnit;
    const float4 rs1 = float4(float(tq_rscale_w2[rs_base + out_c1 + 0u]),
                              float(tq_rscale_w2[rs_base + out_c1 + 1u]),
                              float(tq_rscale_w2[rs_base + out_c1 + 2u]),
                              float(tq_rscale_w2[rs_base + out_c1 + 3u])) * kUnit;
    const uint rows_l[4] = {r_base + 0u, r_base + 8u, r_base + 16u, r_base + 24u};
    const uint e0s[4] = {0u, 4u, 16u, 20u};
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 4u; ++h) {
      const uint rr = rows_l[h];
      if (rr < valid_rows) {
        const float xs = tg_mem.epi.Xsum[rr];
        const float rw = (p.has_route_weights != 0u) ? route_weights[rb + rr] : 1.0f;
        const uint e = e0s[h];
        float4 z0 = rs0 * fma(float4(kMivtSyAvDeltaC), float4(xs), float4(acc[e], acc[e+1], acc[e+2], acc[e+3]));
        z0 = mivt_wxa8_v3_apply_osign4(mivt_wxa8_v3_fwht16_frag4(z0, lane), tq_osign_w2, os_off, out_c0) * rw;
        *reinterpret_cast<device float4 *>(expert_output + ulong(rb + rr) * ulong(p.n) + ulong(out_c0)) = z0;

        float4 z1 = rs1 * fma(float4(kMivtSyAvDeltaC), float4(xs), float4(acc[e+8], acc[e+9], acc[e+10], acc[e+11]));
        z1 = mivt_wxa8_v3_apply_osign4(mivt_wxa8_v3_fwht16_frag4(z1, lane), tq_osign_w2, os_off, out_c1) * rw;
        *reinterpret_cast<device float4 *>(expert_output + ulong(rb + rr) * ulong(p.n) + ulong(out_c1)) = z1;
      }
    }
    return;
  }

  // Portable Apple9 fallback (2 SGs = 64 threads, 32 rows x 64 cols)
  const uint ac16 = (tid & 3u) * 16u;
  const uint ar0 = tid >> 2u;
  const uint ar1 = ar0 + 16u;
  const uint tn0 = tg.x * 4u + sg * 2u;
  ulong bg0 = ulong(expert) * p.expert_stride_u32 + ulong(tn0 + 0u) * ulong(p.kt_groups) * ulong(kWG) * 16ul;
  ulong bg1 = ulong(expert) * p.expert_stride_u32 + ulong(tn0 + 1u) * ulong(p.kt_groups) * ulong(kWG) * 16ul;
  const ulong rs_base = ulong(expert) * ulong(p.n);
  const ulong os_off = ulong(expert) * ulong(p.osign_stride_bytes);
  float acc_f32[32];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 32u; ++r) acc_f32[r] = 0.0f;
  for (uint g = 0u; g < p.kt_groups; ++g) {
    if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k0 = g * 64u;
    *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar0 * 64u + ac16) =
        (ar0 < valid_rows) ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + ar0) * p.padded_k + k0 + ac16) : uint4(0u);
    *reinterpret_cast<threadgroup uint4 *>(tg_mem.kloop.As_i8 + ar1 * 64u + ac16) =
        (ar1 < valid_rows) ? *reinterpret_cast<const device uint4 *>(mid_qa + ulong(rb + ar1) * p.padded_k + k0 + ac16) : uint4(0u);
    if (tid < 32u) tg_mem.kloop.Sa_s[tid] = (tid < valid_rows) ? mid_sa[ulong(g) * p.mp + rb + tid] : 0.0f;
    mivt_wxa8_v3_load_w_u4<kWG>(tq_words_w2, bg0, tg_mem.kloop.Wpack[sg * 2u + 0u], lane);
    mivt_wxa8_v3_load_w_u4<kWG>(tq_words_w2, bg1, tg_mem.kloop.Wpack[sg * 2u + 1u], lane);
    bg0 += ulong(kWG) * 16ul;
    bg1 += ulong(kWG) * 16ul;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    mivt_wxa8_v3_unpack_wpack<kWG, kKs, kWW>(tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack[sg * 2u + 0u], sg * 2u + 0u, lane);
    mivt_wxa8_v3_unpack_wpack<kWG, kKs, kWW>(tg_mem.kloop.Ws_i8, tg_mem.kloop.Wpack[sg * 2u + 1u], sg * 2u + 1u, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c16 = lane & 15u;
    const uint rh = lane >> 4u;
    const threadgroup int8_t *w_ptr = tg_mem.kloop.Ws_i8 + (sg * 32u + rh * 16u + c16) * 64u;
    for (uint r = 0u; r < valid_rows; ++r) {
      int acc_i = 0;
      const threadgroup int8_t *ar = tg_mem.kloop.As_i8 + r * 64u;
      for (uint kk = 0u; kk < 64u; ++kk) acc_i += int(ar[kk]) * int(w_ptr[kk]);
      acc_f32[r] += tg_mem.kloop.Sa_s[r] * float(acc_i);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < valid_rows) {
    float xs = 0.0f;
    for (uint g = 0u; g < p.kt_groups; ++g) {
      const ulong s_off = ulong(g) * ulong(p.mp) + ulong(rb + tid);
      xs += mid_sa[s_off] * mid_ra[s_off];
    }
    tg_mem.epi.Xsum[tid] = xs;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint c16 = lane & 15u;
  const uint rh = lane >> 4u;
  const uint out_r = tg_n0 + (sg * 2u + rh) * 16u + c16;
  const float rs = float(tq_rscale_w2[rs_base + out_r]) * kUnit;
  const float os = mivt_read_bitmask_sign(tq_osign_w2, os_off, out_r);
  for (uint r = 0u; r < valid_rows; ++r) {
    float z = rs * fma(kMivtSyAvDeltaC, tg_mem.epi.Xsum[r], acc_f32[r]);
    z = mivt_fwht16_lane16(z, c16) * os;
    if (p.has_route_weights != 0u) z *= route_weights[rb + r];
    expert_output[ulong(rb + r) * ulong(p.n) + ulong(out_r)] = z;
  }
}

#define DEFINE_MIVT_WXA8_V3_KERNELS(SFX, FMT_ID)                               \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_mivt_wxa8_nax_v3_gate_up_swiglu_bm64_##SFX(              \
      const device int8_t *qa [[buffer(0)]],                                   \
      const device float *sa [[buffer(1)]],                                    \
      const device float *xsum_buf [[buffer(2)]],                              \
      const device uint *tq_words_w1 [[buffer(3)]],                            \
      const device half *tq_rscale_w1 [[buffer(4)]],                           \
      const device uchar *tq_osign_w1 [[buffer(5)]],                           \
      const device uint *tq_words_w3 [[buffer(6)]],                            \
      const device half *tq_rscale_w3 [[buffer(7)]],                           \
      const device uchar *tq_osign_w3 [[buffer(8)]],                           \
      const device uchar *tq_isign_w2 [[buffer(9)]],                           \
      const device uint *tile_expert [[buffer(10)]],                           \
      const device uint *tile_valid_rows [[buffer(11)]],                       \
      const device uint *tile_assign [[buffer(12)]],                           \
      device int8_t *mid_qa [[buffer(13)]],                                    \
      device float *mid_sa [[buffer(14)]],                                     \
      device float *mid_ra [[buffer(15)]],                                     \
      constant MivtWxA8GemmParams &p [[buffer(16)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtWxA8V3Bm64Tg tg_mem;                                       \
    mivt_wxa8_gate_up_bm64_v3_impl<FMT_ID>(                                    \
        qa, sa, xsum_buf, tq_words_w1, tq_rscale_w1, tq_osign_w1,              \
        tq_words_w3, tq_rscale_w3, tq_osign_w3, tq_isign_w2, tile_expert,      \
        tile_valid_rows, tile_assign, mid_qa, mid_sa, mid_ra, p, tg_mem,       \
        tid, lane, sg, tg);                                                    \
  }                                                                            \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void omlx_m5_mivt_wxa8_nax_v3_down_scatter_bm64_##SFX(                \
      const device int8_t *mid_qa [[buffer(0)]],                               \
      const device float *mid_sa [[buffer(1)]],                                \
      const device float *mid_ra [[buffer(2)]],                                \
      const device float *route_weights [[buffer(3)]],                         \
      const device uint *tq_words_w2 [[buffer(4)]],                            \
      const device half *tq_rscale_w2 [[buffer(5)]],                           \
      const device uchar *tq_osign_w2 [[buffer(6)]],                           \
      const device uint *tile_expert [[buffer(7)]],                            \
      const device uint *tile_valid_rows [[buffer(8)]],                        \
      device float *expert_output [[buffer(9)]],                               \
      constant MivtWxA8GemmParams &p [[buffer(10)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtWxA8V3Bm64Tg tg_mem;                                       \
    mivt_wxa8_down_bm64_v3_impl<FMT_ID>(                                       \
        mid_qa, mid_sa, mid_ra, route_weights, tq_words_w2, tq_rscale_w2,      \
        tq_osign_w2, tile_expert, tile_valid_rows, expert_output, p, tg_mem,   \
        tid, lane, sg, tg);                                                    \
  }                                                                            \
  [[max_total_threads_per_threadgroup(64)]]                                    \
  kernel void omlx_m5_mivt_wxa8_nax_v3_gate_up_swiglu_bm32_##SFX(              \
      const device int8_t *qa [[buffer(0)]],                                   \
      const device float *sa [[buffer(1)]],                                    \
      const device float *xsum_buf [[buffer(2)]],                              \
      const device uint *tq_words_w1 [[buffer(3)]],                            \
      const device half *tq_rscale_w1 [[buffer(4)]],                           \
      const device uchar *tq_osign_w1 [[buffer(5)]],                           \
      const device uint *tq_words_w3 [[buffer(6)]],                            \
      const device half *tq_rscale_w3 [[buffer(7)]],                           \
      const device uchar *tq_osign_w3 [[buffer(8)]],                           \
      const device uchar *tq_isign_w2 [[buffer(9)]],                           \
      const device uint *tile_expert [[buffer(10)]],                           \
      const device uint *tile_valid_rows [[buffer(11)]],                       \
      const device uint *tile_assign [[buffer(12)]],                           \
      device int8_t *mid_qa [[buffer(13)]],                                    \
      device float *mid_sa [[buffer(14)]],                                     \
      device float *mid_ra [[buffer(15)]],                                     \
      constant MivtWxA8GemmParams &p [[buffer(16)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtWxA8V3Bm32Tg tg_mem;                                       \
    mivt_wxa8_gate_up_bm32_v3_impl<FMT_ID>(                                    \
        qa, sa, xsum_buf, tq_words_w1, tq_rscale_w1, tq_osign_w1,              \
        tq_words_w3, tq_rscale_w3, tq_osign_w3, tq_isign_w2, tile_expert,      \
        tile_valid_rows, tile_assign, mid_qa, mid_sa, mid_ra, p, tg_mem,       \
        tid, lane, sg, tg);                                                    \
  }                                                                            \
  [[max_total_threads_per_threadgroup(64)]]                                    \
  kernel void omlx_m5_mivt_wxa8_nax_v3_down_scatter_bm32_##SFX(                \
      const device int8_t *mid_qa [[buffer(0)]],                               \
      const device float *mid_sa [[buffer(1)]],                                \
      const device float *mid_ra [[buffer(2)]],                                \
      const device float *route_weights [[buffer(3)]],                         \
      const device uint *tq_words_w2 [[buffer(4)]],                            \
      const device half *tq_rscale_w2 [[buffer(5)]],                           \
      const device uchar *tq_osign_w2 [[buffer(6)]],                           \
      const device uint *tile_expert [[buffer(7)]],                            \
      const device uint *tile_valid_rows [[buffer(8)]],                        \
      device float *expert_output [[buffer(9)]],                               \
      constant MivtWxA8GemmParams &p [[buffer(10)]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg [[threadgroup_position_in_grid]]) {                             \
    threadgroup MivtWxA8V3Bm32Tg tg_mem;                                       \
    mivt_wxa8_down_bm32_v3_impl<FMT_ID>(                                       \
        mid_qa, mid_sa, mid_ra, route_weights, tq_words_w2, tq_rscale_w2,      \
        tq_osign_w2, tile_expert, tile_valid_rows, expert_output, p, tg_mem,   \
        tid, lane, sg, tg);                                                    \
  }

DEFINE_MIVT_WXA8_V3_KERNELS(t2, 0u)
DEFINE_MIVT_WXA8_V3_KERNELS(t2p5, 1u)
DEFINE_MIVT_WXA8_V3_KERNELS(t3, 2u)
