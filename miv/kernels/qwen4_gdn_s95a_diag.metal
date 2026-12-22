// Standalone Stage 9 Step 9-5a diagnostic kernels for
// omlx_m5_q4_gdn_verify_tree8_s8_deferred.
// NOT linked into omlx_m5_qwen_forward_resources and NEVER loaded by
// ninfer-metal-serve.
#include <metal_stdlib>
#include "spec_tree_shared.h"

using namespace metal;

struct GdnLayerParams {
  uint key_heads;
  uint value_heads;
  uint key_dim;
  uint value_dim;
  uint conv_width;
  uint conv_kernel;
  uint tokens;
  float epsilon;
};

inline float gdn_round_bf16(float x) {
  uint u = as_type<uint>(x);
  return as_type<float>((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

inline float gdn_load_state1(device const float *ptr) { return *ptr; }

template <typename QkT>
inline void gdn_s95a_store_conv4(threadgroup QkT *tg_dst, uint lane, float4 out_f);

template <>
inline void gdn_s95a_store_conv4<float>(threadgroup float *tg_dst, uint lane,
                                        float4 out_f) {
  *reinterpret_cast<threadgroup float4 *>(tg_dst + lane * 4u) = out_f;
}

template <>
inline void gdn_s95a_store_conv4<bfloat>(threadgroup bfloat *tg_dst, uint lane,
                                         float4 out_f) {
  *reinterpret_cast<threadgroup bfloat4 *>(tg_dst + lane * 4u) = bfloat4(out_f);
}

template <typename QkT>
inline void gdn_s95a_conv_silu_vec4_q4_deferred_preloaded(
    device const bfloat *qkv,
    bfloat4 c0,
    bfloat4 c1,
    bfloat4 c2,
    bfloat4 c3,
    device bfloat *write_replay_qkv,
    bool do_write_replay,
    bfloat4 h0,
    bfloat4 h1,
    bfloat4 h2,
    uint conv_width,
    uint tok_u,
    threadgroup const ushort *tg_par,
    ulong ch_base,
    uint lane,
    threadgroup QkT *tg_dst) {
  const ulong ch0 = ch_base + ulong(lane) * 4ul;
  const ulong cw = ulong(conv_width);

  const uint p1 = tg_par[tok_u];
  const uint p2 = (p1 < 16u) ? tg_par[p1] : 0xFFFFu;
  const uint p3 = (p2 < 16u) ? tg_par[p2] : 0xFFFFu;

  bfloat4 xm3, xm2, xm1;
  if (p1 >= 16u) {
    xm3 = h0;
    xm2 = h1;
    xm1 = h2;
  } else if (p2 >= 16u) {
    xm3 = h1;
    xm2 = h2;
    xm1 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p1) * cw + ch0);
  } else if (p3 >= 16u) {
    xm3 = h2;
    xm2 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p2) * cw + ch0);
    xm1 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p1) * cw + ch0);
  } else {
    xm3 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p3) * cw + ch0);
    xm2 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p2) * cw + ch0);
    xm1 = *reinterpret_cast<device const bfloat4 *>(qkv + ulong(p1) * cw + ch0);
  }

  const ulong off = ulong(tok_u) * cw + ch0;
  const bfloat4 x0 = *reinterpret_cast<device const bfloat4 *>(qkv + off);
  if (do_write_replay) {
    *reinterpret_cast<device bfloat4 *>(write_replay_qkv + off) = x0;
  }
  float4 sum = fma(float4(xm3),
                   float4(float(c0.x), float(c1.x), float(c2.x), float(c3.x)),
                   float4(0.0f));
  sum = fma(float4(xm2),
            float4(float(c0.y), float(c1.y), float(c2.y), float(c3.y)), sum);
  sum = fma(float4(xm1),
            float4(float(c0.z), float(c1.z), float(c2.z), float(c3.z)), sum);
  sum = fma(float4(x0),
            float4(float(c0.w), float(c1.w), float(c2.w), float(c3.w)), sum);
  // Qwen4 RoundConv=true: round sum to BF16 before SiLU.
  sum = float4(bfloat4(sum));
  const float4 out_f = float4(bfloat4(sum / (1.0f + exp(-sum))));
  gdn_s95a_store_conv4(tg_dst, lane, out_f);
}

// DiagMode:
//   0 = full production kernel
//   1 = no_phase2 (skip mem_device barrier, seq_cst arrive-last, RMSNorm/gate)
//   2 = no_sync_phase2 (run Phase 2 on slice == 0 without cross-TG sync)
//   3 = phase0_only (stop after Phase 0 + Phase 0b)
template <typename QkT, int DiagMode, bool BumpGpr, uint PadWords>
__attribute__((always_inline))
inline void gdn_s95a_tree8_impl(
    device const bfloat *qkv,
    device const bfloat *conv_weight,
    device const bfloat *history,
    device const bfloat *a,
    device const bfloat *b,
    device const bfloat *a_log,
    device const bfloat *dt_bias,
    device float *state,
    device const bfloat *z,
    device const bfloat *norm_weight,
    device bfloat *out_bf16,
    device bfloat *replay_qkv,
    device float *replay_keys,
    device float *replay_decays,
    device float *replay_deltas,
    device atomic_uint *rec_scratch_u32,
    device atomic_uint *done_buf,
    device const SpecTreeRow *tree_rows,
    device const uint *accepted_path_slots,
    constant GdnLayerParams &params,
    constant GdnTreeDeferredParams &dp,
    threadgroup QkT *tg_q,
    threadgroup QkT *tg_k,
    threadgroup float *tg_v,
    threadgroup float *tg_prev_deltas,
    threadgroup float *tg_wkk,
    threadgroup float *tg_wkq,
    threadgroup float *tg_dm,
    threadgroup float *tg_decay,
    threadgroup float *tg_beta,
    threadgroup float *tg_decay_base,
    threadgroup float *tg_prev_decays,
    threadgroup uint *tg_anc,
    threadgroup uint *tg_prev_path,
    threadgroup ushort *tg_par,
    threadgroup uint &tg_is_last_head,
    threadgroup uint *tg_pad,
    uint lane,
    uint sg,
    uint3 tg_position) {
  constexpr uint kSlices = 8u;
  constexpr uint kRowsPerTg = 16u;
  constexpr uint kRowsPerSg = 4u;
  constexpr uint kTokRecU32Stride = 8u;
  constexpr uint kSliceRecU32Stride = 8u * kTokRecU32Stride;

  const uint slice = tg_position.x;
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads || slice >= kSlices) {
    return;
  }
  const ulong value_width = ulong(params.value_heads) * 128ul;
  const uint T = min(params.tokens, 8u);
  if (T == 0u) {
    return;
  }

  const uint repeat = max(1u, params.value_heads / params.key_heads);
  const uint key_head = value_head / repeat;
  const uint key_width = params.key_heads * 128u;
  const ulong cw = ulong(params.conv_width);
  const ulong q_head_offset = ulong(key_head) * 128ul;
  const ulong k_head_offset = ulong(key_width) + q_head_offset;
  const ulong v_head_offset =
      ulong(2u * key_width) + ulong(value_head) * 128ul;
  const uint slice_row0 = slice * kRowsPerTg;
  const ulong slice_rec_u32_base =
      (ulong(value_head) * ulong(kSlices) + ulong(slice)) *
      ulong(kSliceRecU32Stride);
  const uint tid = sg * 32u + lane;
  const uint pending_n = min(dp.pending_count, 16u);
  const bool save_qk = (slice == 0u) && ((value_head % repeat) == 0u);

  if constexpr (PadWords > 0u) {
    if (tid == 0u) {
      tg_pad[0] = slice ^ value_head;
    }
  }

  device bfloat *write_replay_qkv =
      replay_qkv + ulong(dp.write_slot) * 16ul * cw;
  device float *write_replay_keys =
      replay_keys + ulong(dp.write_slot) * 16ul * ulong(key_width);
  device float *write_replay_decays =
      replay_decays + ulong(dp.write_slot) * 16ul * ulong(params.value_heads);
  device const float *prev_keys =
      replay_keys + ulong(dp.read_slot) * 16ul * ulong(key_width);
  device const float *prev_decays =
      replay_decays + ulong(dp.read_slot) * 16ul * ulong(params.value_heads);
  device const float *prev_deltas =
      replay_deltas + ulong(dp.read_slot) * 16ul * value_width;
  device float *write_deltas =
      replay_deltas + ulong(dp.write_slot) * 16ul * value_width;
  device const uint *prev_path =
      accepted_path_slots + ulong(dp.read_slot) * 16ul;

  if (sg == 0u && lane < 16u) {
    tg_prev_path[lane] = (lane < pending_n) ? prev_path[lane] : 0u;
    if (lane < 8u) {
      tg_par[lane] = (lane > 0u && lane < T) ? tree_rows[lane].parent : ushort(0xFFFFu);
      tg_anc[lane] = (lane < T) ? tree_rows[lane].anc_mask : 0u;
    }
  }
  if (tid < 64u) {
    tg_wkk[tid] = 0.0f;
    tg_wkq[tid] = 0.0f;
    tg_dm[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 0: 4 SGs in parallel compute Q conv+L2, K conv+L2, V conv, decay/beta/dm.
  const float inv_s = gdn_round_bf16(rsqrt(128.0f));
  if (sg == 0u) {
    const ulong q_ch0 = q_head_offset + ulong(lane) * 4ul;
    device const bfloat4 *q_wp =
        reinterpret_cast<device const bfloat4 *>(conv_weight + q_ch0 * 4ul);
    const bfloat4 q_c0 = q_wp[0];
    const bfloat4 q_c1 = q_wp[1];
    const bfloat4 q_c2 = q_wp[2];
    const bfloat4 q_c3 = q_wp[3];
    const bfloat4 q_h0 = *reinterpret_cast<device const bfloat4 *>(history + 0ul * cw + q_ch0);
    const bfloat4 q_h1 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * cw + q_ch0);
    const bfloat4 q_h2 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + q_ch0);
    for (uint u = 0u; u < T; ++u) {
      threadgroup QkT *q_row = tg_q + u * 128u;
      gdn_s95a_conv_silu_vec4_q4_deferred_preloaded(
          qkv, q_c0, q_c1, q_c2, q_c3, write_replay_qkv, save_qk, q_h0, q_h1,
          q_h2, params.conv_width, u, tg_par, q_head_offset, lane, q_row);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float q0 = float(q_row[lane + 0u]);
      const float q1 = float(q_row[lane + 32u]);
      const float q2 = float(q_row[lane + 64u]);
      const float q3 = float(q_row[lane + 96u]);
      float query_square = float(bfloat(q0 * q0));
      query_square += float(bfloat(q1 * q1));
      query_square += float(bfloat(q2 * q2));
      query_square += float(bfloat(q3 * q3));
      const float query_inverse = gdn_round_bf16(rsqrt(
          gdn_round_bf16(gdn_round_bf16(simd_sum(query_square)) + 1.e-6f)));
      q_row[lane + 0u] =
          QkT(gdn_round_bf16(gdn_round_bf16(q0 * query_inverse) * inv_s));
      q_row[lane + 32u] =
          QkT(gdn_round_bf16(gdn_round_bf16(q1 * query_inverse) * inv_s));
      q_row[lane + 64u] =
          QkT(gdn_round_bf16(gdn_round_bf16(q2 * query_inverse) * inv_s));
      q_row[lane + 96u] =
          QkT(gdn_round_bf16(gdn_round_bf16(q3 * query_inverse) * inv_s));
    }
  } else if (sg == 1u) {
    const ulong k_ch0 = k_head_offset + ulong(lane) * 4ul;
    device const bfloat4 *k_wp =
        reinterpret_cast<device const bfloat4 *>(conv_weight + k_ch0 * 4ul);
    const bfloat4 k_c0 = k_wp[0];
    const bfloat4 k_c1 = k_wp[1];
    const bfloat4 k_c2 = k_wp[2];
    const bfloat4 k_c3 = k_wp[3];
    const bfloat4 k_h0 = *reinterpret_cast<device const bfloat4 *>(history + 0ul * cw + k_ch0);
    const bfloat4 k_h1 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * cw + k_ch0);
    const bfloat4 k_h2 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + k_ch0);
    for (uint u = 0u; u < T; ++u) {
      threadgroup QkT *k_row = tg_k + u * 128u;
      gdn_s95a_conv_silu_vec4_q4_deferred_preloaded(
          qkv, k_c0, k_c1, k_c2, k_c3, write_replay_qkv, save_qk, k_h0, k_h1,
          k_h2, params.conv_width, u, tg_par, k_head_offset, lane, k_row);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float k0 = float(k_row[lane + 0u]);
      const float k1 = float(k_row[lane + 32u]);
      const float k2 = float(k_row[lane + 64u]);
      const float k3 = float(k_row[lane + 96u]);
      float key_square = float(bfloat(k0 * k0));
      key_square += float(bfloat(k1 * k1));
      key_square += float(bfloat(k2 * k2));
      key_square += float(bfloat(k3 * k3));
      const float key_inverse = gdn_round_bf16(
          rsqrt(gdn_round_bf16(gdn_round_bf16(simd_sum(key_square)) + 1.e-6f)));
      const float nk0 = float(bfloat(k0 * key_inverse));
      const float nk1 = float(bfloat(k1 * key_inverse));
      const float nk2 = float(bfloat(k2 * key_inverse));
      const float nk3 = float(bfloat(k3 * key_inverse));
      k_row[lane + 0u] = QkT(nk0);
      k_row[lane + 32u] = QkT(nk1);
      k_row[lane + 64u] = QkT(nk2);
      k_row[lane + 96u] = QkT(nk3);
      if (save_qk) {
        const ulong k_rec_base = ulong(u) * ulong(key_width) + q_head_offset;
        write_replay_keys[k_rec_base + lane + 0u] = nk0;
        write_replay_keys[k_rec_base + lane + 32u] = nk1;
        write_replay_keys[k_rec_base + lane + 64u] = nk2;
        write_replay_keys[k_rec_base + lane + 96u] = nk3;
      }
    }
  } else if (sg == 2u) {
    if (lane < 4u) {
      const ulong v_ch0 = v_head_offset + ulong(slice_row0) + ulong(lane) * 4ul;
      device const bfloat4 *v_wp =
          reinterpret_cast<device const bfloat4 *>(conv_weight + v_ch0 * 4ul);
      const bfloat4 v_c0 = v_wp[0];
      const bfloat4 v_c1 = v_wp[1];
      const bfloat4 v_c2 = v_wp[2];
      const bfloat4 v_c3 = v_wp[3];
      const bfloat4 v_h0 = *reinterpret_cast<device const bfloat4 *>(history + 0ul * cw + v_ch0);
      const bfloat4 v_h1 = *reinterpret_cast<device const bfloat4 *>(history + 1ul * cw + v_ch0);
      const bfloat4 v_h2 = *reinterpret_cast<device const bfloat4 *>(history + 2ul * cw + v_ch0);
      for (uint u = 0u; u < T; ++u) {
        gdn_s95a_conv_silu_vec4_q4_deferred_preloaded(
            qkv, v_c0, v_c1, v_c2, v_c3, write_replay_qkv, true, v_h0, v_h1,
            v_h2, params.conv_width, u, tg_par,
            v_head_offset + ulong(slice_row0), lane, tg_v + u * kRowsPerTg);
      }
    }
  } else {
    if (lane < 8u) {
      if (lane < T) {
        const float dt_bias_val = float(dt_bias[value_head]);
        const float neg_exp_a = -exp(float(a_log[value_head]));
        const ulong h_idx =
            ulong(lane) * ulong(params.value_heads) + ulong(value_head);
        const float activation = float(bfloat(float(a[h_idx]) + dt_bias_val));
        const float softplus =
            activation > 20.0f ? activation : log(1.0f + exp(activation));
        const float dec = exp(neg_exp_a * float(bfloat(softplus)));
        const float bet = float(bfloat(1.0f / (1.0f + exp(-float(b[h_idx])))));
        tg_decay[lane] = dec;
        tg_beta[lane] = bet;
        if (slice == 0u) {
          write_replay_decays[h_idx] = dec;
        }
      } else {
        tg_decay[lane] = 1.0f;
        tg_beta[lane] = 0.0f;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0u; u < T; ++u) {
      if (lane < 8u) {
        const uint par = tg_par[u];
        if (par < u) {
          if (lane == 0u) {
            tg_decay_base[u] = tg_decay_base[par] * tg_decay[u];
          }
          if (lane < u) {
            tg_dm[u * 8u + lane] = tg_dm[par * 8u + lane] * tg_decay[u];
          }
        } else {
          if (lane == 0u) {
            tg_decay_base[u] = tg_decay[u];
          }
        }
        if (lane == u) {
          tg_dm[u * 8u + u] = 1.0f;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 0b: Gram matrices tg_wkk & tg_wkq in TG SRAM + stage prev_deltas/prev_decays.
  for (uint u = sg; u < T; u += 4u) {
    const uint u_off = u * 128u;
    const float ku0 = float(tg_k[u_off + lane + 0u]);
    const float ku1 = float(tg_k[u_off + lane + 32u]);
    const float ku2 = float(tg_k[u_off + lane + 64u]);
    const float ku3 = float(tg_k[u_off + lane + 96u]);
    const float qu0 = float(tg_q[u_off + lane + 0u]);
    const float qu1 = float(tg_q[u_off + lane + 32u]);
    const float qu2 = float(tg_q[u_off + lane + 64u]);
    const float qu3 = float(tg_q[u_off + lane + 96u]);
    uint mask = tg_anc[u];
    while (mask != 0u) {
      const uint a_idx = ctz(mask);
      mask &= (mask - 1u);
      const uint ak_off = a_idx * 128u;
      const float ak0 = float(tg_k[ak_off + lane + 0u]);
      const float ak1 = float(tg_k[ak_off + lane + 32u]);
      const float ak2 = float(tg_k[ak_off + lane + 64u]);
      const float ak3 = float(tg_k[ak_off + lane + 96u]);
      float kq = fma(ak0, qu0, 0.0f);
      kq = fma(ak1, qu1, kq);
      kq = fma(ak2, qu2, kq);
      kq = fma(ak3, qu3, kq);
      const float skq = simd_sum(kq);
      if (lane == 0u) {
        tg_wkq[u * 8u + a_idx] = tg_dm[u * 8u + a_idx] * skq;
      }
      if (a_idx != u) {
        float kk = fma(ak0, ku0, 0.0f);
        kk = fma(ak1, ku1, kk);
        kk = fma(ak2, ku2, kk);
        kk = fma(ak3, ku3, kk);
        const float skk = simd_sum(kk);
        if (lane == 0u) {
          tg_wkk[a_idx * 8u + u] = tg_dm[u * 8u + a_idx] * skk;
        }
      }
    }
  }
  if (pending_n > 0u) {
    for (uint idx = tid; idx < pending_n * 16u; idx += 128u) {
      const uint s = idx >> 4u;
      const uint r_loc = idx & 15u;
      const uint node = tg_prev_path[s];
      tg_prev_deltas[idx] = prev_deltas[ulong(node) * value_width +
                                        ulong(value_head * 128u + slice_row0 + r_loc)];
    }
    if (tid < pending_n) {
      const uint node = tg_prev_path[tid];
      tg_prev_decays[tid] =
          prev_decays[ulong(node) * ulong(params.value_heads) + value_head];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if constexpr (DiagMode == 3) {
    // Keep Phase 0/0b live by writing a tiny per-TG sink to output.
    if (sg == 0u && lane == 0u) {
      const float s = tg_wkk[0] + tg_wkq[0] + tg_prev_deltas[0] + tg_v[0] +
                      tg_decay_base[0] + tg_beta[0];
      out_bf16[ulong(value_head) * 8ul + ulong(slice)] = bfloat(s);
    }
    if (dp.total_verify_rows == 0xFFFFFFFFu && tid == 0u) {
      float keep = state[0] + float(z[0]) + float(norm_weight[0]) +
                   float(atomic_load_explicit(&rec_scratch_u32[0], memory_order_relaxed)) +
                   float(atomic_load_explicit(&done_buf[0], memory_order_relaxed));
      if constexpr (PadWords > 0u) {
        keep += float(tg_pad[PadWords - 1u]);
      }
      out_bf16[0] = bfloat(keep);
    }
    return;
  }

  // Phase 1: Single-read / single-write register state0 fold + in-register simd_sum tree recurrence.
  const uint r_tg = sg * kRowsPerSg;
  const uint row_b = value_head * 128u + slice_row0 + r_tg;
  device float *st0 = state + ulong(row_b + 0u) * 128ul;
  device float *st1 = state + ulong(row_b + 1u) * 128ul;
  device float *st2 = state + ulong(row_b + 2u) * 128ul;
  device float *st3 = state + ulong(row_b + 3u) * 128ul;
  float r0_s0 = gdn_load_state1(st0 + lane),
        r0_s1 = gdn_load_state1(st0 + lane + 32u),
        r0_s2 = gdn_load_state1(st0 + lane + 64u),
        r0_s3 = gdn_load_state1(st0 + lane + 96u);
  float r1_s0 = gdn_load_state1(st1 + lane),
        r1_s1 = gdn_load_state1(st1 + lane + 32u),
        r1_s2 = gdn_load_state1(st1 + lane + 64u),
        r1_s3 = gdn_load_state1(st1 + lane + 96u);
  float r2_s0 = gdn_load_state1(st2 + lane),
        r2_s1 = gdn_load_state1(st2 + lane + 32u),
        r2_s2 = gdn_load_state1(st2 + lane + 64u),
        r2_s3 = gdn_load_state1(st2 + lane + 96u);
  float r3_s0 = gdn_load_state1(st3 + lane),
        r3_s1 = gdn_load_state1(st3 + lane + 32u),
        r3_s2 = gdn_load_state1(st3 + lane + 64u),
        r3_s3 = gdn_load_state1(st3 + lane + 96u);

  // Optional GPR pressure probe (independent of SRAM, 0-ULP unchanged outputs).
  float gx0 = 0.0f, gx1 = 0.0f, gx2 = 0.0f, gx3 = 0.0f, gx4 = 0.0f,
        gx5 = 0.0f, gx6 = 0.0f, gx7 = 0.0f, gx8 = 0.0f, gx9 = 0.0f,
        gx10 = 0.0f, gx11 = 0.0f, gx12 = 0.0f, gx13 = 0.0f, gx14 = 0.0f,
        gx15 = 0.0f, gx16 = 0.0f, gx17 = 0.0f, gx18 = 0.0f, gx19 = 0.0f,
        gx20 = 0.0f, gx21 = 0.0f, gx22 = 0.0f, gx23 = 0.0f;
  if constexpr (BumpGpr) {
    const float seed = float(tid + dp.total_verify_rows) * 1.0e-5f;
    gx0 = seed + r0_s0; gx1 = seed * 2.0f + r0_s1;
    gx2 = seed * 3.0f + r0_s2; gx3 = seed * 4.0f + r0_s3;
    gx4 = seed * 5.0f + r1_s0; gx5 = seed * 6.0f + r1_s1;
    gx6 = seed * 7.0f + r1_s2; gx7 = seed * 8.0f + r1_s3;
    gx8 = seed * 9.0f + r2_s0; gx9 = seed * 10.0f + r2_s1;
    gx10 = seed * 11.0f + r2_s2; gx11 = seed * 12.0f + r2_s3;
    gx12 = seed * 13.0f + r3_s0; gx13 = seed * 14.0f + r3_s1;
    gx14 = seed * 15.0f + r3_s2; gx15 = seed * 16.0f + r3_s3;
    gx16 = seed * 17.0f + float(value_head); gx17 = seed * 18.0f + float(slice);
    gx18 = seed * 19.0f + float(q_head_offset); gx19 = seed * 20.0f + float(k_head_offset);
    gx20 = seed * 21.0f + float(v_head_offset); gx21 = seed * 22.0f + float(pending_n);
    gx22 = seed * 23.0f + float(T); gx23 = seed * 24.0f + float(row_b);
  }

  if (pending_n > 0u) {
    for (uint s = 0u; s < pending_n; ++s) {
      const uint node = tg_prev_path[s];
      const float dec = tg_prev_decays[s];
      const ulong pk_off =
          ulong(node) * ulong(key_width) + q_head_offset + ulong(lane);
      const float pk0 = prev_keys[pk_off + 0u];
      const float pk1 = prev_keys[pk_off + 32u];
      const float pk2 = prev_keys[pk_off + 64u];
      const float pk3 = prev_keys[pk_off + 96u];
      const float4 pd =
          *reinterpret_cast<threadgroup const float4 *>(tg_prev_deltas + s * 16u + r_tg);
      r0_s0 = fma(pk0, pd.x, r0_s0 * dec);
      r0_s1 = fma(pk1, pd.x, r0_s1 * dec);
      r0_s2 = fma(pk2, pd.x, r0_s2 * dec);
      r0_s3 = fma(pk3, pd.x, r0_s3 * dec);
      r1_s0 = fma(pk0, pd.y, r1_s0 * dec);
      r1_s1 = fma(pk1, pd.y, r1_s1 * dec);
      r1_s2 = fma(pk2, pd.y, r1_s2 * dec);
      r1_s3 = fma(pk3, pd.y, r1_s3 * dec);
      r2_s0 = fma(pk0, pd.z, r2_s0 * dec);
      r2_s1 = fma(pk1, pd.z, r2_s1 * dec);
      r2_s2 = fma(pk2, pd.z, r2_s2 * dec);
      r2_s3 = fma(pk3, pd.z, r2_s3 * dec);
      r3_s0 = fma(pk0, pd.w, r3_s0 * dec);
      r3_s1 = fma(pk1, pd.w, r3_s1 * dec);
      r3_s2 = fma(pk2, pd.w, r3_s2 * dec);
      r3_s3 = fma(pk3, pd.w, r3_s3 * dec);
    }
    auto store_state4 = [&](device float *dst, float s0, float s1, float s2,
                            float s3) {
      dst[lane + 0u] = s0;
      dst[lane + 32u] = s1;
      dst[lane + 64u] = s2;
      dst[lane + 96u] = s3;
    };
    store_state4(st0, r0_s0, r0_s1, r0_s2, r0_s3);
    store_state4(st1, r1_s0, r1_s1, r1_s2, r1_s3);
    store_state4(st2, r2_s0, r2_s1, r2_s2, r2_s3);
    store_state4(st3, r3_s0, r3_s1, r3_s2, r3_s3);
  }

  for (uint u = 0u; u < T; ++u) {
    const uint row_off = u * 128u;
    const float nk0 = float(tg_k[row_off + lane + 0u]);
    const float nk1 = float(tg_k[row_off + lane + 32u]);
    const float nk2 = float(tg_k[row_off + lane + 64u]);
    const float nk3 = float(tg_k[row_off + lane + 96u]);

    if constexpr (BumpGpr) {
      const float u_f = float(u);
      gx0 = fma(gx0, 0.999f, nk0); gx1 = fma(gx1, 0.998f, nk1);
      gx2 = fma(gx2, 0.997f, nk2); gx3 = fma(gx3, 0.996f, nk3);
      gx4 = fma(gx4, 0.995f, u_f); gx5 = fma(gx5, 0.994f, nk0);
      gx6 = fma(gx6, 0.993f, nk1); gx7 = fma(gx7, 0.992f, nk2);
      gx8 = fma(gx8, 0.991f, nk3); gx9 = fma(gx9, 0.990f, u_f);
      gx10 = fma(gx10, 0.989f, nk0); gx11 = fma(gx11, 0.988f, nk1);
      gx12 = fma(gx12, 0.987f, nk2); gx13 = fma(gx13, 0.986f, nk3);
      gx14 = fma(gx14, 0.985f, u_f); gx15 = fma(gx15, 0.984f, nk0);
      gx16 = fma(gx16, 0.983f, nk1); gx17 = fma(gx17, 0.982f, nk2);
      gx18 = fma(gx18, 0.981f, nk3); gx19 = fma(gx19, 0.980f, u_f);
      gx20 = fma(gx20, 0.979f, nk0); gx21 = fma(gx21, 0.978f, nk1);
      gx22 = fma(gx22, 0.977f, nk2); gx23 = fma(gx23, 0.976f, nk3);
    }

    float m0 = fma(r0_s0, nk0, 0.0f);
    m0 = fma(r0_s1, nk1, m0);
    m0 = fma(r0_s2, nk2, m0);
    m0 = fma(r0_s3, nk3, m0);
    const float ms0 = simd_sum(m0);

    float m1 = fma(r1_s0, nk0, 0.0f);
    m1 = fma(r1_s1, nk1, m1);
    m1 = fma(r1_s2, nk2, m1);
    m1 = fma(r1_s3, nk3, m1);
    const float ms1 = simd_sum(m1);

    float m2 = fma(r2_s0, nk0, 0.0f);
    m2 = fma(r2_s1, nk1, m2);
    m2 = fma(r2_s2, nk2, m2);
    m2 = fma(r2_s3, nk3, m2);
    const float ms2 = simd_sum(m2);

    float m3 = fma(r3_s0, nk0, 0.0f);
    m3 = fma(r3_s1, nk1, m3);
    m3 = fma(r3_s2, nk2, m3);
    m3 = fma(r3_s3, nk3, m3);
    const float ms3 = simd_sum(m3);

    if (lane == 0u) {
      const float db = tg_decay_base[u];
      float4 mem4 = float4(ms0, ms1, ms2, ms3) * db;
      uint mask = tg_anc[u] & ~(1u << u);
      while (mask != 0u) {
        const uint a_idx = ctz(mask);
        mask &= (mask - 1u);
        const float wkk = tg_wkk[a_idx * 8u + u];
        const float4 da = *reinterpret_cast<threadgroup const float4 *>(
            tg_prev_deltas + a_idx * 16u + r_tg);
        mem4 = fma(da, float4(wkk), mem4);
      }
      const float4 v4 =
          *reinterpret_cast<threadgroup const float4 *>(tg_v + u * kRowsPerTg + r_tg);
      const float4 d4 = (v4 - mem4) * tg_beta[u];
      *reinterpret_cast<threadgroup float4 *>(tg_prev_deltas + u * 16u + r_tg) = d4;
      *reinterpret_cast<device float4 *>(
          write_deltas + ulong(u) * value_width + ulong(row_b)) = d4;
    }

    const float nq0 = float(tg_q[row_off + lane + 0u]);
    const float nq1 = float(tg_q[row_off + lane + 32u]);
    const float nq2 = float(tg_q[row_off + lane + 64u]);
    const float nq3 = float(tg_q[row_off + lane + 96u]);

    float p0 = fma(r0_s0, nq0, 0.0f);
    p0 = fma(r0_s1, nq1, p0);
    p0 = fma(r0_s2, nq2, p0);
    p0 = fma(r0_s3, nq3, p0);
    const float ps0 = simd_sum(p0);

    float p1 = fma(r1_s0, nq0, 0.0f);
    p1 = fma(r1_s1, nq1, p1);
    p1 = fma(r1_s2, nq2, p1);
    p1 = fma(r1_s3, nq3, p1);
    const float ps1 = simd_sum(p1);

    float p2 = fma(r2_s0, nq0, 0.0f);
    p2 = fma(r2_s1, nq1, p2);
    p2 = fma(r2_s2, nq2, p2);
    p2 = fma(r2_s3, nq3, p2);
    const float ps2 = simd_sum(p2);

    float p3 = fma(r3_s0, nq0, 0.0f);
    p3 = fma(r3_s1, nq1, p3);
    p3 = fma(r3_s2, nq2, p3);
    p3 = fma(r3_s3, nq3, p3);
    const float ps3 = simd_sum(p3);

    if (lane == 0u) {
      const float db = tg_decay_base[u];
      float4 pr4 = float4(ps0, ps1, ps2, ps3) * db;
      uint mask = tg_anc[u];
      while (mask != 0u) {
        const uint a_idx = ctz(mask);
        mask &= (mask - 1u);
        const float wkq = tg_wkq[u * 8u + a_idx];
        const float4 da = *reinterpret_cast<threadgroup const float4 *>(
            tg_prev_deltas + a_idx * 16u + r_tg);
        pr4 = fma(da, float4(wkq), pr4);
      }
      const bfloat p0_bf = bfloat(pr4.x);
      const bfloat p1_bf = bfloat(pr4.y);
      const bfloat p2_bf = bfloat(pr4.z);
      const bfloat p3_bf = bfloat(pr4.w);
      const ulong rec_base = slice_rec_u32_base +
                             ulong(u) * ulong(kTokRecU32Stride) +
                             ulong(r_tg >> 1u);
      const uint u0 = uint(as_type<ushort>(p0_bf)) |
                      (uint(as_type<ushort>(p1_bf)) << 16u);
      const uint u1 = uint(as_type<ushort>(p2_bf)) |
                      (uint(as_type<ushort>(p3_bf)) << 16u);
      atomic_store_explicit(&rec_scratch_u32[rec_base + 0ul], u0,
                            memory_order_relaxed);
      atomic_store_explicit(&rec_scratch_u32[rec_base + 1ul], u1,
                            memory_order_relaxed);
    }
  }

  if constexpr (BumpGpr) {
    if (dp.total_verify_rows == 0xFFFFFFFFu) {
      const float s = (gx0 + gx1 + gx2 + gx3 + gx4 + gx5 + gx6 + gx7) +
                      (gx8 + gx9 + gx10 + gx11 + gx12 + gx13 + gx14 + gx15) +
                      (gx16 + gx17 + gx18 + gx19 + gx20 + gx21 + gx22 + gx23);
      out_bf16[tid] = bfloat(s);
    }
  }
  if constexpr (PadWords > 0u) {
    if (dp.total_verify_rows == 0xFFFFFFFFu) {
      out_bf16[0] = bfloat(float(tg_pad[PadWords - 1u] + tg_pad[tid % PadWords]));
    }
  }

  if constexpr (DiagMode == 1) {
    if (dp.total_verify_rows == 0xFFFFFFFFu && tid == 0u) {
      out_bf16[0] = bfloat(float(z[0]) + float(norm_weight[0]) +
                           float(atomic_load_explicit(&done_buf[0], memory_order_relaxed)));
    }
    return;
  }

  if constexpr (DiagMode == 2) {
    if (dp.total_verify_rows == 0xFFFFFFFFu && tid == 0u) {
      out_bf16[0] = bfloat(float(atomic_load_explicit(&done_buf[0], memory_order_relaxed)));
    }
    // No cross-TG sync: slice 0 runs exact Phase 2 RMSNorm + SigmoidGate.
    if (slice != 0u) {
      return;
    }
  } else {
    // Phase 2: Last-slice fan-in + parallel 4-SG RMSNorm + SigmoidGate.
    threadgroup_barrier(mem_flags::mem_device);
    if (sg == 0u && lane == 0u) {
      device atomic_uint *head_done = &done_buf[ulong(value_head) * 32ul];
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
      const uint prev_h = atomic_fetch_add_explicit(
          head_done, 1u, memory_order_acq_rel, mem_flags::mem_device);
#else
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                          thread_scope_device);
      const uint prev_h =
          atomic_fetch_add_explicit(head_done, 1u, memory_order_relaxed);
#endif
      if (prev_h == kSlices - 1u) {
        atomic_store_explicit(head_done, 0u, memory_order_relaxed);
        tg_is_last_head = 1u;
      } else {
        tg_is_last_head = 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_is_last_head == 0u) {
      return;
    }
#if !defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
#endif
  }

  constexpr uint kSliceShift = 4u;
  constexpr uint kSliceMask = kRowsPerTg - 1u;
  const ulong head_slice0 = ulong(value_head) * ulong(kSlices);
  const float nw0 = float(norm_weight[lane + 0u]);
  const float nw1 = float(norm_weight[lane + 32u]);
  const float nw2 = float(norm_weight[lane + 64u]);
  const float nw3 = float(norm_weight[lane + 96u]);

  for (uint tok = sg; tok < T; tok += 4u) {
    const ulong tok_head_off =
        ulong(tok) * value_width + ulong(value_head) * 128ul;
    auto load_rec = [&](uint feature) -> float {
      const uint sl = feature >> kSliceShift;
      const uint off = (feature & kSliceMask) >> 1u;
      const ulong idx = (head_slice0 + ulong(sl)) * ulong(kSliceRecU32Stride) +
                        ulong(tok) * ulong(kTokRecU32Stride) + ulong(off);
      const uint u =
          atomic_load_explicit(&rec_scratch_u32[idx], memory_order_relaxed);
      return float(as_type<bfloat>(
          ushort((feature & 1u) ? (u >> 16u) : (u & 0xFFFFu))));
    };
    const float rv0 = load_rec(lane + 0u);
    const float rv1 = load_rec(lane + 32u);
    const float rv2 = load_rec(lane + 64u);
    const float rv3 = load_rec(lane + 96u);
    float square_sum = fma(rv0, rv0, 0.0f);
    square_sum = fma(rv1, rv1, square_sum);
    square_sum = fma(rv2, rv2, square_sum);
    square_sum = fma(rv3, rv3, square_sum);
    const float inverse =
        rsqrt(simd_sum(square_sum) / 128.0f + params.epsilon);
    device const bfloat *gate = z + tok_head_off;
    auto write_feat = [&](uint feature, float rv, float nw) {
      const float gate_value = float(gate[feature]);
      const float normalized = float(bfloat(rv * inverse * nw));
      const float gated_val = normalized / (1.0f + exp(-gate_value));
      out_bf16[tok_head_off + feature] = bfloat(gated_val);
    };
    write_feat(lane + 0u, rv0, nw0);
    write_feat(lane + 32u, rv1, nw1);
    write_feat(lane + 64u, rv2, nw2);
    write_feat(lane + 96u, rv3, nw3);
  }
}

#define DEFINE_GDN_S95A_VARIANT(NAME, QK_T, DIAG_MODE, BUMP_GPR, PAD_WORDS)   \
  [[max_total_threads_per_threadgroup(128)]]                                   \
  kernel void NAME(                                                            \
      device const bfloat *qkv [[buffer(0)]],                                  \
      device const bfloat *conv_weight [[buffer(1)]],                          \
      device const bfloat *history [[buffer(2)]],                              \
      device const bfloat *a [[buffer(3)]],                                    \
      device const bfloat *b [[buffer(4)]],                                    \
      device const bfloat *a_log [[buffer(5)]],                                \
      device const bfloat *dt_bias [[buffer(6)]],                              \
      device float *state [[buffer(7)]],                                       \
      device const bfloat *z [[buffer(8)]],                                    \
      device const bfloat *norm_weight [[buffer(9)]],                          \
      device bfloat *output [[buffer(10)]],                                    \
      device bfloat *replay_qkv [[buffer(11)]],                                \
      device float *replay_keys [[buffer(12)]],                                \
      device float *replay_decays [[buffer(13)]],                              \
      device float *replay_deltas [[buffer(14)]],                              \
      device atomic_uint *rec_scratch_u32 [[buffer(15)]],                      \
      device atomic_uint *done_buf [[buffer(16)]],                             \
      device const SpecTreeRow *tree_rows [[buffer(17)]],                      \
      device const uint *accepted_path_slots [[buffer(18)]],                   \
      constant GdnLayerParams &params [[buffer(19)]],                          \
      constant GdnTreeDeferredParams &dp [[buffer(20)]],                       \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint3 tg_position [[threadgroup_position_in_grid]]) {                    \
    threadgroup QK_T tg_q[8u * 128u];                                          \
    threadgroup QK_T tg_k[8u * 128u];                                          \
    threadgroup float tg_v[8u * 16u];                                          \
    threadgroup float tg_prev_deltas[16u * 16u];                               \
    threadgroup float tg_wkk[8u * 8u];                                         \
    threadgroup float tg_wkq[8u * 8u];                                         \
    threadgroup float tg_dm[8u * 8u];                                          \
    threadgroup float tg_decay[8];                                             \
    threadgroup float tg_beta[8];                                              \
    threadgroup float tg_decay_base[8];                                        \
    threadgroup float tg_prev_decays[16];                                      \
    threadgroup uint tg_anc[8];                                                \
    threadgroup uint tg_prev_path[16];                                         \
    threadgroup ushort tg_par[8];                                              \
    threadgroup uint tg_is_last_head;                                          \
    threadgroup uint tg_pad[(PAD_WORDS) > 0u ? (PAD_WORDS) : 1u];              \
    gdn_s95a_tree8_impl<QK_T, DIAG_MODE, BUMP_GPR, PAD_WORDS>(                 \
        qkv, conv_weight, history, a, b, a_log, dt_bias, state, z,             \
        norm_weight, output, replay_qkv, replay_keys, replay_decays,           \
        replay_deltas, rec_scratch_u32, done_buf, tree_rows,                   \
        accepted_path_slots, params, dp, tg_q, tg_k, tg_v, tg_prev_deltas,     \
        tg_wkk, tg_wkq, tg_dm, tg_decay, tg_beta, tg_decay_base,               \
        tg_prev_decays, tg_anc, tg_prev_path, tg_par, tg_is_last_head, tg_pad, \
        lane, sg, tg_position);                                                \
  }

// Note: tg_pad has size 1u (4 B) when PAD_WORDS == 0u, unused & stripped by compiler.
DEFINE_GDN_S95A_VARIANT(gdn_s95a_prod,           float,  0, false, 0u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_sram_6688,      bfloat, 0, false, 0u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_sram_8k,        bfloat, 0, false, 376u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_sram_10k,       bfloat, 0, false, 888u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_sram_12k,       float,  0, false, 376u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_sram_16k,       float,  0, false, 1400u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_sram_20k,       float,  0, false, 2424u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_sram_24k,       float,  0, false, 3448u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_sram_28k,       float,  0, false, 4472u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_sram_32k,       float,  0, false, 5496u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_gpr_high,       float,  0, true,  0u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_no_phase2,      float,  1, false, 0u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_no_sync_phase2, float,  2, false, 0u)
DEFINE_GDN_S95A_VARIANT(gdn_s95a_phase0_only,    float,  3, false, 0u)

#undef DEFINE_GDN_S95A_VARIANT

[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_s95a_state_rw_floor(
    device float *state [[buffer(0)]],
    device float *sink [[buffer(1)]],
    constant GdnLayerParams &params [[buffer(2)]],
    constant GdnTreeDeferredParams &dp [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_position [[threadgroup_position_in_grid]]) {
  const uint slice = tg_position.x;
  const uint value_head = tg_position.y;
  if (value_head >= params.value_heads || slice >= 8u) {
    return;
  }
  const uint row_b = value_head * 128u + slice * 16u + sg * 4u;
  device float *st0 = state + ulong(row_b + 0u) * 128ul;
  device float *st1 = state + ulong(row_b + 1u) * 128ul;
  device float *st2 = state + ulong(row_b + 2u) * 128ul;
  device float *st3 = state + ulong(row_b + 3u) * 128ul;
  float r0_s0 = st0[lane], r0_s1 = st0[lane + 32u], r0_s2 = st0[lane + 64u], r0_s3 = st0[lane + 96u];
  float r1_s0 = st1[lane], r1_s1 = st1[lane + 32u], r1_s2 = st1[lane + 64u], r1_s3 = st1[lane + 96u];
  float r2_s0 = st2[lane], r2_s1 = st2[lane + 32u], r2_s2 = st2[lane + 64u], r2_s3 = st2[lane + 96u];
  float r3_s0 = st3[lane], r3_s1 = st3[lane + 32u], r3_s2 = st3[lane + 64u], r3_s3 = st3[lane + 96u];
  if (dp.pending_count > 0u) {
    const float dec = 0.999f;
    st0[lane] = r0_s0 * dec; st0[lane + 32u] = r0_s1 * dec; st0[lane + 64u] = r0_s2 * dec; st0[lane + 96u] = r0_s3 * dec;
    st1[lane] = r1_s0 * dec; st1[lane + 32u] = r1_s1 * dec; st1[lane + 64u] = r1_s2 * dec; st1[lane + 96u] = r1_s3 * dec;
    st2[lane] = r2_s0 * dec; st2[lane + 32u] = r2_s1 * dec; st2[lane + 64u] = r2_s2 * dec; st2[lane + 96u] = r2_s3 * dec;
    st3[lane] = r3_s0 * dec; st3[lane + 32u] = r3_s1 * dec; st3[lane + 64u] = r3_s2 * dec; st3[lane + 96u] = r3_s3 * dec;
  } else {
    float s = (r0_s0 + r0_s1 + r0_s2 + r0_s3) +
              (r1_s0 + r1_s1 + r1_s2 + r1_s3) +
              (r2_s0 + r2_s1 + r2_s2 + r2_s3) +
              (r3_s0 + r3_s1 + r3_s2 + r3_s3);
    s = simd_sum(s);
    if (lane == 0u && dp.total_verify_rows == 0xFFFFFFFFu) {
      sink[(value_head * 8u + slice) * 4u + sg] = s;
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_s95a_l2_flush(device uint4 *buf [[buffer(0)]],
                              constant uint &n_vec4 [[buffer(1)]],
                              uint gid [[thread_position_in_grid]]) {
  if (gid >= n_vec4) {
    return;
  }
  uint4 v = buf[gid];
  buf[gid] = v + uint4(1u);
}

[[max_total_threads_per_threadgroup(1)]]
kernel void gdn_s95a_dummy_barrier(device uint *sink [[buffer(0)]],
                                   constant uint &tag [[buffer(1)]],
                                   uint gid [[thread_position_in_grid]]) {
  if (gid == 0u) {
    sink[0] = sink[0] + tag;
  }
}

[[max_total_threads_per_threadgroup(1)]]
kernel void gdn_s95a_check_atomic_macro(device uint *out [[buffer(0)]],
                                        uint gid [[thread_position_in_grid]]) {
  if (gid == 0u) {
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
    out[0] = 1u;
#else
    out[0] = 0u;
#endif
  }
}
