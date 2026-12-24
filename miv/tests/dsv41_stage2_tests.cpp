#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "omlx_m5/artifact.h"
#include "omlx_m5/deepseek_v41_forward.h"
#include "omlx_m5/metal.h"

namespace {

using namespace omlx::m5::dsv41;

void expect(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
  expect(a.size() == b.size(), "size mismatch in max_abs_diff");
  float m = 0.0F;
  for (std::size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

float det_val(std::size_t idx, float scale = 0.08F) {
  const auto x = static_cast<float>((idx * 17U + 5U) % 97U) - 48.0F;
  return x * (scale / 48.0F);
}

std::vector<float> make_vec(std::size_t n, float scale = 0.08F,
                            std::size_t salt = 0) {
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = det_val(i * 13U + salt * 7U + 3U, scale);
  }
  return out;
}

LinearWeight make_linear(std::int32_t out_f, std::int32_t in_f,
                         float scale = 0.06F, std::size_t salt = 0) {
  LinearWeight w;
  w.out_features = out_f;
  w.in_features = in_f;
  w.weight =
      make_vec(static_cast<std::size_t>(out_f * in_f), scale, salt + 1U);
  return w;
}

// Reference decoders matching deepseek_v41_engram.metal and
// deepseek_v41_mla_csa2.metal to 0-ULP / <1e-5.
float decode_f8_e4m3fn_ref(std::uint8_t bits) noexcept {
  const std::uint32_t sign = (bits >> 7U) & 1U;
  const std::uint32_t exp = (bits >> 3U) & 0xFU;
  const std::uint32_t man = bits & 0x7U;
  if (exp == 0xFU && man == 0x7U) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  float val = 0.0F;
  if (exp == 0U) {
    val = std::ldexp(static_cast<float>(man) / 8.0F, -6);
  } else {
    val = std::ldexp(1.0F + static_cast<float>(man) / 8.0F,
                     static_cast<int>(exp) - 7);
  }
  return sign ? -val : val;
}

float decode_ue8m0_ref(std::uint8_t bits) noexcept {
  if (bits == 0xFFU) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const std::uint32_t f32_bits =
      (bits == 0U) ? 0x00400000U : (static_cast<std::uint32_t>(bits) << 23U);
  return std::bit_cast<float>(f32_bits);
}

void test_metal_kernels(const std::filesystem::path &metal_dir) {
  auto ctx = omlx::m5::MetalContext::create();
  DeepSeekV41MetalRunner runner(ctx, metal_dir);

  // 1. hc_split_sinkhorn + hc_pre + hc_post
  {
    const std::uint32_t n = 5;
    const std::uint32_t hc = 4;
    const std::uint32_t d = 16;
    const std::uint32_t iters = 20;
    const float eps = 1.0e-6F;
    const auto mixes = make_vec(n * (2U + hc) * hc, 0.4F, 11);
    const std::vector<float> hc_scale = {0.2F, 0.3F, 0.15F};
    const auto hc_base = make_vec((2U + hc) * hc, 0.1F, 13);

    std::vector<float> pre_gpu, post_gpu, comb_gpu;
    runner.hc_split_sinkhorn(mixes, hc_scale, hc_base, n, hc, iters, eps,
                             pre_gpu, post_gpu, comb_gpu);

    // CPU reference
    std::vector<float> pre_cpu(n * hc), post_cpu(n * hc),
        comb_cpu(n * hc * hc);
    for (std::uint32_t r = 0; r < n; ++r) {
      const std::uint32_t cols = (2U + hc) * hc;
      for (std::uint32_t i = 0; i < hc; ++i) {
        const float pv =
            mixes[r * cols + i] * hc_scale[0] + hc_base[i];
        const float pov =
            mixes[r * cols + hc + i] * hc_scale[1] + hc_base[hc + i];
        pre_cpu[r * hc + i] = 1.0F / (1.0F + std::exp(-pv)) + eps;
        post_cpu[r * hc + i] = 2.0F / (1.0F + std::exp(-pov));
      }
      float mat[4][4]{};
      for (std::uint32_t i = 0; i < hc; ++i) {
        for (std::uint32_t j = 0; j < hc; ++j) {
          const float v = mixes[r * cols + (2U + i) * hc + j] * hc_scale[2] +
                          hc_base[(2U + i) * hc + j];
          mat[i][j] = std::exp(v);
        }
      }
      for (std::uint32_t j = 0; j < hc; ++j) {
        float col_sum = 0.0F;
        for (std::uint32_t i = 0; i < hc; ++i)
          col_sum += mat[i][j];
        for (std::uint32_t i = 0; i < hc; ++i)
          mat[i][j] /= (col_sum + eps);
      }
      for (std::uint32_t it = 1; it < iters; ++it) {
        for (std::uint32_t i = 0; i < hc; ++i) {
          float rs = 0.0F;
          for (std::uint32_t j = 0; j < hc; ++j)
            rs += mat[i][j];
          for (std::uint32_t j = 0; j < hc; ++j)
            mat[i][j] /= (rs + eps);
        }
        for (std::uint32_t j = 0; j < hc; ++j) {
          float cs = 0.0F;
          for (std::uint32_t i = 0; i < hc; ++i)
            cs += mat[i][j];
          for (std::uint32_t i = 0; i < hc; ++i)
            mat[i][j] /= (cs + eps);
        }
      }
      for (std::uint32_t i = 0; i < hc; ++i) {
        for (std::uint32_t j = 0; j < hc; ++j) {
          comb_cpu[r * hc * hc + i * hc + j] = mat[i][j];
        }
      }
    }
    expect(max_abs_diff(pre_gpu, pre_cpu) < 1e-5F, "hc_split_sinkhorn pre");
    expect(max_abs_diff(post_gpu, post_cpu) < 1e-5F, "hc_split_sinkhorn post");
    expect(max_abs_diff(comb_gpu, comb_cpu) < 1e-5F, "hc_split_sinkhorn comb");

    const auto x_stream = make_vec(n * hc * d, 0.5F, 17);
    const auto h_pre_gpu = runner.hc_pre(x_stream, pre_gpu, n, d, hc);
    std::vector<float> h_pre_cpu(n * d, 0.0F);
    for (std::uint32_t r = 0; r < n; ++r) {
      for (std::uint32_t col = 0; col < d; ++col) {
        float s = 0.0F;
        for (std::uint32_t c = 0; c < hc; ++c) {
          s += pre_cpu[r * hc + c] * x_stream[r * hc * d + c * d + col];
        }
        h_pre_cpu[r * d + col] = s;
      }
    }
    expect(max_abs_diff(h_pre_gpu, h_pre_cpu) < 1e-5F, "hc_pre parity");

    const auto x_sub = make_vec(n * d, 0.3F, 19);
    const auto h_post_gpu =
        runner.hc_post(x_sub, x_stream, post_gpu, comb_gpu, n, d, hc);
    std::vector<float> h_post_cpu(n * hc * d, 0.0F);
    for (std::uint32_t r = 0; r < n; ++r) {
      for (std::uint32_t c_out = 0; c_out < hc; ++c_out) {
        for (std::uint32_t col = 0; col < d; ++col) {
          float acc = post_cpu[r * hc + c_out] * x_sub[r * d + col];
          for (std::uint32_t c_in = 0; c_in < hc; ++c_in) {
            acc += comb_cpu[r * hc * hc + c_in * hc + c_out] *
                   x_stream[r * hc * d + c_in * d + col];
          }
          h_post_cpu[r * hc * d + c_out * d + col] = acc;
        }
      }
    }
    expect(max_abs_diff(h_post_gpu, h_post_cpu) < 1e-5F, "hc_post parity");
  }

  // 2. rope_interleaved (forward + inverse round-trip)
  {
    const std::uint32_t b = 2, s = 5, h = 4, stride = 12, rope_dim = 8;
    std::vector<float> cs;
    precompute_freqs_cos_sin(static_cast<std::int32_t>(rope_dim),
                             static_cast<std::int32_t>(s), 32, 10000.0, 1.0,
                             32.0, 1.0, cs);
    const auto x = make_vec(b * s * h * stride, 0.8F, 23);
    auto cpu_fwd = x;
    apply_rotary_interleaved_f32(cpu_fwd, cs, static_cast<std::int32_t>(b),
                                 static_cast<std::int32_t>(s),
                                 static_cast<std::int32_t>(h),
                                 static_cast<std::int32_t>(stride),
                                 static_cast<std::int32_t>(rope_dim), false);
    const auto gpu_fwd =
        runner.rope_interleaved(x, cs, b, s, h, stride, rope_dim, false);
    expect(max_abs_diff(gpu_fwd, cpu_fwd) < 1e-5F, "rope forward parity");

    const auto gpu_inv =
        runner.rope_interleaved(gpu_fwd, cs, b, s, h, stride, rope_dim, true);
    expect(max_abs_diff(gpu_inv, x) < 1e-5F, "rope inverse roundtrip");
  }

  // 3. sparse_attn (sink on & off + invalid -1 topk)
  {
    const std::uint32_t b = 1, s = 3, h = 4, d = 16, kv_len = 6, topk = 4;
    const auto q = make_vec(b * s * h * d, 0.5F, 31);
    const auto kv = make_vec(b * kv_len * d, 0.5F, 37);
    const std::vector<float> sink = {0.2F, -0.4F, 0.8F, 0.0F};
    const std::vector<std::int32_t> idxs = {
        0, -1, -1, -1,
        0, 1, 2, -1,
        1, 2, 4, 5,
    };
    const float sc = 1.0F / std::sqrt(static_cast<float>(d));
    for (bool dis : {false, true}) {
      const auto gpu =
          runner.sparse_attn(q, kv, sink, idxs, b, s, h, d, kv_len, topk, sc,
                             dis);
      std::vector<float> cpu(b * s * h * d, 0.0F);
      for (std::uint32_t sq = 0; sq < s; ++sq) {
        for (std::uint32_t hh = 0; hh < h; ++hh) {
          float mx = -1e30F;
          std::vector<float> scores(topk, -1e30F);
          for (std::uint32_t ti = 0; ti < topk; ++ti) {
            const std::int32_t kp = idxs[sq * topk + ti];
            if (kp < 0 || static_cast<std::uint32_t>(kp) >= kv_len)
              continue;
            float dot = 0.0F;
            for (std::uint32_t c = 0; c < d; ++c) {
              dot += q[(sq * h + hh) * d + c] * kv[kp * d + c];
            }
            dot *= sc;
            scores[ti] = dot;
            mx = std::max(mx, dot);
          }
          float sum_e = 0.0F;
          std::vector<float> acc(d, 0.0F);
          for (std::uint32_t ti = 0; ti < topk; ++ti) {
            const std::int32_t kp = idxs[sq * topk + ti];
            if (kp < 0 || static_cast<std::uint32_t>(kp) >= kv_len)
              continue;
            const float w = std::exp(scores[ti] - mx);
            sum_e += w;
            for (std::uint32_t c = 0; c < d; ++c) {
              acc[c] += w * kv[kp * d + c];
            }
          }
          const float sink_term = dis ? 0.0F : std::exp(sink[hh] - mx);
          const float denom = sum_e + sink_term;
          const float inv = (denom > 0.0F) ? (1.0F / denom) : 0.0F;
          for (std::uint32_t c = 0; c < d; ++c) {
            cpu[(sq * h + hh) * d + c] = acc[c] * inv;
          }
        }
      }
      expect(max_abs_diff(gpu, cpu) < 1e-5F, "sparse_attn parity");
    }
  }

  // 4. grouped_wo_a
  {
    const std::uint32_t n = 4, g = 2, gin = 12, r = 6;
    const auto o = make_vec(n * g * gin, 0.3F, 41);
    const auto woa = make_vec(g * r * gin, 0.2F, 43);
    const auto gpu = runner.grouped_wo_a(o, woa, n, g, gin, r);
    std::vector<float> cpu(n * g * r, 0.0F);
    for (std::uint32_t tok = 0; tok < n; ++tok) {
      for (std::uint32_t gg = 0; gg < g; ++gg) {
        for (std::uint32_t rr = 0; rr < r; ++rr) {
          float acc = 0.0F;
          for (std::uint32_t c = 0; c < gin; ++c) {
            acc += o[tok * g * gin + gg * gin + c] *
                   woa[(gg * r + rr) * gin + c];
          }
          cpu[tok * g * r + gg * r + rr] = acc;
        }
      }
    }
    expect(max_abs_diff(gpu, cpu) < 1e-5F, "grouped_wo_a parity");
  }

  // 5. fp4_kv_quant_dequant
  {
    const auto kv = make_vec(4 * 32, 1.5F, 47);
    const auto gpu = runner.fp4_kv_quant_dequant(kv);
    auto cpu = kv;
    fp4_act_quant_dequant_f32(cpu, 16, true);
    expect(max_abs_diff(gpu, cpu) < 1e-5F, "fp4_kv_quant_dequant parity");
  }

  // 6. moe_gate_route + clamped_swiglu
  {
    const std::uint32_t n = 4, ne = 8, tk = 3;
    const auto logits = make_vec(n * ne, 2.0F, 53);
    const auto bias = make_vec(ne, 0.3F, 59);
    const auto bias_vl = make_vec(ne, 0.7F, 61);
    const std::vector<std::uint8_t> imask = {0, 1, 0, 1};
    for (std::uint32_t sf = 0; sf <= 2; ++sf) {
      std::vector<std::int32_t> idxs;
      std::vector<float> wts;
      runner.moe_gate_route(logits, bias, bias_vl, imask, n, ne, tk, sf, true,
                            1.0F, 1.5F, idxs, wts);
      expect(idxs.size() == n * tk && wts.size() == n * tk, "moe sizes");
      for (std::uint32_t i = 0; i < n; ++i) {
        float wsum = 0.0F;
        for (std::uint32_t k = 0; k < tk; ++k) {
          expect(idxs[i * tk + k] >= 0 &&
                     static_cast<std::uint32_t>(idxs[i * tk + k]) < ne,
                 "moe expert range");
          wsum += wts[i * tk + k];
        }
        expect(std::fabs(wsum - 1.5F) < 1e-4F, "moe norm route scale sum");
      }
    }
    const auto gate = make_vec(6 * 12, 20.0F, 67);
    const auto up = make_vec(6 * 12, 20.0F, 71);
    const std::vector<float> rwt = {1.0F, 0.5F, 1.2F, 0.7F, 0.9F, 0.3F};
    const auto gpu = runner.clamped_swiglu(gate, up, rwt, 6, 12, 10.0F);
    std::vector<float> cpu(6 * 12, 0.0F);
    for (std::uint32_t r = 0; r < 6; ++r) {
      for (std::uint32_t c = 0; c < 12; ++c) {
        const std::size_t idx = r * 12 + c;
        const float gc = std::min(gate[idx], 10.0F);
        const float uc = std::clamp(up[idx], -10.0F, 10.0F);
        const float silu = gc / (1.0F + std::exp(-gc));
        cpu[idx] = rwt[r] * silu * uc;
      }
    }
    expect(max_abs_diff(gpu, cpu) < 1e-4F, "clamped_swiglu parity");
  }

  // 7. engram_dequant_fp8_row (0-ULP exact!) + engram_gate_inject
  {
    const std::uint32_t rows = 3;
    std::vector<std::uint8_t> packed(rows * 264U, 0U);
    std::vector<float> cpu_dequant(rows * 256U, 0.0F);
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t g = 0; g < 8U; ++g) {
        const std::uint8_t sc = static_cast<std::uint8_t>(120U + (r * 3U + g));
        packed[r * 264U + 256U + g] = sc;
        const float sf = decode_ue8m0_ref(sc);
        for (std::uint32_t j = 0; j < 32U; ++j) {
          const std::uint32_t c = g * 32U + j;
          std::uint8_t code =
              static_cast<std::uint8_t>((c * 7U + r * 19U) & 0xFFU);
          if ((code & 0x7FU) == 0x7FU)
            code ^= 1U; // avoid NaN
          packed[r * 264U + c] = code;
          cpu_dequant[r * 256U + c] = decode_f8_e4m3fn_ref(code) * sf;
        }
      }
    }
    const auto gpu_dequant = runner.engram_dequant_fp8_row(packed, rows);
    for (std::size_t i = 0; i < cpu_dequant.size(); ++i) {
      expect(std::bit_cast<std::uint32_t>(gpu_dequant[i]) ==
                 std::bit_cast<std::uint32_t>(cpu_dequant[i]),
             "engram_dequant_fp8_row must be 0-ULP bit exact");
    }

    const std::uint32_t n = 4, hc = 4, dim = 16;
    const auto h = make_vec(n * hc * dim, 0.8F, 73);
    const auto key = make_vec(n * hc * dim, 0.6F, 79);
    const auto val = make_vec(n * dim, 0.5F, 83);
    const auto qw = make_vec(hc * dim, 0.9F, 89);
    const auto kw = make_vec(hc * dim, 0.9F, 97);
    const std::vector<std::uint8_t> tmask = {1, 0, 1, 0};
    for (bool dis : {false, true}) {
      const auto gpu = runner.engram_gate_inject(h, key, val, qw, kw, tmask,
                                                 n, hc, dim, 1e-20F, dis);
      std::vector<float> cpu(h.begin(), h.end());
      for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t c = 0; c < hc; ++c) {
          float sqh = 0.0F, sqk = 0.0F;
          for (std::uint32_t col = 0; col < dim; ++col) {
            const float hv = h[t * hc * dim + c * dim + col];
            const float kvv = key[t * hc * dim + c * dim + col];
            sqh += hv * hv;
            sqk += kvv * kvv;
          }
          const float r_h = 1.0F / std::sqrt(sqh / dim + 1e-20F);
          const float r_k = 1.0F / std::sqrt(sqk / dim + 1e-20F);
          float dot = 0.0F;
          for (std::uint32_t col = 0; col < dim; ++col) {
            const float qv = h[t * hc * dim + c * dim + col] * r_h *
                             qw[c * dim + col];
            const float kv_ = key[t * hc * dim + c * dim + col] * r_k *
                              kw[c * dim + col];
            dot += qv * kv_;
          }
          dot /= std::sqrt(static_cast<float>(dim));
          const float mag = std::sqrt(std::max(std::fabs(dot), 1.0e-6F));
          const float gated = dis ? dot : std::copysign(mag, dot);
          const float alpha =
              (tmask[t] == 0U) ? 0.0F : (1.0F / (1.0F + std::exp(-gated)));
          for (std::uint32_t col = 0; col < dim; ++col) {
            cpu[t * hc * dim + c * dim + col] =
                h[t * hc * dim + c * dim + col] + alpha * val[t * dim + col];
          }
        }
      }
      expect(max_abs_diff(gpu, cpu) < 1e-5F, "engram_gate_inject parity");
    }
  }
}

DeepSeekV41Config make_tiny_cfg() {
  DeepSeekV41Config c;
  c.vocab_size = 64;
  c.hidden_size = 16;
  c.moe_intermediate_size = 24;
  c.num_hidden_layers = 4;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 1;
  c.head_dim = 32;
  c.qk_rope_head_dim = 8;
  c.q_lora_rank = 8;
  c.o_lora_rank = 6;
  c.o_groups = 2;
  c.rms_norm_eps = 1e-20;
  c.swiglu_limit = 0.05; // tight to verify non-trivial clipping
  c.sliding_window = 4;
  c.n_routed_experts = 6;
  c.num_experts_per_tok = 2;
  c.scoring_func = "sqrtsoftplus";
  c.gate_temp = 1.0;
  c.norm_topk_prob = true;
  c.routed_scaling_factor = 1.5;
  c.compress_ratios = {0, 2, 2, 0};
  c.kv_source_layer_ids = {1};
  c.index_source_layer_ids = {1, 2};
  c.index_n_heads = 2;
  c.index_head_dim = 32;
  c.index_topk = 4;
  c.candidate_source_layer_id = 1;
  c.candidate_block_size = 2;
  c.candidate_topk_blocks = 2;
  c.hc_mult = 4;
  c.hc_sinkhorn_iters = 20;
  c.hc_eps = 1e-6;
  c.engram_layer_ids = {1};
  c.engram_num_embeddings = {128};
  c.engram_max_ngram_size = 3;
  c.engram_n_heads = 2;
  c.engram_head_dim = 8;
  c.engram_pad_token_id = 2;
  c.engram_compressed_vocab_size = 48;
  c.num_nextn_predict_layers = 2;
  c.dspark_block_size = 3;
  c.dspark_noise_token_id = 1;
  c.dspark_target_layer_ids = {2, 3};
  c.dspark_markov_rank = 6;
  c.dspark_n_routed_experts = 4;
  c.dspark_num_experts_per_tok = 2;
  c.vision_enabled = true;
  c.vision_num_layers = 2;
  c.vision_hidden_size = 16;
  c.vision_num_heads = 2;
  c.vision_intermediate_size = 24;
  c.vision_patch_size = 2;
  c.vision_downsample_ratio = 2;
  c.image_token_id = 60;
  c.max_batch_size = 2;
  c.max_seq_len = 64;
  return c;
}

LayerWeights make_layer_weights(const DeepSeekV41Config &c, std::int32_t l,
                                bool is_mtp, std::size_t salt) {
  LayerWeights lw;
  lw.attn_norm = make_vec(c.hidden_size, 0.5F, salt + 1);
  lw.ffn_norm = make_vec(c.hidden_size, 0.8F, salt + 2);
  const std::int32_t hc_rows = (2 + c.hc_mult) * c.hc_mult;
  lw.hc_attn_fn =
      make_vec(hc_rows * c.hc_mult * c.hidden_size, 0.08F, salt + 3);
  lw.hc_attn_base = make_vec(hc_rows, 0.05F, salt + 4);
  lw.hc_attn_scale = {0.2F, 0.25F, 0.15F};
  lw.hc_ffn_fn =
      make_vec(hc_rows * c.hc_mult * c.hidden_size, 0.08F, salt + 5);
  lw.hc_ffn_base = make_vec(hc_rows, 0.05F, salt + 6);
  lw.hc_ffn_scale = {0.2F, 0.25F, 0.15F};
  lw.wq_a = make_linear(c.q_lora_rank, c.hidden_size, 0.35F, salt + 7);
  lw.q_norm = make_vec(c.q_lora_rank, 0.25F, salt + 8);
  lw.wq_b = make_linear(c.num_attention_heads * c.head_dim, c.q_lora_rank,
                        0.35F, salt + 9);
  lw.wkv = make_linear(c.head_dim, c.hidden_size, 0.35F, salt + 10);
  lw.kv_norm = make_vec(c.head_dim, 0.25F, salt + 11);
  const std::int32_t gin =
      (c.num_attention_heads * c.head_dim) / c.o_groups;
  lw.wo_a = make_linear(c.o_groups * c.o_lora_rank, gin, 0.35F, salt + 12);
  lw.wo_b = make_linear(c.hidden_size, c.o_groups * c.o_lora_rank, 0.35F,
                        salt + 13);
  lw.attn_sink = make_vec(c.num_attention_heads, 0.6F, salt + 14);
  const std::int32_t ne =
      is_mtp ? c.dspark_n_routed_experts : c.n_routed_experts;
  lw.gate.weight = make_linear(ne, c.hidden_size, 0.2F, salt + 15);
  lw.gate.bias = make_vec(ne, 0.1F, salt + 16);
  lw.gate.bias_vl = make_vec(ne, 0.2F, salt + 17);
  lw.experts.resize(static_cast<std::size_t>(ne));
  for (std::int32_t e = 0; e < ne; ++e) {
    lw.experts[e].w1 =
        make_linear(c.moe_intermediate_size, c.hidden_size, 0.4F,
                    salt + 20 + static_cast<std::size_t>(e) * 3);
    lw.experts[e].w2 =
        make_linear(c.hidden_size, c.moe_intermediate_size, 0.4F,
                    salt + 21 + static_cast<std::size_t>(e) * 3);
    lw.experts[e].w3 =
        make_linear(c.moe_intermediate_size, c.hidden_size, 0.4F,
                    salt + 22 + static_cast<std::size_t>(e) * 3);
  }
  lw.shared_experts.w1 =
      make_linear(c.moe_intermediate_size, c.hidden_size, 0.4F, salt + 90);
  lw.shared_experts.w2 =
      make_linear(c.hidden_size, c.moe_intermediate_size, 0.4F, salt + 91);
  lw.shared_experts.w3 =
      make_linear(c.moe_intermediate_size, c.hidden_size, 0.4F, salt + 92);

  if (!is_mtp) {
    if (std::find(c.kv_source_layer_ids.begin(), c.kv_source_layer_ids.end(),
                  l) != c.kv_source_layer_ids.end()) {
      CompressorWeights cp;
      cp.norm = make_vec(c.head_dim, 0.25F, salt + 100);
      cp.wkv = make_linear(c.head_dim, c.hidden_size, 0.35F, salt + 101);
      if (c.compress_ratios.at(l) > 1) {
        cp.wgate = make_linear(c.head_dim, c.hidden_size, 0.35F, salt + 102);
      }
      lw.compressor = std::move(cp);
    }
    const bool is_kv_src =
        std::find(c.kv_source_layer_ids.begin(), c.kv_source_layer_ids.end(),
                  l) != c.kv_source_layer_ids.end();
    const bool is_idx_src =
        std::find(c.index_source_layer_ids.begin(),
                  c.index_source_layer_ids.end(), l) !=
        c.index_source_layer_ids.end();
    if (is_kv_src || is_idx_src) {
      IndexerWeights ix;
      ix.wq_b = make_linear(c.index_n_heads * c.index_head_dim, c.q_lora_rank,
                            0.35F, salt + 110);
      ix.weights_proj =
          make_linear(c.index_n_heads, c.hidden_size, 0.35F, salt + 111);
      if (is_kv_src) {
        ix.wk = make_linear(c.index_head_dim, c.head_dim, 0.35F, salt + 112);
        ix.k_norm = make_vec(c.index_head_dim, 0.25F, salt + 113);
      }
      lw.indexer = std::move(ix);
    }
    const auto eit =
        std::find(c.engram_layer_ids.begin(), c.engram_layer_ids.end(), l);
    if (eit != c.engram_layer_ids.end()) {
      const auto eidx =
          static_cast<std::size_t>(eit - c.engram_layer_ids.begin());
      EngramWeights ew;
      ew.num_embeddings = c.engram_num_embeddings.at(eidx);
      ew.embed_f32 = make_vec(
          static_cast<std::size_t>(ew.num_embeddings * c.engram_head_dim),
          0.6F, salt + 120);
      const std::int32_t n_hash_cols =
          (c.engram_max_ngram_size - 1) * c.engram_n_heads;
      ew.wkv = make_linear(c.hidden_size * (c.hc_mult + 1),
                           n_hash_cols * c.engram_head_dim, 0.45F, salt + 121);
      ew.q_weight = make_vec(c.hc_mult * c.hidden_size, 0.7F, salt + 122);
      ew.k_weight = make_vec(c.hc_mult * c.hidden_size, 0.7F, salt + 123);
      lw.engram = std::move(ew);
    }
  }
  return lw;
}

DeepSeekV41Weights make_tiny_weights(const DeepSeekV41Config &c) {
  DeepSeekV41Weights w;
  w.embed = make_linear(c.vocab_size, c.hidden_size, 0.45F, 1);
  w.norm = make_vec(c.hidden_size, 0.2F, 2);
  w.head = make_linear(c.vocab_size, c.hidden_size, 0.45F, 3);
  w.layers.resize(static_cast<std::size_t>(c.num_hidden_layers));
  for (std::int32_t l = 0; l < c.num_hidden_layers; ++l) {
    w.layers[l] = make_layer_weights(c, l, false, 200U + static_cast<std::size_t>(l) * 200U);
  }
  w.mtp.resize(static_cast<std::size_t>(c.num_nextn_predict_layers));
  for (std::int32_t s = 0; s < c.num_nextn_predict_layers; ++s) {
    w.mtp[s].block = make_layer_weights(c, s, true, 2000U + static_cast<std::size_t>(s) * 200U);
    if (s == 0) {
      w.mtp[s].main_proj = make_linear(
          c.hidden_size,
          c.hidden_size * static_cast<std::int32_t>(c.dspark_target_layer_ids.size()),
          0.15F, 2500);
      w.mtp[s].main_norm = make_vec(c.hidden_size, 0.2F, 2501);
    }
    if (s == c.num_nextn_predict_layers - 1) {
      w.mtp[s].norm = make_vec(c.hidden_size, 0.2F, 2600);
      w.mtp[s].markov_embed =
          make_linear(c.vocab_size, c.dspark_markov_rank, 0.15F, 2601);
      w.mtp[s].markov_head =
          make_linear(c.vocab_size, c.dspark_markov_rank, 0.15F, 2602);
      w.mtp[s].confidence_proj =
          make_linear(1, c.hidden_size + c.dspark_markov_rank, 0.15F, 2603);
    }
  }
  VisionWeights vw;
  vw.patch_proj =
      make_linear(c.vision_hidden_size,
                  3 * c.vision_patch_size * c.vision_patch_size, 0.2F, 3000);
  vw.patch_bias = make_vec(c.vision_hidden_size, 0.05F, 3001);
  vw.blocks.resize(static_cast<std::size_t>(c.vision_num_layers));
  for (std::int32_t vb = 0; vb < c.vision_num_layers; ++vb) {
    auto &b = vw.blocks[vb];
    b.norm1 = make_vec(c.vision_hidden_size, 0.2F, 3100U + vb * 20U);
    b.wqkv = make_linear(3 * c.vision_hidden_size, c.vision_hidden_size, 0.15F,
                         3101U + vb * 20U);
    b.wqkv_bias = make_vec(3 * c.vision_hidden_size, 0.05F, 3102U + vb * 20U);
    b.wo = make_linear(c.vision_hidden_size, c.vision_hidden_size, 0.15F,
                       3103U + vb * 20U);
    b.wo_bias = make_vec(c.vision_hidden_size, 0.05F, 3104U + vb * 20U);
    b.norm2 = make_vec(c.vision_hidden_size, 0.2F, 3105U + vb * 20U);
    b.mlp_w1 = make_linear(2 * c.vision_intermediate_size, c.vision_hidden_size,
                           0.15F, 3106U + vb * 20U);
    b.mlp_w2 = make_linear(c.vision_hidden_size, c.vision_intermediate_size,
                           0.15F, 3107U + vb * 20U);
  }
  vw.norm = make_vec(c.vision_hidden_size, 0.2F, 3200);
  vw.aligner_w1 = make_linear(
      c.hidden_size,
      c.vision_hidden_size * c.vision_downsample_ratio * c.vision_downsample_ratio,
      0.15F, 3201);
  vw.aligner_w1_bias = make_vec(c.hidden_size, 0.05F, 3202);
  vw.aligner_w2 = make_linear(c.hidden_size, c.hidden_size, 0.15F, 3203);
  vw.aligner_w2_bias = make_vec(c.hidden_size, 0.05F, 3204);
  vw.image_start = make_vec(c.hidden_size, 0.15F, 3205);
  vw.image_end = make_vec(c.hidden_size, 0.15F, 3206);
  vw.image_newline = make_vec(c.hidden_size, 0.15F, 3207);
  w.vision = std::move(vw);
  w.engram_hash_table = build_engram_hash_table(c);
  return w;
}

void test_end_to_end_consistency_and_negatives() {
  const auto cfg = make_tiny_cfg();
  const auto weights = make_tiny_weights(cfg);

  const std::vector<std::int32_t> tokens = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};

  // 1. Full prefill [0..10]
  auto s_full = DeepSeekV41State::allocate(cfg, 1, KvCacheMode::fp32);
  const auto out_full = forward_backbone(cfg, weights, s_full, tokens, 1, 10, 0,
                                         PrecisionMode::fp32_reference, true);
  const std::vector<float> last_full(
      out_full.logits.end() - cfg.vocab_size, out_full.logits.end());

  // Determinism check (exact bit-identical replay)
  auto s_rep = DeepSeekV41State::allocate(cfg, 1, KvCacheMode::fp32);
  const auto out_rep = forward_backbone(cfg, weights, s_rep, tokens, 1, 10, 0,
                                        PrecisionMode::fp32_reference, true);
  expect(max_abs_diff(out_full.logits, out_rep.logits) == 0.0F,
         "determinism failure");

  // 2. Chunked prefill [0..5] + [5..10]
  auto s_chunk = DeepSeekV41State::allocate(cfg, 1, KvCacheMode::fp32);
  (void)forward_backbone(cfg, weights, s_chunk,
                         std::span<const std::int32_t>(tokens.data(), 5), 1, 5,
                         0, PrecisionMode::fp32_reference, false);
  const auto out_chunk2 = forward_backbone(
      cfg, weights, s_chunk,
      std::span<const std::int32_t>(tokens.data() + 5, 5), 1, 5, 5,
      PrecisionMode::fp32_reference, false);
  expect(max_abs_diff(last_full, out_chunk2.logits) < 1e-5F,
         "chunked prefill vs full prefill mismatch");

  // 3. Cached decode [0..6] + 6 + 7 + 8 + 9
  auto s_dec = DeepSeekV41State::allocate(cfg, 1, KvCacheMode::fp32);
  (void)forward_backbone(cfg, weights, s_dec,
                         std::span<const std::int32_t>(tokens.data(), 6), 1, 6,
                         0, PrecisionMode::fp32_reference, false);
  ForwardOutput out_dec;
  for (std::int32_t p = 6; p < 10; ++p) {
    out_dec = forward_backbone(
        cfg, weights, s_dec,
        std::span<const std::int32_t>(&tokens[static_cast<std::size_t>(p)], 1),
        1, 1, p, PrecisionMode::fp32_reference, false);
  }
  expect(max_abs_diff(last_full, out_dec.logits) < 1e-5F,
         "cached decode vs full prefill mismatch");

  // 4. KvCacheMode::official_fp4_kv finite check
  {
    auto s_fp4 =
        DeepSeekV41State::allocate(cfg, 1, KvCacheMode::official_fp4_kv);
    const auto out_fp4 =
        forward_backbone(cfg, weights, s_fp4, tokens, 1, 10, 0,
                         PrecisionMode::bf16_quant_sim, false);
    for (float v : out_fp4.logits) {
      expect(std::isfinite(v), "official_fp4_kv non-finite logit");
    }
  }

  // 5. DSpark MTP seed + draft
  {
    const auto seed = forward_dspark(cfg, weights, s_full, tokens,
                                     out_full.main_hidden, 1, 10, 0);
    expect(!seed.has_value(),
           "DSpark seed at start_pos=0 should return nullopt");
    const std::size_t mh_stride =
        cfg.dspark_target_layer_ids.size() * static_cast<std::size_t>(cfg.hidden_size);
    const std::vector<float> last_mh(
        out_full.main_hidden.end() - static_cast<std::ptrdiff_t>(mh_stride),
        out_full.main_hidden.end());
    const std::vector<std::int32_t> draft_tok = {tokens.back()};
    const auto draft =
        forward_dspark(cfg, weights, s_full, draft_tok, last_mh, 1, 1, 10);
    expect(draft.has_value(), "DSpark draft should return output");
    expect(draft->output_ids.size() ==
               static_cast<std::size_t>(cfg.dspark_block_size + 1),
           "DSpark output_ids size");
    expect(draft->logits.size() ==
               static_cast<std::size_t>(cfg.dspark_block_size * cfg.vocab_size),
           "DSpark draft logits size");
    expect(draft->confidence.size() ==
               static_cast<std::size_t>(cfg.dspark_block_size),
           "DSpark draft confidence size");
    for (float v : draft->logits)
      expect(std::isfinite(v), "DSpark draft non-finite logit");
    for (float v : draft->confidence)
      expect(std::isfinite(v), "DSpark confidence non-finite");
  }

  // 6. Vision encode_vision_image + multimodal forward_backbone
  {
    DeepSeekV41ImageInput img;
    img.start = 1;
    img.n_vit_h = 2;
    img.n_vit_w = 2;
    img.patches = make_vec(
        static_cast<std::size_t>(img.n_vit_h * img.n_vit_w * 3 *
                                 cfg.vision_patch_size * cfg.vision_patch_size),
        0.5F, 4000);
    // downsampled grid is 1x1 -> image_start (0), image (1), newline (2), end (3)
    img.types = {0, 1, 2, 3};
    const std::vector<std::int32_t> mm_tokens = {
        3, cfg.image_token_id, cfg.image_token_id, cfg.image_token_id,
        cfg.image_token_id, 9};
    const std::vector<std::int32_t> mm_types = {-1, 0, 1, 2, 3, -1};
    auto s_mm = DeepSeekV41State::allocate(cfg, 1, KvCacheMode::fp32);
    const auto out_mm = forward_backbone(
        cfg, weights, s_mm, mm_tokens, 1, 6, 0,
        PrecisionMode::fp32_reference, false, false,
        std::span<const DeepSeekV41ImageInput>(&img, 1), mm_types);
    for (float v : out_mm.logits) {
      expect(std::isfinite(v), "multimodal non-finite logit");
    }
  }

  // 7. Five negative controls: each MUST produce > 1e-2 max abs diff
  auto run_override = [&](const DebugOverrides &ov) {
    auto st = DeepSeekV41State::allocate(cfg, 1, KvCacheMode::fp32);
    return forward_backbone(cfg, weights, st, tokens, 1, 10, 0,
                            PrecisionMode::fp32_reference, true, false, {}, {},
                            {}, ov)
        .logits;
  };
  {
    DebugOverrides ov;
    ov.disable_rope_inverse = true;
    expect(max_abs_diff(out_full.logits, run_override(ov)) > 1e-2F,
           "negative control disable_rope_inverse failed to shift logits");
  }
  {
    DebugOverrides ov;
    ov.disable_attn_sink = true;
    expect(max_abs_diff(out_full.logits, run_override(ov)) > 1e-2F,
           "negative control disable_attn_sink failed to shift logits");
  }
  {
    DebugOverrides ov;
    ov.disable_shared_kv_owner = true;
    expect(max_abs_diff(out_full.logits, run_override(ov)) > 1e-2F,
           "negative control disable_shared_kv_owner failed to shift logits");
  }
  {
    DebugOverrides ov;
    ov.disable_swiglu_limit = true;
    expect(max_abs_diff(out_full.logits, run_override(ov)) > 1e-2F,
           "negative control disable_swiglu_limit failed to shift logits");
  }
  {
    DebugOverrides ov;
    ov.disable_engram_signed_sqrt = true;
    expect(max_abs_diff(out_full.logits, run_override(ov)) > 1e-2F,
           "negative control disable_engram_signed_sqrt failed to shift logits");
  }
}

void append_u32(std::vector<std::byte> &out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFU));
  }
}
void append_u64(std::vector<std::byte> &out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFU));
  }
}
std::string hex_crc32(std::uint32_t crc) {
  std::ostringstream out;
  out << std::hex << std::nouppercase << std::setfill('0') << std::setw(8)
      << crc;
  return out.str();
}

void test_synthetic_miv_v2_artifact_load() {
  DeepSeekV41Config c;
  c.vocab_size = 16;
  c.hidden_size = 8;
  c.moe_intermediate_size = 8;
  c.num_hidden_layers = 1;
  c.num_attention_heads = 2;
  c.head_dim = 8;
  c.qk_rope_head_dim = 4;
  c.q_lora_rank = 4;
  c.o_lora_rank = 4;
  c.o_groups = 1;
  c.n_routed_experts = 2;
  c.num_experts_per_tok = 1;
  c.compress_ratios = {0};
  c.hc_mult = 4;
  c.max_batch_size = 1;
  c.max_seq_len = 16;

  struct ObjSpec {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::vector<float> vals;
  };
  std::vector<ObjSpec> specs;
  auto add = [&](const std::string &name, std::vector<std::uint64_t> shape,
                 std::size_t salt) {
    std::size_t total = 1;
    for (auto d : shape)
      total *= static_cast<std::size_t>(d);
    specs.push_back({name, std::move(shape), make_vec(total, 0.2F, salt)});
  };

  add("embed.weight", {16, 8}, 1);
  add("norm.weight", {8}, 2);
  add("head.weight", {16, 8}, 3);
  const std::string lp = "layers.0.";
  add(lp + "attn_norm.weight", {8}, 4);
  add(lp + "ffn_norm.weight", {8}, 5);
  add(lp + "hc_attn_fn", {24, 32}, 6);
  add(lp + "hc_attn_base", {24}, 7);
  add(lp + "hc_attn_scale", {3}, 8);
  add(lp + "hc_ffn_fn", {24, 32}, 9);
  add(lp + "hc_ffn_base", {24}, 10);
  add(lp + "hc_ffn_scale", {3}, 11);
  add(lp + "attn.wq_a.weight", {4, 8}, 12);
  add(lp + "attn.q_norm.weight", {4}, 13);
  add(lp + "attn.wq_b.weight", {16, 4}, 14);
  add(lp + "attn.wkv.weight", {8, 8}, 15);
  add(lp + "attn.kv_norm.weight", {8}, 16);
  add(lp + "attn.wo_a.weight", {4, 16}, 17);
  add(lp + "attn.wo_b.weight", {8, 4}, 18);
  add(lp + "attn.attn_sink", {2}, 19);
  add(lp + "ffn.gate.weight", {2, 8}, 20);
  add(lp + "ffn.gate.bias", {2}, 21);
  add(lp + "ffn.shared_experts.w1.weight", {8, 8}, 22);
  add(lp + "ffn.shared_experts.w2.weight", {8, 8}, 23);
  add(lp + "ffn.shared_experts.w3.weight", {8, 8}, 24);
  add(lp + "ffn.experts.w1", {2, 8, 8}, 25);
  add(lp + "ffn.experts.w2", {2, 8, 8}, 26);
  add(lp + "ffn.experts.w3", {2, 8, 8}, 27);

  std::vector<std::byte> payload;
  auto align_payload = [&](std::size_t a) {
    while (payload.size() % a != 0U)
      payload.push_back(std::byte{0});
  };
  std::ostringstream json;
  json << "{\"bindings\":[],\"container_version\":2,\"model\":{"
       << "\"source_profile\":\"mivt_v25e\",\"source_repo\":\"test/dsv41\","
       << "\"source_revision\":\"r1\"},\"objects\":[";
  for (std::size_t i = 0; i < specs.size(); ++i) {
    align_payload(256U);
    const std::uint64_t off = payload.size();
    const std::size_t raw_bytes = specs[i].vals.size() * sizeof(float);
    const auto *raw = reinterpret_cast<const std::byte *>(specs[i].vals.data());
    payload.insert(payload.end(), raw, raw + raw_bytes);
    const std::span<const std::byte> obj_span(payload.data() + off, raw_bytes);
    if (i > 0)
      json << ",";
    json << "{\"format\":\"direct_f32_v1\",\"id\":" << i
         << ",\"layout\":\"contiguous_le_v1\",\"name\":\"" << specs[i].name
         << "\",\"object_bytes\":" << raw_bytes << ",\"object_offset\":" << off
         << ",\"object_sha256\":\"" << omlx::m5::artifact_sha256_hex(obj_span)
         << "\",\"padded_k\":0"
         << ",\"planes\":[{\"alignment\":256,\"bytes\":" << raw_bytes
         << ",\"crc32\":\"" << hex_crc32(omlx::m5::artifact_crc32(obj_span))
         << "\",\"kind\":\"data\",\"offset\":" << off << ",\"sha256\":\""
         << omlx::m5::artifact_sha256_hex(obj_span) << "\"}],\"shape\":[";
    for (std::size_t k = 0; k < specs[i].shape.size(); ++k) {
      if (k > 0)
        json << ",";
      json << specs[i].shape[k];
    }
    json << "],\"source_tensors\":[\"" << specs[i].name << "\"]}";
  }
  json << "],\"payload_bytes\":" << payload.size() << ",\"schema\":\""
       << omlx::m5::kArtifactSchemaV2 << "\",\"views\":[]}";

  const std::string manifest_str = json.str();
  const auto manifest_bytes =
      std::as_bytes(std::span(manifest_str.data(), manifest_str.size()));
  const std::uint64_t payload_offset =
      ((64ULL + manifest_bytes.size() + omlx::m5::kPayloadAlignment - 1ULL) /
       omlx::m5::kPayloadAlignment) *
      omlx::m5::kPayloadAlignment;

  std::vector<std::byte> file;
  for (char ch : omlx::m5::kArtifactMagic)
    file.push_back(static_cast<std::byte>(ch));
  append_u32(file, 2U);
  append_u32(file, 64U);
  append_u64(file, 64ULL);
  append_u64(file, manifest_bytes.size());
  append_u64(file, payload_offset);
  append_u64(file, payload.size());
  append_u32(file, static_cast<std::uint32_t>(specs.size()));
  append_u32(file, omlx::m5::artifact_crc32(manifest_bytes));
  append_u32(file, omlx::m5::artifact_crc32(
                       std::span<const std::byte>(file.data(), 56U)));
  append_u32(file, 0U);
  file.insert(file.end(), manifest_bytes.begin(), manifest_bytes.end());
  file.resize(static_cast<std::size_t>(payload_offset), std::byte{0});
  file.insert(file.end(), payload.begin(), payload.end());

  const auto tmp_path = std::filesystem::temp_directory_path() /
                        "omlx_m5_dsv41_stage2_synthetic_v2.miv";
  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char *>(file.data()),
              static_cast<std::streamsize>(file.size()));
  }
  struct Cleanup {
    std::filesystem::path p;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
  } cleanup{tmp_path};

  const auto art = omlx::m5::ArtifactModel::open(tmp_path, true);
  const auto loaded = load_weights_from_artifact(art, c);
  auto st = DeepSeekV41State::allocate(c, 1, KvCacheMode::fp32);
  const std::vector<std::int32_t> toks = {1, 2, 3};
  const auto out = forward_backbone(c, loaded, st, toks, 1, 3, 0,
                                    PrecisionMode::fp32_reference, false);
  expect(out.logits.size() == static_cast<std::size_t>(c.vocab_size),
         "artifact forward logit size");
  for (float v : out.logits) {
    expect(std::isfinite(v), "artifact forward non-finite logit");
  }
}

} // namespace

int main(int argc, char **argv) {
  const std::filesystem::path metal_dir =
      (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::current_path();
  test_metal_kernels(metal_dir);
  test_end_to_end_consistency_and_negatives();
  test_synthetic_miv_v2_artifact_load();
  std::cout << "dsv41_stage2_tests: PASS (11 Metal kernels, prefill/chunk/decode, "
               "FP4 KV, DSpark, Vision, .miv v2 artifact, 5 negative controls)\n";
  return 0;
}
