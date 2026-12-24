// [MODEL:DeepSeek-V4.1-Flash] Physically isolated forward skeleton & Metal
// GPU runner for DeepSeek-V4.1-Flash-1214.

#include "omlx_m5/deepseek_v41_forward.h"

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace omlx::m5::dsv41 {
namespace {

constexpr float kM_PI_F = 3.14159265358979323846F;

struct Dsv41HcSplitParamsHost {
  std::uint32_t n;
  std::uint32_t hc_mult;
  std::uint32_t sinkhorn_iters;
  float eps;
};

struct Dsv41HcMixParamsHost {
  std::uint32_t n;
  std::uint32_t d;
  std::uint32_t hc_mult;
};

struct Dsv41RopeParamsHost {
  std::uint32_t bsz;
  std::uint32_t seq_len;
  std::uint32_t heads;
  std::uint32_t stride;
  std::uint32_t rope_dim;
  std::uint32_t inverse;
};

struct Dsv41SparseAttnParamsHost {
  std::uint32_t bsz;
  std::uint32_t seq_len;
  std::uint32_t heads;
  std::uint32_t d;
  std::uint32_t kv_len;
  std::uint32_t topk;
  float softmax_scale;
  std::uint32_t disable_attn_sink;
};

struct Dsv41GroupedWoAParamsHost {
  std::uint32_t n;
  std::uint32_t o_groups;
  std::uint32_t group_in;
  std::uint32_t o_lora_rank;
};

struct Dsv41Fp4KvParamsHost {
  std::uint32_t total_groups;
};

struct Dsv41MoeGateParamsHost {
  std::uint32_t n;
  std::uint32_t num_experts;
  std::uint32_t top_k;
  std::uint32_t score_func_id;
  std::uint32_t norm_topk_prob;
  std::uint32_t has_image_mask;
  float gate_temp;
  float route_scale;
};

struct Dsv41SwigluParamsHost {
  std::uint32_t rows;
  std::uint32_t inter_dim;
  std::uint32_t has_row_weight;
  float swiglu_limit;
};

struct Dsv41EngramDequantParamsHost {
  std::uint32_t num_rows;
};

struct Dsv41EngramRowDequantParamsHost {
  std::uint32_t num_rows;
  std::uint32_t head_dim;
  std::uint32_t row_bytes;
};

struct Dsv41EngramGateParamsHost {
  std::uint32_t n;
  std::uint32_t hc_mult;
  std::uint32_t dim;
  float eps;
  float clamp_value;
  std::uint32_t has_token_mask;
  std::uint32_t disable_signed_sqrt;
};

template <class T> std::vector<std::byte> pod_bytes(const T &v) {
  const auto b = std::as_bytes(std::span(&v, 1));
  return {b.begin(), b.end()};
}

[[nodiscard]] inline float bf16_bits_to_f32(std::uint16_t bits) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

[[nodiscard]] inline std::uint8_t encode_f8_e4m3fn(float x) noexcept {
  const float clamped = std::clamp(x, -448.0F, 448.0F);
  const float ax = std::fabs(clamped);
  const std::uint8_t sign = (clamped < 0.0F) ? 0x80U : 0x00U;
  if (ax == 0.0F) {
    return sign;
  }
  std::uint8_t best_code = 0U;
  float best_err = 1.0e30F;
  for (std::uint32_t e = 0U; e < 16U; ++e) {
    const std::uint32_t m_max = (e == 15U) ? 7U : 8U;
    for (std::uint32_t m = 0U; m < m_max; ++m) {
      const float val = (e == 0U)
                            ? std::ldexp(static_cast<float>(m) / 8.0F, -6)
                            : std::ldexp(1.0F + static_cast<float>(m) / 8.0F,
                                         static_cast<int>(e) - 7);
      const float err = std::fabs(ax - val);
      if (err < best_err || (err == best_err && (m & 1U) == 0U)) {
        best_err = err;
        best_code = static_cast<std::uint8_t>((e << 3U) | m);
      }
    }
  }
  return static_cast<std::uint8_t>(sign | best_code);
}

[[nodiscard]] inline float decode_f8_e4m3fn(std::uint8_t code) noexcept {
  const float sgn = (code & 0x80U) != 0U ? -1.0F : 1.0F;
  const std::uint32_t e = (code >> 3U) & 0x0FU;
  const std::uint32_t m = code & 0x07U;
  if (e == 15U && m == 7U) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const float mag = (e == 0U)
                        ? std::ldexp(static_cast<float>(m) / 8.0F, -6)
                        : std::ldexp(1.0F + static_cast<float>(m) / 8.0F,
                                     static_cast<int>(e) - 7);
  return std::copysign(mag, sgn);
}

[[nodiscard]] inline float fast_round_pow2_f32(float x) noexcept {
  if (!(x > 0.0F)) {
    return std::ldexp(1.0F, -126);
  }
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
  const int exp_val = static_cast<int>((bits >> 23U) & 0xFFU) - 127 +
                      (((bits & 0x7FFFFFU) != 0U) ? 1 : 0);
  return std::ldexp(1.0F, exp_val);
}

[[nodiscard]] inline std::uint8_t quant_e2m1_nibble(float v) noexcept {
  const float ax = std::fabs(v);
  const std::uint8_t s = (v < 0.0F) ? 8U : 0U;
  std::uint8_t q = 0U;
  if (ax > 5.0F) {
    q = 7U;
  } else if (ax >= 3.5F) {
    q = 6U;
  } else if (ax > 2.5F) {
    q = 5U;
  } else if (ax >= 1.75F) {
    q = 4U;
  } else if (ax > 1.25F) {
    q = 3U;
  } else if (ax >= 0.75F) {
    q = 2U;
  } else if (ax > 0.25F) {
    q = 1U;
  }
  return static_cast<std::uint8_t>(s | q);
}

[[nodiscard]] inline float dequant_e2m1_nibble(std::uint8_t nib) noexcept {
  static constexpr std::array<float, 8> kMag = {
      0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
  const float v = kMag[nib & 0x07U];
  return (nib & 0x08U) ? -v : v;
}

void round_span_bf16(std::span<float> data, PrecisionMode mode) noexcept {
  if (mode == PrecisionMode::bf16_quant_sim) {
    for (float &v : data) {
      v = bf16_round_f32(v);
    }
  }
}

[[nodiscard]] std::vector<float>
linear_matmul(std::span<const float> x, const LinearWeight &w, std::int32_t rows,
              PrecisionMode mode, bool force_fp32 = false) {
  if (w.out_features <= 0 || w.in_features <= 0 ||
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(w.in_features) >
          x.size()) {
    throw std::invalid_argument("linear_matmul invalid shape");
  }
  std::vector<float> x_eff;
  const float *x_ptr = x.data();
  const float *w_ptr = w.weight.data();
  std::vector<float> w_eff;
  if (!force_fp32 && mode == PrecisionMode::bf16_quant_sim) {
    x_eff.resize(static_cast<std::size_t>(rows) *
                 static_cast<std::size_t>(w.in_features));
    for (std::size_t i = 0; i < x_eff.size(); ++i) {
      x_eff[i] = bf16_round_f32(x[i]);
    }
    w_eff.resize(w.weight.size());
    for (std::size_t i = 0; i < w_eff.size(); ++i) {
      w_eff[i] = bf16_round_f32(w.weight[i]);
    }
    x_ptr = x_eff.data();
    w_ptr = w_eff.data();
  }
  std::vector<float> out(static_cast<std::size_t>(rows) *
                             static_cast<std::size_t>(w.out_features),
                         0.0F);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, w.out_features,
              w.in_features, 1.0F, x_ptr, w.in_features, w_ptr, w.in_features,
              0.0F, out.data(), w.out_features);
  if (!force_fp32) {
    round_span_bf16(out, mode);
  }
  return out;
}

void rms_norm_f32(std::span<const float> x, std::span<const float> weight,
                  std::int32_t rows, std::int32_t dim, double eps,
                  std::vector<float> &out, PrecisionMode mode,
                  bool cast_out_bf16 = true) {
  out.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim));
  const double inv_dim = 1.0 / static_cast<double>(dim);
  for (std::int32_t r = 0; r < rows; ++r) {
    const std::size_t base =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
    double ss = 0.0;
    for (std::int32_t c = 0; c < dim; ++c) {
      const float v = x[base + static_cast<std::size_t>(c)];
      ss += static_cast<double>(v) * static_cast<double>(v);
    }
    const float rstd =
        static_cast<float>(1.0 / std::sqrt(ss * inv_dim + eps));
    for (std::int32_t c = 0; c < dim; ++c) {
      float y = x[base + static_cast<std::size_t>(c)] * rstd *
                weight[static_cast<std::size_t>(c)];
      if (cast_out_bf16 && mode == PrecisionMode::bf16_quant_sim) {
        y = bf16_round_f32(y);
      }
      out[base + static_cast<std::size_t>(c)] = y;
    }
  }
}

inline float sigmoid_f(float x) noexcept {
  return 1.0F / (1.0F + std::exp(-x));
}

inline float softplus_f(float x) noexcept {
  return (x > 20.0F) ? x : std::log1p(std::exp(x));
}

void hc_mixes_cpu(std::span<const float> h_stream,
                  std::span<const float> hc_fn,
                  std::span<const float> hc_scale,
                  std::span<const float> hc_base, std::int32_t rows,
                  std::int32_t dim, std::int32_t hc_mult,
                  std::int32_t sinkhorn_iters, double norm_eps, double hc_eps,
                  std::vector<float> &pre_out, std::vector<float> &post_out,
                  std::vector<float> &comb_out) {
  const std::int32_t hc_dim = hc_mult * dim;
  const std::int32_t mix_hc = (2 + hc_mult) * hc_mult;
  LinearWeight fn_w{mix_hc, hc_dim, {hc_fn.begin(), hc_fn.end()}};
  std::vector<float> mixes =
      linear_matmul(h_stream, fn_w, rows, PrecisionMode::fp32_reference, true);

  for (std::int32_t r = 0; r < rows; ++r) {
    const std::size_t x_base =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(hc_dim);
    double ss = 0.0;
    for (std::int32_t c = 0; c < hc_dim; ++c) {
      const double v = h_stream[x_base + static_cast<std::size_t>(c)];
      ss += v * v;
    }
    const float rstd = static_cast<float>(
        1.0 / std::sqrt(ss / static_cast<double>(hc_dim) + norm_eps));
    const std::size_t m_base =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(mix_hc);
    for (std::int32_t k = 0; k < mix_hc; ++k) {
      mixes[m_base + static_cast<std::size_t>(k)] *= rstd;
    }
  }

  pre_out.resize(static_cast<std::size_t>(rows) *
                 static_cast<std::size_t>(hc_mult));
  post_out.resize(static_cast<std::size_t>(rows) *
                  static_cast<std::size_t>(hc_mult));
  comb_out.resize(static_cast<std::size_t>(rows) *
                  static_cast<std::size_t>(hc_mult * hc_mult));

  const float eps_f = static_cast<float>(hc_eps);
  for (std::int32_t r = 0; r < rows; ++r) {
    const std::size_t m_base =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(mix_hc);
    const std::size_t v_base =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(hc_mult);
    const std::size_t c_base = static_cast<std::size_t>(r) *
                               static_cast<std::size_t>(hc_mult * hc_mult);
    for (std::int32_t j = 0; j < hc_mult; ++j) {
      pre_out[v_base + static_cast<std::size_t>(j)] =
          sigmoid_f(mixes[m_base + static_cast<std::size_t>(j)] * hc_scale[0] +
                    hc_base[static_cast<std::size_t>(j)]) +
          eps_f;
      const std::size_t po = static_cast<std::size_t>(hc_mult + j);
      post_out[v_base + static_cast<std::size_t>(j)] =
          2.0F * sigmoid_f(mixes[m_base + po] * hc_scale[1] + hc_base[po]);
    }
    for (std::int32_t j = 0; j < hc_mult; ++j) {
      float rmax = -std::numeric_limits<float>::infinity();
      for (std::int32_t k = 0; k < hc_mult; ++k) {
        const std::size_t mi =
            static_cast<std::size_t>(2 * hc_mult + j * hc_mult + k);
        const float v = mixes[m_base + mi] * hc_scale[2] + hc_base[mi];
        comb_out[c_base + static_cast<std::size_t>(j * hc_mult + k)] = v;
        rmax = std::max(rmax, v);
      }
      float rsum = 0.0F;
      for (std::int32_t k = 0; k < hc_mult; ++k) {
        auto &cell =
            comb_out[c_base + static_cast<std::size_t>(j * hc_mult + k)];
        cell = std::exp(cell - rmax);
        rsum += cell;
      }
      for (std::int32_t k = 0; k < hc_mult; ++k) {
        auto &cell =
            comb_out[c_base + static_cast<std::size_t>(j * hc_mult + k)];
        cell = cell / rsum + eps_f;
      }
    }
    // First column normalization: comb / (comb.sum(-2) + eps)
    for (std::int32_t k = 0; k < hc_mult; ++k) {
      float csum = 0.0F;
      for (std::int32_t j = 0; j < hc_mult; ++j) {
        csum += comb_out[c_base + static_cast<std::size_t>(j * hc_mult + k)];
      }
      const float inv = 1.0F / (csum + eps_f);
      for (std::int32_t j = 0; j < hc_mult; ++j) {
        comb_out[c_base + static_cast<std::size_t>(j * hc_mult + k)] *= inv;
      }
    }
    for (std::int32_t it = 1; it < sinkhorn_iters; ++it) {
      for (std::int32_t j = 0; j < hc_mult; ++j) {
        float rsum = 0.0F;
        for (std::int32_t k = 0; k < hc_mult; ++k) {
          rsum += comb_out[c_base + static_cast<std::size_t>(j * hc_mult + k)];
        }
        const float inv = 1.0F / (rsum + eps_f);
        for (std::int32_t k = 0; k < hc_mult; ++k) {
          comb_out[c_base + static_cast<std::size_t>(j * hc_mult + k)] *= inv;
        }
      }
      for (std::int32_t k = 0; k < hc_mult; ++k) {
        float csum = 0.0F;
        for (std::int32_t j = 0; j < hc_mult; ++j) {
          csum += comb_out[c_base + static_cast<std::size_t>(j * hc_mult + k)];
        }
        const float inv = 1.0F / (csum + eps_f);
        for (std::int32_t j = 0; j < hc_mult; ++j) {
          comb_out[c_base + static_cast<std::size_t>(j * hc_mult + k)] *= inv;
        }
      }
    }
  }
}

[[nodiscard]] std::vector<float>
hc_pre_cpu(std::span<const float> x_stream, std::span<const float> pre_mix,
           std::int32_t rows, std::int32_t dim, std::int32_t hc_mult,
           PrecisionMode mode) {
  std::vector<float> out(static_cast<std::size_t>(rows) *
                             static_cast<std::size_t>(dim),
                         0.0F);
  for (std::int32_t r = 0; r < rows; ++r) {
    const std::size_t x_base =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(hc_mult * dim);
    const std::size_t o_base =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
    const std::size_t p_base =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(hc_mult);
    for (std::int32_t c = 0; c < hc_mult; ++c) {
      const float pm = pre_mix[p_base + static_cast<std::size_t>(c)];
      const std::size_t off = x_base + static_cast<std::size_t>(c * dim);
      for (std::int32_t d = 0; d < dim; ++d) {
        out[o_base + static_cast<std::size_t>(d)] +=
            pm * x_stream[off + static_cast<std::size_t>(d)];
      }
    }
  }
  round_span_bf16(out, mode);
  return out;
}

[[nodiscard]] std::vector<float>
hc_post_cpu(std::span<const float> x_sub, std::span<const float> residual,
            std::span<const float> post, std::span<const float> comb,
            std::int32_t rows, std::int32_t dim, std::int32_t hc_mult,
            PrecisionMode mode) {
  std::vector<float> out(static_cast<std::size_t>(rows) *
                             static_cast<std::size_t>(hc_mult * dim),
                         0.0F);
  for (std::int32_t r = 0; r < rows; ++r) {
    const std::size_t x_base =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
    const std::size_t s_base =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(hc_mult * dim);
    const std::size_t p_base =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(hc_mult);
    const std::size_t c_base = static_cast<std::size_t>(r) *
                               static_cast<std::size_t>(hc_mult * hc_mult);
    for (std::int32_t c_out = 0; c_out < hc_mult; ++c_out) {
      const float pw = post[p_base + static_cast<std::size_t>(c_out)];
      const std::size_t out_off =
          s_base + static_cast<std::size_t>(c_out * dim);
      for (std::int32_t d = 0; d < dim; ++d) {
        float acc = pw * x_sub[x_base + static_cast<std::size_t>(d)];
        for (std::int32_t c_in = 0; c_in < hc_mult; ++c_in) {
          const float w =
              comb[c_base + static_cast<std::size_t>(c_in * hc_mult + c_out)];
          acc +=
              w * residual[s_base + static_cast<std::size_t>(c_in * dim + d)];
        }
        out[out_off + static_cast<std::size_t>(d)] =
            (mode == PrecisionMode::bf16_quant_sim) ? bf16_round_f32(acc) : acc;
      }
    }
  }
  return out;
}

void sparse_attn_cpu(std::span<const float> q, std::span<const float> kv,
                     std::span<const float> attn_sink,
                     std::span<const std::int32_t> topk_idxs, std::int32_t bsz,
                     std::int32_t seqlen, std::int32_t heads, std::int32_t d,
                     std::int32_t kv_len, std::int32_t topk,
                     float softmax_scale, bool disable_attn_sink,
                     std::vector<float> &out, PrecisionMode mode) {
  out.assign(static_cast<std::size_t>(bsz * seqlen * heads * d), 0.0F);
  std::vector<float> acc(static_cast<std::size_t>(d), 0.0F);
  for (std::int32_t b = 0; b < bsz; ++b) {
    const std::size_t kv_b_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kv_len * d);
    for (std::int32_t s = 0; s < seqlen; ++s) {
      const std::size_t idx_base =
          static_cast<std::size_t>(b * seqlen + s) *
          static_cast<std::size_t>(topk);
      for (std::int32_t h = 0; h < heads; ++h) {
        const std::size_t q_base =
            static_cast<std::size_t>((b * seqlen + s) * heads + h) *
            static_cast<std::size_t>(d);
        float max_logit = -1.0e30F;
        float sum_exp = 0.0F;
        std::fill(acc.begin(), acc.end(), 0.0F);
        for (std::int32_t ti = 0; ti < topk; ++ti) {
          const std::int32_t k_pos =
              topk_idxs[idx_base + static_cast<std::size_t>(ti)];
          if (k_pos < 0 || k_pos >= kv_len) {
            continue;
          }
          const std::size_t kv_row =
              kv_b_base + static_cast<std::size_t>(k_pos * d);
          float dot = 0.0F;
          for (std::int32_t col = 0; col < d; ++col) {
            dot += q[q_base + static_cast<std::size_t>(col)] *
                   kv[kv_row + static_cast<std::size_t>(col)];
          }
          dot *= softmax_scale;
          const float new_max = std::max(max_logit, dot);
          const float rescale = std::exp(max_logit - new_max);
          const float w = std::exp(dot - new_max);
          sum_exp = sum_exp * rescale + w;
          max_logit = new_max;
          for (std::int32_t col = 0; col < d; ++col) {
            acc[static_cast<std::size_t>(col)] =
                acc[static_cast<std::size_t>(col)] * rescale +
                w * kv[kv_row + static_cast<std::size_t>(col)];
          }
        }
        if (!disable_attn_sink) {
          sum_exp += std::exp(attn_sink[static_cast<std::size_t>(h)] - max_logit);
        }
        const float inv =
            (sum_exp > 0.0F && std::isfinite(sum_exp)) ? (1.0F / sum_exp) : 0.0F;
        for (std::int32_t col = 0; col < d; ++col) {
          float y = acc[static_cast<std::size_t>(col)] * inv;
          if (mode == PrecisionMode::bf16_quant_sim) {
            y = bf16_round_f32(y);
          }
          out[q_base + static_cast<std::size_t>(col)] = y;
        }
      }
    }
  }
}

void grouped_wo_a_cpu(std::span<const float> o, const LinearWeight &wo_a,
                      std::int32_t rows, std::int32_t o_groups,
                      std::int32_t group_in, std::int32_t o_lora_rank,
                      std::vector<float> &out, PrecisionMode mode) {
  out.resize(static_cast<std::size_t>(rows) *
             static_cast<std::size_t>(o_groups * o_lora_rank));
  for (std::int32_t r = 0; r < rows; ++r) {
    for (std::int32_t g = 0; g < o_groups; ++g) {
      const std::size_t o_base =
          static_cast<std::size_t>(r * o_groups + g) *
          static_cast<std::size_t>(group_in);
      const std::size_t w_base =
          static_cast<std::size_t>(g * o_lora_rank) *
          static_cast<std::size_t>(group_in);
      const std::size_t out_base =
          static_cast<std::size_t>(r * o_groups + g) *
          static_cast<std::size_t>(o_lora_rank);
      for (std::int32_t k = 0; k < o_lora_rank; ++k) {
        double acc = 0.0;
        const std::size_t wr = w_base + static_cast<std::size_t>(k * group_in);
        for (std::int32_t c = 0; c < group_in; ++c) {
          const float ov = (mode == PrecisionMode::bf16_quant_sim)
                               ? bf16_round_f32(o[o_base + static_cast<std::size_t>(c)])
                               : o[o_base + static_cast<std::size_t>(c)];
          const float wv = (mode == PrecisionMode::bf16_quant_sim)
                               ? bf16_round_f32(wo_a.weight[wr + static_cast<std::size_t>(c)])
                               : wo_a.weight[wr + static_cast<std::size_t>(c)];
          acc += static_cast<double>(ov) * static_cast<double>(wv);
        }
        float y = static_cast<float>(acc);
        if (mode == PrecisionMode::bf16_quant_sim) {
          y = bf16_round_f32(y);
        }
        out[out_base + static_cast<std::size_t>(k)] = y;
      }
    }
  }
}

void compress_entry_write(const CompressedKvEntry &entry, std::span<float> dst) {
  if (!entry.fp4_codes.empty()) {
    const std::size_t d = dst.size();
    for (std::size_t i = 0; i < d; ++i) {
      const std::uint8_t byte = entry.fp4_codes[i >> 1U];
      const std::uint8_t nib =
          ((i & 1U) == 0U) ? (byte & 0x0FU) : (byte >> 4U);
      const float sc = decode_f8_e4m3fn(entry.fp4_scales[i >> 4U]);
      dst[i] = dequant_e2m1_nibble(nib) * sc;
    }
  } else {
    std::copy(entry.fp32.begin(), entry.fp32.end(), dst.begin());
  }
}

CompressedKvEntry make_compressed_entry(std::span<const float> src,
                                        KvCacheMode kv_mode,
                                        bool sim_fp4_quant) {
  CompressedKvEntry entry;
  if (kv_mode == KvCacheMode::official_fp4_kv) {
    const std::size_t d = src.size();
    entry.fp4_codes.assign(d / 2U, 0U);
    entry.fp4_scales.assign(d / 16U, 0U);
    for (std::size_t g = 0; g < d / 16U; ++g) {
      const std::size_t base = g * 16U;
      float amax = 6.0F * std::ldexp(1.0F, -9);
      for (std::size_t i = 0; i < 16U; ++i) {
        amax = std::max(amax, std::fabs(src[base + i]));
      }
      const std::uint8_t sc_u8 = encode_f8_e4m3fn(amax / 6.0F);
      entry.fp4_scales[g] = sc_u8;
      const float sc = decode_f8_e4m3fn(sc_u8);
      const float inv = 1.0F / sc;
      for (std::size_t i = 0; i < 16U; i += 2U) {
        const std::uint8_t n0 =
            quant_e2m1_nibble(std::clamp(src[base + i] * inv, -6.0F, 6.0F));
        const std::uint8_t n1 =
            quant_e2m1_nibble(std::clamp(src[base + i + 1U] * inv, -6.0F, 6.0F));
        entry.fp4_codes[(base + i) >> 1U] =
            static_cast<std::uint8_t>(n0 | (n1 << 4U));
      }
    }
  } else {
    entry.fp32.assign(src.begin(), src.end());
    if (sim_fp4_quant) {
      fp4_act_quant_dequant_f32(entry.fp32, 16, true);
    }
  }
  return entry;
}

void select_candidate_blocks_causal(
    std::span<const float> scores, std::int32_t width,
    std::int32_t compress_len, std::int32_t topk_blocks,
    std::int32_t block_size, std::vector<std::uint8_t> &keep_out) {
  keep_out.assign(static_cast<std::size_t>(width), 0U);
  if (width <= 0 || block_size <= 0 || topk_blocks <= 0 || compress_len <= 0) {
    return;
  }
  const std::int32_t num_blocks = (width + block_size - 1) / block_size;
  std::vector<float> b_scores(static_cast<std::size_t>(num_blocks),
                              -std::numeric_limits<float>::infinity());
  for (std::int32_t blk = 0; blk < num_blocks; ++blk) {
    float bmax = -std::numeric_limits<float>::infinity();
    const std::int32_t j_end = std::min(width, (blk + 1) * block_size);
    for (std::int32_t j = blk * block_size; j < j_end; ++j) {
      bmax = std::max(bmax, scores[static_cast<std::size_t>(j)]);
    }
    b_scores[static_cast<std::size_t>(blk)] = bmax;
  }
  const std::int32_t last = (compress_len - 1) / block_size;
  if (last >= 0 && last < num_blocks) {
    b_scores[static_cast<std::size_t>(last)] =
        std::numeric_limits<float>::infinity();
  }
  const std::int32_t take = std::min(topk_blocks, num_blocks);
  std::vector<std::int32_t> order(static_cast<std::size_t>(num_blocks));
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + take, order.end(),
                    [&](std::int32_t a, std::int32_t b) {
                      const float va = b_scores[static_cast<std::size_t>(a)];
                      const float vb = b_scores[static_cast<std::size_t>(b)];
                      if (va != vb) {
                        return va > vb;
                      }
                      return a < b;
                    });
  for (std::int32_t k = 0; k < take; ++k) {
    const std::int32_t blk = order[static_cast<std::size_t>(k)];
    if (b_scores[static_cast<std::size_t>(blk)] >
        -std::numeric_limits<float>::infinity()) {
      const std::int32_t j_begin = blk * block_size;
      const std::int32_t j_end = std::min(width, (blk + 1) * block_size);
      for (std::int32_t j = j_begin; j < j_end; ++j) {
        keep_out[static_cast<std::size_t>(j)] = 1U;
      }
    }
  }
}

void moe_forward_cpu(const LayerWeights &lw, std::span<const float> x,
                     std::int32_t rows, std::int32_t dim, std::int32_t topk,
                     std::string_view score_func, double gate_temp,
                     bool norm_topk_prob, double route_scale,
                     double swiglu_limit,
                     std::span<const std::uint8_t> image_mask,
                     std::vector<float> &out, PrecisionMode mode,
                     bool disable_swiglu_limit) {
  const std::int32_t E = static_cast<std::int32_t>(lw.experts.size());
  // Gate always computes in fp32 (model.py:813)
  std::vector<float> gate_logits =
      linear_matmul(x, lw.gate.weight, rows, PrecisionMode::fp32_reference, true);
  std::vector<float> scores(static_cast<std::size_t>(rows * E), 0.0F);
  for (std::int32_t r = 0; r < rows; ++r) {
    const std::size_t off = static_cast<std::size_t>(r * E);
    if (score_func == "softmax") {
      float rmax = -std::numeric_limits<float>::infinity();
      for (std::int32_t e = 0; e < E; ++e) {
        const float z =
            gate_logits[off + static_cast<std::size_t>(e)] /
            static_cast<float>(gate_temp);
        scores[off + static_cast<std::size_t>(e)] = z;
        rmax = std::max(rmax, z);
      }
      float rsum = 0.0F;
      for (std::int32_t e = 0; e < E; ++e) {
        float &v = scores[off + static_cast<std::size_t>(e)];
        v = std::exp(v - rmax);
        rsum += v;
      }
      for (std::int32_t e = 0; e < E; ++e) {
        scores[off + static_cast<std::size_t>(e)] /= rsum;
      }
    } else if (score_func == "sigmoid") {
      for (std::int32_t e = 0; e < E; ++e) {
        const float z =
            gate_logits[off + static_cast<std::size_t>(e)] /
            static_cast<float>(gate_temp);
        scores[off + static_cast<std::size_t>(e)] = sigmoid_f(z);
      }
    } else {
      for (std::int32_t e = 0; e < E; ++e) {
        const float z =
            gate_logits[off + static_cast<std::size_t>(e)] /
            static_cast<float>(gate_temp);
        scores[off + static_cast<std::size_t>(e)] = std::sqrt(softplus_f(z));
      }
    }
  }

  std::vector<std::vector<std::int32_t>> routed_tokens(static_cast<std::size_t>(E));
  std::vector<std::vector<float>> routed_weights(static_cast<std::size_t>(E));
  std::vector<float> sel_scores(static_cast<std::size_t>(E));
  std::vector<std::int32_t> order(static_cast<std::size_t>(E));

  for (std::int32_t r = 0; r < rows; ++r) {
    const std::size_t off = static_cast<std::size_t>(r * E);
    const bool use_vl = (!image_mask.empty() && image_mask[static_cast<std::size_t>(r)] != 0U &&
                         !lw.gate.bias_vl.empty());
    const auto &bias = use_vl ? lw.gate.bias_vl : lw.gate.bias;
    for (std::int32_t e = 0; e < E; ++e) {
      sel_scores[static_cast<std::size_t>(e)] =
          scores[off + static_cast<std::size_t>(e)] +
          (bias.empty() ? 0.0F : bias[static_cast<std::size_t>(e)]);
    }
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                      [&](std::int32_t a, std::int32_t b) {
                        const float va = sel_scores[static_cast<std::size_t>(a)];
                        const float vb = sel_scores[static_cast<std::size_t>(b)];
                        if (va != vb) {
                          return va > vb;
                        }
                        return a < b;
                      });
    double wsum = 0.0;
    for (std::int32_t k = 0; k < topk; ++k) {
      wsum += static_cast<double>(
          scores[off + static_cast<std::size_t>(order[static_cast<std::size_t>(k)])]);
    }
    const double scale =
        ((norm_topk_prob && topk > 1) ? (1.0 / (wsum + 1.0e-20)) : 1.0) *
        route_scale;
    for (std::int32_t k = 0; k < topk; ++k) {
      const std::int32_t e_idx = order[static_cast<std::size_t>(k)];
      const float rw = static_cast<float>(
          static_cast<double>(scores[off + static_cast<std::size_t>(e_idx)]) *
          scale);
      routed_tokens[static_cast<std::size_t>(e_idx)].push_back(r);
      routed_weights[static_cast<std::size_t>(e_idx)].push_back(rw);
    }
  }

  const float eff_limit =
      disable_swiglu_limit ? 0.0F : static_cast<float>(swiglu_limit);
  out.assign(static_cast<std::size_t>(rows * dim), 0.0F);

  auto run_expert = [&](const ExpertWeights &ex, std::span<const float> ex_in,
                        std::int32_t m_rows,
                        std::span<const float> w_opt) -> std::vector<float> {
    const std::int32_t inter = ex.w1.out_features;
    std::vector<float> gate_v = linear_matmul(ex_in, ex.w1, m_rows, mode);
    std::vector<float> up_v = linear_matmul(ex_in, ex.w3, m_rows, mode);
    std::vector<float> mid(static_cast<std::size_t>(m_rows * inter), 0.0F);
    for (std::int32_t mr = 0; mr < m_rows; ++mr) {
      const float row_w = w_opt.empty() ? 1.0F : w_opt[static_cast<std::size_t>(mr)];
      const std::size_t base = static_cast<std::size_t>(mr * inter);
      for (std::int32_t c = 0; c < inter; ++c) {
        float g = gate_v[base + static_cast<std::size_t>(c)];
        float u = up_v[base + static_cast<std::size_t>(c)];
        if (eff_limit > 0.0F) {
          u = std::clamp(u, -eff_limit, eff_limit);
          g = std::min(g, eff_limit);
        }
        float act = (g / (1.0F + std::exp(-g))) * u * row_w;
        if (mode == PrecisionMode::bf16_quant_sim) {
          act = bf16_round_f32(act);
        }
        mid[base + static_cast<std::size_t>(c)] = act;
      }
    }
    return linear_matmul(mid, ex.w2, m_rows, mode);
  };

  for (std::int32_t e = 0; e < E; ++e) {
    const auto &toks = routed_tokens[static_cast<std::size_t>(e)];
    if (toks.empty()) {
      continue;
    }
    const std::int32_t m_rows = static_cast<std::int32_t>(toks.size());
    std::vector<float> ex_in(static_cast<std::size_t>(m_rows * dim));
    for (std::int32_t mr = 0; mr < m_rows; ++mr) {
      const std::size_t src_off =
          static_cast<std::size_t>(toks[static_cast<std::size_t>(mr)] * dim);
      std::copy(x.begin() + static_cast<std::ptrdiff_t>(src_off),
                x.begin() + static_cast<std::ptrdiff_t>(src_off + dim),
                ex_in.begin() + static_cast<std::ptrdiff_t>(mr * dim));
    }
    const auto ex_out = run_expert(
        lw.experts[static_cast<std::size_t>(e)], ex_in, m_rows,
        routed_weights[static_cast<std::size_t>(e)]);
    for (std::int32_t mr = 0; mr < m_rows; ++mr) {
      const std::size_t dst_off =
          static_cast<std::size_t>(toks[static_cast<std::size_t>(mr)] * dim);
      const std::size_t src_off = static_cast<std::size_t>(mr * dim);
      for (std::int32_t c = 0; c < dim; ++c) {
        out[dst_off + static_cast<std::size_t>(c)] +=
            ex_out[src_off + static_cast<std::size_t>(c)];
      }
    }
  }
  const auto sh_out = run_expert(lw.shared_experts, x, rows, {});
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] += sh_out[i];
    if (mode == PrecisionMode::bf16_quant_sim) {
      out[i] = bf16_round_f32(out[i]);
    }
  }
}

void block_attention_cpu(
    std::int32_t layer_id, const DeepSeekV41Config &cfg, const LayerWeights &lw,
    DeepSeekV41State &state, std::span<const float> x_norm, std::int32_t bsz,
    std::int32_t seq_len, std::int32_t start_pos, PrecisionMode mode,
    const DebugOverrides &overrides,
    std::vector<std::vector<std::int32_t>> &shared_topk_idxs,
    std::vector<std::vector<std::uint8_t>> &shared_candidates,
    std::vector<float> &out) {
  const std::int32_t n_heads = cfg.num_attention_heads;
  const std::int32_t hd = cfg.head_dim;
  const std::int32_t rd = cfg.qk_rope_head_dim;
  const std::int32_t win = cfg.sliding_window;
  const std::int32_t ratio = (layer_id < static_cast<std::int32_t>(cfg.compress_ratios.size()))
                                 ? cfg.compress_ratios[static_cast<std::size_t>(layer_id)]
                                 : 0;
  const std::int32_t orig_len =
      (ratio > 0) ? cfg.rope_original_max_position_embeddings : 0;
  const double theta = (ratio > 0) ? cfg.compress_rope_theta : cfg.rope_theta;
  const std::int32_t end_pos = start_pos + seq_len;

  std::vector<float> freqs_cos_sin;
  precompute_freqs_cos_sin(rd, std::max(end_pos, win + 1), orig_len, theta,
                           cfg.rope_scaling_factor, cfg.rope_yarn_beta_fast,
                           cfg.rope_yarn_beta_slow, freqs_cos_sin);
  const std::size_t pair_floats = static_cast<std::size_t>(rd);
  const auto chunk_cos_sin = std::span<const float>(freqs_cos_sin)
                                 .subspan(static_cast<std::size_t>(start_pos) *
                                              pair_floats,
                                          static_cast<std::size_t>(seq_len) *
                                              pair_floats);

  const std::int32_t rows = bsz * seq_len;
  // qr = q_norm(wq_a(x))
  const auto qa = linear_matmul(x_norm, lw.wq_a, rows, mode);
  std::vector<float> qr;
  rms_norm_f32(qa, lw.q_norm, rows, cfg.q_lora_rank, cfg.rms_norm_eps, qr, mode);
  auto q = linear_matmul(qr, lw.wq_b, rows, mode);
  apply_rotary_interleaved_f32(q, chunk_cos_sin, bsz, seq_len, n_heads, hd, rd,
                               false);

  // window KV = kv_norm(wkv(x)) + RoPE + optional BF16/FP8 act_quant
  const auto kva = linear_matmul(x_norm, lw.wkv, rows, mode);
  std::vector<float> kv_chunk;
  rms_norm_f32(kva, lw.kv_norm, rows, hd, cfg.rms_norm_eps, kv_chunk, mode);
  apply_rotary_interleaved_f32(kv_chunk, chunk_cos_sin, bsz, seq_len, 1, hd, rd,
                               false);
  if (mode == PrecisionMode::bf16_quant_sim) {
    fp8_block32_quant_dequant_f32(kv_chunk, true);
  }

  const bool is_kv_src = std::find(cfg.kv_source_layer_ids.begin(),
                                   cfg.kv_source_layer_ids.end(),
                                   layer_id) != cfg.kv_source_layer_ids.end();
  const bool is_idx_src =
      std::find(cfg.index_source_layer_ids.begin(),
                cfg.index_source_layer_ids.end(),
                layer_id) != cfg.index_source_layer_ids.end();

  // Handle compressed KV + Indexer BEFORE overwriting window_kv_cache if any
  const std::int32_t kv_owner =
      state.kv_owner_layer[static_cast<std::size_t>(layer_id)];
  const std::int32_t idx_owner =
      state.index_owner_layer[static_cast<std::size_t>(layer_id)];
  const std::int32_t eff_kv_owner =
      (overrides.disable_shared_kv_owner && !is_kv_src) ? -1 : kv_owner;
  const std::int32_t eff_idx_owner =
      (overrides.disable_shared_kv_owner && !is_idx_src) ? -1 : idx_owner;

  std::int32_t total_compress_len = 0;
  std::vector<std::int32_t> comp_topk_idxs;

  if (ratio > 0) {
    total_compress_len = end_pos / ratio;
    const std::int32_t prev_compress_len = start_pos / ratio;
    const std::int32_t new_latents = total_compress_len - prev_compress_len;
    std::vector<float> latents(
        static_cast<std::size_t>(bsz * std::max(0, new_latents) * hd), 0.0F);

    if (is_kv_src) {
      const auto &comp = *lw.compressor;
      if (ratio == 1) {
        const auto wkv_out = linear_matmul(x_norm, comp.wkv, rows, mode);
        rms_norm_f32(wkv_out, comp.norm, rows, hd, cfg.rms_norm_eps, latents,
                     mode);
      } else {
        // softmax pooling in fp32 (model.py:467-489)
        const auto c_kv = linear_matmul(x_norm, comp.wkv, rows,
                                        PrecisionMode::fp32_reference, true);
        const auto c_sc = linear_matmul(x_norm, comp.wgate, rows,
                                        PrecisionMode::fp32_reference, true);
        auto &kv_st = state.comp_kv_state[static_cast<std::size_t>(layer_id)];
        auto &sc_st =
            state.comp_score_state[static_cast<std::size_t>(layer_id)];
        std::vector<float> pre_norm_latents(
            static_cast<std::size_t>(bsz * std::max(0, new_latents) * hd),
            0.0F);
        for (std::int32_t b = 0; b < bsz; ++b) {
          std::int32_t out_j = 0;
          for (std::int32_t t = 0; t < seq_len; ++t) {
            const std::int32_t pos = start_pos + t;
            const std::int32_t slot = pos % ratio;
            const std::size_t src_off =
                static_cast<std::size_t>((b * seq_len + t) * hd);
            const std::size_t st_off =
                static_cast<std::size_t>((b * ratio + slot) * hd);
            std::copy(c_kv.begin() + static_cast<std::ptrdiff_t>(src_off),
                      c_kv.begin() + static_cast<std::ptrdiff_t>(src_off + hd),
                      kv_st.begin() + static_cast<std::ptrdiff_t>(st_off));
            std::copy(c_sc.begin() + static_cast<std::ptrdiff_t>(src_off),
                      c_sc.begin() + static_cast<std::ptrdiff_t>(src_off + hd),
                      sc_st.begin() + static_cast<std::ptrdiff_t>(st_off));
            if ((pos + 1) % ratio == 0) {
              const std::size_t lat_off =
                  static_cast<std::size_t>((b * new_latents + out_j) * hd);
              for (std::int32_t d = 0; d < hd; ++d) {
                float smax = -std::numeric_limits<float>::infinity();
                for (std::int32_t s = 0; s < ratio; ++s) {
                  smax = std::max(
                      smax,
                      sc_st[static_cast<std::size_t>((b * ratio + s) * hd + d)]);
                }
                float ssum = 0.0F;
                for (std::int32_t s = 0; s < ratio; ++s) {
                  ssum += std::exp(
                      sc_st[static_cast<std::size_t>((b * ratio + s) * hd + d)] -
                      smax);
                }
                double acc = 0.0;
                for (std::int32_t s = 0; s < ratio; ++s) {
                  const float w =
                      std::exp(sc_st[static_cast<std::size_t>(
                                         (b * ratio + s) * hd + d)] -
                               smax) /
                      ssum;
                  acc += static_cast<double>(w) *
                         static_cast<double>(
                             kv_st[static_cast<std::size_t>((b * ratio + s) * hd +
                                                            d)]);
                }
                float lv = static_cast<float>(acc);
                if (mode == PrecisionMode::bf16_quant_sim) {
                  lv = bf16_round_f32(lv);
                }
                pre_norm_latents[lat_off + static_cast<std::size_t>(d)] = lv;
              }
              ++out_j;
            }
          }
        }
        if (new_latents > 0) {
          rms_norm_f32(pre_norm_latents, comp.norm, bsz * new_latents, hd,
                       cfg.rms_norm_eps, latents, mode);
        }
      }
    }

    // Indexer (writes index_k_cache before RoPE overwrites latent)
    const std::int32_t topk = std::min(cfg.index_topk, total_compress_len);
    if (is_idx_src) {
      if (total_compress_len == 0 || topk <= 0) {
        shared_topk_idxs[static_cast<std::size_t>(layer_id)].clear();
      } else {
        const auto &idx_w = *lw.indexer;
        const std::int32_t ihd = cfg.index_head_dim;
        const std::int32_t inh = cfg.index_n_heads;
        if (is_kv_src && new_latents > 0) {
          const auto wk_raw =
              linear_matmul(latents, idx_w.wk, bsz * new_latents, mode);
          std::vector<float> k_new;
          rms_norm_f32(wk_raw, idx_w.k_norm, bsz * new_latents, ihd,
                       cfg.rms_norm_eps, k_new, mode);
          std::vector<float> lat_cos_sin(static_cast<std::size_t>(new_latents) *
                                         pair_floats);
          for (std::int32_t j = 0; j < new_latents; ++j) {
            const std::int32_t tok_pos = (prev_compress_len + j) * ratio;
            const std::size_t src =
                static_cast<std::size_t>(tok_pos) * pair_floats;
            std::copy(freqs_cos_sin.begin() + static_cast<std::ptrdiff_t>(src),
                      freqs_cos_sin.begin() +
                          static_cast<std::ptrdiff_t>(src + pair_floats),
                      lat_cos_sin.begin() +
                          static_cast<std::ptrdiff_t>(j * pair_floats));
          }
          apply_rotary_interleaved_f32(k_new, lat_cos_sin, bsz, new_latents, 1,
                                       ihd, rd, false);
          if (mode == PrecisionMode::bf16_quant_sim) {
            fp4_act_quant_dequant_f32(k_new, 32, false);
          }
          auto &k_cache = state.index_k_cache[static_cast<std::size_t>(layer_id)];
          for (std::int32_t b = 0; b < bsz; ++b) {
            for (std::int32_t j = 0; j < new_latents; ++j) {
              const std::size_t dst_off =
                  static_cast<std::size_t>(b * cfg.max_seq_len / ratio +
                                           prev_compress_len + j) *
                  static_cast<std::size_t>(ihd);
              const std::size_t src_off =
                  static_cast<std::size_t>((b * new_latents + j) * ihd);
              std::copy(k_new.begin() + static_cast<std::ptrdiff_t>(src_off),
                        k_new.begin() +
                            static_cast<std::ptrdiff_t>(src_off + ihd),
                        k_cache.begin() + static_cast<std::ptrdiff_t>(dst_off));
            }
          }
        }

        auto q_idx = linear_matmul(qr, idx_w.wq_b, rows, mode);
        apply_rotary_interleaved_f32(q_idx, chunk_cos_sin, bsz, seq_len, inh,
                                     ihd, rd, false);
        if (mode == PrecisionMode::bf16_quant_sim) {
          fp4_act_quant_dequant_f32(q_idx, 32, false);
        }
        const float w_scale =
            1.0F / (std::sqrt(static_cast<float>(ihd)) *
                    std::sqrt(static_cast<float>(inh)));
        auto weights = linear_matmul(x_norm, idx_w.weights_proj, rows, mode);
        for (float &w : weights) {
          w *= w_scale;
        }

        const bool is_cand_src = (layer_id == cfg.candidate_source_layer_id);
        const bool uses_cands = (cfg.candidate_source_layer_id >= 0 &&
                                 cfg.candidate_source_layer_id < layer_id &&
                                 !overrides.disable_shared_kv_owner);
        const std::vector<float> zero_k_cache(
            static_cast<std::size_t>(bsz * (cfg.max_seq_len / ratio) * ihd),
            0.0F);
        const auto &k_cache =
            (eff_kv_owner >= 0 &&
             !state.index_k_cache[static_cast<std::size_t>(eff_kv_owner)].empty())
                ? state.index_k_cache[static_cast<std::size_t>(eff_kv_owner)]
                : zero_k_cache;

        comp_topk_idxs.assign(static_cast<std::size_t>(rows * topk), -1);
        if (is_cand_src) {
          shared_candidates[static_cast<std::size_t>(layer_id)].assign(
              static_cast<std::size_t>(rows * total_compress_len), 0U);
        }
        std::vector<float> row_scores(static_cast<std::size_t>(total_compress_len));
        std::vector<std::uint8_t> cand_mask;
        std::vector<std::int32_t> pos_order(
            static_cast<std::size_t>(total_compress_len));

        for (std::int32_t b = 0; b < bsz; ++b) {
          const std::size_t kc_b =
              static_cast<std::size_t>(b * (cfg.max_seq_len / ratio) * ihd);
          for (std::int32_t t = 0; t < seq_len; ++t) {
            const std::int32_t tok = b * seq_len + t;
            const std::int32_t pos = start_pos + t;
            const std::int32_t clen = (pos + 1) / ratio;
            for (std::int32_t c = 0; c < total_compress_len; ++c) {
              if (c >= clen) {
                row_scores[static_cast<std::size_t>(c)] =
                    -std::numeric_limits<float>::infinity();
                continue;
              }
              const std::size_t kc_off =
                  kc_b + static_cast<std::size_t>(c * ihd);
              float s_acc = 0.0F;
              for (std::int32_t h = 0; h < inh; ++h) {
                const std::size_t q_off =
                    static_cast<std::size_t>((tok * inh + h) * ihd);
                float dot = 0.0F;
                for (std::int32_t d = 0; d < ihd; ++d) {
                  dot += q_idx[q_off + static_cast<std::size_t>(d)] *
                         k_cache[kc_off + static_cast<std::size_t>(d)];
                }
                const float r_dot = (dot > 0.0F) ? dot : 0.0F;
                s_acc +=
                    r_dot * weights[static_cast<std::size_t>(tok * inh + h)];
              }
              row_scores[static_cast<std::size_t>(c)] = s_acc;
            }
            if (is_cand_src) {
              select_candidate_blocks_causal(
                  row_scores, total_compress_len, clen,
                  cfg.candidate_topk_blocks, cfg.candidate_block_size,
                  cand_mask);
              auto &dst_cand =
                  shared_candidates[static_cast<std::size_t>(layer_id)];
              std::copy(cand_mask.begin(), cand_mask.end(),
                        dst_cand.begin() +
                            static_cast<std::ptrdiff_t>(tok * total_compress_len));
            } else if (uses_cands &&
                       cfg.candidate_source_layer_id <
                           static_cast<std::int32_t>(shared_candidates.size()) &&
                       !shared_candidates[static_cast<std::size_t>(
                                              cfg.candidate_source_layer_id)]
                            .empty()) {
              const auto &src_cand =
                  shared_candidates[static_cast<std::size_t>(
                      cfg.candidate_source_layer_id)];
              const std::size_t c_base =
                  static_cast<std::size_t>(tok * total_compress_len);
              for (std::int32_t c = 0; c < total_compress_len; ++c) {
                if (src_cand[c_base + static_cast<std::size_t>(c)] == 0U) {
                  row_scores[static_cast<std::size_t>(c)] =
                      -std::numeric_limits<float>::infinity();
                }
              }
            }

            std::iota(pos_order.begin(), pos_order.end(), 0);
            std::partial_sort(
                pos_order.begin(), pos_order.begin() + topk, pos_order.end(),
                [&](std::int32_t a, std::int32_t b_i) {
                  const float va = row_scores[static_cast<std::size_t>(a)];
                  const float vb = row_scores[static_cast<std::size_t>(b_i)];
                  if (va != vb) {
                    return va > vb;
                  }
                  return a < b_i;
                });
            std::vector<std::int32_t> picked(
                pos_order.begin(), pos_order.begin() + topk);
            std::sort(picked.begin(), picked.end());
            for (std::int32_t k = 0; k < topk; ++k) {
              const std::int32_t c_idx = picked[static_cast<std::size_t>(k)];
              comp_topk_idxs[static_cast<std::size_t>(tok * topk + k)] =
                  (c_idx < clen) ? c_idx : -1;
            }
          }
        }
        shared_topk_idxs[static_cast<std::size_t>(layer_id)] = comp_topk_idxs;
      }
    } else if (eff_idx_owner >= 0) {
      comp_topk_idxs =
          shared_topk_idxs[static_cast<std::size_t>(eff_idx_owner)];
    }

    // Rotate completed latents & write compress_kv_cache AFTER Indexer ran
    if (is_kv_src && new_latents > 0) {
      std::vector<float> lat_cos_sin(static_cast<std::size_t>(new_latents) *
                                     pair_floats);
      for (std::int32_t j = 0; j < new_latents; ++j) {
        const std::int32_t tok_pos = (prev_compress_len + j) * ratio;
        const std::size_t src =
            static_cast<std::size_t>(tok_pos) * pair_floats;
        std::copy(freqs_cos_sin.begin() + static_cast<std::ptrdiff_t>(src),
                  freqs_cos_sin.begin() +
                      static_cast<std::ptrdiff_t>(src + pair_floats),
                  lat_cos_sin.begin() +
                      static_cast<std::ptrdiff_t>(j * pair_floats));
      }
      apply_rotary_interleaved_f32(latents, lat_cos_sin, bsz, new_latents, 1,
                                   hd, rd, false);
      auto &cc = state.compress_kv_cache[static_cast<std::size_t>(layer_id)];
      const std::int32_t stride_c = cfg.max_seq_len / ratio;
      for (std::int32_t b = 0; b < bsz; ++b) {
        for (std::int32_t j = 0; j < new_latents; ++j) {
          const std::size_t src_off =
              static_cast<std::size_t>((b * new_latents + j) * hd);
          const std::size_t dst_idx =
              static_cast<std::size_t>(b * stride_c + prev_compress_len + j);
          cc[dst_idx] = make_compressed_entry(
              std::span<const float>(latents.data() + src_off,
                                     static_cast<std::size_t>(hd)),
              state.kv_cache_mode, mode == PrecisionMode::bf16_quant_sim);
        }
      }
    }
  }

  // Assemble unified causal [window_kv | compress_kv] buffer and topk_idxs
  // identical across prefill, chunked prefill, and cached decode.
  const std::int32_t prev_tail = (start_pos == 0) ? 0 : std::min(start_pos, win);
  const std::int32_t win_buf_len = prev_tail + seq_len;
  const std::int32_t win_topk = std::min(end_pos, win);
  const std::int32_t comp_k =
      (total_compress_len > 0 && !comp_topk_idxs.empty())
          ? static_cast<std::int32_t>(comp_topk_idxs.size() /
                                      static_cast<std::size_t>(rows))
          : 0;
  const std::int32_t total_kv_len = win_buf_len + total_compress_len;
  const std::int32_t total_topk = win_topk + comp_k;

  std::vector<float> kv_all(
      static_cast<std::size_t>(bsz * total_kv_len * hd), 0.0F);
  std::vector<std::int32_t> topk_all(
      static_cast<std::size_t>(rows * total_topk), -1);

  auto &wcache = state.window_kv_cache[static_cast<std::size_t>(layer_id)];
  for (std::int32_t b = 0; b < bsz; ++b) {
    const std::size_t wc_b =
        static_cast<std::size_t>(b * win * hd);
    const std::size_t dst_b =
        static_cast<std::size_t>(b * total_kv_len * hd);
    // Copy chronological tail [start_pos - prev_tail .. start_pos - 1] from ring
    for (std::int32_t i = 0; i < prev_tail; ++i) {
      const std::int32_t k_pos = start_pos - prev_tail + i;
      const std::size_t r_off =
          wc_b + static_cast<std::size_t>((k_pos % win) * hd);
      const std::size_t d_off = dst_b + static_cast<std::size_t>(i * hd);
      std::copy(wcache.begin() + static_cast<std::ptrdiff_t>(r_off),
                wcache.begin() + static_cast<std::ptrdiff_t>(r_off + hd),
                kv_all.begin() + static_cast<std::ptrdiff_t>(d_off));
    }
    // Copy current chunk keys [start_pos .. end_pos - 1]
    const std::size_t chunk_src = static_cast<std::size_t>(b * seq_len * hd);
    const std::size_t chunk_dst =
        dst_b + static_cast<std::size_t>(prev_tail * hd);
    std::copy(kv_chunk.begin() + static_cast<std::ptrdiff_t>(chunk_src),
              kv_chunk.begin() +
                  static_cast<std::ptrdiff_t>(chunk_src + seq_len * hd),
              kv_all.begin() + static_cast<std::ptrdiff_t>(chunk_dst));
    // Update persistent ring buffer for this layer
    for (std::int32_t t = 0; t < seq_len; ++t) {
      const std::int32_t pos = start_pos + t;
      const std::size_t s_off =
          chunk_src + static_cast<std::size_t>(t * hd);
      const std::size_t r_off =
          wc_b + static_cast<std::size_t>((pos % win) * hd);
      std::copy(kv_chunk.begin() + static_cast<std::ptrdiff_t>(s_off),
                kv_chunk.begin() + static_cast<std::ptrdiff_t>(s_off + hd),
                wcache.begin() + static_cast<std::ptrdiff_t>(r_off));
    }
    // Append compressed KV slice from owner (unless disabled by negative test)
    if (total_compress_len > 0 && eff_kv_owner >= 0) {
      const std::int32_t stride_c = cfg.max_seq_len / ratio;
      const auto &cc =
          state.compress_kv_cache[static_cast<std::size_t>(eff_kv_owner)];
      for (std::int32_t c = 0; c < total_compress_len; ++c) {
        const auto &entry = cc[static_cast<std::size_t>(b * stride_c + c)];
        const std::size_t d_off =
            dst_b + static_cast<std::size_t>((win_buf_len + c) * hd);
        compress_entry_write(
            entry, std::span<float>(kv_all.data() + d_off,
                                    static_cast<std::size_t>(hd)));
      }
    }

    // Build topk_all indices for each query token t in 0..seq_len-1
    for (std::int32_t t = 0; t < seq_len; ++t) {
      const std::int32_t tok = b * seq_len + t;
      const std::int32_t pos = start_pos + t;
      const std::int32_t w_start = std::max(0, pos - win + 1);
      const std::size_t out_row = static_cast<std::size_t>(tok * total_topk);
      for (std::int32_t k = 0; k < win_topk; ++k) {
        const std::int32_t k_pos = w_start + k;
        topk_all[out_row + static_cast<std::size_t>(k)] =
            (k_pos <= pos) ? (k_pos - (start_pos - prev_tail)) : -1;
      }
      for (std::int32_t k = 0; k < comp_k; ++k) {
        const std::int32_t c_idx =
            comp_topk_idxs[static_cast<std::size_t>(tok * comp_k + k)];
        topk_all[out_row + static_cast<std::size_t>(win_topk + k)] =
            (c_idx >= 0) ? (win_buf_len + c_idx) : -1;
      }
    }
  }

  std::vector<float> attn_out;
  sparse_attn_cpu(q, kv_all, lw.attn_sink, topk_all, bsz, seq_len, n_heads, hd,
                  total_kv_len, total_topk, 1.0F / std::sqrt(static_cast<float>(hd)),
                  overrides.disable_attn_sink, attn_out, mode);
  if (!overrides.disable_rope_inverse) {
    apply_rotary_interleaved_f32(attn_out, chunk_cos_sin, bsz, seq_len, n_heads,
                                 hd, rd, true);
  }
  if (mode == PrecisionMode::bf16_quant_sim) {
    fp8_block32_quant_dequant_f32(attn_out, true);
  }

  std::vector<float> wo_a_out;
  const std::int32_t group_in = (n_heads * hd) / cfg.o_groups;
  grouped_wo_a_cpu(attn_out, lw.wo_a, rows, cfg.o_groups, group_in,
                   cfg.o_lora_rank, wo_a_out, mode);
  out = linear_matmul(wo_a_out, lw.wo_b, rows, mode);
}

[[nodiscard]] std::vector<std::int64_t>
compute_engram_hashes(const DeepSeekV41Config &cfg,
                      const EngramHashTable &ht, DeepSeekV41State &state,
                      std::span<const std::int32_t> input_ids,
                      std::int32_t bsz, std::int32_t seq_len,
                      std::int32_t start_pos,
                      std::span<const std::uint8_t> engram_mask) {
  const std::int32_t n_el =
      static_cast<std::int32_t>(cfg.engram_layer_ids.size());
  const std::int32_t max_ng = cfg.engram_max_ngram_size;
  const std::int32_t nh = ht.n_hash_cols;
  constexpr std::int64_t kDead = -1;

  for (std::int32_t b = 0; b < bsz; ++b) {
    for (std::int32_t t = 0; t < seq_len; ++t) {
      const std::size_t idx = static_cast<std::size_t>(b * seq_len + t);
      const std::int32_t tid = input_ids[idx];
      std::int64_t val = ht.token_map[static_cast<std::size_t>(tid)];
      if (!engram_mask.empty() && engram_mask[idx] == 0U) {
        val = kDead;
      }
      state.engram_token_cache[static_cast<std::size_t>(
          b * cfg.max_seq_len + start_pos + t)] = val;
    }
  }

  std::vector<std::int64_t> out(
      static_cast<std::size_t>(bsz * seq_len * n_el * nh), 0);
  std::vector<std::int64_t> shifted(static_cast<std::size_t>(max_ng), 0);

  for (std::int32_t b = 0; b < bsz; ++b) {
    const std::size_t c_base = static_cast<std::size_t>(b * cfg.max_seq_len);
    for (std::int32_t t = 0; t < seq_len; ++t) {
      const std::int32_t pos = start_pos + t;
      bool blocked = false;
      for (std::int32_t shift = 0; shift < max_ng; ++shift) {
        const std::int32_t p = std::max(0, pos - shift);
        const std::int64_t src =
            state.engram_token_cache[c_base + static_cast<std::size_t>(p)];
        if (pos < shift || src == kDead) {
          blocked = true;
        }
        shifted[static_cast<std::size_t>(shift)] = blocked ? ht.pad_id : src;
      }
      for (std::int32_t li = 0; li < n_el; ++li) {
        std::int64_t rolling =
            shifted[0] *
            ht.multipliers[static_cast<std::size_t>(li * max_ng)];
        for (std::int32_t i = 1; i < max_ng; ++i) {
          rolling ^=
              shifted[static_cast<std::size_t>(i)] *
              ht.multipliers[static_cast<std::size_t>(li * max_ng + i)];
          for (std::int32_t h_i = 0; h_i < cfg.engram_n_heads; ++h_i) {
            const std::int32_t col = (i - 1) * cfg.engram_n_heads + h_i;
            const std::int64_t mod =
                ht.primes[static_cast<std::size_t>(li * nh + col)];
            const std::int64_t off =
                ht.offsets[static_cast<std::size_t>(li * nh + col)];
            // Python `%` always yields [0, mod - 1]
            std::int64_t rem = rolling % mod;
            if (rem < 0) {
              rem += mod;
            }
            const std::size_t dst = static_cast<std::size_t>(
                ((b * seq_len + t) * n_el + li) * nh + col);
            out[dst] = rem + off;
          }
        }
      }
    }
  }
  return out;
}

[[nodiscard]] std::vector<float>
apply_engram_cpu(const DeepSeekV41Config &cfg, const EngramWeights &ew,
                 std::span<const float> h_stream,
                 std::span<const std::int64_t> layer_hash_ids,
                 std::int32_t bsz, std::int32_t seq_len,
                 std::span<const std::uint8_t> engram_mask, PrecisionMode mode,
                 bool disable_signed_sqrt) {
  const std::int32_t rows = bsz * seq_len;
  const std::int32_t dim = cfg.hidden_size;
  const std::int32_t hc = cfg.hc_mult;
  const std::int32_t n_cols =
      (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
  const std::int32_t ehd = cfg.engram_head_dim;

  std::vector<float> flat_emb(
      static_cast<std::size_t>(rows * n_cols * ehd), 0.0F);
  if (ew.offload_table != nullptr) {
    const std::size_t total_lookups =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(n_cols);
    const std::vector<std::uint8_t> packed =
        (seq_len > 1)
            ? ew.offload_table->read_rows_packed_prefill(
                  layer_hash_ids.first(total_lookups))
            : ew.offload_table->read_rows_packed(
                  layer_hash_ids.first(total_lookups));
    ew.offload_table->dequant_packed_rows_f32(
        packed, static_cast<std::uint32_t>(total_lookups), flat_emb);
    round_span_bf16(flat_emb, mode);
  } else {
    for (std::int32_t r = 0; r < rows; ++r) {
      for (std::int32_t c = 0; c < n_cols; ++c) {
        const std::int64_t eid =
            layer_hash_ids[static_cast<std::size_t>(r * n_cols + c)];
        if (eid < 0 || eid >= ew.num_embeddings) {
          throw std::out_of_range("Engram hash id out of table range");
        }
        const std::size_t dst_off =
            static_cast<std::size_t>((r * n_cols + c) * ehd);
        if (!ew.embed_fp8_rows.empty()) {
          const std::size_t rb =
              static_cast<std::size_t>(eid) *
              static_cast<std::size_t>(ehd + ehd / 32);
          for (std::int32_t d = 0; d < ehd; ++d) {
            const float w =
                decode_f8_e4m3fn(ew.embed_fp8_rows[rb + static_cast<std::size_t>(d)]);
            const std::uint8_t s_code =
                ew.embed_fp8_rows[rb + static_cast<std::size_t>(ehd + (d >> 5U))];
            const float sc = std::bit_cast<float>(
                (s_code == 0U) ? 0x00400000U
                               : (static_cast<std::uint32_t>(s_code) << 23U));
            float v = w * sc;
            if (mode == PrecisionMode::bf16_quant_sim) {
              v = bf16_round_f32(v);
            }
            flat_emb[dst_off + static_cast<std::size_t>(d)] = v;
          }
        } else {
          const std::size_t src_off =
              static_cast<std::size_t>(eid) * static_cast<std::size_t>(ehd);
          for (std::int32_t d = 0; d < ehd; ++d) {
            float v = ew.embed_f32[src_off + static_cast<std::size_t>(d)];
            if (mode == PrecisionMode::bf16_quant_sim) {
              v = bf16_round_f32(v);
            }
            flat_emb[dst_off + static_cast<std::size_t>(d)] = v;
          }
        }
      }
    }
  }

  const auto kv = linear_matmul(flat_emb, ew.wkv, rows, mode);
  const std::int32_t kv_stride = (hc + 1) * dim;
  const std::int32_t key_stride = hc * dim;
  const float inv_dim = 1.0F / static_cast<float>(dim);
  const float inv_sqrt_dim = 1.0F / std::sqrt(static_cast<float>(dim));
  std::vector<float> out(h_stream.begin(), h_stream.end());

  for (std::int32_t r = 0; r < rows; ++r) {
    const std::size_t kv_off = static_cast<std::size_t>(r * kv_stride);
    const std::size_t val_off = kv_off + static_cast<std::size_t>(key_stride);
    const bool zero_gate =
        (!engram_mask.empty() && engram_mask[static_cast<std::size_t>(r)] == 0U);
    for (std::int32_t c = 0; c < hc; ++c) {
      const std::size_t h_off = static_cast<std::size_t>((r * hc + c) * dim);
      const std::size_t k_off = kv_off + static_cast<std::size_t>(c * dim);
      const std::size_t w_off = static_cast<std::size_t>(c * dim);
      double sum_h2 = 0.0;
      double sum_k2 = 0.0;
      double sum_dot = 0.0;
      for (std::int32_t d = 0; d < dim; ++d) {
        const float hv = h_stream[h_off + static_cast<std::size_t>(d)];
        const float kv_v = kv[k_off + static_cast<std::size_t>(d)];
        const float w = ew.q_weight[w_off + static_cast<std::size_t>(d)] *
                        ew.k_weight[w_off + static_cast<std::size_t>(d)];
        sum_h2 += static_cast<double>(hv) * static_cast<double>(hv);
        sum_k2 += static_cast<double>(kv_v) * static_cast<double>(kv_v);
        sum_dot += static_cast<double>(hv) * static_cast<double>(w) *
                   static_cast<double>(kv_v);
      }
      const double rstd =
          (1.0 / std::sqrt(sum_h2 * inv_dim + cfg.rms_norm_eps)) *
          (1.0 / std::sqrt(sum_k2 * inv_dim + cfg.rms_norm_eps));
      const float dot = static_cast<float>(sum_dot * rstd * inv_sqrt_dim);
      float g_in = dot;
      if (!disable_signed_sqrt) {
        g_in = std::copysign(
            std::sqrt(std::max(std::fabs(dot), 1.0e-6F)), dot);
      }
      const float gate = zero_gate ? 0.0F : sigmoid_f(g_in);
      for (std::int32_t d = 0; d < dim; ++d) {
        float y =
            h_stream[h_off + static_cast<std::size_t>(d)] +
            gate * kv[val_off + static_cast<std::size_t>(d)];
        if (mode == PrecisionMode::bf16_quant_sim) {
          y = bf16_round_f32(y);
        }
        out[h_off + static_cast<std::size_t>(d)] = y;
      }
    }
  }
  return out;
}

[[nodiscard]] std::int32_t next_prime(std::int32_t start,
                                      std::unordered_set<std::int64_t> &seen) {
  auto is_prime = [](std::int64_t n) {
    if (n < 2) {
      return false;
    }
    if (n == 2 || n == 3) {
      return true;
    }
    if ((n % 2) == 0 || (n % 3) == 0) {
      return false;
    }
    for (std::int64_t f = 5; f * f <= n; f += 6) {
      if ((n % f) == 0 || (n % (f + 2)) == 0) {
        return false;
      }
    }
    return true;
  };
  std::int64_t cand = static_cast<std::int64_t>(start) + 1;
  while (!is_prime(cand) || seen.contains(cand)) {
    ++cand;
  }
  seen.insert(cand);
  return static_cast<std::int32_t>(cand);
}

[[nodiscard]] std::vector<float> read_1d_or_flat(const ArtifactModel &art,
                                                 const ArtifactObject &obj) {
  const auto data = art.plane_bytes(obj, art.plane(obj, "data"));
  if (obj.format == "direct_bf16_v1") {
    const std::size_t n = data.size() / 2U;
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t b = 0U;
      std::memcpy(&b, data.data() + i * 2U, 2U);
      out[i] = bf16_bits_to_f32(b);
    }
    return out;
  }
  if (obj.format == "direct_fp32_v1" || obj.format == "direct_f32_v1") {
    const std::size_t n = data.size() / 4U;
    std::vector<float> out(n);
    std::memcpy(out.data(), data.data(), n * sizeof(float));
    return out;
  }
  throw std::invalid_argument("unsupported direct format: " + obj.format);
}

[[nodiscard]] std::vector<float> decode_2d_object(const ArtifactModel &art,
                                                  const ArtifactObject &obj) {
  if (obj.format == "direct_bf16_v1" || obj.format == "direct_fp32_v1" ||
      obj.format == "direct_f32_v1") {
    return read_1d_or_flat(art, obj);
  }
  const std::uint64_t rows = obj.shape.at(0);
  const std::uint64_t cols = obj.shape.at(1);
  std::vector<float> out(static_cast<std::size_t>(rows * cols));
  for (std::uint64_t r = 0; r < rows; ++r) {
    const auto row_v = art.decode_weight_row(obj, r, 0ULL, cols, true);
    std::copy(row_v.begin(), row_v.end(),
              out.begin() + static_cast<std::ptrdiff_t>(r * cols));
  }
  return out;
}

} // namespace

float bf16_round_f32(float v) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
    return v;
  }
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  const std::uint32_t rounded = (bits + 0x7FFFU + lsb) & 0xFFFF0000U;
  return std::bit_cast<float>(rounded);
}

void fp8_block32_quant_dequant_f32(std::span<float> data, bool round_ue8m0) {
  constexpr std::size_t kBlk = 32U;
  constexpr float kFp8Max = 448.0F;
  constexpr float kInvMax = 1.0F / kFp8Max;
  for (std::size_t off = 0; off + kBlk <= data.size(); off += kBlk) {
    float amax = 1.0e-4F;
    for (std::size_t i = 0; i < kBlk; ++i) {
      amax = std::max(amax, std::fabs(data[off + i]));
    }
    const float sc =
        round_ue8m0 ? fast_round_pow2_f32(amax * kInvMax) : (amax * kInvMax);
    const float inv_s = 1.0F / sc;
    for (std::size_t i = 0; i < kBlk; ++i) {
      const float q = decode_f8_e4m3fn(
          encode_f8_e4m3fn(std::clamp(data[off + i] * inv_s, -kFp8Max, kFp8Max)));
      data[off + i] = bf16_round_f32(q * sc);
    }
  }
}

void fp4_act_quant_dequant_f32(std::span<float> data, std::int32_t block_size,
                               bool e4m3_scale) {
  const std::size_t blk = static_cast<std::size_t>(block_size);
  const float min_amax =
      e4m3_scale ? (6.0F * std::ldexp(1.0F, -9)) : (6.0F * std::ldexp(1.0F, -126));
  for (std::size_t off = 0; off + blk <= data.size(); off += blk) {
    float amax = min_amax;
    for (std::size_t i = 0; i < blk; ++i) {
      amax = std::max(amax, std::fabs(data[off + i]));
    }
    const float sc =
        e4m3_scale ? decode_f8_e4m3fn(encode_f8_e4m3fn(amax / 6.0F))
                   : fast_round_pow2_f32(amax / 6.0F);
    const float inv_s = 1.0F / sc;
    for (std::size_t i = 0; i < blk; ++i) {
      const float q =
          dequant_e2m1_nibble(quant_e2m1_nibble(std::clamp(data[off + i] * inv_s, -6.0F, 6.0F)));
      data[off + i] = bf16_round_f32(q * sc);
    }
  }
}

void precompute_freqs_cos_sin(std::int32_t rope_dim, std::int32_t seqlen,
                              std::int32_t orig_seqlen, double theta,
                              double factor, double beta_fast, double beta_slow,
                              std::vector<float> &out_cos_sin) {
  const std::int32_t half = rope_dim / 2;
  std::vector<float> freqs(static_cast<std::size_t>(half));
  for (std::int32_t i = 0; i < half; ++i) {
    freqs[static_cast<std::size_t>(i)] = static_cast<float>(
        1.0 / std::pow(theta, static_cast<double>(2 * i) /
                                  static_cast<double>(rope_dim)));
  }
  if (orig_seqlen > 0) {
    auto corr_dim = [&](double rots) {
      return static_cast<double>(rope_dim) *
             std::log(static_cast<double>(orig_seqlen) /
                      (rots * 2.0 * static_cast<double>(kM_PI_F))) /
             (2.0 * std::log(theta));
    };
    const double low = std::max(std::floor(corr_dim(beta_fast)), 0.0);
    const double high =
        std::min(std::ceil(corr_dim(beta_slow)), static_cast<double>(rope_dim - 1));
    const double span = std::max(high - low, 1.0e-3);
    for (std::int32_t i = 0; i < half; ++i) {
      const double ramp = std::clamp((static_cast<double>(i) - low) / span, 0.0, 1.0);
      const double smooth = 1.0 - ramp;
      const double f = static_cast<double>(freqs[static_cast<std::size_t>(i)]);
      freqs[static_cast<std::size_t>(i)] =
          static_cast<float>((f / factor) * (1.0 - smooth) + f * smooth);
    }
  }
  out_cos_sin.resize(static_cast<std::size_t>(seqlen * rope_dim));
  for (std::int32_t s = 0; s < seqlen; ++s) {
    for (std::int32_t i = 0; i < half; ++i) {
      const float ang =
          static_cast<float>(s) * freqs[static_cast<std::size_t>(i)];
      out_cos_sin[static_cast<std::size_t>(s * rope_dim + 2 * i)] =
          std::cos(ang);
      out_cos_sin[static_cast<std::size_t>(s * rope_dim + 2 * i + 1)] =
          std::sin(ang);
    }
  }
}

void apply_rotary_interleaved_f32(std::span<float> x,
                                  std::span<const float> cos_sin,
                                  std::int32_t bsz, std::int32_t seqlen,
                                  std::int32_t heads, std::int32_t stride,
                                  std::int32_t rope_dim, bool inverse) {
  const std::int32_t half = rope_dim / 2;
  for (std::int32_t b = 0; b < bsz; ++b) {
    for (std::int32_t s = 0; s < seqlen; ++s) {
      const std::size_t f_off = static_cast<std::size_t>(s * rope_dim);
      for (std::int32_t h = 0; h < heads; ++h) {
        const std::size_t r_off =
            static_cast<std::size_t>((b * seqlen + s) * heads + h) *
                static_cast<std::size_t>(stride) +
            static_cast<std::size_t>(stride - rope_dim);
        for (std::int32_t p = 0; p < half; ++p) {
          const float cs = cos_sin[f_off + static_cast<std::size_t>(2 * p)];
          const float sn_raw =
              cos_sin[f_off + static_cast<std::size_t>(2 * p + 1)];
          const float sn = inverse ? -sn_raw : sn_raw;
          const float x0 = x[r_off + static_cast<std::size_t>(2 * p)];
          const float x1 = x[r_off + static_cast<std::size_t>(2 * p + 1)];
          x[r_off + static_cast<std::size_t>(2 * p)] = x0 * cs - x1 * sn;
          x[r_off + static_cast<std::size_t>(2 * p + 1)] = x1 * cs + x0 * sn;
        }
      }
    }
  }
}

DeepSeekV41Config DeepSeekV41Config::from_qwen_config(const QwenModelConfig &src,
                                                      std::int32_t max_batch,
                                                      std::int32_t max_seq) {
  if (!src.is_deepseek_v41) {
    throw std::invalid_argument(
        "DeepSeekV41Config::from_qwen_config requires is_deepseek_v41=true");
  }
  DeepSeekV41Config c;
  c.vocab_size = src.vocab_size;
  c.hidden_size = src.hidden_size;
  c.moe_intermediate_size = src.intermediate_size;
  c.num_hidden_layers = src.num_hidden_layers;
  c.num_attention_heads = src.num_attention_heads;
  c.num_key_value_heads = src.num_key_value_heads;
  c.head_dim = src.head_dim;
  c.qk_rope_head_dim = src.qk_rope_head_dim;
  c.q_lora_rank = src.q_lora_rank;
  c.o_lora_rank = src.o_lora_rank;
  c.o_groups = src.o_groups;
  c.rms_norm_eps = src.rms_norm_eps;
  c.swiglu_limit = src.swiglu_limit;
  c.sliding_window = src.sliding_window;
  c.n_routed_experts = src.num_experts;
  c.num_experts_per_tok = src.num_experts_per_token;
  c.scoring_func = src.moe_scoring_func;
  c.norm_topk_prob = src.norm_topk_prob;
  c.routed_scaling_factor = src.routed_scaling_factor;
  c.compress_ratios = src.compress_ratios;
  c.kv_source_layer_ids = src.kv_source_layer_ids;
  c.index_source_layer_ids = src.index_source_layer_ids;
  c.rope_theta = src.rope_theta;
  c.compress_rope_theta = src.compress_rope_theta;
  c.rope_original_max_position_embeddings =
      src.rope_original_max_position_embeddings;
  c.rope_scaling_factor = src.rope_scaling_factor;
  c.rope_yarn_beta_fast = src.rope_yarn_beta_fast;
  c.rope_yarn_beta_slow = src.rope_yarn_beta_slow;
  c.index_n_heads = src.index_n_heads;
  c.index_head_dim = src.index_head_dim;
  c.index_topk = src.index_topk;
  c.candidate_source_layer_id = src.candidate_source_layer_id;
  c.candidate_topk_blocks = src.candidate_topk_blocks;
  c.candidate_block_size = src.candidate_block_size;
  c.hc_mult = src.hc_mult;
  c.hc_sinkhorn_iters = src.hc_sinkhorn_iters;
  c.hc_eps = src.hc_eps;
  c.engram_layer_ids = src.engram_layer_ids;
  c.engram_num_embeddings = src.engram_num_embeddings;
  c.engram_max_ngram_size = src.engram_max_ngram_size;
  c.engram_vocab_size = src.engram_vocab_size;
  c.engram_n_heads = src.engram_n_heads;
  c.engram_head_dim = src.engram_head_dim;
  c.engram_pad_token_id = src.engram_pad_token_id;
  c.engram_compressed_vocab_size = src.engram_compressed_vocab_size;
  c.num_nextn_predict_layers = src.num_nextn_predict_layers;
  c.dspark_block_size = src.dspark_block_size;
  c.dspark_noise_token_id = src.dspark_noise_token_id;
  c.dspark_target_layer_ids = src.dspark_target_layer_ids;
  c.dspark_markov_rank = src.dspark_markov_rank;
  c.dspark_n_routed_experts = src.dspark_n_routed_experts;
  c.dspark_num_experts_per_tok = src.dspark_num_experts_per_tok;
  c.vision_enabled = src.vision_config.enabled;
  c.vision_num_layers = src.vision_config.depth;
  c.vision_hidden_size = src.vision_config.hidden_size;
  c.vision_num_heads = src.vision_config.num_heads;
  c.vision_intermediate_size = src.vision_config.intermediate_size;
  c.vision_patch_size = src.vision_config.patch_size;
  c.vision_rope_theta = src.vision_config.rope_theta;
  c.vision_downsample_ratio = src.vision_config.downsample_ratio;
  c.image_token_id = src.vision_config.image_token_id;
  c.max_batch_size = max_batch;
  c.max_seq_len = max_seq;
  return c;
}

EngramHashTable
build_engram_hash_table(const DeepSeekV41Config &cfg,
                        std::span<const std::int64_t> custom_token_map) {
  EngramHashTable ht;
  if (cfg.engram_layer_ids.empty()) {
    return ht;
  }
  if (!custom_token_map.empty()) {
    ht.token_map.assign(custom_token_map.begin(), custom_token_map.end());
  } else {
    ht.token_map.resize(static_cast<std::size_t>(cfg.vocab_size));
    for (std::int32_t i = 0; i < cfg.vocab_size; ++i) {
      ht.token_map[static_cast<std::size_t>(i)] =
          (cfg.engram_compressed_vocab_size > 0)
              ? (i % cfg.engram_compressed_vocab_size)
              : i;
    }
  }
  const std::int64_t comp_vocab =
      (cfg.engram_compressed_vocab_size > 0)
          ? cfg.engram_compressed_vocab_size
          : static_cast<std::int64_t>(cfg.vocab_size);
  ht.compressed_vocab_size = comp_vocab;
  ht.pad_id = (cfg.engram_pad_token_id >= 0 &&
               cfg.engram_pad_token_id <
                   static_cast<std::int32_t>(ht.token_map.size()))
                  ? ht.token_map[static_cast<std::size_t>(cfg.engram_pad_token_id)]
                  : 0;

  const std::int32_t n_el =
      static_cast<std::int32_t>(cfg.engram_layer_ids.size());
  const std::int32_t max_ng = cfg.engram_max_ngram_size;
  const std::int32_t nh = (max_ng - 1) * cfg.engram_n_heads;
  ht.n_hash_cols = nh;
  ht.primes.resize(static_cast<std::size_t>(n_el * nh));
  ht.offsets.resize(static_cast<std::size_t>(n_el * nh));
  ht.multipliers.resize(static_cast<std::size_t>(n_el * max_ng));

  // Match official inference/engram.py exact prime search & RNG multipliers
  std::unordered_set<std::int64_t> seen;
  for (std::int32_t li = 0; li < n_el; ++li) {
    std::int64_t running_off = 0;
    for (std::int32_t ng = 0; ng < max_ng - 1; ++ng) {
      std::int32_t cur = static_cast<std::int32_t>(cfg.engram_vocab_size - 1);
      for (std::int32_t h = 0; h < cfg.engram_n_heads; ++h) {
        cur = next_prime(cur, seen);
        const std::size_t idx =
            static_cast<std::size_t>(li * nh + ng * cfg.engram_n_heads + h);
        ht.primes[idx] = cur;
        ht.offsets[idx] = running_off;
        running_off += cur;
      }
    }
    const std::uint64_t layer_id =
        static_cast<std::uint64_t>(cfg.engram_layer_ids[static_cast<std::size_t>(li)]);
    const std::int64_t max_long = std::numeric_limits<std::int64_t>::max();
    const std::uint64_t bound = static_cast<std::uint64_t>(
        std::max<std::int64_t>(1, (max_long / comp_vocab) / 2));
    // Deterministic odd multipliers when caller does not inject Numpy PCG64 ones
    std::mt19937_64 rng(10007ULL * layer_id);
    for (std::int32_t m = 0; m < max_ng; ++m) {
      const std::int64_t val = static_cast<std::int64_t>(rng() % bound);
      ht.multipliers[static_cast<std::size_t>(li * max_ng + m)] = val * 2 + 1;
    }
  }
  return ht;
}

DeepSeekV41State DeepSeekV41State::allocate(const DeepSeekV41Config &cfg,
                                            std::int32_t batch_size,
                                            KvCacheMode kv_mode) {
  DeepSeekV41State s;
  s.batch_size = batch_size;
  s.max_seq_len = cfg.max_seq_len;
  s.kv_cache_mode = kv_mode;

  const std::int32_t L = cfg.num_hidden_layers;
  s.kv_owner_layer.assign(static_cast<std::size_t>(L), -1);
  s.index_owner_layer.assign(static_cast<std::size_t>(L), -1);
  std::int32_t cur_kv = -1;
  std::int32_t cur_idx = -1;
  for (std::int32_t l = 0; l < L; ++l) {
    if (std::find(cfg.kv_source_layer_ids.begin(),
                  cfg.kv_source_layer_ids.end(), l) !=
        cfg.kv_source_layer_ids.end()) {
      cur_kv = l;
    }
    if (std::find(cfg.index_source_layer_ids.begin(),
                  cfg.index_source_layer_ids.end(), l) !=
        cfg.index_source_layer_ids.end()) {
      cur_idx = l;
    }
    const std::int32_t r =
        (l < static_cast<std::int32_t>(cfg.compress_ratios.size()))
            ? cfg.compress_ratios[static_cast<std::size_t>(l)]
            : 0;
    s.kv_owner_layer[static_cast<std::size_t>(l)] = (r > 0) ? cur_kv : -1;
    s.index_owner_layer[static_cast<std::size_t>(l)] = (r > 0) ? cur_idx : -1;
  }

  s.window_kv_cache.resize(static_cast<std::size_t>(L));
  s.compress_kv_cache.resize(static_cast<std::size_t>(L));
  s.comp_kv_state.resize(static_cast<std::size_t>(L));
  s.comp_score_state.resize(static_cast<std::size_t>(L));
  s.index_k_cache.resize(static_cast<std::size_t>(L));

  for (std::int32_t l = 0; l < L; ++l) {
    s.window_kv_cache[static_cast<std::size_t>(l)].assign(
        static_cast<std::size_t>(batch_size * cfg.sliding_window * cfg.head_dim),
        0.0F);
    const std::int32_t r =
        (l < static_cast<std::int32_t>(cfg.compress_ratios.size()))
            ? cfg.compress_ratios[static_cast<std::size_t>(l)]
            : 0;
    if (s.kv_owner_layer[static_cast<std::size_t>(l)] == l && r > 0) {
      const std::int32_t clen = cfg.max_seq_len / r;
      s.compress_kv_cache[static_cast<std::size_t>(l)].resize(
          static_cast<std::size_t>(batch_size * clen));
      if (r > 1) {
        s.comp_kv_state[static_cast<std::size_t>(l)].assign(
            static_cast<std::size_t>(batch_size * r * cfg.head_dim), 0.0F);
        s.comp_score_state[static_cast<std::size_t>(l)].assign(
            static_cast<std::size_t>(batch_size * r * cfg.head_dim),
            -std::numeric_limits<float>::infinity());
      }
      if (std::find(cfg.index_source_layer_ids.begin(),
                    cfg.index_source_layer_ids.end(), l) !=
          cfg.index_source_layer_ids.end()) {
        s.index_k_cache[static_cast<std::size_t>(l)].assign(
            static_cast<std::size_t>(batch_size * clen * cfg.index_head_dim),
            0.0F);
      }
    }
  }
  s.engram_token_cache.assign(
      static_cast<std::size_t>(batch_size * cfg.max_seq_len), -1);
  s.mtp_window_kv_cache.resize(
      static_cast<std::size_t>(cfg.num_nextn_predict_layers));
  for (auto &mw : s.mtp_window_kv_cache) {
    mw.assign(
        static_cast<std::size_t>(batch_size * cfg.sliding_window * cfg.head_dim),
        0.0F);
  }
  return s;
}

void DeepSeekV41State::reset() {
  for (auto &w : window_kv_cache) {
    std::fill(w.begin(), w.end(), 0.0F);
  }
  for (auto &cc : compress_kv_cache) {
    for (auto &entry : cc) {
      entry = {};
    }
  }
  for (auto &kv : comp_kv_state) {
    std::fill(kv.begin(), kv.end(), 0.0F);
  }
  for (auto &sc : comp_score_state) {
    std::fill(sc.begin(), sc.end(), -std::numeric_limits<float>::infinity());
  }
  for (auto &ik : index_k_cache) {
    std::fill(ik.begin(), ik.end(), 0.0F);
  }
  std::fill(engram_token_cache.begin(), engram_token_cache.end(), -1);
  for (auto &mw : mtp_window_kv_cache) {
    std::fill(mw.begin(), mw.end(), 0.0F);
  }
}

DeepSeekV41Weights load_weights_from_artifact(
    const ArtifactModel &artifact, const DeepSeekV41Config &cfg,
    EngramResidency engram_residency) {
  std::unordered_map<std::string, const ArtifactObject *> by_name;
  for (const auto &obj : artifact.objects()) {
    by_name.emplace(obj.name, &obj);
  }
  auto require_2d = [&](const std::string &mod) -> LinearWeight {
    const auto it = by_name.find(mod);
    const ArtifactObject *obj =
        (it != by_name.end()) ? it->second
                              : by_name.contains(mod + ".weight")
                                    ? by_name.at(mod + ".weight")
                                    : nullptr;
    if (obj == nullptr) {
      throw std::runtime_error("missing DeepSeek-V4.1 2D artifact object: " + mod);
    }
    return {static_cast<std::int32_t>(obj->shape.at(0)),
            static_cast<std::int32_t>(obj->shape.at(1)),
            decode_2d_object(artifact, *obj)};
  };
  auto require_vec = [&](const std::string &name) -> std::vector<float> {
    const auto it = by_name.find(name);
    if (it == by_name.end()) {
      throw std::runtime_error("missing DeepSeek-V4.1 tensor: " + name);
    }
    return read_1d_or_flat(artifact, *it->second);
  };

  DeepSeekV41Weights w;
  w.embed = require_2d("embed");
  w.norm = require_vec("norm.weight");
  w.head = require_2d("head");
  w.layers.resize(static_cast<std::size_t>(cfg.num_hidden_layers));

  for (std::int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::string lp = "layers." + std::to_string(l) + ".";
    auto &lw = w.layers[static_cast<std::size_t>(l)];
    lw.attn_norm = require_vec(lp + "attn_norm.weight");
    lw.ffn_norm = require_vec(lp + "ffn_norm.weight");
    lw.hc_attn_fn = require_vec(lp + "hc_attn_fn");
    lw.hc_attn_base = require_vec(lp + "hc_attn_base");
    lw.hc_attn_scale = require_vec(lp + "hc_attn_scale");
    lw.hc_ffn_fn = require_vec(lp + "hc_ffn_fn");
    lw.hc_ffn_base = require_vec(lp + "hc_ffn_base");
    lw.hc_ffn_scale = require_vec(lp + "hc_ffn_scale");
    lw.wq_a = require_2d(lp + "attn.wq_a");
    lw.q_norm = require_vec(lp + "attn.q_norm.weight");
    lw.wq_b = require_2d(lp + "attn.wq_b");
    lw.wkv = require_2d(lp + "attn.wkv");
    lw.kv_norm = require_vec(lp + "attn.kv_norm.weight");
    lw.wo_a = require_2d(lp + "attn.wo_a");
    lw.wo_b = require_2d(lp + "attn.wo_b");
    lw.attn_sink = require_vec(lp + "attn.attn_sink");
    lw.gate.weight = require_2d(lp + "ffn.gate");
    lw.gate.bias = require_vec(lp + "ffn.gate.bias");
    if (by_name.contains(lp + "ffn.gate.bias_vl")) {
      lw.gate.bias_vl = require_vec(lp + "ffn.gate.bias_vl");
    }
    lw.shared_experts.w1 = require_2d(lp + "ffn.shared_experts.w1");
    lw.shared_experts.w2 = require_2d(lp + "ffn.shared_experts.w2");
    lw.shared_experts.w3 = require_2d(lp + "ffn.shared_experts.w3");

    const auto &o_w1 = *by_name.at(lp + "ffn.experts.w1");
    const auto &o_w2 = *by_name.at(lp + "ffn.experts.w2");
    const auto &o_w3 = *by_name.at(lp + "ffn.experts.w3");
    const std::uint64_t E = o_w1.shape.at(0);
    lw.experts.resize(static_cast<std::size_t>(E));
    for (std::uint64_t e = 0; e < E; ++e) {
      auto read_exp = [&](const ArtifactObject &o) -> LinearWeight {
        const std::uint64_t rN = o.shape.at(1);
        const std::uint64_t rK = o.shape.at(2);
        std::vector<float> buf(static_cast<std::size_t>(rN * rK));
        if (o.format == "direct_bf16_v1" || o.format == "direct_fp32_v1" ||
            o.format == "direct_f32_v1") {
          const auto flat = read_1d_or_flat(artifact, o);
          std::copy_n(flat.begin() + static_cast<std::ptrdiff_t>(e * rN * rK),
                      static_cast<std::size_t>(rN * rK), buf.begin());
          return {static_cast<std::int32_t>(rN), static_cast<std::int32_t>(rK),
                  std::move(buf)};
        }
        for (std::uint64_t r = 0; r < rN; ++r) {
          const auto rv =
              artifact.decode_weight_row(o, e * rN + r, 0ULL, rK, true);
          std::copy(rv.begin(), rv.end(),
                    buf.begin() + static_cast<std::ptrdiff_t>(r * rK));
        }
        return {static_cast<std::int32_t>(rN), static_cast<std::int32_t>(rK),
                std::move(buf)};
      };
      lw.experts[static_cast<std::size_t>(e)].w1 = read_exp(o_w1);
      lw.experts[static_cast<std::size_t>(e)].w2 = read_exp(o_w2);
      lw.experts[static_cast<std::size_t>(e)].w3 = read_exp(o_w3);
    }

    const std::string emb_name = lp + "engram.embed";
    if (by_name.contains(emb_name) || by_name.contains(emb_name + ".weight")) {
      const auto &e_obj = by_name.contains(emb_name)
                              ? *by_name.at(emb_name)
                              : *by_name.at(emb_name + ".weight");
      EngramWeights ew;
      ew.num_embeddings = static_cast<std::int64_t>(e_obj.shape.at(0));
      if (is_engram_row_format(e_obj.format)) {
        ew.offload_table = DeepSeekEngramTable::from_artifact(
            artifact, e_obj.name, engram_residency);
      } else {
        ew.embed_f32 = decode_2d_object(artifact, e_obj);
      }
      ew.wkv = require_2d(lp + "engram.wkv");
      ew.q_weight = require_vec(lp + "engram.q_weight");
      ew.k_weight = require_vec(lp + "engram.k_weight");
      lw.engram = std::move(ew);
    }
  }
  return w;
}

std::vector<float> encode_vision_image(const DeepSeekV41Config &cfg,
                                       const VisionWeights &vis,
                                       std::span<const float> patches,
                                       std::int32_t n_vit_h,
                                       std::int32_t n_vit_w,
                                       PrecisionMode mode) {
  const std::int32_t np = n_vit_h * n_vit_w;
  const std::int32_t vdim = cfg.vision_hidden_size;
  const std::int32_t vheads = cfg.vision_num_heads;
  const std::int32_t vhd = vdim / vheads;
  const std::int32_t rope_dim = vhd / 2;
  const std::int32_t half_r = rope_dim / 2;

  // 2D half-split RoPE (inference/vision.py:get_vision_cos_sin)
  std::vector<float> cos_tab(static_cast<std::size_t>(np * rope_dim));
  std::vector<float> sin_tab(static_cast<std::size_t>(np * rope_dim));
  std::vector<double> inv_freq(static_cast<std::size_t>(half_r));
  for (std::int32_t i = 0; i < half_r; ++i) {
    inv_freq[static_cast<std::size_t>(i)] =
        1.0 / std::pow(cfg.vision_rope_theta,
                       static_cast<double>(2 * i) /
                           static_cast<double>(rope_dim));
  }
  for (std::int32_t hp = 0; hp < n_vit_h; ++hp) {
    for (std::int32_t wp = 0; wp < n_vit_w; ++wp) {
      const std::size_t row =
          static_cast<std::size_t>((hp * n_vit_w + wp) * rope_dim);
      for (std::int32_t i = 0; i < half_r; ++i) {
        const double ah =
            static_cast<double>(hp) * inv_freq[static_cast<std::size_t>(i)];
        const double aw =
            static_cast<double>(wp) * inv_freq[static_cast<std::size_t>(i)];
        cos_tab[row + static_cast<std::size_t>(i)] =
            static_cast<float>(std::cos(ah));
        sin_tab[row + static_cast<std::size_t>(i)] =
            static_cast<float>(std::sin(ah));
        cos_tab[row + static_cast<std::size_t>(half_r + i)] =
            static_cast<float>(std::cos(aw));
        sin_tab[row + static_cast<std::size_t>(half_r + i)] =
            static_cast<float>(std::sin(aw));
      }
    }
  }

  auto apply_half_rotary = [&](std::vector<float> &t) {
    const std::int32_t half_hd = vhd / 2;
    for (std::int32_t p = 0; p < np; ++p) {
      const std::size_t f_off = static_cast<std::size_t>(p * rope_dim);
      for (std::int32_t h = 0; h < vheads; ++h) {
        const std::size_t off =
            static_cast<std::size_t>((p * vheads + h) * vhd);
        for (std::int32_t i = 0; i < half_hd; ++i) {
          const float x1 = t[off + static_cast<std::size_t>(i)];
          const float x2 = t[off + static_cast<std::size_t>(half_hd + i)];
          const float cs = cos_tab[f_off + static_cast<std::size_t>(i)];
          const float sn = sin_tab[f_off + static_cast<std::size_t>(i)];
          float o1 = x1 * cs - x2 * sn;
          float o2 = x2 * cs + x1 * sn;
          if (mode == PrecisionMode::bf16_quant_sim) {
            o1 = bf16_round_f32(o1);
            o2 = bf16_round_f32(o2);
          }
          t[off + static_cast<std::size_t>(i)] = o1;
          t[off + static_cast<std::size_t>(half_hd + i)] = o2;
        }
      }
    }
  };

  // PatchEmbed
  std::vector<float> x = linear_matmul(patches, vis.patch_proj, np, mode);
  for (std::int32_t p = 0; p < np; ++p) {
    for (std::int32_t c = 0; c < vdim; ++c) {
      float v = x[static_cast<std::size_t>(p * vdim + c)] +
                vis.patch_bias[static_cast<std::size_t>(c)];
      if (mode == PrecisionMode::bf16_quant_sim) {
        v = bf16_round_f32(v);
      }
      x[static_cast<std::size_t>(p * vdim + c)] = v;
    }
  }

  std::vector<float> xn;
  const float attn_scale = 1.0F / std::sqrt(static_cast<float>(vhd));
  for (const auto &blk : vis.blocks) {
    // vision.py RMSNorm default eps=1e-6
    rms_norm_f32(x, blk.norm1, np, vdim, 1.0e-6, xn, mode);
    auto qkv = linear_matmul(xn, blk.wqkv, np, mode);
    for (std::int32_t p = 0; p < np; ++p) {
      for (std::int32_t c = 0; c < 3 * vdim; ++c) {
        float v = qkv[static_cast<std::size_t>(p * 3 * vdim + c)] +
                  blk.wqkv_bias[static_cast<std::size_t>(c)];
        if (mode == PrecisionMode::bf16_quant_sim) {
          v = bf16_round_f32(v);
        }
        qkv[static_cast<std::size_t>(p * 3 * vdim + c)] = v;
      }
    }
    std::vector<float> q(static_cast<std::size_t>(np * vdim));
    std::vector<float> k(static_cast<std::size_t>(np * vdim));
    std::vector<float> v(static_cast<std::size_t>(np * vdim));
    for (std::int32_t p = 0; p < np; ++p) {
      const std::size_t base3 = static_cast<std::size_t>(p * 3 * vdim);
      const std::size_t base = static_cast<std::size_t>(p * vdim);
      std::copy(qkv.begin() + static_cast<std::ptrdiff_t>(base3),
                qkv.begin() + static_cast<std::ptrdiff_t>(base3 + vdim),
                q.begin() + static_cast<std::ptrdiff_t>(base));
      std::copy(qkv.begin() + static_cast<std::ptrdiff_t>(base3 + vdim),
                qkv.begin() + static_cast<std::ptrdiff_t>(base3 + 2 * vdim),
                k.begin() + static_cast<std::ptrdiff_t>(base));
      std::copy(qkv.begin() + static_cast<std::ptrdiff_t>(base3 + 2 * vdim),
                qkv.begin() + static_cast<std::ptrdiff_t>(base3 + 3 * vdim),
                v.begin() + static_cast<std::ptrdiff_t>(base));
    }
    apply_half_rotary(q);
    apply_half_rotary(k);

    std::vector<float> ao(static_cast<std::size_t>(np * vdim), 0.0F);
    std::vector<float> probs(static_cast<std::size_t>(np));
    for (std::int32_t h = 0; h < vheads; ++h) {
      for (std::int32_t qi = 0; qi < np; ++qi) {
        const std::size_t q_off = static_cast<std::size_t>((qi * vheads + h) * vhd);
        float lmax = -std::numeric_limits<float>::infinity();
        for (std::int32_t ki = 0; ki < np; ++ki) {
          const std::size_t k_off =
              static_cast<std::size_t>((ki * vheads + h) * vhd);
          float dot = 0.0F;
          for (std::int32_t d = 0; d < vhd; ++d) {
            dot += q[q_off + static_cast<std::size_t>(d)] *
                   k[k_off + static_cast<std::size_t>(d)];
          }
          dot *= attn_scale;
          probs[static_cast<std::size_t>(ki)] = dot;
          lmax = std::max(lmax, dot);
        }
        float psum = 0.0F;
        for (std::int32_t ki = 0; ki < np; ++ki) {
          float pv = std::exp(probs[static_cast<std::size_t>(ki)] - lmax);
          probs[static_cast<std::size_t>(ki)] = pv;
          psum += pv;
        }
        for (std::int32_t ki = 0; ki < np; ++ki) {
          const float w = probs[static_cast<std::size_t>(ki)] / psum;
          const std::size_t v_off =
              static_cast<std::size_t>((ki * vheads + h) * vhd);
          for (std::int32_t d = 0; d < vhd; ++d) {
            ao[q_off + static_cast<std::size_t>(d)] +=
                w * v[v_off + static_cast<std::size_t>(d)];
          }
        }
      }
    }
    auto wo_out = linear_matmul(ao, blk.wo, np, mode);
    for (std::int32_t p = 0; p < np; ++p) {
      for (std::int32_t c = 0; c < vdim; ++c) {
        float y = x[static_cast<std::size_t>(p * vdim + c)] +
                  wo_out[static_cast<std::size_t>(p * vdim + c)] +
                  blk.wo_bias[static_cast<std::size_t>(c)];
        if (mode == PrecisionMode::bf16_quant_sim) {
          y = bf16_round_f32(y);
        }
        x[static_cast<std::size_t>(p * vdim + c)] = y;
      }
    }

    // MLP: w2(silu(gate) * up)
    rms_norm_f32(x, blk.norm2, np, vdim, 1.0e-6, xn, mode);
    const auto w1_out = linear_matmul(xn, blk.mlp_w1, np, mode);
    const std::int32_t vinter = cfg.vision_intermediate_size;
    std::vector<float> mlp_mid(static_cast<std::size_t>(np * vinter));
    for (std::int32_t p = 0; p < np; ++p) {
      const std::size_t src_off = static_cast<std::size_t>(p * 2 * vinter);
      const std::size_t dst_off = static_cast<std::size_t>(p * vinter);
      for (std::int32_t c = 0; c < vinter; ++c) {
        const float g = w1_out[src_off + static_cast<std::size_t>(c)];
        const float u = w1_out[src_off + static_cast<std::size_t>(vinter + c)];
        float a = (g / (1.0F + std::exp(-g))) * u;
        if (mode == PrecisionMode::bf16_quant_sim) {
          a = bf16_round_f32(a);
        }
        mlp_mid[dst_off + static_cast<std::size_t>(c)] = a;
      }
    }
    const auto w2_out = linear_matmul(mlp_mid, blk.mlp_w2, np, mode);
    for (std::size_t i = 0; i < x.size(); ++i) {
      x[i] += w2_out[i];
      if (mode == PrecisionMode::bf16_quant_sim) {
        x[i] = bf16_round_f32(x[i]);
      }
    }
  }
  rms_norm_f32(x, vis.norm, np, vdim, 1.0e-6, xn, mode);

  // Aligner (vision.py:114-119): pad right/bottom to multiple of r, unfold r x r
  const std::int32_t r = cfg.vision_downsample_ratio;
  const std::int32_t pad_h = (n_vit_h + r - 1) / r * r;
  const std::int32_t pad_w = (n_vit_w + r - 1) / r * r;
  const std::int32_t out_h = pad_h / r;
  const std::int32_t out_w = pad_w / r;
  const std::int32_t n_vis = out_h * out_w;
  const std::int32_t in_dim = vdim * r * r;
  std::vector<float> unfolded(static_cast<std::size_t>(n_vis * in_dim), 0.0F);
  for (std::int32_t oh = 0; oh < out_h; ++oh) {
    for (std::int32_t ow = 0; ow < out_w; ++ow) {
      const std::size_t dst_row =
          static_cast<std::size_t>((oh * out_w + ow) * in_dim);
      // Channel-major unfold: c outer, ky, kx inner matching F.unfold(C, H, W)
      for (std::int32_t c = 0; c < vdim; ++c) {
        for (std::int32_t ky = 0; ky < r; ++ky) {
          const std::int32_t ih = oh * r + ky;
          for (std::int32_t kx = 0; kx < r; ++kx) {
            const std::int32_t iw = ow * r + kx;
            const std::size_t k_col =
                static_cast<std::size_t>((c * r + ky) * r + kx);
            if (ih < n_vit_h && iw < n_vit_w) {
              unfolded[dst_row + k_col] =
                  xn[static_cast<std::size_t>((ih * n_vit_w + iw) * vdim + c)];
            }
          }
        }
      }
    }
  }
  auto a1 = linear_matmul(unfolded, vis.aligner_w1, n_vis, mode);
  const std::int32_t dim = cfg.hidden_size;
  for (std::int32_t row = 0; row < n_vis; ++row) {
    for (std::int32_t c = 0; c < dim; ++c) {
      const float z = a1[static_cast<std::size_t>(row * dim + c)] +
                      vis.aligner_w1_bias[static_cast<std::size_t>(c)];
      float g =
          0.5F * z *
          (1.0F + std::erff(z * 0.7071067811865475F));
      if (mode == PrecisionMode::bf16_quant_sim) {
        g = bf16_round_f32(g);
      }
      a1[static_cast<std::size_t>(row * dim + c)] = g;
    }
  }
  auto a2 = linear_matmul(a1, vis.aligner_w2, n_vis, mode);
  for (std::int32_t row = 0; row < n_vis; ++row) {
    for (std::int32_t c = 0; c < dim; ++c) {
      float v = a2[static_cast<std::size_t>(row * dim + c)] +
                vis.aligner_w2_bias[static_cast<std::size_t>(c)];
      if (mode == PrecisionMode::bf16_quant_sim) {
        v = bf16_round_f32(v);
      }
      a2[static_cast<std::size_t>(row * dim + c)] = v;
    }
  }
  return a2;
}

ForwardOutput forward_backbone(
    const DeepSeekV41Config &cfg, const DeepSeekV41Weights &weights,
    DeepSeekV41State &state, std::span<const std::int32_t> input_ids,
    std::int32_t batch_size, std::int32_t seq_len, std::int32_t start_pos,
    PrecisionMode mode, bool full_logits, bool collect_layer_trace,
    std::span<const DeepSeekV41ImageInput> images,
    std::span<const std::int32_t> token_types,
    std::span<const std::int64_t> precomputed_hashes,
    const DebugOverrides &overrides) {
  const std::int32_t rows = batch_size * seq_len;
  const std::int32_t dim = cfg.hidden_size;
  const std::int32_t hc = cfg.hc_mult;
  if (static_cast<std::int32_t>(input_ids.size()) != rows) {
    throw std::invalid_argument("forward_backbone input_ids size mismatch");
  }
  if (start_pos + seq_len > cfg.max_seq_len) {
    throw std::invalid_argument("forward_backbone sequence exceeds max_seq_len");
  }

  std::vector<std::uint8_t> image_mask;
  std::vector<std::uint8_t> engram_mask;
  if (!token_types.empty()) {
    image_mask.resize(static_cast<std::size_t>(rows));
    engram_mask.resize(static_cast<std::size_t>(rows));
    for (std::int32_t i = 0; i < rows; ++i) {
      const bool is_img = token_types[static_cast<std::size_t>(i)] >= 0;
      image_mask[static_cast<std::size_t>(i)] = is_img ? 1U : 0U;
      engram_mask[static_cast<std::size_t>(i)] = is_img ? 0U : 1U;
    }
  }

  // Compute or consume Engram hashes BEFORE layer 0 (rolling state across chunks/decode)
  std::vector<std::int64_t> hashes;
  const std::int32_t n_el =
      static_cast<std::int32_t>(cfg.engram_layer_ids.size());
  const std::int32_t nh = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
  if (n_el > 0) {
    if (!precomputed_hashes.empty()) {
      hashes.assign(precomputed_hashes.begin(), precomputed_hashes.end());
    } else if (weights.engram_hash_table.has_value()) {
      hashes = compute_engram_hashes(cfg, *weights.engram_hash_table, state,
                                     input_ids, batch_size, seq_len, start_pos,
                                     engram_mask);
    }
  }

  // Embedding lookup
  std::vector<float> h_flat(static_cast<std::size_t>(rows * dim));
  for (std::int32_t i = 0; i < rows; ++i) {
    const std::int32_t tid = input_ids[static_cast<std::size_t>(i)];
    if (tid < 0 || tid >= cfg.vocab_size) {
      throw std::out_of_range("forward_backbone token id out of vocab range");
    }
    const std::size_t src = static_cast<std::size_t>(tid * dim);
    const std::size_t dst = static_cast<std::size_t>(i * dim);
    for (std::int32_t d = 0; d < dim; ++d) {
      float v = weights.embed.weight[src + static_cast<std::size_t>(d)];
      if (mode == PrecisionMode::bf16_quant_sim) {
        v = bf16_round_f32(v);
      }
      h_flat[dst + static_cast<std::size_t>(d)] = v;
    }
  }

  // Merge ViT embeddings into image token spans (image_processor.py layout)
  if (!images.empty() && weights.vision.has_value()) {
    const auto &vis = *weights.vision;
    for (const auto &im : images) {
      const auto vis_emb = encode_vision_image(cfg, vis, im.patches, im.n_vit_h,
                                               im.n_vit_w, mode);
      std::size_t img_row = 0;
      for (std::size_t k = 0; k < im.types.size(); ++k) {
        const std::size_t tok_dst =
            static_cast<std::size_t>((im.start + static_cast<std::int32_t>(k)) * dim);
        const std::int32_t tt = im.types[k];
        if (tt == 0) {
          std::copy(vis.image_start.begin(), vis.image_start.end(),
                    h_flat.begin() + static_cast<std::ptrdiff_t>(tok_dst));
        } else if (tt == 3) {
          std::copy(vis.image_end.begin(), vis.image_end.end(),
                    h_flat.begin() + static_cast<std::ptrdiff_t>(tok_dst));
        } else if (tt == 2) {
          std::copy(vis.image_newline.begin(), vis.image_newline.end(),
                    h_flat.begin() + static_cast<std::ptrdiff_t>(tok_dst));
        } else if (tt == 1) {
          const std::size_t src_off = img_row * static_cast<std::size_t>(dim);
          std::copy(vis_emb.begin() + static_cast<std::ptrdiff_t>(src_off),
                    vis_emb.begin() + static_cast<std::ptrdiff_t>(src_off + dim),
                    h_flat.begin() + static_cast<std::ptrdiff_t>(tok_dst));
          ++img_row;
        }
        if (mode == PrecisionMode::bf16_quant_sim) {
          round_span_bf16(std::span<float>(h_flat.data() + tok_dst,
                                           static_cast<std::size_t>(dim)),
                          mode);
        }
      }
    }
  }

  // Expand to hc_mult copies: [B, S, hc_mult, dim]
  std::vector<float> h_stream(static_cast<std::size_t>(rows * hc * dim));
  for (std::int32_t r = 0; r < rows; ++r) {
    const std::size_t src = static_cast<std::size_t>(r * dim);
    for (std::int32_t c = 0; c < hc; ++c) {
      const std::size_t dst = static_cast<std::size_t>((r * hc + c) * dim);
      std::copy(h_flat.begin() + static_cast<std::ptrdiff_t>(src),
                h_flat.begin() + static_cast<std::ptrdiff_t>(src + dim),
                h_stream.begin() + static_cast<std::ptrdiff_t>(dst));
    }
  }

  // One-hot initial pre_mix
  std::vector<float> pre_mix(static_cast<std::size_t>(rows * hc), 0.0F);
  for (std::int32_t r = 0; r < rows; ++r) {
    pre_mix[static_cast<std::size_t>(r * hc)] = 1.0F;
  }

  ForwardOutput result;
  std::vector<std::vector<std::int32_t>> shared_topk(
      static_cast<std::size_t>(cfg.num_hidden_layers));
  std::vector<std::vector<std::uint8_t>> shared_cands(
      static_cast<std::size_t>(cfg.num_hidden_layers));
  const std::int32_t n_targets =
      static_cast<std::int32_t>(cfg.dspark_target_layer_ids.size());
  if (n_targets > 0) {
    result.main_hidden.resize(static_cast<std::size_t>(rows * n_targets * dim));
  }

  for (std::int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const auto &lw = weights.layers[static_cast<std::size_t>(l)];
    if (lw.engram.has_value()) {
      const auto el_it = std::find(cfg.engram_layer_ids.begin(),
                                   cfg.engram_layer_ids.end(), l);
      const std::int32_t eli =
          static_cast<std::int32_t>(el_it - cfg.engram_layer_ids.begin());
      std::vector<std::int64_t> layer_hashes(static_cast<std::size_t>(rows * nh));
      for (std::int32_t r = 0; r < rows; ++r) {
        const std::size_t src =
            static_cast<std::size_t>((r * n_el + eli) * nh);
        std::copy(hashes.begin() + static_cast<std::ptrdiff_t>(src),
                  hashes.begin() + static_cast<std::ptrdiff_t>(src + nh),
                  layer_hashes.begin() + static_cast<std::ptrdiff_t>(r * nh));
      }
      h_stream = apply_engram_cpu(cfg, *lw.engram, h_stream, layer_hashes,
                                  batch_size, seq_len, engram_mask, mode,
                                  overrides.disable_engram_signed_sqrt);
      if (collect_layer_trace) {
        result.engram_outputs.push_back(h_stream);
      }
    }

    // DSpark target tap reads attention input (after Engram, before Block l)
    const auto tgt_it = std::find(cfg.dspark_target_layer_ids.begin(),
                                  cfg.dspark_target_layer_ids.end(), l);
    if (tgt_it != cfg.dspark_target_layer_ids.end()) {
      const std::int32_t ti =
          static_cast<std::int32_t>(tgt_it - cfg.dspark_target_layer_ids.begin());
      const float inv_hc = 1.0F / static_cast<float>(hc);
      for (std::int32_t r = 0; r < rows; ++r) {
        const std::size_t h_base = static_cast<std::size_t>(r * hc * dim);
        const std::size_t dst_base =
            static_cast<std::size_t>((r * n_targets + ti) * dim);
        for (std::int32_t d = 0; d < dim; ++d) {
          double sum = 0.0;
          for (std::int32_t c = 0; c < hc; ++c) {
            sum += static_cast<double>(
                h_stream[h_base + static_cast<std::size_t>(c * dim + d)]);
          }
          float mv = static_cast<float>(sum) * inv_hc;
          if (mode == PrecisionMode::bf16_quant_sim) {
            mv = bf16_round_f32(mv);
          }
          result.main_hidden[dst_base + static_cast<std::size_t>(d)] = mv;
        }
      }
    }

    // Attention sub-block
    std::vector<float> attn_pre, attn_post, attn_comb;
    hc_mixes_cpu(h_stream, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                 rows, dim, hc, cfg.hc_sinkhorn_iters, cfg.rms_norm_eps,
                 cfg.hc_eps, attn_pre, attn_post, attn_comb);
    const auto x_attn_in = hc_pre_cpu(h_stream, pre_mix, rows, dim, hc, mode);
    std::vector<float> x_attn_norm;
    rms_norm_f32(x_attn_in, lw.attn_norm, rows, dim, cfg.rms_norm_eps,
                 x_attn_norm, mode);
    std::vector<float> x_attn_out;
    block_attention_cpu(l, cfg, lw, state, x_attn_norm, batch_size, seq_len,
                        start_pos, mode, overrides, shared_topk, shared_cands,
                        x_attn_out);
    h_stream = hc_post_cpu(x_attn_out, h_stream, attn_post, attn_comb, rows,
                           dim, hc, mode);

    // FFN sub-block
    std::vector<float> ffn_pre, ffn_post, ffn_comb;
    hc_mixes_cpu(h_stream, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, rows,
                 dim, hc, cfg.hc_sinkhorn_iters, cfg.rms_norm_eps, cfg.hc_eps,
                 ffn_pre, ffn_post, ffn_comb);
    const auto x_ffn_in = hc_pre_cpu(h_stream, attn_pre, rows, dim, hc, mode);
    std::vector<float> x_ffn_norm;
    rms_norm_f32(x_ffn_in, lw.ffn_norm, rows, dim, cfg.rms_norm_eps,
                 x_ffn_norm, mode);
    std::vector<float> x_ffn_out;
    moe_forward_cpu(lw, x_ffn_norm, rows, dim, cfg.num_experts_per_tok,
                    cfg.scoring_func, cfg.gate_temp, cfg.norm_topk_prob,
                    cfg.routed_scaling_factor, cfg.swiglu_limit, image_mask,
                    x_ffn_out, mode, overrides.disable_swiglu_limit);
    h_stream = hc_post_cpu(x_ffn_out, h_stream, ffn_post, ffn_comb, rows, dim,
                           hc, mode);
    pre_mix = std::move(ffn_pre);

    if (collect_layer_trace) {
      result.layer_outputs.push_back(h_stream);
    }
  }

  auto collapsed = hc_pre_cpu(h_stream, pre_mix, rows, dim, hc, mode);
  if (collect_layer_trace) {
    result.pre_norm_hidden = collapsed;
  }

  if (full_logits) {
    std::vector<float> normed;
    rms_norm_f32(collapsed, weights.norm, rows, dim, cfg.rms_norm_eps, normed,
                 mode);
    result.logits =
        linear_matmul(normed, weights.head, rows, mode, true);
  } else {
    std::vector<float> last_h(static_cast<std::size_t>(batch_size * dim));
    for (std::int32_t b = 0; b < batch_size; ++b) {
      const std::size_t src =
          static_cast<std::size_t>((b * seq_len + (seq_len - 1)) * dim);
      std::copy(collapsed.begin() + static_cast<std::ptrdiff_t>(src),
                collapsed.begin() + static_cast<std::ptrdiff_t>(src + dim),
                last_h.begin() + static_cast<std::ptrdiff_t>(b * dim));
    }
    std::vector<float> normed;
    rms_norm_f32(last_h, weights.norm, batch_size, dim, cfg.rms_norm_eps,
                 normed, mode);
    result.logits =
        linear_matmul(normed, weights.head, batch_size, mode, true);
  }
  return result;
}

std::optional<DSparkOutput> forward_dspark(
    const DeepSeekV41Config &cfg, const DeepSeekV41Weights &weights,
    DeepSeekV41State &state, std::span<const std::int32_t> input_ids,
    std::span<const float> main_hidden, std::int32_t batch_size,
    std::int32_t seq_len, std::int32_t start_pos, PrecisionMode mode,
    const DebugOverrides &overrides) {
  if (weights.mtp.empty() || cfg.dspark_block_size <= 0) {
    return std::nullopt;
  }
  const std::int32_t dim = cfg.hidden_size;
  const std::int32_t n_heads = cfg.num_attention_heads;
  const std::int32_t hd = cfg.head_dim;
  const std::int32_t rd = cfg.qk_rope_head_dim;
  const std::int32_t win = cfg.sliding_window;
  const std::int32_t blk = cfg.dspark_block_size;
  const std::int32_t n_mtp = static_cast<std::int32_t>(weights.mtp.size());
  const std::int32_t dspark_experts =
      (cfg.dspark_n_routed_experts > 0) ? cfg.dspark_n_routed_experts
                                        : cfg.n_routed_experts;
  const std::int32_t dspark_topk =
      (cfg.dspark_num_experts_per_tok > 0) ? cfg.dspark_num_experts_per_tok
                                           : cfg.num_experts_per_tok;
  (void)dspark_experts;

  // 1. forward_embed (model.py:1131-1138)
  const std::int32_t main_rows = batch_size * seq_len;
  const auto proj_main =
      linear_matmul(main_hidden, weights.mtp[0].main_proj, main_rows, mode);
  std::vector<float> main_x;
  rms_norm_f32(proj_main, weights.mtp[0].main_norm, main_rows, dim,
               cfg.rms_norm_eps, main_x, mode);

  std::vector<float> freqs_cos_sin;
  precompute_freqs_cos_sin(rd, start_pos + seq_len + blk + 2, 0, cfg.rope_theta,
                           cfg.rope_scaling_factor, cfg.rope_yarn_beta_fast,
                           cfg.rope_yarn_beta_slow, freqs_cos_sin);
  const std::size_t pair_f = static_cast<std::size_t>(rd);
  const auto main_cs = std::span<const float>(freqs_cos_sin)
                           .subspan(static_cast<std::size_t>(start_pos) * pair_f,
                                    static_cast<std::size_t>(seq_len) * pair_f);

  if (start_pos == 0) {
    // Prefill only seeds each MTP layer's window KV cache with main_x (model.py:1046-1054, 1126-1128)
    for (std::int32_t m = 0; m < n_mtp; ++m) {
      const auto &mw = weights.mtp[static_cast<std::size_t>(m)].block;
      const auto kva = linear_matmul(main_x, mw.wkv, main_rows, mode);
      std::vector<float> m_kv;
      rms_norm_f32(kva, mw.kv_norm, main_rows, hd, cfg.rms_norm_eps, m_kv, mode);
      apply_rotary_interleaved_f32(m_kv, main_cs, batch_size, seq_len, 1, hd,
                                   rd, false);
      if (mode == PrecisionMode::bf16_quant_sim) {
        fp8_block32_quant_dequant_f32(m_kv, true);
      }
      auto &wc = state.mtp_window_kv_cache[static_cast<std::size_t>(m)];
      for (std::int32_t b = 0; b < batch_size; ++b) {
        for (std::int32_t t = std::max(0, seq_len - win); t < seq_len; ++t) {
          const std::size_t src =
              static_cast<std::size_t>((b * seq_len + t) * hd);
          const std::size_t dst =
              static_cast<std::size_t>((b * win + (t % win)) * hd);
          std::copy(m_kv.begin() + static_cast<std::ptrdiff_t>(src),
                    m_kv.begin() + static_cast<std::ptrdiff_t>(src + hd),
                    wc.begin() + static_cast<std::ptrdiff_t>(dst));
        }
      }
    }
    return std::nullopt;
  }

  // Decode / verify step (start_pos > 0, seq_len == 1)
  if (seq_len != 1) {
    throw std::invalid_argument("forward_dspark decode requires seq_len == 1");
  }
  const std::int32_t rows = batch_size * blk;
  const std::int32_t hc = cfg.hc_mult;
  std::vector<float> h_stream(static_cast<std::size_t>(rows * hc * dim));
  for (std::int32_t b = 0; b < batch_size; ++b) {
    for (std::int32_t k = 0; k < blk; ++k) {
      const std::int32_t tid =
          (k == 0) ? input_ids[static_cast<std::size_t>(b)]
                   : cfg.dspark_noise_token_id;
      const std::size_t src = static_cast<std::size_t>(tid * dim);
      for (std::int32_t c = 0; c < hc; ++c) {
        const std::size_t dst =
            static_cast<std::size_t>(((b * blk + k) * hc + c) * dim);
        for (std::int32_t d = 0; d < dim; ++d) {
          float v = weights.embed.weight[src + static_cast<std::size_t>(d)];
          if (mode == PrecisionMode::bf16_quant_sim) {
            v = bf16_round_f32(v);
          }
          h_stream[dst + static_cast<std::size_t>(d)] = v;
        }
      }
    }
  }
  std::vector<float> pre_mix(static_cast<std::size_t>(rows * hc), 0.0F);
  for (std::int32_t r = 0; r < rows; ++r) {
    pre_mix[static_cast<std::size_t>(r * hc)] = 1.0F;
  }

  const auto draft_cs =
      std::span<const float>(freqs_cos_sin)
          .subspan(static_cast<std::size_t>((start_pos + seq_len) * rd),
                   static_cast<std::size_t>(blk * rd));
  const std::int32_t n_win_visible = std::min(win, start_pos + 1);
  const std::int32_t dspark_topk_len = n_win_visible + blk;
  const std::int32_t dspark_kv_len = win + blk;

  std::vector<std::int32_t> topk_idxs(
      static_cast<std::size_t>(rows * dspark_topk_len));
  for (std::int32_t b = 0; b < batch_size; ++b) {
    for (std::int32_t k = 0; k < blk; ++k) {
      const std::size_t out_off =
          static_cast<std::size_t>((b * blk + k) * dspark_topk_len);
      for (std::int32_t wi = 0; wi < n_win_visible; ++wi) {
        topk_idxs[out_off + static_cast<std::size_t>(wi)] = wi;
      }
      for (std::int32_t bi = 0; bi < blk; ++bi) {
        topk_idxs[out_off + static_cast<std::size_t>(n_win_visible + bi)] =
            win + bi;
      }
    }
  }

  for (std::int32_t m = 0; m < n_mtp; ++m) {
    const auto &lw = weights.mtp[static_cast<std::size_t>(m)].block;
    std::vector<float> attn_pre, attn_post, attn_comb;
    hc_mixes_cpu(h_stream, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                 rows, dim, hc, cfg.hc_sinkhorn_iters, cfg.rms_norm_eps,
                 cfg.hc_eps, attn_pre, attn_post, attn_comb);
    const auto x_in = hc_pre_cpu(h_stream, pre_mix, rows, dim, hc, mode);
    std::vector<float> x_norm;
    rms_norm_f32(x_in, lw.attn_norm, rows, dim, cfg.rms_norm_eps, x_norm, mode);

    // DSparkAttention (model.py:1035-1077)
    const auto main_kva = linear_matmul(main_x, lw.wkv, main_rows, mode);
    std::vector<float> main_kv;
    rms_norm_f32(main_kva, lw.kv_norm, main_rows, hd, cfg.rms_norm_eps, main_kv,
                 mode);
    apply_rotary_interleaved_f32(main_kv, main_cs, batch_size, seq_len, 1, hd,
                                 rd, false);
    if (mode == PrecisionMode::bf16_quant_sim) {
      fp8_block32_quant_dequant_f32(main_kv, true);
    }

    auto &wc = state.mtp_window_kv_cache[static_cast<std::size_t>(m)];
    for (std::int32_t b = 0; b < batch_size; ++b) {
      const std::size_t dst =
          static_cast<std::size_t>((b * win + (start_pos % win)) * hd);
      const std::size_t src = static_cast<std::size_t>(b * hd);
      std::copy(main_kv.begin() + static_cast<std::ptrdiff_t>(src),
                main_kv.begin() + static_cast<std::ptrdiff_t>(src + hd),
                wc.begin() + static_cast<std::ptrdiff_t>(dst));
    }

    const auto qa = linear_matmul(x_norm, lw.wq_a, rows, mode);
    std::vector<float> qr;
    rms_norm_f32(qa, lw.q_norm, rows, cfg.q_lora_rank, cfg.rms_norm_eps, qr,
                 mode);
    auto q = linear_matmul(qr, lw.wq_b, rows, mode);
    apply_rotary_interleaved_f32(q, draft_cs, batch_size, blk, n_heads, hd, rd,
                                 false);

    const auto kva = linear_matmul(x_norm, lw.wkv, rows, mode);
    std::vector<float> kv_draft;
    rms_norm_f32(kva, lw.kv_norm, rows, hd, cfg.rms_norm_eps, kv_draft, mode);
    apply_rotary_interleaved_f32(kv_draft, draft_cs, batch_size, blk, 1, hd, rd,
                                 false);
    if (mode == PrecisionMode::bf16_quant_sim) {
      fp8_block32_quant_dequant_f32(kv_draft, true);
    }

    std::vector<float> kv_cat(
        static_cast<std::size_t>(batch_size * dspark_kv_len * hd));
    for (std::int32_t b = 0; b < batch_size; ++b) {
      const std::size_t dst_b =
          static_cast<std::size_t>(b * dspark_kv_len * hd);
      const std::size_t wc_b = static_cast<std::size_t>(b * win * hd);
      const std::size_t dr_b = static_cast<std::size_t>(b * blk * hd);
      std::copy(wc.begin() + static_cast<std::ptrdiff_t>(wc_b),
                wc.begin() + static_cast<std::ptrdiff_t>(wc_b + win * hd),
                kv_cat.begin() + static_cast<std::ptrdiff_t>(dst_b));
      std::copy(kv_draft.begin() + static_cast<std::ptrdiff_t>(dr_b),
                kv_draft.begin() + static_cast<std::ptrdiff_t>(dr_b + blk * hd),
                kv_cat.begin() +
                    static_cast<std::ptrdiff_t>(dst_b + win * hd));
    }

    std::vector<float> attn_out;
    sparse_attn_cpu(q, kv_cat, lw.attn_sink, topk_idxs, batch_size, blk,
                    n_heads, hd, dspark_kv_len, dspark_topk_len,
                    1.0F / std::sqrt(static_cast<float>(hd)),
                    overrides.disable_attn_sink, attn_out, mode);
    if (!overrides.disable_rope_inverse) {
      apply_rotary_interleaved_f32(attn_out, draft_cs, batch_size, blk, n_heads,
                                   hd, rd, true);
    }
    if (mode == PrecisionMode::bf16_quant_sim) {
      fp8_block32_quant_dequant_f32(attn_out, true);
    }
    std::vector<float> wo_a_out;
    grouped_wo_a_cpu(attn_out, lw.wo_a, rows, cfg.o_groups,
                     (n_heads * hd) / cfg.o_groups, cfg.o_lora_rank, wo_a_out,
                     mode);
    const auto x_attn = linear_matmul(wo_a_out, lw.wo_b, rows, mode);
    h_stream =
        hc_post_cpu(x_attn, h_stream, attn_post, attn_comb, rows, dim, hc, mode);

    std::vector<float> ffn_pre, ffn_post, ffn_comb;
    hc_mixes_cpu(h_stream, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, rows,
                 dim, hc, cfg.hc_sinkhorn_iters, cfg.rms_norm_eps, cfg.hc_eps,
                 ffn_pre, ffn_post, ffn_comb);
    const auto x_fin = hc_pre_cpu(h_stream, attn_pre, rows, dim, hc, mode);
    std::vector<float> x_fn;
    rms_norm_f32(x_fin, lw.ffn_norm, rows, dim, cfg.rms_norm_eps, x_fn, mode);
    std::vector<float> x_ffn;
    moe_forward_cpu(lw, x_fn, rows, dim, dspark_topk, cfg.scoring_func,
                    cfg.gate_temp, cfg.norm_topk_prob,
                    cfg.routed_scaling_factor, cfg.swiglu_limit, {}, x_ffn,
                    mode, overrides.disable_swiglu_limit);
    h_stream =
        hc_post_cpu(x_ffn, h_stream, ffn_post, ffn_comb, rows, dim, hc, mode);
    pre_mix = std::move(ffn_pre);
  }

  // forward_head (model.py:1140-1159)
  const auto x_coll = hc_pre_cpu(h_stream, pre_mix, rows, dim, hc, mode);
  std::vector<float> x_normed;
  rms_norm_f32(x_coll, weights.mtp.back().norm, rows, dim, cfg.rms_norm_eps,
               x_normed, mode);
  DSparkOutput out;
  out.logits = linear_matmul(x_normed, weights.head, rows, mode, true);
  out.output_ids.resize(static_cast<std::size_t>(batch_size * (blk + 1)));
  for (std::int32_t b = 0; b < batch_size; ++b) {
    out.output_ids[static_cast<std::size_t>(b * (blk + 1))] =
        input_ids[static_cast<std::size_t>(b)];
  }

  const auto &last_mtp = weights.mtp.back();
  const std::int32_t m_rank = cfg.dspark_markov_rank;
  std::vector<float> markov_embeds(static_cast<std::size_t>(rows * m_rank));
  std::vector<float> cur_emb(static_cast<std::size_t>(batch_size * m_rank));

  for (std::int32_t i = 0; i < blk; ++i) {
    for (std::int32_t b = 0; b < batch_size; ++b) {
      const std::int32_t tid =
          out.output_ids[static_cast<std::size_t>(b * (blk + 1) + i)];
      const std::size_t src = static_cast<std::size_t>(tid * m_rank);
      const std::size_t dst_cur = static_cast<std::size_t>(b * m_rank);
      const std::size_t dst_all =
          static_cast<std::size_t>((b * blk + i) * m_rank);
      for (std::int32_t d = 0; d < m_rank; ++d) {
        float ev =
            last_mtp.markov_embed.weight[src + static_cast<std::size_t>(d)];
        if (mode == PrecisionMode::bf16_quant_sim) {
          ev = bf16_round_f32(ev);
        }
        cur_emb[dst_cur + static_cast<std::size_t>(d)] = ev;
        markov_embeds[dst_all + static_cast<std::size_t>(d)] = ev;
      }
    }
    const auto m_logits = linear_matmul(cur_emb, last_mtp.markov_head,
                                        batch_size, mode, true);
    for (std::int32_t b = 0; b < batch_size; ++b) {
      const std::size_t dst_l =
          static_cast<std::size_t>((b * blk + i) * cfg.vocab_size);
      const std::size_t src_l = static_cast<std::size_t>(b * cfg.vocab_size);
      float best_v = -std::numeric_limits<float>::infinity();
      std::int32_t best_id = 0;
      for (std::int32_t v = 0; v < cfg.vocab_size; ++v) {
        float &cell = out.logits[dst_l + static_cast<std::size_t>(v)];
        cell += m_logits[src_l + static_cast<std::size_t>(v)];
        if (cell > best_v) {
          best_v = cell;
          best_id = v;
        }
      }
      out.output_ids[static_cast<std::size_t>(b * (blk + 1) + i + 1)] =
          best_id;
    }
  }

  // Confidence head uses x_coll BEFORE norm concatenated with markov_embeds (model.py:1147-1158)
  std::vector<float> conf_in(static_cast<std::size_t>(rows * (dim + m_rank)));
  for (std::int32_t r = 0; r < rows; ++r) {
    const std::size_t c_off = static_cast<std::size_t>(r * (dim + m_rank));
    const std::size_t x_off = static_cast<std::size_t>(r * dim);
    const std::size_t m_off = static_cast<std::size_t>(r * m_rank);
    std::copy(x_coll.begin() + static_cast<std::ptrdiff_t>(x_off),
              x_coll.begin() + static_cast<std::ptrdiff_t>(x_off + dim),
              conf_in.begin() + static_cast<std::ptrdiff_t>(c_off));
    std::copy(markov_embeds.begin() + static_cast<std::ptrdiff_t>(m_off),
              markov_embeds.begin() + static_cast<std::ptrdiff_t>(m_off + m_rank),
              conf_in.begin() + static_cast<std::ptrdiff_t>(c_off + dim));
  }
  out.confidence = linear_matmul(conf_in, last_mtp.confidence_proj, rows,
                                 PrecisionMode::fp32_reference, true);
  return out;
}

class DeepSeekV41MetalRunner::Impl {
public:
  const MetalContext &context;
  std::vector<MetalPipelineInfo> pipelines;

  Impl(const MetalContext &ctx, const std::filesystem::path &lib_dir)
      : context(ctx) {
    struct LibDef {
      std::string key;
      std::string filename;
    };
    const std::array<LibDef, 4> libs = {{
        {"dsv41_hc", "omlx_m5_deepseek_v41_hc.metallib"},
        {"dsv41_mla_csa2", "omlx_m5_deepseek_v41_mla_csa2.metallib"},
        {"dsv41_moe_gate", "omlx_m5_deepseek_v41_moe_gate.metallib"},
        {"dsv41_engram", "omlx_m5_deepseek_v41_engram.metallib"},
    }};
    for (const auto &ld : libs) {
      const auto full = lib_dir / ld.filename;
      context.register_library({.key = ld.key, .path = full});
    }
    const std::array<std::pair<std::string, std::string>, 14> fns = {{
        {"dsv41_hc", "dsv41_hc_split_sinkhorn_f32"},
        {"dsv41_hc", "dsv41_hc_pre_f32"},
        {"dsv41_hc", "dsv41_hc_post_f32"},
        {"dsv41_mla_csa2", "dsv41_rope_interleaved_f32"},
        {"dsv41_mla_csa2", "dsv41_sparse_attn_f32"},
        {"dsv41_mla_csa2", "dsv41_grouped_wo_a_f32"},
        {"dsv41_mla_csa2", "dsv41_fp4_kv_quant_dequant_f32"},
        {"dsv41_moe_gate", "dsv41_moe_gate_route_f32"},
        {"dsv41_moe_gate", "dsv41_clamped_swiglu_f32"},
        {"dsv41_engram", "dsv41_engram_dequant_fp8_row_f32"},
        {"dsv41_engram", "dsv41_engram_dequant_fp8_row_bf16"},
        {"dsv41_engram", "dsv41_engram_dequant_q6_row_f32"},
        {"dsv41_engram", "dsv41_engram_dequant_q6_row_bf16"},
        {"dsv41_engram", "dsv41_engram_gate_inject_f32"},
    }};
    for (const auto &[lib_k, fn_name] : fns) {
      pipelines.push_back(context.warmup_pipeline(
          {.key = fn_name, .library_key = lib_k, .function_name = fn_name}));
    }
  }

  template <class T>
  MetalBuffer upload_vec(std::span<const T> s, std::uint64_t min_bytes = 4) const {
    if (s.empty()) {
      return context.make_buffer(min_bytes);
    }
    return context.upload(std::as_bytes(s));
  }

  template <class T>
  std::vector<T> download_vec(const MetalBuffer &buf, std::size_t count) const {
    const auto raw = buf.read(0, count * sizeof(T));
    std::vector<T> out(count);
    if (count > 0U) {
      std::memcpy(out.data(), raw.data(), count * sizeof(T));
    }
    return out;
  }

  void run_dispatch(std::string key, MetalDispatchKind kind,
                    MetalDispatchSize grid, MetalDispatchSize tg,
                    std::vector<const MetalBuffer *> bufs,
                    std::vector<std::byte> param_bytes) const {
    std::vector<MetalResourceArgument> rargs;
    std::vector<MetalBufferBinding> binds;
    rargs.reserve(bufs.size());
    binds.reserve(bufs.size());
    for (std::uint32_t i = 0; i < bufs.size(); ++i) {
      rargs.push_back({.argument_index = i,
                       .resource_slot = i,
                       .minimum_bytes = bufs[i]->size()});
      binds.push_back({.resource_slot = i, .buffer = bufs[i], .offset = 0});
    }
    MetalDispatchDescriptor desc{
        .pipeline_key = key,
        .kind = kind,
        .barrier_before = true,
        .grid = grid,
        .threads_per_threadgroup = tg,
        .resources = std::move(rargs),
        .constant_arguments = {
            {.argument_index = static_cast<std::uint32_t>(bufs.size()),
             .bytes = std::move(param_bytes)}},
    };
    const auto plan = context.prepare_command_plan(
        {.key = key + ".plan." + std::to_string(grid.width) + "." +
                std::to_string(bufs[0]->size()),
         .icb_qualified = false,
         .dispatches = {std::move(desc)},
         .ranges = {}});
    static_cast<void>(context.execute(plan, binds));
  }
};

DeepSeekV41MetalRunner::DeepSeekV41MetalRunner(
    const MetalContext &context, const std::filesystem::path &libraries_dir)
    : impl_(std::make_unique<Impl>(context, libraries_dir)) {}
DeepSeekV41MetalRunner::~DeepSeekV41MetalRunner() = default;
DeepSeekV41MetalRunner::DeepSeekV41MetalRunner(
    DeepSeekV41MetalRunner &&) noexcept = default;
DeepSeekV41MetalRunner &
DeepSeekV41MetalRunner::operator=(DeepSeekV41MetalRunner &&) noexcept = default;

void DeepSeekV41MetalRunner::hc_split_sinkhorn(
    std::span<const float> mixes, std::span<const float> hc_scale,
    std::span<const float> hc_base, std::uint32_t n, std::uint32_t hc_mult,
    std::uint32_t sinkhorn_iters, float eps, std::vector<float> &pre_out,
    std::vector<float> &post_out, std::vector<float> &comb_out) const {
  auto b_mix = impl_->upload_vec(mixes);
  auto b_sc = impl_->upload_vec(hc_scale);
  auto b_base = impl_->upload_vec(hc_base);
  auto b_pre = impl_->context.make_buffer(std::size_t(n) * hc_mult * 4ULL);
  auto b_post = impl_->context.make_buffer(std::size_t(n) * hc_mult * 4ULL);
  auto b_comb =
      impl_->context.make_buffer(std::size_t(n) * hc_mult * hc_mult * 4ULL);
  Dsv41HcSplitParamsHost p{n, hc_mult, sinkhorn_iters, eps};
  impl_->run_dispatch("dsv41_hc_split_sinkhorn_f32",
                      MetalDispatchKind::threadgroups, {n, 1, 1}, {32, 1, 1},
                      {&b_mix, &b_sc, &b_base, &b_pre, &b_post, &b_comb},
                      pod_bytes(p));
  pre_out = impl_->download_vec<float>(b_pre, std::size_t(n) * hc_mult);
  post_out = impl_->download_vec<float>(b_post, std::size_t(n) * hc_mult);
  comb_out =
      impl_->download_vec<float>(b_comb, std::size_t(n) * hc_mult * hc_mult);
}

std::vector<float>
DeepSeekV41MetalRunner::hc_pre(std::span<const float> x,
                               std::span<const float> pre_mix, std::uint32_t n,
                               std::uint32_t d, std::uint32_t hc_mult) const {
  auto b_x = impl_->upload_vec(x);
  auto b_pm = impl_->upload_vec(pre_mix);
  auto b_out = impl_->context.make_buffer(std::size_t(n) * d * 4ULL);
  Dsv41HcMixParamsHost p{n, d, hc_mult};
  impl_->run_dispatch("dsv41_hc_pre_f32", MetalDispatchKind::threads,
                      {std::uint64_t(n) * d, 1, 1}, {64, 1, 1},
                      {&b_x, &b_pm, &b_out}, pod_bytes(p));
  return impl_->download_vec<float>(b_out, std::size_t(n) * d);
}

std::vector<float>
DeepSeekV41MetalRunner::hc_post(std::span<const float> x_sub,
                                std::span<const float> residual,
                                std::span<const float> post,
                                std::span<const float> comb, std::uint32_t n,
                                std::uint32_t d, std::uint32_t hc_mult) const {
  auto b_x = impl_->upload_vec(x_sub);
  auto b_res = impl_->upload_vec(residual);
  auto b_post = impl_->upload_vec(post);
  auto b_comb = impl_->upload_vec(comb);
  auto b_out = impl_->context.make_buffer(std::size_t(n) * hc_mult * d * 4ULL);
  Dsv41HcMixParamsHost p{n, d, hc_mult};
  impl_->run_dispatch("dsv41_hc_post_f32", MetalDispatchKind::threads,
                      {std::uint64_t(n) * hc_mult * d, 1, 1}, {64, 1, 1},
                      {&b_x, &b_res, &b_post, &b_comb, &b_out}, pod_bytes(p));
  return impl_->download_vec<float>(b_out, std::size_t(n) * hc_mult * d);
}

std::vector<float> DeepSeekV41MetalRunner::rope_interleaved(
    std::span<const float> x, std::span<const float> cos_sin, std::uint32_t bsz,
    std::uint32_t seq_len, std::uint32_t heads, std::uint32_t stride,
    std::uint32_t rope_dim, bool inverse) const {
  auto b_x = impl_->upload_vec(x);
  auto b_cs = impl_->upload_vec(cos_sin);
  Dsv41RopeParamsHost p{bsz, seq_len, heads, stride, rope_dim, inverse ? 1U : 0U};
  const std::uint64_t total =
      std::uint64_t(bsz) * seq_len * heads * (rope_dim / 2U);
  impl_->run_dispatch("dsv41_rope_interleaved_f32", MetalDispatchKind::threads,
                      {total, 1, 1}, {64, 1, 1}, {&b_x, &b_cs}, pod_bytes(p));
  return impl_->download_vec<float>(b_x, x.size());
}

std::vector<float> DeepSeekV41MetalRunner::sparse_attn(
    std::span<const float> q, std::span<const float> kv,
    std::span<const float> attn_sink, std::span<const std::int32_t> topk_idxs,
    std::uint32_t bsz, std::uint32_t seq_len, std::uint32_t heads,
    std::uint32_t d, std::uint32_t kv_len, std::uint32_t topk,
    float softmax_scale, bool disable_attn_sink) const {
  auto b_q = impl_->upload_vec(q);
  auto b_kv = impl_->upload_vec(kv);
  auto b_sink = impl_->upload_vec(attn_sink);
  auto b_idx = impl_->upload_vec(topk_idxs);
  auto b_out = impl_->context.make_buffer(q.size() * 4ULL);
  Dsv41SparseAttnParamsHost p{bsz, seq_len, heads, d,
                              kv_len, topk, softmax_scale,
                              disable_attn_sink ? 1U : 0U};
  const std::uint64_t nq = std::uint64_t(bsz) * seq_len * heads;
  impl_->run_dispatch("dsv41_sparse_attn_f32", MetalDispatchKind::threadgroups,
                      {nq, 1, 1}, {32, 1, 1},
                      {&b_q, &b_kv, &b_sink, &b_idx, &b_out}, pod_bytes(p));
  return impl_->download_vec<float>(b_out, q.size());
}

std::vector<float> DeepSeekV41MetalRunner::grouped_wo_a(
    std::span<const float> o, std::span<const float> wo_a, std::uint32_t n,
    std::uint32_t o_groups, std::uint32_t group_in,
    std::uint32_t o_lora_rank) const {
  auto b_o = impl_->upload_vec(o);
  auto b_w = impl_->upload_vec(wo_a);
  const std::size_t out_n = std::size_t(n) * o_groups * o_lora_rank;
  auto b_out = impl_->context.make_buffer(out_n * 4ULL);
  Dsv41GroupedWoAParamsHost p{n, o_groups, group_in, o_lora_rank};
  impl_->run_dispatch("dsv41_grouped_wo_a_f32", MetalDispatchKind::threads,
                      {out_n, 1, 1}, {64, 1, 1}, {&b_o, &b_w, &b_out},
                      pod_bytes(p));
  return impl_->download_vec<float>(b_out, out_n);
}

std::vector<float>
DeepSeekV41MetalRunner::fp4_kv_quant_dequant(std::span<const float> kv) const {
  auto b_kv = impl_->upload_vec(kv);
  Dsv41Fp4KvParamsHost p{static_cast<std::uint32_t>(kv.size() / 16U)};
  impl_->run_dispatch("dsv41_fp4_kv_quant_dequant_f32",
                      MetalDispatchKind::threads, {p.total_groups, 1, 1},
                      {64, 1, 1}, {&b_kv}, pod_bytes(p));
  return impl_->download_vec<float>(b_kv, kv.size());
}

void DeepSeekV41MetalRunner::moe_gate_route(
    std::span<const float> logits, std::span<const float> bias,
    std::span<const float> bias_vl, std::span<const std::uint8_t> image_mask,
    std::uint32_t n, std::uint32_t num_experts, std::uint32_t top_k,
    std::uint32_t score_func_id, bool norm_topk_prob, float gate_temp,
    float route_scale, std::vector<std::int32_t> &topk_indices_out,
    std::vector<float> &topk_weights_out) const {
  auto b_l = impl_->upload_vec(logits);
  auto b_b = impl_->upload_vec(bias);
  auto b_bv = impl_->upload_vec(bias_vl, std::size_t(num_experts) * 4ULL);
  auto b_im = impl_->upload_vec(image_mask, n);
  auto b_idx = impl_->context.make_buffer(std::size_t(n) * top_k * 4ULL);
  auto b_w = impl_->context.make_buffer(std::size_t(n) * top_k * 4ULL);
  Dsv41MoeGateParamsHost p{n,
                           num_experts,
                           top_k,
                           score_func_id,
                           norm_topk_prob ? 1U : 0U,
                           image_mask.empty() ? 0U : 1U,
                           gate_temp,
                           route_scale};
  impl_->run_dispatch("dsv41_moe_gate_route_f32",
                      MetalDispatchKind::threadgroups, {n, 1, 1}, {32, 1, 1},
                      {&b_l, &b_b, &b_bv, &b_im, &b_idx, &b_w}, pod_bytes(p));
  topk_indices_out =
      impl_->download_vec<std::int32_t>(b_idx, std::size_t(n) * top_k);
  topk_weights_out = impl_->download_vec<float>(b_w, std::size_t(n) * top_k);
}

std::vector<float> DeepSeekV41MetalRunner::clamped_swiglu(
    std::span<const float> gate, std::span<const float> up,
    std::span<const float> row_weight, std::uint32_t rows,
    std::uint32_t inter_dim, float swiglu_limit) const {
  auto b_g = impl_->upload_vec(gate);
  auto b_u = impl_->upload_vec(up);
  auto b_rw = impl_->upload_vec(row_weight, rows * 4ULL);
  auto b_out = impl_->context.make_buffer(gate.size() * 4ULL);
  Dsv41SwigluParamsHost p{rows, inter_dim, row_weight.empty() ? 0U : 1U,
                          swiglu_limit};
  impl_->run_dispatch("dsv41_clamped_swiglu_f32", MetalDispatchKind::threads,
                      {gate.size(), 1, 1}, {64, 1, 1},
                      {&b_g, &b_u, &b_rw, &b_out}, pod_bytes(p));
  return impl_->download_vec<float>(b_out, gate.size());
}

std::vector<float> DeepSeekV41MetalRunner::engram_dequant_fp8_row(
    std::span<const std::uint8_t> packed_rows, std::uint32_t num_rows) const {
  auto b_in = impl_->upload_vec(packed_rows);
  const std::size_t out_n = std::size_t(num_rows) * 256U;
  auto b_out = impl_->context.make_buffer(out_n * 4ULL);
  Dsv41EngramDequantParamsHost p{num_rows};
  impl_->run_dispatch("dsv41_engram_dequant_fp8_row_f32",
                      MetalDispatchKind::threads, {out_n, 1, 1}, {64, 1, 1},
                      {&b_in, &b_out}, pod_bytes(p));
  return impl_->download_vec<float>(b_out, out_n);
}

std::vector<std::uint16_t> DeepSeekV41MetalRunner::engram_dequant_fp8_row_bf16(
    std::span<const std::uint8_t> packed_rows, std::uint32_t num_rows,
    std::uint32_t head_dim) const {
  const std::uint32_t row_b =
      static_cast<std::uint32_t>(engram_row_bytes(head_dim, EngramRowFormat::fp8_e4m3_ue8m0_row_v1));
  auto b_in = impl_->upload_vec(packed_rows);
  const std::size_t out_n = std::size_t(num_rows) * head_dim;
  auto b_out = impl_->context.make_buffer(out_n * 2ULL);
  Dsv41EngramRowDequantParamsHost p{num_rows, head_dim, row_b};
  impl_->run_dispatch("dsv41_engram_dequant_fp8_row_bf16",
                      MetalDispatchKind::threads, {out_n, 1, 1}, {64, 1, 1},
                      {&b_in, &b_out}, pod_bytes(p));
  return impl_->download_vec<std::uint16_t>(b_out, out_n);
}

std::vector<float> DeepSeekV41MetalRunner::engram_dequant_q6_row_f32(
    std::span<const std::uint8_t> packed_rows, std::uint32_t num_rows,
    std::uint32_t head_dim) const {
  const std::uint32_t row_b =
      static_cast<std::uint32_t>(engram_row_bytes(head_dim, EngramRowFormat::affine_q6_g64_row_v1));
  auto b_in = impl_->upload_vec(packed_rows);
  const std::size_t out_n = std::size_t(num_rows) * head_dim;
  auto b_out = impl_->context.make_buffer(out_n * 4ULL);
  Dsv41EngramRowDequantParamsHost p{num_rows, head_dim, row_b};
  impl_->run_dispatch("dsv41_engram_dequant_q6_row_f32",
                      MetalDispatchKind::threads, {out_n, 1, 1}, {64, 1, 1},
                      {&b_in, &b_out}, pod_bytes(p));
  return impl_->download_vec<float>(b_out, out_n);
}

std::vector<std::uint16_t> DeepSeekV41MetalRunner::engram_dequant_q6_row_bf16(
    std::span<const std::uint8_t> packed_rows, std::uint32_t num_rows,
    std::uint32_t head_dim) const {
  const std::uint32_t row_b =
      static_cast<std::uint32_t>(engram_row_bytes(head_dim, EngramRowFormat::affine_q6_g64_row_v1));
  auto b_in = impl_->upload_vec(packed_rows);
  const std::size_t out_n = std::size_t(num_rows) * head_dim;
  auto b_out = impl_->context.make_buffer(out_n * 2ULL);
  Dsv41EngramRowDequantParamsHost p{num_rows, head_dim, row_b};
  impl_->run_dispatch("dsv41_engram_dequant_q6_row_bf16",
                      MetalDispatchKind::threads, {out_n, 1, 1}, {64, 1, 1},
                      {&b_in, &b_out}, pod_bytes(p));
  return impl_->download_vec<std::uint16_t>(b_out, out_n);
}

std::vector<float> DeepSeekV41MetalRunner::engram_gate_inject(
    std::span<const float> h, std::span<const float> key,
    std::span<const float> value, std::span<const float> q_weight,
    std::span<const float> k_weight, std::span<const std::uint8_t> token_mask,
    std::uint32_t n, std::uint32_t hc_mult, std::uint32_t dim, float eps,
    bool disable_signed_sqrt) const {
  auto b_h = impl_->upload_vec(h);
  auto b_k = impl_->upload_vec(key);
  auto b_v = impl_->upload_vec(value);
  auto b_qw = impl_->upload_vec(q_weight);
  auto b_kw = impl_->upload_vec(k_weight);
  auto b_tm = impl_->upload_vec(token_mask, n);
  auto b_out = impl_->context.make_buffer(h.size() * 4ULL);
  Dsv41EngramGateParamsHost p{n,
                              hc_mult,
                              dim,
                              eps,
                              1.0e-6F,
                              token_mask.empty() ? 0U : 1U,
                              disable_signed_sqrt ? 1U : 0U};
  impl_->run_dispatch("dsv41_engram_gate_inject_f32",
                      MetalDispatchKind::threadgroups,
                      {std::uint64_t(n) * hc_mult, 1, 1}, {32, 1, 1},
                      {&b_h, &b_k, &b_v, &b_qw, &b_kw, &b_tm, &b_out},
                      pod_bytes(p));
  return impl_->download_vec<float>(b_out, h.size());
}

} // namespace omlx::m5::dsv41
