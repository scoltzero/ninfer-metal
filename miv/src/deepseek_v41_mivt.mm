// [MODEL:DeepSeek-V4.1-Flash] Stage 5 Tri-State MIVT2.5e Metal 4 Dispatch Engine
// & MTLSharedEvent Engram Single-CB Bridge (WI5.1-WI5.4).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "omlx_m5/deepseek_v41_mivt.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace omlx::m5::dsv41 {
namespace {

constexpr float kMivtSyAvCentre = 32347.0F / 256.0F;
constexpr std::array<std::uint32_t, 4> kMivtSyAvK = {
    0x229C08B7U, 0x1721C301U, 0x1CBE79B1U, 0xEF93FDEDU};

bool env_flag_enabled(const char *name) noexcept {
  const char *val = std::getenv(name);
  if (val == nullptr || val[0] == '\0') {
    return false;
  }
  return std::string_view(val) != "0";
}

[[nodiscard]] inline float decode_f16_bits(std::uint16_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16U;
  const std::uint32_t exp = (bits >> 10U) & 0x1FU;
  const std::uint32_t mant = bits & 0x03FFU;
  const float sign_val = (sign != 0U) ? -1.0F : 1.0F;
  if (exp == 0U) {
    if (mant == 0U) {
      return std::bit_cast<float>(sign);
    }
    return std::copysign(std::ldexp(static_cast<float>(mant), -24), sign_val);
  }
  if (exp == 31U) {
    return mant == 0U ? std::copysign(std::numeric_limits<float>::infinity(),
                                      sign_val)
                      : std::numeric_limits<float>::quiet_NaN();
  }
  const std::uint32_t f32_bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  return std::bit_cast<float>(f32_bits);
}

void fwht_inplace(float *data, std::size_t n) noexcept {
  for (std::size_t len = 1; len < n; len <<= 1U) {
    const std::size_t step = len << 1U;
    for (std::size_t i = 0; i < n; i += step) {
      for (std::size_t j = 0; j < len; ++j) {
        const float u = data[i + j];
        const float v = data[i + j + len];
        data[i + j] = u + v;
        data[i + j + len] = u - v;
      }
    }
  }
  const float inv_sqrt = 1.0F / std::sqrt(static_cast<float>(n));
  for (std::size_t i = 0; i < n; ++i) {
    data[i] *= inv_sqrt;
  }
}

[[nodiscard]] std::string format_suffix(MivtFormatId id) {
  switch (id) {
  case MivtFormatId::t2:
    return "t2";
  case MivtFormatId::t2p5:
    return "t2p5";
  case MivtFormatId::t3:
    return "t3";
  }
  return "t2p5";
}

struct MivtRmsRht64ParamsHost {
  std::uint32_t rows;
  std::uint32_t k_dim;
  std::uint32_t padded_k;
  std::uint32_t has_norm;
  std::uint32_t has_isign;
  std::uint32_t isign_stride_bytes;
  float eps;
};

struct MivtDecodeGateUpParamsHost {
  std::uint32_t num_active;
  std::uint32_t nt;
  std::uint32_t kt;
  std::uint32_t kt_groups;
  std::uint32_t n_dim;
  std::uint32_t padded_k;
  std::uint64_t expert_stride_u32;
  std::uint32_t osign_stride_bytes;
  std::uint32_t w2_isign_stride_bytes;
  std::uint32_t inter_blocks;
  float swiglu_limit;
};

struct MivtDecodeDownParamsHost {
  std::uint32_t top_k;
  std::uint32_t nt;
  std::uint32_t kt;
  std::uint32_t kt_groups;
  std::uint32_t n_dim;
  std::uint32_t padded_k;
  std::uint64_t expert_stride_u32;
  std::uint32_t osign_stride_bytes;
  std::uint32_t mid_xsum_blocks;
  std::uint32_t has_shared;
  std::uint32_t has_residual;
};

struct MivtVerifyGemmParamsHost {
  std::uint32_t n;
  std::uint32_t k;
  std::uint32_t padded_k;
  std::uint32_t n_tiles_n;
  std::uint32_t kt_groups;
  std::uint64_t expert_stride_u32;
  std::uint32_t osign_stride_bytes;
  std::uint32_t w2_isign_stride_bytes;
  std::uint32_t inter_blocks;
  std::uint32_t total_tiles;
  std::uint32_t has_route_weights;
  float swiglu_limit;
};

struct MivtWxA8BucketParamsHost {
  std::uint32_t rows;
  std::uint32_t num_experts;
  std::uint32_t top_k;
  std::uint32_t hot_threshold;
  std::uint32_t hetero_enabled;
};

struct MivtWxA8GemmParamsHost {
  std::uint32_t n;
  std::uint32_t k;
  std::uint32_t padded_k;
  std::uint32_t mp;
  std::uint32_t mid_mp;
  std::uint32_t n_tiles_n;
  std::uint32_t kt_groups;
  std::uint64_t expert_stride_u32;
  std::uint32_t osign_stride_bytes;
  std::uint32_t w2_isign_stride_bytes;
  std::uint32_t total_tiles;
  std::uint32_t has_route_weights;
  float swiglu_limit;
};

struct MivtRhtToA8ParamsHost {
  std::uint32_t rows;
  std::uint32_t k_dim;
  std::uint32_t padded_k;
  std::uint32_t mp;
  std::uint32_t has_norm;
  std::uint32_t has_isign;
  std::uint32_t isign_stride_bytes;
  float eps;
};

struct MivtReduceTokensParamsHost {
  std::uint32_t rows;
  std::uint32_t top_k;
  std::uint32_t n_dim;
  std::uint32_t has_shared;
  std::uint32_t has_residual;
};

struct Dsv41EngramRowDequantParamsHost {
  std::uint32_t num_rows;
  std::uint32_t head_dim;
  std::uint32_t row_bytes;
};

template <class T>
std::vector<std::byte> pod_bytes(const T &val) {
  const auto bytes = std::as_bytes(std::span(&val, 1));
  return {bytes.begin(), bytes.end()};
}

template <class T>
MetalBuffer upload_pod_vec(const MetalContext &ctx, std::span<const T> values) {
  if (values.empty()) {
    return ctx.make_buffer(64);
  }
  return ctx.upload(std::as_bytes(values));
}

template <class T>
std::vector<T> read_pod_vec(const MetalBuffer &buf, std::size_t count) {
  if (count == 0) {
    return {};
  }
  const auto raw = buf.read(0, count * sizeof(T));
  std::vector<T> out(count);
  std::memcpy(out.data(), raw.data(), count * sizeof(T));
  return out;
}

void decode_l0_syav_matrix(
    const std::uint32_t *tq_words, const std::uint16_t *tq_rscale,
    const std::uint8_t *tq_isign, const std::uint8_t *tq_osign,
    std::uint32_t expert_id, std::uint32_t n_dim, std::uint32_t k_dim,
    MivtFormatId fmt_id, bool share_isign, std::vector<float> &out_matrix) {
  const std::uint32_t nt = n_dim / 16U;
  const std::uint32_t kt = k_dim / 16U;
  const std::uint32_t kt_groups = kt / 4U;
  const std::uint32_t w_words = mivt_words_per_tile(fmt_id);
  const std::uint32_t w_groups = w_words / 4U;
  const std::uint32_t ks = w_words / 2U;
  const float unit = mivt_syav_unit(fmt_id);
  const std::uint64_t e_stride =
      static_cast<std::uint64_t>(nt) * kt * w_words;

  out_matrix.assign(static_cast<std::size_t>(n_dim) * k_dim, 0.0F);
  std::vector<float> panel(16ULL * k_dim, 0.0F);

  const std::uint64_t isign_row =
      share_isign ? 0ULL : static_cast<std::uint64_t>(expert_id) * (k_dim / 8U);
  const std::uint64_t osign_row =
      static_cast<std::uint64_t>(expert_id) * (n_dim / 8U);

  for (std::uint32_t tn = 0; tn < nt; ++tn) {
    for (std::uint32_t rl = 0; rl < 16U; ++rl) {
      const float rscale = decode_f16_bits(
          tq_rscale[static_cast<std::size_t>(expert_id) * n_dim + tn * 16U + rl]);
      float *prow = panel.data() + static_cast<std::size_t>(rl) * k_dim;
      for (std::uint32_t tk = 0; tk < kt; ++tk) {
        const std::uint32_t g = tk / 4U;
        const std::uint32_t sub = tk % 4U;
        const auto load_word = [&](std::uint32_t wi) -> std::uint32_t {
          const std::uint32_t q4 = wi / 4U;
          const std::uint32_t ln = wi % 4U;
          const std::uint64_t idx =
              static_cast<std::uint64_t>(expert_id) * e_stride +
              ((((static_cast<std::uint64_t>(tn) * kt_groups + g) * w_groups +
                 q4) *
                    4ULL +
                sub) *
                   4ULL +
               ln);
          return tq_words[idx];
        };
        for (std::uint32_t ql = 0; ql < 4U; ++ql) {
          const std::uint32_t q = rl * 4U + ql;
          const std::uint32_t bp = q * ks;
          const std::uint32_t wi = bp >> 5U;
          const std::uint32_t bo = bp & 31U;
          const std::uint32_t w0 = load_word(wi);
          const std::uint32_t win =
              (bo == 0U)
                  ? w0
                  : ((w0 >> bo) | (load_word((wi + 1U) % w_words) << (32U - bo)));
          const std::uint32_t r1 = (win & 0xFFFFU) * kMivtSyAvK[ql];
          const std::uint32_t d = ((r1 & 0x87878787U) * 0x11U) + r1;
          for (std::uint32_t j = 0; j < 4U; ++j) {
            const std::uint32_t b = (d >> (j * 8U)) & 0xFFU;
            prow[tk * 16U + ql * 4U + j] =
                rscale * unit * (static_cast<float>(b) - kMivtSyAvCentre);
          }
        }
      }
      for (std::uint32_t off = 0; off < k_dim; off += 64U) {
        fwht_inplace(prow + off, 64U);
      }
    }
    std::array<float, 16> col16{};
    for (std::uint32_t col = 0; col < k_dim; ++col) {
      const float isgn =
          ((tq_isign[isign_row + (col >> 3U)] >> (col & 7U)) & 1U) != 0U ? -1.0F
                                                                         : 1.0F;
      for (std::uint32_t rl = 0; rl < 16U; ++rl) {
        col16[rl] = panel[static_cast<std::size_t>(rl) * k_dim + col];
      }
      fwht_inplace(col16.data(), 16U);
      for (std::uint32_t rl = 0; rl < 16U; ++rl) {
        const std::uint32_t r = tn * 16U + rl;
        const float osgn =
            ((tq_osign[osign_row + (r >> 3U)] >> (r & 7U)) & 1U) != 0U ? -1.0F
                                                                       : 1.0F;
        out_matrix[static_cast<std::size_t>(r) * k_dim + col] =
            col16[rl] * osgn * isgn;
      }
    }
  }
}

} // namespace

MivtRuntimeFlags MivtRuntimeFlags::from_env() {
  return MivtRuntimeFlags{
      .disable_decode = env_flag_enabled("OMLX_M5_DISABLE_MIVT_DECODE"),
      .disable_verify = env_flag_enabled("OMLX_M5_DISABLE_MIVT_VERIFY"),
      .disable_wxa8 = env_flag_enabled("OMLX_M5_DISABLE_MIVT_WXA8"),
      .disable_hetero_bm = env_flag_enabled("OMLX_M5_DISABLE_MIVT_HETERO_BM"),
      .disable_shared_event_engram =
          env_flag_enabled("OMLX_M5_DISABLE_MIVT_SHARED_EVENT_ENGRAM"),
  };
}

std::string MivtRuntimeFlags::plan_key_suffix(MivtFormatId w13_fmt,
                                              MivtFormatId w2_fmt,
                                              std::uint32_t rows,
                                              MivtNumericPolicy policy) const {
  return ".mivt.w13_" + format_suffix(w13_fmt) + ".w2_" +
         format_suffix(w2_fmt) + ".m" + std::to_string(rows) + ".pol" +
         std::to_string(static_cast<int>(policy)) + ".f" +
         (disable_decode ? "d0" : "d1") + (disable_verify ? "v0" : "v1") +
         (disable_wxa8 ? "p0" : "p1") + (disable_hetero_bm ? "h0" : "h1");
}

MivtFormatId parse_mivt_format_id(std::string_view fmt_name) {
  if (fmt_name == "mivt_syav_t2_v1") {
    return MivtFormatId::t2;
  }
  if (fmt_name == "mivt_syav_t2p5_v1") {
    return MivtFormatId::t2p5;
  }
  if (fmt_name == "mivt_syav_t3_v1") {
    return MivtFormatId::t3;
  }
  throw std::invalid_argument("Unsupported MIVT format: " +
                              std::string(fmt_name));
}

std::string_view mivt_format_name(MivtFormatId id) noexcept {
  switch (id) {
  case MivtFormatId::t2:
    return "mivt_syav_t2_v1";
  case MivtFormatId::t2p5:
    return "mivt_syav_t2p5_v1";
  case MivtFormatId::t3:
    return "mivt_syav_t3_v1";
  }
  return "mivt_syav_t2p5_v1";
}

std::uint32_t mivt_words_per_tile(MivtFormatId id) noexcept {
  switch (id) {
  case MivtFormatId::t2:
    return 16U;
  case MivtFormatId::t2p5:
    return 20U;
  case MivtFormatId::t3:
    return 24U;
  }
  return 20U;
}

float mivt_syav_unit(MivtFormatId id) noexcept {
  switch (id) {
  case MivtFormatId::t2:
    return 0.01878814958035946F;
  case MivtFormatId::t2p5:
    return 0.020539404824376106F;
  case MivtFormatId::t3:
    return 0.02089974470436573F;
  }
  return 0.020539404824376106F;
}

MivtExpertLayerGpu upload_mivt_expert_layer_from_artifact(
    const MetalContext &ctx, const ArtifactModel &artifact,
    std::string_view layer_prefix, std::uint32_t max_experts_to_load) {
  const auto &o_w1 = artifact.object(std::string(layer_prefix) + ".ffn.experts.w1");
  const auto &o_w2 = artifact.object(std::string(layer_prefix) + ".ffn.experts.w2");
  const auto &o_w3 = artifact.object(std::string(layer_prefix) + ".ffn.experts.w3");

  const auto w13_fmt = parse_mivt_format_id(o_w1.format);
  if (o_w3.format != o_w1.format) {
    throw std::runtime_error("Stage 5 requires paired w1/w3 MIVT format");
  }
  const auto w2_fmt = parse_mivt_format_id(o_w2.format);

  const std::uint32_t total_exp = static_cast<std::uint32_t>(o_w1.shape[0]);
  const std::uint32_t inter = static_cast<std::uint32_t>(o_w1.shape[1]);
  const std::uint32_t hidden = static_cast<std::uint32_t>(o_w1.shape[2]);
  const std::uint32_t use_exp =
      (max_experts_to_load == 0U || max_experts_to_load > total_exp)
          ? total_exp
          : max_experts_to_load;

  const auto upload_slice = [&](const ArtifactObject &obj,
                                std::string_view kind) -> MetalBuffer {
    const auto &pl = artifact.plane(obj, kind);
    const std::size_t slice_bytes =
        (static_cast<std::size_t>(pl.bytes) / total_exp) * use_exp;
    std::vector<std::byte> host(slice_bytes);
    artifact.read_plane_chunk(pl, 0, host);
    return ctx.upload(host);
  };

  MivtExpertLayerGpu layer;
  layer.w13_format = w13_fmt;
  layer.w2_format = w2_fmt;
  layer.num_experts = use_exp;
  layer.hidden_size = hidden;
  layer.intermediate_size = inter;
  layer.top_k = 6;
  layer.share_w1_w3_isign = true;
  layer.share_w2_isign = true;
  layer.swiglu_limit = 10.0F;

  layer.w1_words = upload_slice(o_w1, "tq_words");
  layer.w1_rscale = upload_slice(o_w1, "tq_rscale");
  layer.w1_osign = upload_slice(o_w1, "tq_osign");
  layer.w3_words = upload_slice(o_w3, "tq_words");
  layer.w3_rscale = upload_slice(o_w3, "tq_rscale");
  layer.w3_osign = upload_slice(o_w3, "tq_osign");
  layer.w2_words = upload_slice(o_w2, "tq_words");
  layer.w2_rscale = upload_slice(o_w2, "tq_rscale");
  layer.w2_osign = upload_slice(o_w2, "tq_osign");
  layer.w13_isign = upload_slice(o_w1, "tq_isign");
  layer.w2_isign = upload_slice(o_w2, "tq_isign");
  return layer;
}

MivtExpertLayerGpu upload_mivt_expert_layer_from_vectors(
    const MetalContext &ctx, MivtFormatId w13_fmt, MivtFormatId w2_fmt,
    std::uint32_t num_experts, std::uint32_t hidden_size,
    std::uint32_t intermediate_size, std::uint32_t top_k,
    std::span<const std::uint32_t> w1_words,
    std::span<const std::uint16_t> w1_rscale,
    std::span<const std::uint8_t> w1_osign,
    std::span<const std::uint32_t> w3_words,
    std::span<const std::uint16_t> w3_rscale,
    std::span<const std::uint8_t> w3_osign,
    std::span<const std::uint32_t> w2_words,
    std::span<const std::uint16_t> w2_rscale,
    std::span<const std::uint8_t> w2_osign,
    std::span<const std::uint8_t> w13_isign,
    std::span<const std::uint8_t> w2_isign, bool share_w2_isign,
    float swiglu_limit) {
  MivtExpertLayerGpu layer;
  layer.w13_format = w13_fmt;
  layer.w2_format = w2_fmt;
  layer.num_experts = num_experts;
  layer.hidden_size = hidden_size;
  layer.intermediate_size = intermediate_size;
  layer.top_k = top_k;
  layer.share_w1_w3_isign = true;
  layer.share_w2_isign = share_w2_isign;
  layer.swiglu_limit = swiglu_limit;

  layer.w1_words = upload_pod_vec(ctx, w1_words);
  layer.w1_rscale = upload_pod_vec(ctx, w1_rscale);
  layer.w1_osign = upload_pod_vec(ctx, w1_osign);
  layer.w3_words = upload_pod_vec(ctx, w3_words);
  layer.w3_rscale = upload_pod_vec(ctx, w3_rscale);
  layer.w3_osign = upload_pod_vec(ctx, w3_osign);
  layer.w2_words = upload_pod_vec(ctx, w2_words);
  layer.w2_rscale = upload_pod_vec(ctx, w2_rscale);
  layer.w2_osign = upload_pod_vec(ctx, w2_osign);
  layer.w13_isign = upload_pod_vec(ctx, w13_isign);
  layer.w2_isign = upload_pod_vec(ctx, w2_isign);
  return layer;
}

std::vector<float> cpu_reference_mivt_moe_f32(
    const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
    std::span<const std::int32_t> topk_indices,
    std::span<const float> route_weights, std::uint32_t rows) {
  const std::uint32_t h = layer.hidden_size;
  const std::uint32_t inter = layer.intermediate_size;
  const std::uint32_t k = layer.top_k;

  const auto w1_w =
      read_pod_vec<std::uint32_t>(layer.w1_words, layer.w1_words.size() / 4);
  const auto w1_r =
      read_pod_vec<std::uint16_t>(layer.w1_rscale, layer.w1_rscale.size() / 2);
  const auto w1_o = read_pod_vec<std::uint8_t>(layer.w1_osign, layer.w1_osign.size());
  const auto w3_w =
      read_pod_vec<std::uint32_t>(layer.w3_words, layer.w3_words.size() / 4);
  const auto w3_r =
      read_pod_vec<std::uint16_t>(layer.w3_rscale, layer.w3_rscale.size() / 2);
  const auto w3_o = read_pod_vec<std::uint8_t>(layer.w3_osign, layer.w3_osign.size());
  const auto w2_w =
      read_pod_vec<std::uint32_t>(layer.w2_words, layer.w2_words.size() / 4);
  const auto w2_r =
      read_pod_vec<std::uint16_t>(layer.w2_rscale, layer.w2_rscale.size() / 2);
  const auto w2_o = read_pod_vec<std::uint8_t>(layer.w2_osign, layer.w2_osign.size());
  const auto w13_i =
      read_pod_vec<std::uint8_t>(layer.w13_isign, layer.w13_isign.size());
  const auto w2_i =
      read_pod_vec<std::uint8_t>(layer.w2_isign, layer.w2_isign.size());

  std::unordered_map<std::uint32_t, std::vector<float>> cache_w1, cache_w3, cache_w2;
  std::vector<float> y(static_cast<std::size_t>(rows) * h, 0.0F);
  std::vector<float> mid(inter, 0.0F);

  for (std::uint32_t r = 0; r < rows; ++r) {
    const float *x_row = x_f32.data() + static_cast<std::size_t>(r) * h;
    float *y_row = y.data() + static_cast<std::size_t>(r) * h;
    for (std::uint32_t s = 0; s < k; ++s) {
      const std::uint32_t eid =
          static_cast<std::uint32_t>(topk_indices[static_cast<std::size_t>(r) * k + s]);
      const float rw = route_weights[static_cast<std::size_t>(r) * k + s];
      if (!cache_w1.contains(eid)) {
        decode_l0_syav_matrix(w1_w.data(), w1_r.data(), w13_i.data(), w1_o.data(),
                              eid, inter, h, layer.w13_format,
                              layer.share_w1_w3_isign, cache_w1[eid]);
        decode_l0_syav_matrix(w3_w.data(), w3_r.data(), w13_i.data(), w3_o.data(),
                              eid, inter, h, layer.w13_format,
                              layer.share_w1_w3_isign, cache_w3[eid]);
        decode_l0_syav_matrix(w2_w.data(), w2_r.data(), w2_i.data(), w2_o.data(),
                              eid, h, inter, layer.w2_format,
                              layer.share_w2_isign, cache_w2[eid]);
      }
      const auto &W1 = cache_w1[eid];
      const auto &W3 = cache_w3[eid];
      const auto &W2 = cache_w2[eid];
      for (std::uint32_t c = 0; c < inter; ++c) {
        double g = 0.0;
        double u = 0.0;
        const std::size_t row_off = static_cast<std::size_t>(c) * h;
        for (std::uint32_t j = 0; j < h; ++j) {
          const double xj = x_row[j];
          g += static_cast<double>(W1[row_off + j]) * xj;
          u += static_cast<double>(W3[row_off + j]) * xj;
        }
        float gf = static_cast<float>(g);
        float uf = static_cast<float>(u);
        if (layer.swiglu_limit > 0.0F) {
          gf = std::min(gf, layer.swiglu_limit);
          uf = std::clamp(uf, -layer.swiglu_limit, layer.swiglu_limit);
        }
        mid[c] = (gf / (1.0F + std::exp(-gf))) * uf;
      }
      for (std::uint32_t c = 0; c < h; ++c) {
        double d = 0.0;
        const std::size_t row_off = static_cast<std::size_t>(c) * inter;
        for (std::uint32_t j = 0; j < inter; ++j) {
          d += static_cast<double>(W2[row_off + j]) * mid[j];
        }
        y_row[c] += rw * static_cast<float>(d);
      }
    }
  }
  return y;
}

class DeepSeekV41MivtEngine::Impl {
public:
  const MetalContext &context;
  MivtRuntimeFlags flags;

  explicit Impl(const MetalContext &ctx, const std::filesystem::path &lib_dir,
                MivtRuntimeFlags runtime_flags)
      : context(ctx), flags(runtime_flags) {
    const std::array<std::pair<std::string, std::string>, 3> libs = {{
        {"dsv41_mivt_decode", "omlx_m5_mivt_moe_decode.metallib"},
        {"dsv41_mivt_verify", "omlx_m5_mivt_verify_nax.metallib"},
        {"dsv41_mivt_wxa8", "omlx_m5_mivt_wxa8_nax.metallib"},
    }};
    for (const auto &[key, fn] : libs) {
      context.register_library({.key = key, .path = lib_dir / fn});
    }

    const std::array<std::string, 3> fmts = {"t2", "t2p5", "t3"};
    warmup_fn("dsv41_mivt_decode", "omlx_m5_mivt_rmsnorm_rht64_f32");
    for (const auto &f : fmts) {
      warmup_fn("dsv41_mivt_decode",
                "omlx_m5_mivt_moe_gate_up_swiglu_decode_v3_" + f);
      warmup_fn("dsv41_mivt_decode",
                "omlx_m5_mivt_moe_down_reduce_decode_v3_" + f);

      warmup_fn("dsv41_mivt_verify",
                "omlx_m5_mivt_verify_gate_up_swiglu_v4_bm8_" + f);
      warmup_fn("dsv41_mivt_verify", "omlx_m5_mivt_verify_down_v4_bm8_" + f);
      warmup_fn("dsv41_mivt_verify",
                "omlx_m5_mivt_verify_gate_up_swiglu_bm16_" + f);
      warmup_fn("dsv41_mivt_verify", "omlx_m5_mivt_verify_down_bm16_" + f);

      warmup_fn("dsv41_mivt_wxa8",
                "omlx_m5_mivt_wxa8_nax_gate_up_swiglu_bm64_" + f);
      warmup_fn("dsv41_mivt_wxa8",
                "omlx_m5_mivt_wxa8_nax_down_scatter_bm64_" + f);
      warmup_fn("dsv41_mivt_wxa8",
                "omlx_m5_mivt_wxa8_nax_gate_up_swiglu_bm16_" + f);
      warmup_fn("dsv41_mivt_wxa8",
                "omlx_m5_mivt_wxa8_nax_down_scatter_bm16_" + f);
    }
    warmup_fn("dsv41_mivt_wxa8", "omlx_m5_mivt_rht64_to_a8_f32");
    warmup_fn("dsv41_mivt_wxa8", "omlx_m5_mivt_bucket_384_hetero");
    warmup_fn("dsv41_mivt_wxa8", "omlx_m5_mivt_moe_reduce_tokens_f32");
  }

  void warmup_fn(const std::string &lib_key, const std::string &fn_name) {
    static_cast<void>(context.warmup_pipeline(
        {.key = fn_name, .library_key = lib_key, .function_name = fn_name}));
  }

  MetalDispatchDescriptor make_disp(
      const std::string &key, MetalDispatchKind kind, MetalDispatchSize grid,
      MetalDispatchSize tg, std::vector<const MetalBuffer *> bufs,
      std::vector<std::byte> param_bytes) const {
    std::vector<MetalResourceArgument> rargs;
    rargs.reserve(bufs.size());
    for (std::uint32_t i = 0; i < bufs.size(); ++i) {
      rargs.push_back({.argument_index = i,
                       .resource_slot = i,
                       .minimum_bytes = bufs[i]->size()});
    }
    return MetalDispatchDescriptor{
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
  }

  double run_plan(const std::string &plan_key,
                  std::vector<MetalDispatchDescriptor> dispatches,
                  const std::vector<const MetalBuffer *> &unique_bufs) const {
    std::set<std::uint32_t> used_slots;
    for (const auto &d : dispatches) {
      for (const auto &r : d.resources) {
        used_slots.insert(r.resource_slot);
      }
    }
    std::vector<MetalBufferBinding> binds;
    binds.reserve(used_slots.size());
    for (const std::uint32_t s : used_slots) {
      binds.push_back(
          {.resource_slot = s, .buffer = unique_bufs[s], .offset = 0});
    }
    const auto plan = context.prepare_command_plan({.key = plan_key,
                                                    .icb_qualified = false,
                                                    .dispatches = std::move(dispatches),
                                                    .ranges = {}});
    const auto sub = context.execute(plan, binds);
    return sub.timing.gpu_ms > 0.0 ? sub.timing.gpu_ms : sub.timing.wall_ms;
  }

  MetalDispatchDescriptor make_bound_disp(
      const std::string &key, MetalDispatchKind kind, MetalDispatchSize grid,
      MetalDispatchSize tg,
      const std::vector<std::pair<std::uint32_t, const MetalBuffer *>> &slot_bufs,
      std::vector<std::byte> param_bytes) const {
    std::vector<MetalResourceArgument> rargs;
    rargs.reserve(slot_bufs.size());
    for (std::uint32_t i = 0; i < slot_bufs.size(); ++i) {
      rargs.push_back({.argument_index = i,
                       .resource_slot = slot_bufs[i].first,
                       .minimum_bytes = slot_bufs[i].second->size()});
    }
    return MetalDispatchDescriptor{
        .pipeline_key = key,
        .kind = kind,
        .barrier_before = true,
        .grid = grid,
        .threads_per_threadgroup = tg,
        .resources = std::move(rargs),
        .constant_arguments = {
            {.argument_index = static_cast<std::uint32_t>(slot_bufs.size()),
             .bytes = std::move(param_bytes)}},
    };
  }

  double run_single(const std::string &plan_key, const std::string &fn_key,
                    MetalDispatchKind kind, MetalDispatchSize grid,
                    MetalDispatchSize tg, std::vector<const MetalBuffer *> bufs,
                    std::vector<std::byte> param_bytes) const {
    std::vector<MetalBufferBinding> binds;
    binds.reserve(bufs.size());
    for (std::uint32_t i = 0; i < bufs.size(); ++i) {
      binds.push_back({.resource_slot = i, .buffer = bufs[i], .offset = 0});
    }
    auto d = make_disp(fn_key, kind, grid, tg, bufs, std::move(param_bytes));
    const auto plan = context.prepare_command_plan(
        {.key = plan_key, .icb_qualified = false, .dispatches = {std::move(d)}, .ranges = {}});
    const auto sub = context.execute(plan, binds);
    return sub.timing.gpu_ms > 0.0 ? sub.timing.gpu_ms : sub.timing.wall_ms;
  }

  std::vector<float> run_decode_m1_internal(
      const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
      std::span<const std::int32_t> topk_indices,
      std::span<const float> route_weights, MivtDecodeVariant variant,
      MivtMoeRunStats *stats_out) const {
    (void)variant;
    const std::uint32_t h = layer.hidden_size;
    const std::uint32_t inter = layer.intermediate_size;
    const std::uint32_t top_k = layer.top_k;
    const std::string fmt13 = format_suffix(layer.w13_format);
    const std::string fmt2 = format_suffix(layer.w2_format);
    const std::string vstr = "v3";

    auto b_x = upload_pod_vec(context, x_f32.first(h));
    auto b_dummy_norm = context.make_buffer(64);
    auto b_xrot = context.make_buffer(static_cast<std::size_t>(h) * 4ULL);
    auto b_xsum = context.make_buffer(64);
    std::vector<std::uint32_t> eids(top_k);
    for (std::uint32_t s = 0; s < top_k; ++s) {
      eids[s] = static_cast<std::uint32_t>(topk_indices[s]);
    }
    auto b_eids = upload_pod_vec(context, std::span<const std::uint32_t>(eids));
    auto b_rw = upload_pod_vec(context, route_weights.first(top_k));
    const std::uint32_t inter_blks = inter / 64U;
    auto b_mid_rot =
        context.make_buffer(static_cast<std::size_t>(top_k) * inter * 4ULL);
    auto b_mid_xsum =
        context.make_buffer(static_cast<std::size_t>(top_k) * inter_blks * 4ULL);
    auto b_dummy_opt = context.make_buffer(64);
    auto b_y = context.make_buffer(static_cast<std::size_t>(h) * 4ULL);

    const MivtRmsRht64ParamsHost p_rht{
        .rows = 1U,
        .k_dim = h,
        .padded_k = h,
        .has_norm = 0U,
        .has_isign = 1U,
        .isign_stride_bytes = 0U,
        .eps = 1.0e-20F,
    };
    const std::uint32_t nt_gu = inter / 16U;
    const std::uint32_t kt_gu = h / 16U;
    const std::uint64_t stride_gu =
        static_cast<std::uint64_t>(nt_gu) * kt_gu *
        mivt_words_per_tile(layer.w13_format);
    const MivtDecodeGateUpParamsHost p_gu{
        .num_active = top_k,
        .nt = nt_gu,
        .kt = kt_gu,
        .kt_groups = kt_gu / 4U,
        .n_dim = inter,
        .padded_k = h,
        .expert_stride_u32 = stride_gu,
        .osign_stride_bytes = inter / 8U,
        .w2_isign_stride_bytes = 0U,
        .inter_blocks = inter_blks,
        .swiglu_limit = layer.swiglu_limit,
    };
    const std::uint32_t nt_dn = h / 16U;
    const std::uint32_t kt_dn = inter / 16U;
    const std::uint64_t stride_dn =
        static_cast<std::uint64_t>(nt_dn) * kt_dn *
        mivt_words_per_tile(layer.w2_format);
    const MivtDecodeDownParamsHost p_dn{
        .top_k = top_k,
        .nt = nt_dn,
        .kt = kt_dn,
        .kt_groups = kt_dn / 4U,
        .n_dim = h,
        .padded_k = inter,
        .expert_stride_u32 = stride_dn,
        .osign_stride_bytes = h / 8U,
        .mid_xsum_blocks = inter_blks,
        .has_shared = 0U,
        .has_residual = 0U,
    };

    // Unified resource slots [0..19] across single command plan
    const std::vector<const MetalBuffer *> slots = {
        &b_x,               // 0
        &b_dummy_norm,      // 1
        &layer.w13_isign,   // 2
        &b_xrot,            // 3
        &b_xsum,            // 4
        &layer.w1_words,    // 5
        &layer.w1_rscale,   // 6
        &layer.w1_osign,    // 7
        &layer.w3_words,    // 8
        &layer.w3_rscale,   // 9
        &layer.w3_osign,    // 10
        &layer.w2_isign,    // 11
        &b_eids,            // 12
        &b_mid_rot,         // 13
        &b_mid_xsum,        // 14
        &layer.w2_words,    // 15
        &layer.w2_rscale,   // 16
        &layer.w2_osign,    // 17
        &b_rw,              // 18
        &b_dummy_opt,       // 19
        &b_y,               // 20
    };

    const std::string gu_key =
        "omlx_m5_mivt_moe_gate_up_swiglu_decode_" + vstr + "_" + fmt13;
    const std::string dn_key =
        "omlx_m5_mivt_moe_down_reduce_decode_" + vstr + "_" + fmt2;

    std::vector<MetalDispatchDescriptor> disps;
    disps.push_back(make_bound_disp(
        "omlx_m5_mivt_rmsnorm_rht64_f32", MetalDispatchKind::threadgroups,
        {1, 1, 1}, {256, 1, 1},
        {{0, &b_x}, {1, &b_dummy_norm}, {2, &layer.w13_isign}, {3, &b_xrot}, {4, &b_xsum}},
        pod_bytes(p_rht)));
    disps.push_back(make_bound_disp(
        gu_key, MetalDispatchKind::threadgroups,
        {static_cast<std::uint64_t>(top_k) * inter_blks, 1, 1}, {256, 1, 1},
        {{5, &layer.w1_words},
         {6, &layer.w1_rscale},
         {7, &layer.w1_osign},
         {8, &layer.w3_words},
         {9, &layer.w3_rscale},
         {10, &layer.w3_osign},
         {11, &layer.w2_isign},
         {3, &b_xrot},
         {4, &b_xsum},
         {12, &b_eids},
         {13, &b_mid_rot},
         {14, &b_mid_xsum}},
        pod_bytes(p_gu)));
    disps.push_back(make_bound_disp(
        dn_key, MetalDispatchKind::threadgroups, {nt_dn, 1, 1}, {192, 1, 1},
        {{15, &layer.w2_words},
         {16, &layer.w2_rscale},
         {17, &layer.w2_osign},
         {13, &b_mid_rot},
         {14, &b_mid_xsum},
         {12, &b_eids},
         {18, &b_rw},
         {19, &b_dummy_opt},
         {19, &b_dummy_opt},
         {20, &b_y}},
        pod_bytes(p_dn)));

    const std::string pkey =
        "dsv41.decode." + vstr + "." + fmt13 + "." + fmt2 + ".h" +
        std::to_string(h) + ".i" + std::to_string(inter) + ".k" +
        std::to_string(top_k);
    const double ms = run_plan(pkey, std::move(disps), slots);
    if (stats_out != nullptr) {
      stats_out->regime = MivtRegime::decode_m1;
      stats_out->gpu_ms = ms;
      stats_out->plan_key = pkey;
    }
    return read_pod_vec<float>(b_y, h);
  }

  std::vector<float> run_verify_nax_internal(
      const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
      std::span<const std::int32_t> topk_indices,
      std::span<const float> route_weights, std::uint32_t rows,
      MivtMoeRunStats *stats_out) const {
    const std::uint32_t h = layer.hidden_size;
    const std::uint32_t inter = layer.intermediate_size;
    const std::uint32_t top_k = layer.top_k;
    const std::string fmt13 = format_suffix(layer.w13_format);
    const std::string fmt2 = format_suffix(layer.w2_format);

    // Build compact deterministic BM=8 / BM=16 verify buckets on host (M <= 16 -> < 1 us)
    std::vector<std::vector<std::uint32_t>> exp_assigns(layer.num_experts);
    std::uint32_t max_cnt = 0;
    for (std::uint32_t a = 0; a < rows * top_k; ++a) {
      const auto eid = static_cast<std::uint32_t>(topk_indices[a]);
      exp_assigns[eid].push_back(a);
      max_cnt = std::max<std::uint32_t>(
          max_cnt, static_cast<std::uint32_t>(exp_assigns[eid].size()));
    }
    const std::uint32_t bm = (max_cnt <= 8U) ? 8U : 16U;
    std::vector<std::uint32_t> tile_expert;
    std::vector<std::uint32_t> tile_valid_rows;
    std::vector<std::uint32_t> tile_tok;
    std::vector<float> sorted_rw;
    std::vector<std::uint32_t> assign_to_pos(rows * top_k, 0U);
    std::uint32_t cur_rb = 0;
    for (std::uint32_t e = 0; e < layer.num_experts; ++e) {
      const auto &lst = exp_assigns[e];
      if (lst.empty()) {
        continue;
      }
      const std::uint32_t cnt = static_cast<std::uint32_t>(lst.size());
      const std::uint32_t aligned = (cnt + 7U) & ~7U;
      for (std::uint32_t off = 0; off < cnt; off += bm) {
        const std::uint32_t row0 = cur_rb + off;
        tile_expert.push_back((e & 0xFFFFU) | ((row0 >> 3U) << 16U));
        tile_valid_rows.push_back(std::min<std::uint32_t>(bm, cnt - off));
      }
      tile_tok.resize(cur_rb + aligned, 0U);
      sorted_rw.resize(cur_rb + aligned, 0.0F);
      for (std::uint32_t i = 0; i < cnt; ++i) {
        const std::uint32_t a = lst[i];
        tile_tok[cur_rb + i] = a / top_k;
        sorted_rw[cur_rb + i] = route_weights[a];
        assign_to_pos[a] = cur_rb + i;
      }
      cur_rb += aligned;
    }

    const std::uint32_t n_tiles = static_cast<std::uint32_t>(tile_expert.size());
    if (n_tiles == 0U) {
      return std::vector<float>(static_cast<std::size_t>(rows) * h, 0.0F);
    }

    auto b_x = upload_pod_vec(context, x_f32.first(static_cast<std::size_t>(rows) * h));
    auto b_dummy = context.make_buffer(64);
    auto b_xrot = context.make_buffer(static_cast<std::size_t>(rows) * h * 4ULL);
    auto b_xsum = context.make_buffer(static_cast<std::size_t>(rows) * 4ULL);
    auto b_te = upload_pod_vec(context, std::span<const std::uint32_t>(tile_expert));
    auto b_tvr =
        upload_pod_vec(context, std::span<const std::uint32_t>(tile_valid_rows));
    auto b_ttok = upload_pod_vec(context, std::span<const std::uint32_t>(tile_tok));
    auto b_srw = upload_pod_vec(context, std::span<const float>(sorted_rw));
    auto b_a2p =
        upload_pod_vec(context, std::span<const std::uint32_t>(assign_to_pos));
    const std::uint32_t inter_blks = inter / 64U;
    auto b_mid_rot =
        context.make_buffer(static_cast<std::size_t>(cur_rb) * inter * 4ULL);
    auto b_mid_xsum =
        context.make_buffer(static_cast<std::size_t>(cur_rb) * inter_blks * 4ULL);
    auto b_exp_out =
        context.make_buffer(static_cast<std::size_t>(cur_rb) * h * 4ULL);
    auto b_y = context.make_buffer(static_cast<std::size_t>(rows) * h * 4ULL);

    const MivtRmsRht64ParamsHost p_rht{
        .rows = rows,
        .k_dim = h,
        .padded_k = h,
        .has_norm = 0U,
        .has_isign = 1U,
        .isign_stride_bytes = 0U,
        .eps = 1.0e-20F,
    };
    const MivtVerifyGemmParamsHost p_gu{
        .n = inter,
        .k = h,
        .padded_k = h,
        .n_tiles_n = inter / 64U,
        .kt_groups = h / 64U,
        .expert_stride_u32 =
            static_cast<std::uint64_t>(inter / 16U) * (h / 16U) *
            mivt_words_per_tile(layer.w13_format),
        .osign_stride_bytes = inter / 8U,
        .w2_isign_stride_bytes = 0U,
        .inter_blocks = inter_blks,
        .total_tiles = n_tiles,
        .has_route_weights = 0U,
        .swiglu_limit = layer.swiglu_limit,
    };
    const MivtVerifyGemmParamsHost p_dn{
        .n = h,
        .k = inter,
        .padded_k = inter,
        .n_tiles_n = h / 64U,
        .kt_groups = inter / 64U,
        .expert_stride_u32 =
            static_cast<std::uint64_t>(h / 16U) * (inter / 16U) *
            mivt_words_per_tile(layer.w2_format),
        .osign_stride_bytes = h / 8U,
        .w2_isign_stride_bytes = 0U,
        .inter_blocks = inter_blks,
        .total_tiles = n_tiles,
        .has_route_weights = 1U,
        .swiglu_limit = layer.swiglu_limit,
    };
    const MivtReduceTokensParamsHost p_red{
        .rows = rows,
        .top_k = top_k,
        .n_dim = h,
        .has_shared = 0U,
        .has_residual = 0U,
    };

    const std::string bm_s = (bm == 8U) ? "v4_bm8" : "bm16";
    const std::uint64_t ver_tg = (bm == 8U) ? 256ULL : 128ULL;
    const std::string gu_key =
        "omlx_m5_mivt_verify_gate_up_swiglu_" + bm_s + "_" + fmt13;
    const std::string dn_key = "omlx_m5_mivt_verify_down_" + bm_s + "_" + fmt2;

    const std::vector<const MetalBuffer *> slots = {
        &b_x,            // 0
        &b_dummy,        // 1
        &layer.w13_isign,// 2
        &b_xrot,         // 3
        &b_xsum,         // 4
        &layer.w1_words, // 5
        &layer.w1_rscale,// 6
        &layer.w1_osign, // 7
        &layer.w3_words, // 8
        &layer.w3_rscale,// 9
        &layer.w3_osign, // 10
        &layer.w2_isign, // 11
        &b_te,           // 12
        &b_tvr,          // 13
        &b_ttok,         // 14
        &b_mid_rot,      // 15
        &b_mid_xsum,     // 16
        &layer.w2_words, // 17
        &layer.w2_rscale,// 18
        &layer.w2_osign, // 19
        &b_srw,          // 20
        &b_exp_out,      // 21
        &b_a2p,          // 22
        &b_y,            // 23
    };
    std::vector<MetalDispatchDescriptor> disps;
    disps.push_back(make_bound_disp(
        "omlx_m5_mivt_rmsnorm_rht64_f32", MetalDispatchKind::threadgroups,
        {rows, 1, 1}, {256, 1, 1},
        {{0, &b_x}, {1, &b_dummy}, {2, &layer.w13_isign}, {3, &b_xrot}, {4, &b_xsum}},
        pod_bytes(p_rht)));
    disps.push_back(make_bound_disp(
        gu_key, MetalDispatchKind::threadgroups, {inter / 64U, n_tiles, 1},
        {ver_tg, 1, 1},
        {{5, &layer.w1_words},
         {6, &layer.w1_rscale},
         {7, &layer.w1_osign},
         {8, &layer.w3_words},
         {9, &layer.w3_rscale},
         {10, &layer.w3_osign},
         {11, &layer.w2_isign},
         {3, &b_xrot},
         {4, &b_xsum},
         {12, &b_te},
         {13, &b_tvr},
         {14, &b_ttok},
         {15, &b_mid_rot},
         {16, &b_mid_xsum}},
        pod_bytes(p_gu)));
    disps.push_back(make_bound_disp(
        dn_key, MetalDispatchKind::threadgroups, {h / 64U, n_tiles, 1},
        {ver_tg, 1, 1},
        {{17, &layer.w2_words},
         {18, &layer.w2_rscale},
         {19, &layer.w2_osign},
         {15, &b_mid_rot},
         {16, &b_mid_xsum},
         {20, &b_srw},
         {12, &b_te},
         {13, &b_tvr},
         {14, &b_ttok},
         {21, &b_exp_out}},
        pod_bytes(p_dn)));
    disps.push_back(make_bound_disp(
        "omlx_m5_mivt_moe_reduce_tokens_f32", MetalDispatchKind::threads,
        {static_cast<std::uint64_t>(rows) * h, 1, 1}, {128, 1, 1},
        {{21, &b_exp_out},
         {22, &b_a2p},
         {1, &b_dummy},
         {1, &b_dummy},
         {23, &b_y}},
        pod_bytes(p_red)));

    const std::string pkey = "dsv41.verify." + bm_s + "." + fmt13 + "." + fmt2 +
                             ".m" + std::to_string(rows) + ".t" +
                             std::to_string(n_tiles) + ".rb" +
                             std::to_string(cur_rb);
    const double ms = run_plan(pkey, std::move(disps), slots);
    if (stats_out != nullptr) {
      stats_out->regime = MivtRegime::verify_nax;
      stats_out->gpu_ms = ms;
      stats_out->plan_key = pkey;
      stats_out->hot_tiles_bm64 = 0;
      stats_out->tail_tiles_bm16 = (bm == 16U) ? n_tiles : 0U;
    }
    return read_pod_vec<float>(b_y, static_cast<std::size_t>(rows) * h);
  }

  std::vector<float> run_wxa8_prefill_internal(
      const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
      std::span<const std::int32_t> topk_indices,
      std::span<const float> route_weights, std::uint32_t rows, bool hetero_bm,
      MivtMoeRunStats *stats_out) const {
    const std::uint32_t h = layer.hidden_size;
    const std::uint32_t inter = layer.intermediate_size;
    const std::uint32_t top_k = layer.top_k;
    const std::string fmt13 = format_suffix(layer.w13_format);
    const std::string fmt2 = format_suffix(layer.w2_format);

    const std::uint32_t mp_in = rows;
    const std::uint32_t g_in = h / 64U;
    const std::uint32_t g_mid = inter / 64U;
    const std::size_t total_assigns = static_cast<std::size_t>(rows) * top_k;
    const std::size_t max_tiles = total_assigns + layer.num_experts;
    const std::size_t max_padded_rows = total_assigns + layer.num_experts * 8ULL;

    auto b_x = upload_pod_vec(context, x_f32.first(static_cast<std::size_t>(rows) * h));
    auto b_dummy = context.make_buffer(64);
    auto b_qa = context.make_buffer(static_cast<std::size_t>(rows) * h);
    auto b_sa = context.make_buffer(static_cast<std::size_t>(g_in) * mp_in * 4ULL);
    auto b_ra = context.make_buffer(static_cast<std::size_t>(g_in) * mp_in * 4ULL);
    auto b_xsum = context.make_buffer(static_cast<std::size_t>(rows) * 4ULL);

    auto b_topk = upload_pod_vec(context, topk_indices.first(total_assigns));
    auto b_rw = upload_pod_vec(context, route_weights.first(total_assigns));
    auto b_hte = context.make_buffer(max_tiles * 4ULL);
    auto b_htv = context.make_buffer(max_tiles * 4ULL);
    auto b_tte = context.make_buffer(max_tiles * 4ULL);
    auto b_ttv = context.make_buffer(max_tiles * 4ULL);
    auto b_tassign = context.make_buffer(max_padded_rows * 4ULL);
    auto b_srw = context.make_buffer(max_padded_rows * 4ULL);
    auto b_a2p = context.make_buffer(total_assigns * 4ULL);
    auto b_tot = context.make_buffer(16);

    const MivtRhtToA8ParamsHost p_a8{
        .rows = rows,
        .k_dim = h,
        .padded_k = h,
        .mp = mp_in,
        .has_norm = 0U,
        .has_isign = 1U,
        .isign_stride_bytes = 0U,
        .eps = 1.0e-20F,
    };
    const MivtWxA8BucketParamsHost p_bkt{
        .rows = rows,
        .num_experts = layer.num_experts,
        .top_k = top_k,
        .hot_threshold = 16U,
        .hetero_enabled = (hetero_bm && !flags.disable_hetero_bm) ? 1U : 0U,
    };

    const double ms_prep = run_single(
        "dsv41.rht_a8." + std::to_string(rows) + "." + std::to_string(h),
        "omlx_m5_mivt_rht64_to_a8_f32", MetalDispatchKind::threadgroups,
        {rows, 1, 1}, {256, 1, 1},
        {&b_x, &b_dummy, &layer.w13_isign, &b_qa, &b_sa, &b_ra, &b_xsum},
        pod_bytes(p_a8));

    const double ms_bkt = run_single(
        "dsv41.bkt." + std::to_string(rows) + ".e" +
            std::to_string(layer.num_experts) + ".het" +
            std::to_string(p_bkt.hetero_enabled),
        "omlx_m5_mivt_bucket_384_hetero", MetalDispatchKind::threadgroups,
        {1, 1, 1}, {256, 1, 1},
        {&b_topk, &b_rw, &b_hte, &b_htv, &b_tte, &b_ttv, &b_tassign, &b_srw,
         &b_a2p, &b_tot},
        pod_bytes(p_bkt));

    const auto tot_vec = read_pod_vec<std::uint32_t>(b_tot, 3);
    const std::uint32_t hot_tiles = tot_vec[0];
    const std::uint32_t tail_tiles = tot_vec[1];
    const std::uint32_t padded_rows = std::max<std::uint32_t>(1U, tot_vec[2]);
    const std::uint32_t mid_mp = padded_rows;

    auto b_mid_qa =
        context.make_buffer(static_cast<std::size_t>(padded_rows) * inter);
    auto b_mid_sa =
        context.make_buffer(static_cast<std::size_t>(g_mid) * mid_mp * 4ULL);
    auto b_mid_ra =
        context.make_buffer(static_cast<std::size_t>(g_mid) * mid_mp * 4ULL);
    auto b_exp_out =
        context.make_buffer(static_cast<std::size_t>(padded_rows) * h * 4ULL);
    auto b_y = context.make_buffer(static_cast<std::size_t>(rows) * h * 4ULL);

    const std::uint64_t stride_gu =
        static_cast<std::uint64_t>(inter / 16U) * (h / 16U) *
        mivt_words_per_tile(layer.w13_format);
    const std::uint64_t stride_dn =
        static_cast<std::uint64_t>(h / 16U) * (inter / 16U) *
        mivt_words_per_tile(layer.w2_format);

    const std::vector<const MetalBuffer *> slots = {
        &b_qa,           // 0
        &b_sa,           // 1
        &b_xsum,         // 2
        &layer.w1_words, // 3
        &layer.w1_rscale,// 4
        &layer.w1_osign, // 5
        &layer.w3_words, // 6
        &layer.w3_rscale,// 7
        &layer.w3_osign, // 8
        &layer.w2_isign, // 9
        &b_hte,          // 10
        &b_htv,          // 11
        &b_tassign,      // 12
        &b_mid_qa,       // 13
        &b_mid_sa,       // 14
        &b_mid_ra,       // 15
        &b_tte,          // 16
        &b_ttv,          // 17
        &b_srw,          // 18
        &layer.w2_words, // 19
        &layer.w2_rscale,// 20
        &layer.w2_osign, // 21
        &b_exp_out,      // 22
        &b_a2p,          // 23
        &b_dummy,        // 24
        &b_y,            // 25
    };

    std::vector<MetalDispatchDescriptor> disps;
    if (hot_tiles > 0U) {
      const MivtWxA8GemmParamsHost p_gu_hot{
          .n = inter,
          .k = h,
          .padded_k = h,
          .mp = mp_in,
          .mid_mp = mid_mp,
          .n_tiles_n = inter / 64U,
          .kt_groups = h / 64U,
          .expert_stride_u32 = stride_gu,
          .osign_stride_bytes = inter / 8U,
          .w2_isign_stride_bytes = 0U,
          .total_tiles = hot_tiles,
          .has_route_weights = 0U,
          .swiglu_limit = layer.swiglu_limit,
      };
      disps.push_back(make_bound_disp(
          "omlx_m5_mivt_wxa8_nax_gate_up_swiglu_bm64_" + fmt13,
          MetalDispatchKind::threadgroups, {inter / 64U, hot_tiles, 1},
          {128, 1, 1},
          {{0, &b_qa},
           {1, &b_sa},
           {2, &b_xsum},
           {3, &layer.w1_words},
           {4, &layer.w1_rscale},
           {5, &layer.w1_osign},
           {6, &layer.w3_words},
           {7, &layer.w3_rscale},
           {8, &layer.w3_osign},
           {9, &layer.w2_isign},
           {10, &b_hte},
           {11, &b_htv},
           {12, &b_tassign},
           {13, &b_mid_qa},
           {14, &b_mid_sa},
           {15, &b_mid_ra}},
          pod_bytes(p_gu_hot)));
    }
    if (tail_tiles > 0U) {
      const MivtWxA8GemmParamsHost p_gu_tail{
          .n = inter,
          .k = h,
          .padded_k = h,
          .mp = mp_in,
          .mid_mp = mid_mp,
          .n_tiles_n = inter / 64U,
          .kt_groups = h / 64U,
          .expert_stride_u32 = stride_gu,
          .osign_stride_bytes = inter / 8U,
          .w2_isign_stride_bytes = 0U,
          .total_tiles = tail_tiles,
          .has_route_weights = 0U,
          .swiglu_limit = layer.swiglu_limit,
      };
      disps.push_back(make_bound_disp(
          "omlx_m5_mivt_wxa8_nax_gate_up_swiglu_bm16_" + fmt13,
          MetalDispatchKind::threadgroups, {inter / 64U, tail_tiles, 1},
          {128, 1, 1},
          {{0, &b_qa},
           {1, &b_sa},
           {2, &b_xsum},
           {3, &layer.w1_words},
           {4, &layer.w1_rscale},
           {5, &layer.w1_osign},
           {6, &layer.w3_words},
           {7, &layer.w3_rscale},
           {8, &layer.w3_osign},
           {9, &layer.w2_isign},
           {16, &b_tte},
           {17, &b_ttv},
           {12, &b_tassign},
           {13, &b_mid_qa},
           {14, &b_mid_sa},
           {15, &b_mid_ra}},
          pod_bytes(p_gu_tail)));
    }
    if (hot_tiles > 0U) {
      const MivtWxA8GemmParamsHost p_dn_hot{
          .n = h,
          .k = inter,
          .padded_k = inter,
          .mp = mid_mp,
          .mid_mp = mid_mp,
          .n_tiles_n = h / 64U,
          .kt_groups = inter / 64U,
          .expert_stride_u32 = stride_dn,
          .osign_stride_bytes = h / 8U,
          .w2_isign_stride_bytes = 0U,
          .total_tiles = hot_tiles,
          .has_route_weights = 1U,
          .swiglu_limit = layer.swiglu_limit,
      };
      disps.push_back(make_bound_disp(
          "omlx_m5_mivt_wxa8_nax_down_scatter_bm64_" + fmt2,
          MetalDispatchKind::threadgroups, {h / 64U, hot_tiles, 1},
          {128, 1, 1},
          {{13, &b_mid_qa},
           {14, &b_mid_sa},
           {15, &b_mid_ra},
           {18, &b_srw},
           {19, &layer.w2_words},
           {20, &layer.w2_rscale},
           {21, &layer.w2_osign},
           {10, &b_hte},
           {11, &b_htv},
           {22, &b_exp_out}},
          pod_bytes(p_dn_hot)));
    }
    if (tail_tiles > 0U) {
      const MivtWxA8GemmParamsHost p_dn_tail{
          .n = h,
          .k = inter,
          .padded_k = inter,
          .mp = mid_mp,
          .mid_mp = mid_mp,
          .n_tiles_n = h / 64U,
          .kt_groups = inter / 64U,
          .expert_stride_u32 = stride_dn,
          .osign_stride_bytes = h / 8U,
          .w2_isign_stride_bytes = 0U,
          .total_tiles = tail_tiles,
          .has_route_weights = 1U,
          .swiglu_limit = layer.swiglu_limit,
      };
      disps.push_back(make_bound_disp(
          "omlx_m5_mivt_wxa8_nax_down_scatter_bm16_" + fmt2,
          MetalDispatchKind::threadgroups, {h / 64U, tail_tiles, 1},
          {128, 1, 1},
          {{13, &b_mid_qa},
           {14, &b_mid_sa},
           {15, &b_mid_ra},
           {18, &b_srw},
           {19, &layer.w2_words},
           {20, &layer.w2_rscale},
           {21, &layer.w2_osign},
           {16, &b_tte},
           {17, &b_ttv},
           {22, &b_exp_out}},
          pod_bytes(p_dn_tail)));
    }

    const MivtReduceTokensParamsHost p_red{
        .rows = rows,
        .top_k = top_k,
        .n_dim = h,
        .has_shared = 0U,
        .has_residual = 0U,
    };
    disps.push_back(make_bound_disp(
        "omlx_m5_mivt_moe_reduce_tokens_f32", MetalDispatchKind::threads,
        {static_cast<std::uint64_t>(rows) * h, 1, 1}, {128, 1, 1},
        {{22, &b_exp_out},
         {23, &b_a2p},
         {24, &b_dummy},
         {24, &b_dummy},
         {25, &b_y}},
        pod_bytes(p_red)));

    const std::string pkey =
        "dsv41.wxa8." + fmt13 + "." + fmt2 + ".m" + std::to_string(rows) +
        ".h" + std::to_string(hot_tiles) + ".t" + std::to_string(tail_tiles) +
        ".pr" + std::to_string(padded_rows);
    const double ms_gemm = run_plan(pkey, std::move(disps), slots);
    if (stats_out != nullptr) {
      stats_out->regime = MivtRegime::wxa8_prefill;
      stats_out->hot_tiles_bm64 = hot_tiles;
      stats_out->tail_tiles_bm16 = tail_tiles;
      stats_out->gpu_ms = ms_prep + ms_bkt + ms_gemm;
      stats_out->plan_key = pkey;
    }
    return read_pod_vec<float>(b_y, static_cast<std::size_t>(rows) * h);
  }
};

DeepSeekV41MivtEngine::DeepSeekV41MivtEngine(
    const MetalContext &context, const std::filesystem::path &libraries_dir,
    MivtRuntimeFlags flags)
    : flags_(flags),
      impl_(std::make_unique<Impl>(context, libraries_dir, flags)) {}

DeepSeekV41MivtEngine::~DeepSeekV41MivtEngine() = default;
DeepSeekV41MivtEngine::DeepSeekV41MivtEngine(
    DeepSeekV41MivtEngine &&) noexcept = default;
DeepSeekV41MivtEngine &
DeepSeekV41MivtEngine::operator=(DeepSeekV41MivtEngine &&) noexcept = default;

bool DeepSeekV41MivtEngine::is_apple10() const noexcept {
  id<MTLDevice> dev =
      (__bridge id<MTLDevice>)impl_->context.native_mtl_device();
  if (dev == nil) {
    return false;
  }
  if (@available(macOS 15.0, *)) {
    if ([dev supportsFamily:(MTLGPUFamily)1010]) {
      return true;
    }
  }
  const char *name = dev.name ? dev.name.UTF8String : "";
  return std::strstr(name, "M5") != nullptr;
}

std::vector<float> DeepSeekV41MivtEngine::forward_decode_m1(
    const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
    std::span<const std::int32_t> topk_indices,
    std::span<const float> route_weights, MivtDecodeVariant variant,
    MivtMoeRunStats *stats_out) const {
  return impl_->run_decode_m1_internal(layer, x_f32, topk_indices, route_weights,
                                       variant, stats_out);
}

std::vector<float> DeepSeekV41MivtEngine::forward_verify_nax(
    const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
    std::span<const std::int32_t> topk_indices,
    std::span<const float> route_weights, std::uint32_t rows,
    MivtMoeRunStats *stats_out) const {
  return impl_->run_verify_nax_internal(layer, x_f32, topk_indices,
                                        route_weights, rows, stats_out);
}

std::vector<float> DeepSeekV41MivtEngine::forward_wxa8_prefill(
    const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
    std::span<const std::int32_t> topk_indices,
    std::span<const float> route_weights, std::uint32_t rows, bool hetero_bm,
    MivtMoeRunStats *stats_out) const {
  return impl_->run_wxa8_prefill_internal(layer, x_f32, topk_indices,
                                          route_weights, rows, hetero_bm,
                                          stats_out);
}

std::vector<float> DeepSeekV41MivtEngine::forward(
    const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
    std::span<const std::int32_t> topk_indices,
    std::span<const float> route_weights, std::uint32_t rows,
    MivtNumericPolicy policy, MivtDecodeVariant decode_variant,
    MivtMoeRunStats *stats_out) const {
  if (rows == 0U) {
    return {};
  }
  const std::string pkey_suffix = flags_.plan_key_suffix(
      layer.w13_format, layer.w2_format, rows, policy);

  if (policy == MivtNumericPolicy::row_exact_portable_v1 ||
      (rows == 1U && flags_.disable_decode)) {
    std::vector<float> out(static_cast<std::size_t>(rows) * layer.hidden_size);
    double total_ms = 0.0;
    for (std::uint32_t r = 0; r < rows; ++r) {
      MivtMoeRunStats st{};
      const auto x_sub = x_f32.subspan(
          static_cast<std::size_t>(r) * layer.hidden_size, layer.hidden_size);
      const auto t_sub = topk_indices.subspan(
          static_cast<std::size_t>(r) * layer.top_k, layer.top_k);
      const auto w_sub = route_weights.subspan(
          static_cast<std::size_t>(r) * layer.top_k, layer.top_k);
      const auto row_y = impl_->run_decode_m1_internal(
          layer, x_sub, t_sub, w_sub, decode_variant, &st);
      total_ms += st.gpu_ms;
      std::copy(row_y.begin(), row_y.end(),
                out.begin() +
                    static_cast<std::ptrdiff_t>(r) * layer.hidden_size);
    }
    if (stats_out != nullptr) {
      stats_out->regime = MivtRegime::row_exact_reference;
      stats_out->gpu_ms = total_ms;
      stats_out->plan_key = "row_exact" + pkey_suffix;
    }
    return out;
  }

  if (rows == 1U) {
    auto out = impl_->run_decode_m1_internal(layer, x_f32, topk_indices,
                                             route_weights, decode_variant,
                                             stats_out);
    if (stats_out != nullptr) {
      stats_out->plan_key += pkey_suffix;
    }
    return out;
  }

  if (rows <= 16U || flags_.disable_wxa8) {
    if (!flags_.disable_verify) {
      auto out = impl_->run_verify_nax_internal(layer, x_f32, topk_indices,
                                                route_weights, rows, stats_out);
      if (stats_out != nullptr) {
        stats_out->plan_key += pkey_suffix;
      }
      return out;
    }
    return forward(layer, x_f32, topk_indices, route_weights, rows,
                   MivtNumericPolicy::row_exact_portable_v1, decode_variant,
                   stats_out);
  }

  auto out = impl_->run_wxa8_prefill_internal(
      layer, x_f32, topk_indices, route_weights, rows, !flags_.disable_hetero_bm,
      stats_out);
  if (stats_out != nullptr) {
    stats_out->plan_key += pkey_suffix;
  }
  return out;
}

namespace {

MivtColdDramProbeResult summarize_samples(std::string label,
                                          std::vector<double> us_samples,
                                          std::uint64_t bytes_per_dispatch,
                                          double flops_per_dispatch) {
  std::sort(us_samples.begin(), us_samples.end());
  const std::size_t n = us_samples.size();
  const double p50 = us_samples[n / 2U];
  const double p10 = us_samples[n / 10U];
  const double p90 = us_samples[(n * 9U) / 10U];
  const double sec = std::max(1.0e-9, p50 * 1.0e-6);
  return MivtColdDramProbeResult{
      .label = std::move(label),
      .p50_us = p50,
      .p10_us = p10,
      .p90_us = p90,
      .cold_gb_s = static_cast<double>(bytes_per_dispatch) / (sec * 1.0e9),
      .effective_tflops = flops_per_dispatch / (sec * 1.0e12),
      .bytes_per_dispatch = bytes_per_dispatch,
  };
}

} // namespace

MivtColdDramProbeResult DeepSeekV41MivtEngine::probe_cold_decode(
    const MivtExpertLayerGpu &pool_layer, MivtDecodeVariant variant,
    std::uint32_t iters, std::uint32_t warmup) const {
  (void)variant;
  const std::uint32_t h = pool_layer.hidden_size;
  const std::uint32_t inter = pool_layer.intermediate_size;
  const std::uint32_t k = pool_layer.top_k;
  const std::uint32_t n_pool = pool_layer.num_experts;
  const std::string fmt13 = format_suffix(pool_layer.w13_format);
  const std::string fmt2 = format_suffix(pool_layer.w2_format);
  const std::string vstr = "v3";

  std::vector<float> x_h(h, 0.02F);
  std::vector<float> rw_h(k, 1.0F / static_cast<float>(k));
  auto b_xrot = upload_pod_vec(impl_->context, std::span<const float>(x_h));
  auto b_xsum = impl_->context.make_buffer(64);
  auto b_rw = upload_pod_vec(impl_->context, std::span<const float>(rw_h));
  auto b_mid_rot = impl_->context.make_buffer(static_cast<std::size_t>(k) * inter * 4ULL);
  const std::uint32_t inter_blks = inter / 64U;
  auto b_mid_xsum =
      impl_->context.make_buffer(static_cast<std::size_t>(k) * inter_blks * 4ULL);
  auto b_dummy = impl_->context.make_buffer(64);
  auto b_y = impl_->context.make_buffer(static_cast<std::size_t>(h) * 4ULL);

  const MivtDecodeGateUpParamsHost p_gu{
      .num_active = k,
      .nt = inter / 16U,
      .kt = h / 16U,
      .kt_groups = (h / 16U) / 4U,
      .n_dim = inter,
      .padded_k = h,
      .expert_stride_u32 =
          static_cast<std::uint64_t>(inter / 16U) * (h / 16U) *
          mivt_words_per_tile(pool_layer.w13_format),
      .osign_stride_bytes = inter / 8U,
      .w2_isign_stride_bytes = 0U,
      .inter_blocks = inter_blks,
      .swiglu_limit = pool_layer.swiglu_limit,
  };
  const MivtDecodeDownParamsHost p_dn{
      .top_k = k,
      .nt = h / 16U,
      .kt = inter / 16U,
      .kt_groups = (inter / 16U) / 4U,
      .n_dim = h,
      .padded_k = inter,
      .expert_stride_u32 =
          static_cast<std::uint64_t>(h / 16U) * (inter / 16U) *
          mivt_words_per_tile(pool_layer.w2_format),
      .osign_stride_bytes = h / 8U,
      .mid_xsum_blocks = inter_blks,
      .has_shared = 0U,
      .has_residual = 0U,
  };

  std::vector<double> samples_us;
  samples_us.reserve(iters);
  const std::uint32_t total = warmup + iters;
  const std::uint32_t windows = std::max(1U, n_pool / k);

  for (std::uint32_t it = 0; it < total; ++it) {
    const std::uint32_t base_e = (it % windows) * k;
    std::vector<std::uint32_t> eids(k);
    for (std::uint32_t s = 0; s < k; ++s) {
      eids[s] = (base_e + s) % n_pool;
    }
    auto b_eids =
        upload_pod_vec(impl_->context, std::span<const std::uint32_t>(eids));
    const std::vector<const MetalBuffer *> slots = {
        &pool_layer.w1_words,  // 0
        &pool_layer.w1_rscale, // 1
        &pool_layer.w1_osign,  // 2
        &pool_layer.w3_words,  // 3
        &pool_layer.w3_rscale, // 4
        &pool_layer.w3_osign,  // 5
        &pool_layer.w2_isign,  // 6
        &b_xrot,               // 7
        &b_xsum,               // 8
        &b_eids,               // 9
        &b_mid_rot,            // 10
        &b_mid_xsum,           // 11
        &pool_layer.w2_words,  // 12
        &pool_layer.w2_rscale, // 13
        &pool_layer.w2_osign,  // 14
        &b_rw,                 // 15
        &b_dummy,              // 16
        &b_y,                  // 17
    };
    std::vector<MetalDispatchDescriptor> disps;
    disps.push_back(impl_->make_bound_disp(
        "omlx_m5_mivt_moe_gate_up_swiglu_decode_" + vstr + "_" + fmt13,
        MetalDispatchKind::threadgroups,
        {static_cast<std::uint64_t>(k) * inter_blks, 1, 1}, {256, 1, 1},
        {{0, &pool_layer.w1_words},
         {1, &pool_layer.w1_rscale},
         {2, &pool_layer.w1_osign},
         {3, &pool_layer.w3_words},
         {4, &pool_layer.w3_rscale},
         {5, &pool_layer.w3_osign},
         {6, &pool_layer.w2_isign},
         {7, &b_xrot},
         {8, &b_xsum},
         {9, &b_eids},
         {10, &b_mid_rot},
         {11, &b_mid_xsum}},
        pod_bytes(p_gu)));
    disps.push_back(impl_->make_bound_disp(
        "omlx_m5_mivt_moe_down_reduce_decode_" + vstr + "_" + fmt2,
        MetalDispatchKind::threadgroups, {h / 16U, 1, 1}, {192, 1, 1},
        {{12, &pool_layer.w2_words},
         {13, &pool_layer.w2_rscale},
         {14, &pool_layer.w2_osign},
         {10, &b_mid_rot},
         {11, &b_mid_xsum},
         {9, &b_eids},
         {15, &b_rw},
         {16, &b_dummy},
         {16, &b_dummy},
         {17, &b_y}},
        pod_bytes(p_dn)));
    const double ms = impl_->run_plan(
        "probe.dec." + vstr + "." + fmt13 + "." + fmt2, std::move(disps), slots);
    if (it >= warmup) {
      samples_us.push_back(ms * 1000.0);
    }
  }

  const std::uint64_t gu_bytes =
      2ULL * k * (inter / 16U) * (h / 16U) *
      mivt_words_per_tile(pool_layer.w13_format) * 4ULL;
  const std::uint64_t dn_bytes =
      1ULL * k * (h / 16U) * (inter / 16U) *
      mivt_words_per_tile(pool_layer.w2_format) * 4ULL;
  const double flops = 6.0 * k * static_cast<double>(inter) * h;
  return summarize_samples("decode_" + vstr + "_" + fmt13 + "_" + fmt2,
                           std::move(samples_us), gu_bytes + dn_bytes, flops);
}

MivtColdDramProbeResult DeepSeekV41MivtEngine::probe_cold_verify(
    const MivtExpertLayerGpu &pool_layer, std::uint32_t rows,
    std::uint32_t iters, std::uint32_t warmup) const {
  const std::uint32_t h = pool_layer.hidden_size;
  const std::uint32_t inter = pool_layer.intermediate_size;
  const std::uint32_t k = pool_layer.top_k;
  const std::uint32_t n_pool = pool_layer.num_experts;
  const std::string fmt13 = format_suffix(pool_layer.w13_format);
  const std::string fmt2 = format_suffix(pool_layer.w2_format);

  std::vector<float> x_h(static_cast<std::size_t>(rows) * h, 0.015F);
  std::vector<float> rw_h(static_cast<std::size_t>(rows) * k,
                          1.0F / static_cast<float>(k));
  std::vector<std::int32_t> topk_h(static_cast<std::size_t>(rows) * k);
  std::vector<double> samples_us;
  samples_us.reserve(iters);

  for (std::uint32_t it = 0; it < warmup + iters; ++it) {
    const std::uint32_t e_off = (it * k) % n_pool;
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t s = 0; s < k; ++s) {
        topk_h[static_cast<std::size_t>(r) * k + s] =
            static_cast<std::int32_t>((e_off + s) % n_pool);
      }
    }
    MivtMoeRunStats st{};
    static_cast<void>(impl_->run_verify_nax_internal(
        pool_layer, x_h, topk_h, rw_h, rows, &st));
    if (it >= warmup) {
      samples_us.push_back(st.gpu_ms * 1000.0);
    }
  }
  const std::uint64_t unique_e = std::min<std::uint64_t>(n_pool, k);
  const std::uint64_t w_bytes =
      2ULL * unique_e * (inter / 16U) * (h / 16U) *
          mivt_words_per_tile(pool_layer.w13_format) * 4ULL +
      unique_e * (h / 16U) * (inter / 16U) *
          mivt_words_per_tile(pool_layer.w2_format) * 4ULL;
  const double flops = 6.0 * rows * k * static_cast<double>(inter) * h;
  return summarize_samples("verify_m" + std::to_string(rows) + "_" + fmt13 +
                               "_" + fmt2,
                           std::move(samples_us), w_bytes, flops);
}

MivtColdDramProbeResult DeepSeekV41MivtEngine::probe_cold_prefill(
    const MivtExpertLayerGpu &pool_layer, std::uint32_t rows, bool use_wxa8,
    bool hetero_bm, std::uint32_t iters, std::uint32_t warmup) const {
  const std::uint32_t h = pool_layer.hidden_size;
  const std::uint32_t inter = pool_layer.intermediate_size;
  const std::uint32_t k = pool_layer.top_k;
  const std::uint32_t n_pool = pool_layer.num_experts;
  const std::string fmt13 = format_suffix(pool_layer.w13_format);
  const std::string fmt2 = format_suffix(pool_layer.w2_format);

  std::vector<float> x_h(static_cast<std::size_t>(rows) * h, 0.015F);
  std::vector<float> rw_h(static_cast<std::size_t>(rows) * k,
                          1.0F / static_cast<float>(k));
  std::vector<std::int32_t> topk_h(static_cast<std::size_t>(rows) * k);
  // Heavy-tailed + sparse cold tail distribution mimicking 384x6 MoE tokens
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t s = 0; s < k; ++s) {
      std::uint32_t eid = 0;
      if (s < 3U) {
        eid = (r % 8U) * 3U + s; // hot experts (>16 tokens each)
      } else {
        eid = (24U + (r * 7U + s * 13U)) % n_pool; // cold sparse tail
      }
      topk_h[static_cast<std::size_t>(r) * k + s] =
          static_cast<std::int32_t>(eid);
    }
  }

  std::vector<double> samples_us;
  samples_us.reserve(iters);
  for (std::uint32_t it = 0; it < warmup + iters; ++it) {
    MivtMoeRunStats st{};
    if (use_wxa8) {
      static_cast<void>(impl_->run_wxa8_prefill_internal(
          pool_layer, x_h, topk_h, rw_h, rows, hetero_bm, &st));
    } else {
      static_cast<void>(impl_->run_verify_nax_internal(
          pool_layer, x_h, topk_h, rw_h, rows, &st));
    }
    if (it >= warmup) {
      samples_us.push_back(st.gpu_ms * 1000.0);
    }
  }
  const std::uint64_t active_exp = std::min<std::uint64_t>(n_pool, rows * k);
  const std::uint64_t w_bytes =
      2ULL * active_exp * (inter / 16U) * (h / 16U) *
          mivt_words_per_tile(pool_layer.w13_format) * 4ULL +
      active_exp * (h / 16U) * (inter / 16U) *
          mivt_words_per_tile(pool_layer.w2_format) * 4ULL;
  const double flops = 6.0 * rows * k * static_cast<double>(inter) * h;
  const std::string tag = use_wxa8
                              ? (hetero_bm ? "wxa8_hetero" : "wxa8_uniform64")
                              : "wa16_verify_baseline";
  return summarize_samples(tag + "_m" + std::to_string(rows) + "_" + fmt13 +
                               "_" + fmt2,
                           std::move(samples_us), w_bytes, flops);
}

// ============================================================================
// WI5.4: Single Continuous MTLCommandBuffer + MTLSharedEvent Engram Bridge
// ============================================================================

class DeepSeekEngramSharedEventBridge::Impl {
public:
  const MetalContext &context;
  std::vector<std::shared_ptr<const DeepSeekEngramTable>> tables;
  std::size_t max_rows_per_layer = 256;
  bool disable_shared_event = false;
  bool enable_overlap_opt = true;
  static constexpr std::size_t kRingSlots = 4U;
  id<MTLDevice> device = nil;
  id<MTLSharedEvent> shared_event = nil;
  id<MTLComputePipelineState> pso_fp8_bf16 = nil;
  id<MTLComputePipelineState> pso_q6_bf16 = nil;
  // Ring-buffered UMA staging: staging[slot][layer_idx]
  std::array<std::vector<id<MTLBuffer>>, kRingSlots> staging;
  std::uint64_t total_staging_bytes = 0;

  struct PendingStep {
    std::uint64_t step_id = 0;
    std::vector<std::vector<std::int64_t>> row_ids;
  };
  mutable std::mutex mu;
  std::condition_variable cv;
  mutable std::condition_variable done_cv;
  std::deque<PendingStep> queue;
  std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> step_counts;
  bool has_completed_step = false;
  std::uint64_t completed_step_id = 0;
  bool stop = false;
  std::thread worker;
  std::atomic<double> last_io_ms{0.0};
  std::atomic<double> last_l1_io_ms{0.0};
  std::atomic<double> last_l14_io_ms{0.0};
  std::atomic<std::uint64_t> last_rows_read{0ULL};
  std::array<std::atomic<double>, kRingSlots> slot_io_ms{};
  std::array<std::atomic<double>, kRingSlots> slot_l1_io_ms{};
  std::array<std::atomic<double>, kRingSlots> slot_l14_io_ms{};
  std::array<std::atomic<std::uint64_t>, kRingSlots> slot_rows_read{};

  bool disable_engram_mt = false;
  static constexpr std::size_t kIoPoolThreads = 24U;
  struct IoJob {
    const DeepSeekEngramTable *tbl = nullptr;
    const std::int64_t *row_ids = nullptr;
    std::uint8_t *dst = nullptr;
    std::size_t count = 0;
    std::size_t rb = 0;
    std::size_t chunk_size = 1;
    bool sorted_coalesce = false;
    std::atomic<std::size_t> next_idx{0};
    std::atomic<std::size_t> done_workers{0};
    std::size_t active_workers = 0;
  };
  std::mutex io_mu;
  std::condition_variable io_cv;
  std::condition_variable io_done_cv;
  IoJob current_io_job;
  bool io_job_active = false;
  std::exception_ptr io_job_error = nullptr;
  std::uint64_t io_job_gen = 0;
  bool io_stop = false;
  std::vector<std::thread> io_workers;
  std::vector<std::uint8_t> unique_scratch;
  std::vector<std::pair<std::int64_t, std::uint32_t>> sort_pairs;
  std::vector<std::int64_t> unique_ids;
  std::vector<std::uint32_t> orig_to_unique;

  Impl(const MetalContext &ctx, const std::filesystem::path &lib_dir,
       std::vector<std::shared_ptr<const DeepSeekEngramTable>> tbls,
       std::size_t max_rows, bool disable_se, bool overlap_opt)
      : context(ctx), tables(std::move(tbls)), max_rows_per_layer(max_rows),
        disable_shared_event(disable_se), enable_overlap_opt(overlap_opt) {
    device = (__bridge id<MTLDevice>)context.native_mtl_device();
    if (device == nil) {
      throw std::runtime_error("MTLDevice unavailable for Engram bridge");
    }
    shared_event = [device newSharedEvent];
    if (shared_event == nil) {
      throw std::runtime_error("Failed to create MTLSharedEvent");
    }
    const auto eng_lib = lib_dir / "omlx_m5_deepseek_v41_engram.metallib";
    NSError *err = nil;
    id<MTLLibrary> lib = [device
        newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:eng_lib.c_str()]]
                    error:&err];
    if (lib == nil) {
      throw std::runtime_error("Failed to load engram metallib: " +
                               eng_lib.string());
    }
    id<MTLFunction> f8 = [lib newFunctionWithName:@"dsv41_engram_dequant_fp8_row_bf16"];
    id<MTLFunction> f6 = [lib newFunctionWithName:@"dsv41_engram_dequant_q6_row_bf16"];
    pso_fp8_bf16 = [device newComputePipelineStateWithFunction:f8 error:&err];
    pso_q6_bf16 = [device newComputePipelineStateWithFunction:f6 error:&err];
    if (pso_fp8_bf16 == nil || pso_q6_bf16 == nil) {
      throw std::runtime_error("Failed to compile engram BF16 dequant PSOs");
    }

    for (std::size_t slot = 0; slot < kRingSlots; ++slot) {
      staging[slot].reserve(tables.size());
      for (const auto &t : tables) {
        const std::size_t bytes =
            std::max<std::size_t>(256, max_rows_per_layer * t->row_bytes());
        id<MTLBuffer> buf =
            [device newBufferWithLength:bytes
                                options:MTLResourceStorageModeShared];
        if (buf == nil) {
          throw std::runtime_error("Failed to allocate Engram UMA staging");
        }
        staging[slot].push_back(buf);
        total_staging_bytes += bytes;
      }
      slot_io_ms[slot].store(0.0, std::memory_order_relaxed);
      slot_l1_io_ms[slot].store(0.0, std::memory_order_relaxed);
      slot_l14_io_ms[slot].store(0.0, std::memory_order_relaxed);
      slot_rows_read[slot].store(0ULL, std::memory_order_relaxed);
    }

    disable_engram_mt = env_flag_enabled("OMLX_M5_DISABLE_DSV41_ENGRAM_MT");
    if (!disable_engram_mt) {
      io_workers.reserve(kIoPoolThreads);
      for (std::size_t i = 0; i < kIoPoolThreads; ++i) {
        io_workers.emplace_back([this, i]() { io_worker_loop(i); });
      }
    }
    worker = std::thread([this]() { worker_loop(); });
  }

  ~Impl() {
    {
      std::scoped_lock lock(mu);
      stop = true;
    }
    cv.notify_all();
    done_cv.notify_all();
    if (worker.joinable()) {
      worker.join();
    }
    {
      std::scoped_lock lock(io_mu);
      io_stop = true;
    }
    io_cv.notify_all();
    for (auto &t : io_workers) {
      if (t.joinable()) {
        t.join();
      }
    }
  }

  void io_worker_loop(std::size_t worker_idx) {
    std::uint64_t seen_gen = 0;
    while (true) {
      const DeepSeekEngramTable *tbl = nullptr;
      const std::int64_t *row_ids = nullptr;
      std::uint8_t *dst = nullptr;
      std::size_t cnt = 0;
      std::size_t rb = 0;
      std::size_t ch = 1;
      bool sorted_coalesce = false;
      std::size_t active_w = 0;
      {
        std::unique_lock lock(io_mu);
        io_cv.wait(lock, [this, worker_idx, &seen_gen]() {
          return io_stop ||
                 (io_job_active && io_job_gen != seen_gen &&
                  worker_idx < current_io_job.active_workers);
        });
        if (io_stop) {
          return;
        }
        seen_gen = io_job_gen;
        tbl = current_io_job.tbl;
        row_ids = current_io_job.row_ids;
        dst = current_io_job.dst;
        cnt = current_io_job.count;
        rb = current_io_job.rb;
        ch = current_io_job.chunk_size;
        sorted_coalesce = current_io_job.sorted_coalesce;
        active_w = current_io_job.active_workers;
      }
      try {
        if (ch <= 1U) {
          while (true) {
            const std::size_t idx =
                current_io_job.next_idx.fetch_add(1U, std::memory_order_relaxed);
            if (idx >= cnt) {
              break;
            }
            tbl->read_single_row_packed(
                row_ids[idx],
                std::span<std::uint8_t>(dst + idx * rb, rb),
                true);
          }
        } else {
          while (true) {
            const std::size_t start =
                current_io_job.next_idx.fetch_add(ch, std::memory_order_relaxed);
            if (start >= cnt) {
              break;
            }
            const std::size_t len = std::min(ch, cnt - start);
            tbl->read_sorted_rows_packed_range(
                std::span<const std::int64_t>(row_ids + start, len),
                dst + start * rb,
                sorted_coalesce);
          }
        }
      } catch (...) {
        std::scoped_lock lock(io_mu);
        if (!io_job_error) {
          io_job_error = std::current_exception();
        }
      }
      const std::size_t done =
          current_io_job.done_workers.fetch_add(1U, std::memory_order_acq_rel) + 1U;
      if (done == active_w) {
        std::scoped_lock lock(io_mu);
        io_job_active = false;
        io_done_cv.notify_one();
      }
    }
  }

  void run_parallel_preads(const DeepSeekEngramTable *tbl,
                           const std::int64_t *row_ids,
                           std::uint8_t *dst,
                           std::size_t count,
                           std::size_t rb,
                           std::size_t max_threads,
                           bool sorted_coalesce) {
    if (count == 0U) {
      return;
    }
    const std::size_t sync_thresh = enable_overlap_opt ? 8U : 4U;
    if (disable_engram_mt || io_workers.empty() || count <= sync_thresh || max_threads <= 1U) {
      if (enable_overlap_opt) {
        tbl->read_sorted_rows_packed_range(
            std::span<const std::int64_t>(row_ids, count), dst, sorted_coalesce);
      } else {
        for (std::size_t r = 0; r < count; ++r) {
          tbl->read_single_row_packed(
              row_ids[r], std::span<std::uint8_t>(dst + r * rb, rb), true);
        }
      }
      return;
    }
    std::exception_ptr err;
    {
      std::unique_lock lock(io_mu);
      io_done_cv.wait(lock, [this]() { return !io_job_active; });
      current_io_job.tbl = tbl;
      current_io_job.row_ids = row_ids;
      current_io_job.dst = dst;
      current_io_job.count = count;
      current_io_job.rb = rb;
      if (enable_overlap_opt) {
        current_io_job.active_workers = std::min(io_workers.size(), max_threads);
        current_io_job.chunk_size = sorted_coalesce ? 64U : 4U;
        current_io_job.sorted_coalesce = sorted_coalesce;
      } else {
        current_io_job.active_workers = io_workers.size();
        current_io_job.chunk_size = 1U;
        current_io_job.sorted_coalesce = false;
      }
      current_io_job.next_idx.store(0U, std::memory_order_relaxed);
      current_io_job.done_workers.store(0U, std::memory_order_relaxed);
      io_job_error = nullptr;
      ++io_job_gen;
      io_job_active = true;
    }
    io_cv.notify_all();
    {
      std::unique_lock lock(io_mu);
      io_done_cv.wait(lock, [this]() { return !io_job_active; });
      err = io_job_error;
      io_job_error = nullptr;
    }
    if (err) {
      std::rethrow_exception(err);
    }
  }

  [[nodiscard]] std::uint64_t signal_value(std::uint64_t step_id,
                                           std::size_t layer_slot) const noexcept {
    return step_id * std::max<std::size_t>(1, tables.size()) + layer_slot + 1ULL;
  }

  void stage_step_sync(const PendingStep &job) {
    const std::size_t slot = static_cast<std::size_t>(job.step_id & (kRingSlots - 1ULL));
    if (tables.empty()) {
      slot_l1_io_ms[slot].store(0.0, std::memory_order_release);
      slot_l14_io_ms[slot].store(0.0, std::memory_order_release);
      slot_io_ms[slot].store(0.0, std::memory_order_release);
      slot_rows_read[slot].store(0ULL, std::memory_order_release);
      last_l1_io_ms.store(0.0, std::memory_order_release);
      last_l14_io_ms.store(0.0, std::memory_order_release);
      last_io_ms.store(0.0, std::memory_order_release);
      last_rows_read.store(0ULL, std::memory_order_release);
      {
        std::scoped_lock lock(mu);
        has_completed_step = true;
        completed_step_id = std::max(completed_step_id, job.step_id);
      }
      done_cv.notify_all();
      return;
    }
    const auto t_step0 = std::chrono::steady_clock::now();
    double l1_ms = 0.0;
    double l14_ms = 0.0;
    std::uint64_t total_rows = 0ULL;
    for (std::size_t li = 0; li < tables.size(); ++li) {
      const auto t_li0 = std::chrono::steady_clock::now();
      const auto &tbl = tables[li];
      const auto &ids = (li < job.row_ids.size()) ? job.row_ids[li]
                                                  : std::vector<std::int64_t>{};
      const std::size_t n_rows = std::min(ids.size(), max_rows_per_layer);
      total_rows += static_cast<std::uint64_t>(n_rows);
      const std::size_t rb = tbl->row_bytes();
      auto *dst = static_cast<std::uint8_t *>(staging[slot][li].contents);
      if (disable_engram_mt || n_rows <= 4U) {
        if (enable_overlap_opt) {
          tbl->read_sorted_rows_packed_range(
              std::span<const std::int64_t>(ids.data(), n_rows), dst, false);
        } else {
          for (std::size_t r = 0; r < n_rows; ++r) {
            tbl->read_single_row_packed(ids[r], std::span<std::uint8_t>(dst + r * rb, rb),
                                        true);
          }
        }
      } else if (n_rows <= 64U) {
        const std::size_t thr = enable_overlap_opt
                                    ? std::min<std::size_t>(kIoPoolThreads, (n_rows + 3U) / 4U)
                                    : std::min<std::size_t>(8U, n_rows);
        run_parallel_preads(tbl.get(), ids.data(), dst, n_rows, rb, thr, false);
      } else {
        sort_pairs.resize(n_rows);
        for (std::size_t r = 0; r < n_rows; ++r) {
          sort_pairs[r] = {ids[r], static_cast<std::uint32_t>(r)};
        }
        std::sort(sort_pairs.begin(), sort_pairs.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
        unique_ids.clear();
        unique_ids.reserve(n_rows);
        orig_to_unique.resize(n_rows);
        for (std::size_t i = 0; i < n_rows; ++i) {
          if (i == 0U || sort_pairs[i].first != sort_pairs[i - 1U].first) {
            unique_ids.push_back(sort_pairs[i].first);
          }
          orig_to_unique[sort_pairs[i].second] =
              static_cast<std::uint32_t>(unique_ids.size() - 1U);
        }
        const std::size_t u_count = unique_ids.size();
        unique_scratch.resize(u_count * rb);
        run_parallel_preads(tbl.get(), unique_ids.data(), unique_scratch.data(),
                            u_count, rb, kIoPoolThreads, enable_overlap_opt);
        for (std::size_t r = 0; r < n_rows; ++r) {
          const std::size_t uid = orig_to_unique[r];
          std::memcpy(dst + r * rb, unique_scratch.data() + uid * rb, rb);
        }
      }
      const auto t_li1 = std::chrono::steady_clock::now();
      const double li_ms =
          std::chrono::duration<double, std::milli>(t_li1 - t_li0).count();
      if (li == 0U) {
        l1_ms = li_ms;
        slot_l1_io_ms[slot].store(li_ms, std::memory_order_release);
        last_l1_io_ms.store(li_ms, std::memory_order_release);
      } else if (li == 1U) {
        l14_ms = li_ms;
      }
      if (li + 1U == tables.size()) {
        const double total_ms =
            std::chrono::duration<double, std::milli>(t_li1 - t_step0).count();
        slot_l1_io_ms[slot].store(l1_ms, std::memory_order_release);
        slot_l14_io_ms[slot].store(l14_ms, std::memory_order_release);
        slot_io_ms[slot].store(total_ms, std::memory_order_release);
        slot_rows_read[slot].store(total_rows, std::memory_order_release);
        last_l14_io_ms.store(l14_ms, std::memory_order_release);
        last_io_ms.store(total_ms, std::memory_order_release);
        last_rows_read.store(total_rows, std::memory_order_release);
      }
      if (!disable_shared_event) {
        shared_event.signaledValue = signal_value(job.step_id, li);
      }
    }
    {
      std::scoped_lock lock(mu);
      has_completed_step = true;
      completed_step_id = std::max(completed_step_id, job.step_id);
    }
    done_cv.notify_all();
  }

  void worker_loop() {
    while (true) {
      PendingStep job;
      {
        std::unique_lock lock(mu);
        cv.wait(lock, [this]() { return stop || !queue.empty(); });
        if (stop && queue.empty()) {
          return;
        }
        job = std::move(queue.front());
        queue.pop_front();
      }
      stage_step_sync(job);
    }
  }
};

DeepSeekEngramSharedEventBridge::DeepSeekEngramSharedEventBridge(
    const MetalContext &context, const std::filesystem::path &libraries_dir,
    std::vector<std::shared_ptr<const DeepSeekEngramTable>> layer_tables,
    std::size_t max_rows_per_layer, bool disable_shared_event,
    bool enable_overlap_opt)
    : impl_(std::make_unique<Impl>(context, libraries_dir,
                                   std::move(layer_tables), max_rows_per_layer,
                                   disable_shared_event, enable_overlap_opt)) {}

DeepSeekEngramSharedEventBridge::~DeepSeekEngramSharedEventBridge() = default;

void DeepSeekEngramSharedEventBridge::begin_step_async(
    std::uint64_t step_id, std::vector<std::vector<std::int64_t>> layer_row_ids) {
  std::vector<std::uint32_t> cnts(impl_->tables.size(), 0U);
  for (std::size_t i = 0; i < impl_->tables.size() && i < layer_row_ids.size(); ++i) {
    cnts[i] = static_cast<std::uint32_t>(
        std::min(layer_row_ids[i].size(), impl_->max_rows_per_layer));
  }
  {
    std::scoped_lock lock(impl_->mu);
    impl_->step_counts[step_id] = std::move(cnts);
    if (!impl_->disable_shared_event) {
      impl_->queue.push_back({step_id, std::move(layer_row_ids)});
    }
  }
  if (impl_->disable_shared_event) {
    impl_->stage_step_sync({step_id, std::move(layer_row_ids)});
  } else {
    impl_->cv.notify_one();
  }
}

void DeepSeekEngramSharedEventBridge::encode_wait_and_dequant_into_cb(
    void *mtl_command_buffer, std::uint64_t step_id, std::size_t layer_slot,
    const MetalBuffer &dst_bf16_buffer) {
  if (mtl_command_buffer == nullptr || layer_slot >= impl_->tables.size()) {
    throw std::invalid_argument("Invalid arguments for Engram SharedEvent wait");
  }
  std::uint32_t num_rows = 0;
  {
    std::scoped_lock lock(impl_->mu);
    const auto it = impl_->step_counts.find(step_id);
    if (it != impl_->step_counts.end() && layer_slot < it->second.size()) {
      num_rows = it->second[layer_slot];
    }
    if (layer_slot + 1U == impl_->tables.size() && it != impl_->step_counts.end()) {
      impl_->step_counts.erase(it);
    }
  }
  if (num_rows == 0U) {
    return;
  }

  id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_command_buffer;
  if (!impl_->disable_shared_event) {
    [cb encodeWaitForEvent:impl_->shared_event
                     value:impl_->signal_value(step_id, layer_slot)];
  }
  const auto &tbl = impl_->tables[layer_slot];
  const std::size_t slot = static_cast<std::size_t>(step_id & (Impl::kRingSlots - 1ULL));
  id<MTLBuffer> src_buf = impl_->staging[slot][layer_slot];
  id<MTLBuffer> dst_buf =
      (__bridge id<MTLBuffer>)dst_bf16_buffer.native_mtl_buffer();
  id<MTLComputePipelineState> pso =
      (tbl->format() == EngramRowFormat::fp8_e4m3_ue8m0_row_v1)
          ? impl_->pso_fp8_bf16
          : impl_->pso_q6_bf16;

  Dsv41EngramRowDequantParamsHost params{
      .num_rows = num_rows,
      .head_dim = tbl->head_dim(),
      .row_bytes = static_cast<std::uint32_t>(tbl->row_bytes()),
  };
  const NSUInteger total_elems =
      static_cast<NSUInteger>(num_rows) * tbl->head_dim();
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:pso];
  [enc setBuffer:src_buf offset:0 atIndex:0];
  [enc setBuffer:dst_buf offset:0 atIndex:1];
  [enc setBytes:&params length:sizeof(params) atIndex:2];
  [enc dispatchThreads:MTLSizeMake(total_elems, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  [enc endEncoding];
}

void DeepSeekEngramSharedEventBridge::wait_step_complete(std::uint64_t step_id) const {
  if (impl_->disable_shared_event) {
    return;
  }
  std::unique_lock lock(impl_->mu);
  impl_->done_cv.wait(lock, [this, step_id]() {
    return impl_->stop ||
           (impl_->has_completed_step && impl_->completed_step_id >= step_id);
  });
}

void DeepSeekEngramSharedEventBridge::discard_step(std::uint64_t step_id) {
  std::scoped_lock lock(impl_->mu);
  impl_->step_counts.erase(step_id);
}

bool DeepSeekEngramSharedEventBridge::overlap_opt_enabled() const noexcept {
  return impl_->enable_overlap_opt;
}

std::uint64_t DeepSeekEngramSharedEventBridge::metal_staging_uma_bytes() const noexcept {
  return impl_->total_staging_bytes;
}

double DeepSeekEngramSharedEventBridge::last_step_io_ms() const noexcept {
  return impl_->last_io_ms.load(std::memory_order_acquire);
}

double DeepSeekEngramSharedEventBridge::last_step_l1_io_ms() const noexcept {
  return impl_->last_l1_io_ms.load(std::memory_order_acquire);
}

double DeepSeekEngramSharedEventBridge::last_step_l14_io_ms() const noexcept {
  return impl_->last_l14_io_ms.load(std::memory_order_acquire);
}

std::uint64_t DeepSeekEngramSharedEventBridge::last_step_rows_read() const noexcept {
  return impl_->last_rows_read.load(std::memory_order_acquire);
}

double DeepSeekEngramSharedEventBridge::step_io_ms(std::uint64_t step_id) const noexcept {
  const std::size_t slot = static_cast<std::size_t>(step_id & (Impl::kRingSlots - 1ULL));
  return impl_->slot_io_ms[slot].load(std::memory_order_acquire);
}

double DeepSeekEngramSharedEventBridge::step_l1_io_ms(std::uint64_t step_id) const noexcept {
  const std::size_t slot = static_cast<std::size_t>(step_id & (Impl::kRingSlots - 1ULL));
  return impl_->slot_l1_io_ms[slot].load(std::memory_order_acquire);
}

double DeepSeekEngramSharedEventBridge::step_l14_io_ms(std::uint64_t step_id) const noexcept {
  const std::size_t slot = static_cast<std::size_t>(step_id & (Impl::kRingSlots - 1ULL));
  return impl_->slot_l14_io_ms[slot].load(std::memory_order_acquire);
}

std::uint64_t DeepSeekEngramSharedEventBridge::step_rows_read(std::uint64_t step_id) const noexcept {
  const std::size_t slot = static_cast<std::size_t>(step_id & (Impl::kRingSlots - 1ULL));
  return impl_->slot_rows_read[slot].load(std::memory_order_acquire);
}

} // namespace omlx::m5::dsv41
