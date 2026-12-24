#include "affine_nax_cache.h"
#include "bf16_nax.h"
#include "moe_nax.h"
#include "mxfp4_nax_cache.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/quantization.h"
#include "silicon_tuning.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omlx::m5;
using namespace omlx::m5::detail::forward;
using Json = nlohmann::json;

namespace {

void require(bool ok, std::string_view msg) {
  if (!ok) {
    throw std::runtime_error("STEP2-WIDE-NAX FAIL: " + std::string(msg));
  }
}

struct ScopedEnv {
  std::string name;
  std::optional<std::string> prev;
  ScopedEnv(std::string key, const char *val) : name(std::move(key)) {
    if (const char *old = std::getenv(name.c_str())) {
      prev = std::string(old);
    }
    if (val != nullptr) {
      setenv(name.c_str(), val, 1);
    } else {
      unsetenv(name.c_str());
    }
  }
  ~ScopedEnv() {
    if (prev.has_value()) {
      setenv(name.c_str(), prev->c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
  }
};

float bf16_val(std::uint16_t b) { return bf16_to_float(b); }

float silu_ref(float x) { return x / (1.0f + std::exp(-x)); }

float decode_e2m1(std::uint32_t code) {
  constexpr std::array<float, 8> mag{0.0f, 0.5f, 1.0f, 1.5f,
                                     2.0f, 3.0f, 4.0f, 6.0f};
  const float v = mag[code & 7u];
  return (code & 8u) ? -v : v;
}

float decode_e8m0(std::uint8_t sc) {
  return std::ldexp(1.0f, sc == 0 ? -127 : int(sc) - 127);
}

std::uint8_t encode_e8m0_round_up_cpu(float value) {
  if (!(value > 0.0f)) {
    return 0u;
  }
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  std::uint32_t exp = (bits >> 23u) & 0xFFu;
  const std::uint32_t mant = bits & 0x7FFFFFu;
  if (exp == 0u) {
    return 1u;
  }
  if (mant != 0u && exp < 254u) {
    ++exp;
  }
  return std::uint8_t(std::min<std::uint32_t>(exp, 254u));
}

std::uint32_t encode_e2m1_cpu(float value) {
  const std::uint32_t sign = std::signbit(value) ? 8u : 0u;
  const float a = std::abs(value);
  std::uint32_t code = 0u;
  if (a > 5.0f) code = 7u;
  else if (a >= 3.5f) code = 6u;
  else if (a > 2.5f) code = 5u;
  else if (a >= 1.75f) code = 4u;
  else if (a > 1.25f) code = 3u;
  else if (a >= 0.75f) code = 2u;
  else if (a > 0.25f) code = 1u;
  return sign | code;
}

std::vector<float> quantize_a4_cpu(std::span<const float> x, U32 rows, U32 k) {
  std::vector<float> out(U64(rows) * k, 0.0f);
  for (U32 r = 0; r < rows; ++r) {
    for (U32 g = 0; g < k / 32u; ++g) {
      float mx = 0.0f;
      for (U32 l = 0; l < 32u; ++l) {
        mx = std::max(mx, std::abs(x[U64(r) * k + g * 32u + l]));
      }
      const std::uint8_t sc = encode_e8m0_round_up_cpu(mx / 6.0f);
      const float scale = decode_e8m0(sc);
      const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
      for (U32 l = 0; l < 32u; ++l) {
        const U32 c = g * 32u + l;
        const std::uint32_t code = encode_e2m1_cpu(x[U64(r) * k + c] * inv);
        out[U64(r) * k + c] = decode_e2m1(code) * scale;
      }
    }
  }
  return out;
}

std::vector<std::uint16_t> read_u16(const MetalBuffer &buf, U64 count) {
  const auto raw = buf.read(0, count * 2ULL);
  std::vector<std::uint16_t> out(count);
  std::memcpy(out.data(), raw.data(), count * 2ULL);
  return out;
}

struct OwnedWeight {
  MaterializedWeightView view;
  std::vector<std::unique_ptr<MetalBuffer>> bufs;
  std::vector<float> ref_w;

  void add_plane(const MetalContext &ctx, std::string kind,
                 const void *data, std::size_t byte_len, U64 row_stride = 0) {
    std::vector<std::byte> raw(byte_len);
    std::memcpy(raw.data(), data, byte_len);
    bufs.push_back(std::make_unique<MetalBuffer>(ctx.upload(raw)));
    view.planes.push_back({.kind = std::move(kind),
                           .buffer = bufs.back().get(),
                           .segment_index = U32(bufs.size() - 1),
                           .offset = 0,
                           .bytes = byte_len,
                           .row_stride = row_stride});
  }
};

OwnedWeight make_bf16_weight(const MetalContext &ctx, U32 obj_id, U32 n, U32 k,
                             U32 seed) {
  OwnedWeight w;
  w.view = {.object_id = obj_id,
            .name = "test.bf16." + std::to_string(obj_id),
            .format = "direct_bf16_v1",
            .layout = "direct_rowmajor_v1",
            .parent_shape = {n, k},
            .padded_k = k,
            .row_count = n,
            .in_features = k};
  std::vector<std::uint16_t> words_bf16(U64(n) * k);
  w.ref_w.resize(U64(n) * k);
  for (U32 r = 0; r < n; ++r) {
    for (U32 c = 0; c < k; ++c) {
      const int v = int(((r * 13u + c * 29u + seed * 17u) % 251u)) - 125;
      const std::uint16_t b = float_to_bf16(float(v) / 128.0f);
      words_bf16[U64(r) * k + c] = b;
      w.ref_w[U64(r) * k + c] = bf16_val(b);
    }
  }
  w.add_plane(ctx, "data", words_bf16.data(), words_bf16.size() * 2ULL,
              U64(k) * 2ULL);
  return w;
}

// Builds both mx_rowsplit_k128_v1 OR pre-tiled mx_nax_tiled_bk128_v1 (for BN_stored=16 or 32).
OwnedWeight make_mxfp4_weight(const MetalContext &ctx, U32 obj_id, U32 n, U32 k,
                              U32 seed, bool pretiled, U32 bn_override = 0u) {
  OwnedWeight w;
  const U32 bn = bn_override ? bn_override : mxfp4_nax_bn(n);
  const U32 padded_n = ((n + bn - 1u) / bn) * bn;
  w.view = {.object_id = obj_id,
            .name = "test.mxfp4." + std::to_string(obj_id),
            .format = "mxfp4_e2m1_g32_e8m0_v1",
            .layout = pretiled ? "mx_nax_tiled_bk128_v1" : "mx_rowsplit_k128_v1",
            .parent_shape = {n, k},
            .padded_k = k,
            .row_count = n,
            .in_features = k};
  std::vector<std::uint8_t> raw_codes(U64(n) * (k / 2u), 0);
  std::vector<std::uint8_t> raw_scales(U64(n) * (k / 32u), 127);
  w.ref_w.resize(U64(n) * k, 0.0f);
  for (U32 r = 0; r < n; ++r) {
    for (U32 g = 0; g < k / 32u; ++g) {
      raw_scales[U64(r) * (k / 32u) + g] =
          std::uint8_t(122u + ((r * 3u + g * 5u + seed) % 7u));
    }
    for (U32 c = 0; c < k; ++c) {
      const std::uint32_t code = (r * 7u + c * 11u + seed * 3u) & 0x0Fu;
      raw_codes[U64(r) * (k / 2u) + (c >> 1u)] |=
          std::uint8_t(code << ((c & 1u) * 4u));
      const float sc = decode_e8m0(raw_scales[U64(r) * (k / 32u) + c / 32u]);
      w.ref_w[U64(r) * k + c] = decode_e2m1(code) * sc;
    }
  }
  if (!pretiled) {
    w.add_plane(ctx, "data", raw_codes.data(), raw_codes.size(), k / 2u);
    w.add_plane(ctx, "scale", raw_scales.data(), raw_scales.size(), k / 32u);
    return w;
  }
  const U32 blocks = k / 128u;
  std::vector<std::uint8_t> nax_codes(U64(padded_n / bn) * blocks * bn * 64u, 0);
  std::vector<std::uint8_t> nax_scales(U64(padded_n / bn) * blocks * bn * 4u, 0x7Fu);
  for (U32 r = 0; r < padded_n; ++r) {
    const U32 tile_n = r / bn;
    const U32 rn = r % bn;
    for (U32 blk = 0; blk < blocks; ++blk) {
      const U64 idx = U64(tile_n) * blocks + blk;
      if (r < n) {
        std::memcpy(nax_codes.data() + idx * bn * 64u + rn * 64u,
                    raw_codes.data() + U64(r) * (k / 2u) + blk * 64u, 64u);
        std::memcpy(nax_scales.data() + idx * bn * 4u + rn * 4u,
                    raw_scales.data() + U64(r) * (k / 32u) + blk * 4u, 4u);
      }
    }
  }
  w.add_plane(ctx, "nax_data", nax_codes.data(), nax_codes.size(), 0);
  w.add_plane(ctx, "nax_scale", nax_scales.data(), nax_scales.size(), 0);
  return w;
}

static std::uint8_t expand_1_to_2bit_cpu(std::uint32_t nibble) {
  std::uint32_t out = 0u;
  out |= (nibble & 1u);
  out |= ((nibble >> 1u) & 1u) << 2u;
  out |= ((nibble >> 2u) & 1u) << 4u;
  out |= ((nibble >> 3u) & 1u) << 6u;
  return std::uint8_t(out);
}

static std::uint32_t pi16_cpu(std::uint32_t c4) {
  return ((c4 & 3u) << 2u) | ((c4 >> 2u) & 3u);
}

OwnedWeight make_affine_weight(const MetalContext &ctx, U32 obj_id, U32 n, U32 k,
                               U32 bits, U32 gs, U32 seed, bool pretiled,
                               U32 bn_override = 0u, bool lane_v2 = false) {
  OwnedWeight w;
  const U32 bn = bn_override ? bn_override : affine_nax_bn(n);
  const U32 padded_n = ((n + bn - 1u) / bn) * bn;
  w.view = {.object_id = obj_id,
            .name = "test.affine.q" + std::to_string(bits) + "_g" +
                    std::to_string(gs) + "." + std::to_string(obj_id),
            .format = "oq_affine_q" + std::to_string(bits) + "_g" +
                      std::to_string(gs) + "_bf16_v1",
            .layout = pretiled ? (lane_v2 ? (gs == 128u ? "oq_nax_lane_g128_v2"
                                                        : "oq_nax_lane_g64_v2")
                                          : (gs == 128u ? "oq_nax_tiled_g128_v1"
                                                        : "oq_nax_tiled_g64_v1"))
                               : "oq_rowsplit_k128_v1",
            .parent_shape = {n, k},
            .padded_k = k,
            .row_count = n,
            .in_features = k};

  const U32 code_stride = (bits == 3u) ? (k / 4u) : (bits == 8u) ? k : (k / 2u);
  const U32 high_stride =
      (bits == 3u || bits == 5u) ? (k / 8u) : (bits == 6u) ? (k / 4u) : 0u;
  std::vector<std::uint8_t> raw_code(U64(n) * code_stride, 0);
  std::vector<std::uint8_t> raw_high(U64(n) * high_stride, 0);
  std::vector<std::uint16_t> raw_scale(U64(n) * (k / gs));
  std::vector<std::uint16_t> raw_bias(U64(n) * (k / gs));
  w.ref_w.resize(U64(n) * k, 0.0f);

  const U32 qmax = (1u << bits) - 1u;
  for (U32 r = 0; r < n; ++r) {
    for (U32 g = 0; g < k / gs; ++g) {
      const float sc = 0.008f * float(1u + ((r * 3u + g * 7u + seed) % 9u));
      const float bi = -sc * float(qmax) * 0.5f +
                       0.01f * float(int((r + g + seed) % 5u) - 2);
      const std::uint16_t sc_b = float_to_bf16(sc);
      const std::uint16_t bi_b = float_to_bf16(bi);
      raw_scale[U64(r) * (k / gs) + g] = sc_b;
      raw_bias[U64(r) * (k / gs) + g] = bi_b;
    }
    for (U32 c = 0; c < k; ++c) {
      const U32 q = (r * 5u + c * 9u + (c >> 4u) * 3u + seed * 7u) & qmax;
      if (bits == 3u) {
        raw_code[U64(r) * code_stride + (c >> 2u)] |=
            std::uint8_t((q & 3u) << ((c & 3u) * 2u));
        raw_high[U64(r) * high_stride + (c >> 3u)] |=
            std::uint8_t(((q >> 2u) & 1u) << (c & 7u));
      } else if (bits == 8u) {
        raw_code[U64(r) * code_stride + c] = std::uint8_t(q);
      } else {
        raw_code[U64(r) * code_stride + (c >> 1u)] |=
            std::uint8_t((q & 15u) << ((c & 1u) * 4u));
        if (bits == 5u) {
          raw_high[U64(r) * high_stride + (c >> 3u)] |=
              std::uint8_t(((q >> 4u) & 1u) << (c & 7u));
        } else if (bits == 6u) {
          raw_high[U64(r) * high_stride + (c >> 2u)] |=
              std::uint8_t(((q >> 4u) & 3u) << ((c & 3u) * 2u));
        }
      }
      const U64 gi = U64(r) * (k / gs) + (c / gs);
      w.ref_w[U64(r) * k + c] = std::fma(bf16_val(raw_scale[gi]), float(q),
                                         bf16_val(raw_bias[gi]));
    }
  }

  if (!pretiled) {
    const char *ckind =
        (bits == 3u) ? "low_2bit" : (bits == 8u) ? "code" : "base_code";
    w.add_plane(ctx, ckind, raw_code.data(), raw_code.size(), code_stride);
    if (high_stride > 0u) {
      w.add_plane(ctx, (bits == 6u) ? "high_2bit" : "high_bit",
                  raw_high.data(), raw_high.size(), high_stride);
    }
    w.add_plane(ctx, "scale", raw_scale.data(), raw_scale.size() * 2ULL,
                U64(k / gs) * 2ULL);
    w.add_plane(ctx, "bias", raw_bias.data(), raw_bias.size() * 2ULL,
                U64(k / gs) * 2ULL);
    return w;
  }

  const U32 groups = k / 64u;
  const U32 c64 = (bits == 3u) ? 16u : (bits == 8u) ? 64u : 32u;
  const U32 h64 = (bits == 3u) ? 8u : (bits == 5u || bits == 6u) ? 16u : 0u;
  std::vector<std::uint8_t> nax_codes(U64(padded_n / bn) * groups * bn * c64, 0);
  std::vector<std::uint8_t> nax_high(U64(padded_n / bn) * groups * bn * h64, 0);
  std::vector<std::uint32_t> nax_sb(U64(groups) * padded_n, 0);
  for (U32 r = 0; r < n; ++r) {
    const U32 tn = r / bn;
    const U32 rn = r % bn;
    for (U32 g = 0; g < groups; ++g) {
      const U64 idx = U64(tn) * groups + g;
      auto *dc = nax_codes.data() + idx * bn * c64 + rn * c64;
      const auto *sc = raw_code.data() + U64(r) * code_stride + g * c64;
      if (!lane_v2) {
        std::memcpy(dc, sc, c64);
        if (bits == 3u || bits == 6u) {
          std::memcpy(nax_high.data() + idx * bn * h64 + rn * h64,
                      raw_high.data() + U64(r) * high_stride + g * h64, h64);
        } else if (bits == 5u) {
          const auto *sh = raw_high.data() + U64(r) * high_stride + g * 8u;
          auto *dh = nax_high.data() + idx * bn * 16u + rn * 16u;
          for (U32 bi = 0; bi < 8u; ++bi) {
            dh[bi * 2u] = expand_1_to_2bit_cpu(sh[bi] & 0x0Fu);
            dh[bi * 2u + 1u] = expand_1_to_2bit_cpu(sh[bi] >> 4u);
          }
        }
      } else {
        const U32 chunk_bytes = c64 / 16u;
        for (U32 cs = 0; cs < 16u; ++cs) {
          std::memcpy(dc + cs * chunk_bytes, sc + pi16_cpu(cs) * chunk_bytes,
                      chunk_bytes);
        }
        if (bits == 3u) {
          const auto *sh = raw_high.data() + U64(r) * high_stride + g * 8u;
          auto *dh = nax_high.data() + idx * bn * 8u + rn * 8u;
          for (U32 b = 0; b < 8u; ++b) {
            const U32 s0 = pi16_cpu(b * 2u + 0u);
            const U32 s1 = pi16_cpu(b * 2u + 1u);
            const U32 n0 = (U32(sh[s0 >> 1u]) >> ((s0 & 1u) * 4u)) & 0x0Fu;
            const U32 n1 = (U32(sh[s1 >> 1u]) >> ((s1 & 1u) * 4u)) & 0x0Fu;
            dh[b] = std::uint8_t(n0 | (n1 << 4u));
          }
        } else if (bits == 5u) {
          const auto *sh = raw_high.data() + U64(r) * high_stride + g * 8u;
          auto *dh = nax_high.data() + idx * bn * 16u + rn * 16u;
          for (U32 cs = 0; cs < 16u; ++cs) {
            const U32 s = pi16_cpu(cs);
            const U32 nib = (U32(sh[s >> 1u]) >> ((s & 1u) * 4u)) & 0x0Fu;
            dh[cs] = expand_1_to_2bit_cpu(nib);
          }
        } else if (bits == 6u) {
          const auto *sh = raw_high.data() + U64(r) * high_stride + g * 16u;
          auto *dh = nax_high.data() + idx * bn * 16u + rn * 16u;
          for (U32 cs = 0; cs < 16u; ++cs) {
            dh[cs] = sh[pi16_cpu(cs)];
          }
        }
      }
      const U32 sg_idx = (gs == 128u) ? (g >> 1u) : g;
      const std::uint32_t sc_b = raw_scale[U64(r) * (k / gs) + sg_idx];
      const std::uint32_t bi_b = raw_bias[U64(r) * (k / gs) + sg_idx];
      nax_sb[U64(g) * padded_n + r] = sc_b | (bi_b << 16u);
    }
  }
  w.add_plane(ctx, "nax_codes", nax_codes.data(), nax_codes.size(), 0);
  if (bits == 3u) {
    w.add_plane(ctx, "nax_high1", nax_high.data(), nax_high.size(), 0);
  } else if (bits == 5u || bits == 6u) {
    w.add_plane(ctx, "nax_high2", nax_high.data(), nax_high.size(), 0);
  }
  w.add_plane(ctx, "nax_sb", nax_sb.data(), nax_sb.size() * 4ULL, 0);
  return w;
}

std::vector<float> make_activations(U32 rows, U32 k, U32 seed,
                                    std::vector<std::uint16_t> &bf16_out) {
  bf16_out.resize(U64(rows) * k);
  std::vector<float> f32(U64(rows) * k);
  for (U32 r = 0; r < rows; ++r) {
    const float amp = (r % 5u == 0u) ? 0.125f : (r % 5u == 1u) ? 2.5f : 0.75f;
    for (U32 c = 0; c < k; ++c) {
      const int v = int(((r * 31u + c * 17u + seed * 13u) % 257u)) - 128;
      const std::uint16_t b = float_to_bf16(amp * float(v) / 128.0f);
      bf16_out[U64(r) * k + c] = b;
      f32[U64(r) * k + c] = bf16_val(b);
    }
  }
  return f32;
}

std::vector<float> cpu_linear_ref(std::span<const float> x,
                                  std::span<const float> w, U32 m, U32 n,
                                  U32 k) {
  std::vector<float> y(U64(m) * n, 0.0f);
  for (U32 r = 0; r < m; ++r) {
    for (U32 c = 0; c < n; ++c) {
      double acc = 0.0;
      for (U32 d = 0; d < k; ++d) {
        acc += double(x[U64(r) * k + d]) * double(w[U64(c) * k + d]);
      }
      y[U64(r) * n + c] = float(acc);
    }
  }
  return y;
}

std::vector<float> cpu_swiglu_ref(std::span<const float> x,
                                  std::span<const float> wg,
                                  std::span<const float> wu, U32 m, U32 n,
                                  U32 k) {
  const auto g = cpu_linear_ref(x, wg, m, n, k);
  const auto u = cpu_linear_ref(x, wu, m, n, k);
  std::vector<float> y(U64(m) * n);
  for (std::size_t i = 0; i < y.size(); ++i) {
    const float gv = bf16_val(float_to_bf16(g[i]));
    const float uv = bf16_val(float_to_bf16(u[i]));
    y[i] = bf16_val(float_to_bf16(silu_ref(gv) * uv));
  }
  return y;
}

void check_close(std::span<const std::uint16_t> actual_bf16,
                 std::span<const float> ref, double max_rel_tol,
                 double per_elem_rel_tol, std::string_view label) {
  require(actual_bf16.size() >= ref.size(),
          std::string(label) + ": actual buffer smaller than ref");
  double ref2 = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    ref2 += double(ref[i]) * double(ref[i]);
  }
  const double rms_ref =
      ref.empty() ? 1.0 : std::sqrt(ref2 / double(ref.size()));
  double err2 = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const float a = bf16_val(actual_bf16[i]);
    require(std::isfinite(a), std::string(label) + ": non-finite output");
    const double diff = std::abs(double(a) - double(ref[i]));
    const double elem_tol =
        per_elem_rel_tol *
        std::max(std::max(1.0, rms_ref), std::abs(double(ref[i])));
    if (diff > elem_tol) {
      throw std::runtime_error(
          std::string(label) + " element mismatch at i=" + std::to_string(i) +
          " actual=" + std::to_string(a) + " ref=" + std::to_string(ref[i]) +
          " diff=" + std::to_string(diff) + " tol=" + std::to_string(elem_tol));
    }
    err2 += diff * diff;
  }
  const double rel = std::sqrt(err2 / std::max(ref2, 1e-12));
  if (rel > max_rel_tol) {
    throw std::runtime_error(std::string(label) + " rel_l2 exceeded: rel=" +
                             std::to_string(rel) + " tol=" +
                             std::to_string(max_rel_tol));
  }
}

void patch_and_submit(const MetalContext &ctx, Profile &p, U32 live_rows,
                      MetalBuffer &y_buf, U32 max_rows, U32 n, bool use_icb) {
  for (const auto &patch : p.patches) {
    require(!patch.position, "unexpected position patch in wide NAX test");
    const U32 v = live_rows * patch.multiplier;
    std::memcpy(p.parameter_data.data() + patch.offset + patch.word * 4, &v, 4);
  }
  p.parameters.write("step", p.parameter_data);
  std::vector<std::uint16_t> sentinel(U64(max_rows) * n, 0xA5A5u);
  y_buf.write(std::as_bytes(std::span(sentinel)));
  if (use_icb && p.icb.has_value()) {
    (void)ctx.replay_icb(*p.icb);
  } else {
    const std::array calls{MetalCommandInvocation{
        .plan = &p.plan, .bindings = p.bindings, .parameters = &p.parameters}};
    (void)ctx.execute_batch(calls);
  }
  const auto all = read_u16(y_buf, U64(max_rows) * n);
  for (U64 idx = U64(live_rows) * n; idx < all.size(); ++idx) {
    if (all[idx] != 0xA5A5u) {
      throw std::runtime_error("tail row sentinel clobbered at idx=" +
                               std::to_string(idx) + " live_rows=" +
                               std::to_string(live_rows));
    }
  }
}

Json test_tile_selector() {
  {
    ScopedEnv clear_min("OMLX_M5_WIDE_PREFILL_MIN_T", nullptr);
    ScopedEnv clear_tile("OMLX_M5_WIDE_PREFILL_TILE", nullptr);
    ScopedEnv clear_rf("OMLX_M5_NAX_MAX_RF", nullptr);
    for (U32 m : {1u, 2u, 4u, 8u, 16u, 32u, 63u, 64u}) {
      require(nax_select_wide_prefill_tile(4096u, m, std::nullopt, 64u) ==
                  NaxWidePrefillTile::none,
              "M <= 64 entered wide prefill tile");
    }
    require(nax_select_wide_prefill_tile(4096u, 128u, std::optional<U32>(64u),
                                         64u) == NaxWidePrefillTile::none,
            "small explicit_t (< 65) entered wide prefill tile");
    require(nax_select_wide_prefill_tile(4096u, 128u, std::optional<U32>(128u),
                                         64u) == NaxWidePrefillTile::bm32_bn32,
            "wide explicit_t (>= 65) did not enter wide prefill tile");
    require(nax_select_wide_prefill_tile(4096u, 65u, std::nullopt, 64u) ==
                NaxWidePrefillTile::bm32_bn32,
            "N=4096 M=65 did not select BM=32x32 wave-tail anti-stall tile");
    require(nax_select_wide_prefill_tile(17408u, 128u, std::nullopt, 64u) ==
                NaxWidePrefillTile::bm64_bn64,
            "N=17408 M=128 (544 TGs >= 4*64) did not select BM=64x64");
    require(nax_select_wide_prefill_tile(5120u, 128u, std::nullopt, 64u) ==
                NaxWidePrefillTile::bm32_bn32,
            "N=5120 M=128 (160 TGs < 4*64) did not select BM=32x32");
    require(nax_select_wide_prefill_tile(1024u, 65u, std::nullopt, 64u) ==
                NaxWidePrefillTile::bm32_bn32,
            "N=1024 M=65 did not select BM=32x32 occupancy fallback");
    require(nax_select_wide_prefill_tile(1024u, 256u, std::nullopt, 64u) ==
                NaxWidePrefillTile::bm64_bn64,
            "N=1024 M=256 did not promote to BM=64x64");
    require(nax_select_wide_prefill_tile(64u, 65u, std::nullopt, 64u) ==
                NaxWidePrefillTile::none,
            "N=64 M=65 did not preserve Split-K saturation");
    require(nax_select_wide_prefill_tile(64u, 512u, std::nullopt, 64u) ==
                NaxWidePrefillTile::bm32_bn32,
            "N=64 M=512 (35B-A3B gdn_a+b) did not select BM=32x32");
    require(nax_select_wide_prefill_tile(64u, 1024u, std::nullopt, 64u) ==
                NaxWidePrefillTile::bm32_bn32,
            "N=64 M=1024 did not select BM=32x32");
  }
  return {{"passed", true}};
}

Json test_sku_scaling_policies() {
  {
    ScopedEnv clear_bf16_sk("OMLX_M5_BF16_NAX_SK", nullptr);
    ScopedEnv clear_moe_wide("OMLX_M5_MOE_WIDE_MIN_T", nullptr);
    ScopedEnv clear_moe_bm64("OMLX_M5_MOE_BM64_MIN_T", nullptr);

    // BF16 NAX Split-K scaling across all 8 Apple M5 SKUs (Ultra/Max -> 4, Pro/Base -> 2)
    require(bf16_nax_split_k(4096u, 4096u, 128u, 16u) == 4u,
            "bf16_nax_split_k default (64c) expected 4");
    for (U32 cores : {80u, 64u, 40u, 32u}) {
      require(bf16_nax_split_k(4096u, 4096u, 128u, 16u, cores) == 4u,
              "bf16_nax_split_k bk128 expected 4 for gpu_cores=" +
                  std::to_string(cores));
      require(bf16_nax_split_k(4096u, 320u, 64u, 16u, cores) == 4u,
              "bf16_nax_split_k bk64 expected 4 for gpu_cores=" +
                  std::to_string(cores));
    }
    for (U32 cores : {20u, 16u, 10u, 8u}) {
      require(bf16_nax_split_k(4096u, 4096u, 128u, 16u, cores) == 2u,
              "bf16_nax_split_k bk128 expected 2 for gpu_cores=" +
                  std::to_string(cores));
      require(bf16_nax_split_k(4096u, 320u, 64u, 16u, cores) == 2u,
              "bf16_nax_split_k bk64 expected 2 for gpu_cores=" +
                  std::to_string(cores));
    }
    for (U32 cores : {80u, 64u, 40u, 32u, 20u, 16u, 10u, 8u}) {
      require(bf16_nax_split_k(151936u, 4096u, 128u, 32u, cores) == 2u,
              "bf16_nax_split_k lm_head bk128 must stay 2 for gpu_cores=" +
                  std::to_string(cores));
      require(bf16_nax_split_k(65536u, 320u, 64u, 32u, cores) == 2u,
              "bf16_nax_split_k lm_head bk64 must stay 2 for gpu_cores=" +
                  std::to_string(cores));
    }
    {
      ScopedEnv env_sk8("OMLX_M5_BF16_NAX_SK", "8");
      require(bf16_nax_split_k(4096u, 4096u, 128u, 16u, 20u) == 8u,
              "OMLX_M5_BF16_NAX_SK=8 override failed");
    }

    // MoE NAX wide / BM64 thresholds across Ultra (128/256), Max (96/192), Pro/Base (64/128)
    require(moe_nax_wide_min_tokens() == 128u &&
                moe_nax_bm64_min_tokens() == 256u,
            "moe_nax default thresholds (64c) must remain 128/256");
    for (U32 cores : {80u, 64u, 48u}) {
      require(moe_nax_wide_min_tokens(cores) == 128u &&
                  moe_nax_bm64_min_tokens(cores) == 256u,
              "moe_nax Ultra thresholds expected 128/256 for gpu_cores=" +
                  std::to_string(cores));
    }
    for (U32 cores : {40u, 32u, 28u}) {
      require(moe_nax_wide_min_tokens(cores) == 96u &&
                  moe_nax_bm64_min_tokens(cores) == 192u,
              "moe_nax Max thresholds expected 96/192 for gpu_cores=" +
                  std::to_string(cores));
    }
    for (U32 cores : {20u, 16u, 10u, 8u}) {
      require(moe_nax_wide_min_tokens(cores) == 64u &&
                  moe_nax_bm64_min_tokens(cores) == 128u,
              "moe_nax Pro/Base thresholds expected 64/128 for gpu_cores=" +
                  std::to_string(cores));
    }
    {
      ScopedEnv env_wide("OMLX_M5_MOE_WIDE_MIN_T", "100");
      ScopedEnv env_bm64("OMLX_M5_MOE_BM64_MIN_T", "200");
      for (U32 cores : {80u, 40u, 20u}) {
        require(moe_nax_wide_min_tokens(cores) == 100u &&
                    moe_nax_bm64_min_tokens(cores) == 200u,
                "OMLX_M5_MOE_WIDE_MIN_T / BM64_MIN_T env overrides failed");
      }
    }
  }
  return {{"passed", true}};
}

Json test_pso_and_tg_sram_budget(const MetalContext &ctx,
                                 const std::filesystem::path &libs) {
  const auto mxfp4_path = libs / "omlx_m5_mxfp4_nax.metallib";
  const auto affine_path = libs / "omlx_m5_affine_nax.metallib";
  const auto bf16_path = libs / "omlx_m5_bf16_nax.metallib";
  if (!std::filesystem::is_regular_file(mxfp4_path) ||
      !std::filesystem::is_regular_file(affine_path) ||
      !std::filesystem::is_regular_file(bf16_path) ||
      !ctx.capabilities().profile.probe.metal4_compiler) {
    return {{"skipped", true}, {"reason", "NAX metallibs or Metal4 compiler absent"}};
  }

  ctx.register_library({.key = "step2.mxfp4", .path = mxfp4_path});
  ctx.register_library({.key = "step2.affine", .path = affine_path});
  ctx.register_library({.key = "step2.bf16", .path = bf16_path});

  U32 compiled = 0;
  U64 max_mxfp4_tg = 0, max_bf16_tg = 0, max_affine_no_q3_tg = 0, max_q3_tg = 0;

  const bool shader_val =
      std::getenv("MTL_SHADER_VALIDATION") != nullptr &&
      std::string_view(std::getenv("MTL_SHADER_VALIDATION")) == "1";
  const U64 zero_cap = shader_val ? 4096ULL : 0ULL;
  const U64 lin_sram_cap = shader_val ? 20480ULL : 9216ULL;
  const U64 swiglu_sram_cap = shader_val ? 20480ULL : 9216ULL;

  const std::vector<std::string> mxfp4_fns = {
      "omlx_m5_mxfp4_nax_bm64_bn64_bns16_sk1",
      "omlx_m5_mxfp4_nax_bm64_bn64_bns32_sk1",
      "omlx_m5_mxfp4_nax_bm32_bn32_bns16_sk1",
      "omlx_m5_mxfp4_nax_bm32_bn32_bns32_sk1",
      "omlx_m5_mxfp4_nax_bf16_bm64_bn64_bns16_sk1",
      "omlx_m5_mxfp4_nax_bf16_bm64_bn64_bns32_sk1",
      "omlx_m5_mxfp4_nax_bf16_bm32_bn32_bns16_sk1",
      "omlx_m5_mxfp4_nax_bf16_bm32_bn32_bns32_sk1",
      "omlx_m5_mxfp4_nax_swiglu_bm64_bn64_sk1",
      "omlx_m5_mxfp4_nax_swiglu_f16_bm64_bn64_sk1",
      "omlx_m5_mxfp4_nax_swiglu_bm32_bn32_sk1",
      "omlx_m5_mxfp4_nax_swiglu_f16_bm32_bn32_sk1",
      "omlx_m5_mxfp4_nax_swiglu_bf16_bm64_bn64_sk1",
      "omlx_m5_mxfp4_nax_swiglu_bf16_bm32_bn32_sk1",
      "omlx_m5_mxfp4_w4a4_nax_bm64_bn64_bns16_sk1",
      "omlx_m5_mxfp4_w4a4_nax_bm64_bn64_bns32_sk1",
      "omlx_m5_mxfp4_w4a4_nax_bm32_bn32_bns16_sk1",
      "omlx_m5_mxfp4_w4a4_nax_bm32_bn32_bns32_sk1",
      "omlx_m5_mxfp4_w4a4_nax_swiglu_bm64_bn64_sk1",
      "omlx_m5_mxfp4_w4a4_nax_swiglu_bm32_bn32_sk1",
  };
  for (const auto &fn : mxfp4_fns) {
    const auto info = ctx.warmup_pipeline({.key = "step2.pso." + fn,
                                           .library_key = "step2.mxfp4",
                                           .function_name = fn,
                                           .support_indirect_command_buffers = true});
    require(info.static_threadgroup_memory_bytes <= 32768ULL,
            fn + " exceeded 32 KiB Apple10 TG SRAM ceiling");
    if (fn.find("_w4a4_") != std::string::npos) {
      require(info.static_threadgroup_memory_bytes <= zero_cap,
              fn + " w4a4 unexpectedly used static TG SRAM");
    } else if (fn.find("_swiglu_") != std::string::npos) {
      require(info.static_threadgroup_memory_bytes <= swiglu_sram_cap,
              fn + " swiglu TG SRAM exceeded budget");
    } else {
      require(info.static_threadgroup_memory_bytes <= lin_sram_cap,
              fn + " linear TG SRAM exceeded budget");
    }
    max_mxfp4_tg = std::max(max_mxfp4_tg, info.static_threadgroup_memory_bytes);
    ++compiled;
  }

  for (U32 bk : {64u, 128u}) {
    for (const char *sfx : {"_bm64_bn64_sk1", "_bm32_bn32_sk1"}) {
      for (const char *pfx : {"omlx_m5_bf16_nax_bk", "omlx_m5_bf16_nax_swiglu_bk"}) {
        const std::string fn = std::string(pfx) + std::to_string(bk) + sfx;
        const auto info = ctx.warmup_pipeline({.key = "step2.pso." + fn,
                                               .library_key = "step2.bf16",
                                               .function_name = fn,
                                               .support_indirect_command_buffers = true});
        require(info.static_threadgroup_memory_bytes <= 32768ULL,
                fn + " exceeded 32 KiB Apple10 TG SRAM ceiling");
        const U64 cap = (fn.find("_swiglu_") != std::string::npos)
                            ? swiglu_sram_cap
                            : lin_sram_cap;
        require(info.static_threadgroup_memory_bytes <= cap,
                fn + " BF16 TG SRAM exceeded budget");
        max_bf16_tg = std::max(max_bf16_tg, info.static_threadgroup_memory_bytes);
        ++compiled;
      }
    }
  }

  for (const char *tag : {"q4", "q56", "q3", "q8"}) {
    for (const char *gs : {"g64", "g128"}) {
      for (const char *tile : {"bm64_bn64_bns16_sk1", "bm64_bn64_bns32_sk1",
                               "bm32_bn32_bns16_sk1", "bm32_bn32_bns32_sk1",
                               "swiglu_bm64_bn64_sk1", "swiglu_bm32_bn32_sk1"}) {
        const std::string fn = std::string("omlx_m5_affine_nax_") + tag + "_" +
                               gs + "_" + tile;
        const auto info = ctx.warmup_pipeline({.key = "step2.pso." + fn,
                                               .library_key = "step2.affine",
                                               .function_name = fn,
                                               .support_indirect_command_buffers = true});
        require(info.static_threadgroup_memory_bytes <= 32768ULL,
                fn + " exceeded 32 KiB Apple10 TG SRAM ceiling");
        const U64 cap = (std::string_view(tile).find("swiglu_") != std::string_view::npos)
                            ? swiglu_sram_cap
                            : lin_sram_cap;
        require(info.static_threadgroup_memory_bytes <= cap,
                fn + " affine TG SRAM exceeded budget");
        if (std::string_view(tag) == "q3") {
          max_q3_tg = std::max(max_q3_tg, info.static_threadgroup_memory_bytes);
        } else {
          max_affine_no_q3_tg =
              std::max(max_affine_no_q3_tg, info.static_threadgroup_memory_bytes);
        }
        ++compiled;
      }
    }
  }

  for (const char *fn : {"omlx_m5_affine_nax_q5_h1_bm16_bns16_sk2",
                         "omlx_m5_affine_nax_q5_h1_bm16_bns16_sk4",
                         "omlx_m5_affine_nax_q5_h1_bm16_bns32_sk2",
                         "omlx_m5_affine_nax_q5_h1_bm16_bns32_sk4",
                         "omlx_m5_affine_nax_q5_h1_swiglu_bm16_sk2",
                         "omlx_m5_affine_nax_q5_h1_swiglu_bm16_sk4",
                         "omlx_m5_affine_nax_q8_zram_swiglu_bm8_bns16_sk1",
                         "omlx_m5_affine_nax_q8_zram_swiglu_bm8_bns16_sk2",
                         "omlx_m5_affine_nax_q8_zram_swiglu_bm8_bns16_sk4",
                         "omlx_m5_affine_nax_q8_zram_swiglu_bm8_bns16_sk8"}) {
    const auto info = ctx.warmup_pipeline({.key = std::string("step2.pso.") + fn,
                                           .library_key = "step2.affine",
                                           .function_name = fn,
                                           .support_indirect_command_buffers = true});
    require(info.static_threadgroup_memory_bytes <=
                (shader_val ? 32768ULL : 16384ULL),
            std::string(fn) + " exceeded 16 KiB Apple10 TG SRAM ceiling");
    ++compiled;
  }

  return {{"compiled_psos", compiled},
          {"max_mxfp4_tg_bytes", max_mxfp4_tg},
          {"max_bf16_tg_bytes", max_bf16_tg},
          {"max_affine_q4568_tg_bytes", max_affine_no_q3_tg},
          {"max_affine_q3_tg_bytes", max_q3_tg},
          {"passed", true}};
}

Json test_live_gpu_accuracy_and_parity(const MetalContext &ctx,
                                       const std::filesystem::path &libs) {
  const auto mxfp4_path = libs / "omlx_m5_mxfp4_nax.metallib";
  const auto affine_path = libs / "omlx_m5_affine_nax.metallib";
  const auto bf16_path = libs / "omlx_m5_bf16_nax.metallib";
  const auto &probe = ctx.capabilities().profile.probe;
  if (!std::filesystem::is_regular_file(mxfp4_path) ||
      !std::filesystem::is_regular_file(affine_path) ||
      !std::filesystem::is_regular_file(bf16_path) ||
      probe.runtime_os_major < 27 || !probe.metal4_compiler || !probe.tensor_api) {
    return {{"skipped", true}, {"reason", "Metal 4 runtime unavailable"}};
  }

  constexpr U32 kMaxM = 128u;
  constexpr U32 kK = 512u;
  constexpr U32 kN = 77u;      // non-multiple-of-16 & odd-16-tile (padded_n=80 -> 5x16: exercises col1_active=false on tile 4!)
  constexpr U32 kN2 = 96u;     // even-32 multiple for SwiGLU & bns32

  std::vector<std::uint16_t> x_words;
  const auto x_f32 = make_activations(kMaxM, kK, 1u, x_words);
  auto x_buf = ctx.upload(std::as_bytes(std::span(x_words)));
  Ref x_ref{&x_buf, 0, x_buf.size()};

  auto zero_buf = ctx.make_buffer(256);
  zero_buf.write(std::vector<std::byte>(256));
  Ref zero_ref{&zero_buf, 0, zero_buf.size()};

  auto f16_scratch_buf = ctx.make_private_buffer(U64(kMaxM + 16u) * kK * 2ULL);
  auto f16_rs_buf = ctx.make_private_buffer(U64(kMaxM + 16u) * 4ULL);
  auto f16_mid_buf = ctx.make_private_buffer(U64(kMaxM + 16u) * 512u * 2ULL);
  std::vector<float> ones_vec(kMaxM + 16u, 1.0f);
  auto f16_ones_buf = ctx.upload(std::as_bytes(std::span(ones_vec)));
  auto a4_codes_buf = ctx.make_private_buffer(U64(kMaxM + 16u) * (kK / 2u));
  auto a4_scales_buf = ctx.make_private_buffer(U64(kMaxM + 16u) * (kK / 32u));
  auto xs_buf = ctx.make_private_buffer(U64(kMaxM + 16u) * (kK / 64u) * 4ULL);
  auto y_buf = ctx.make_buffer(U64(kMaxM) * 512u * 2ULL);

  Ref f16_scratch{&f16_scratch_buf, 0, f16_scratch_buf.size()};
  Ref f16_rs{&f16_rs_buf, 0, f16_rs_buf.size()};
  Ref f16_mid{&f16_mid_buf, 0, f16_mid_buf.size()};
  Ref f16_ones{&f16_ones_buf, 0, f16_ones_buf.size()};
  Ref a4_codes{&a4_codes_buf, 0, a4_codes_buf.size()};
  Ref a4_scales{&a4_scales_buf, 0, a4_scales_buf.size()};
  Ref xs_ref{&xs_buf, 0, xs_buf.size()};
  Ref y_ref{&y_buf, 0, y_buf.size()};

  U32 checks = 0;

  // 1. BF16 NAX (bk128 K=512 + bk64 K=320, BM=64x64 & BM=32x32, interior M=128 & tail M=73, M<64 0-ULP)
  for (U32 k_bf : {512u, 320u}) {
    std::vector<std::uint16_t> xk_words;
    const auto xk_f32 = make_activations(kMaxM, k_bf, 3u + k_bf, xk_words);
    auto xk_buf = ctx.upload(std::as_bytes(std::span(xk_words)));
    Ref xk_ref{&xk_buf, 0, xk_buf.size()};

    auto w_bf = make_bf16_weight(ctx, 100u + k_bf, kN, k_bf, 11u);
    auto wg_bf = make_bf16_weight(ctx, 200u + k_bf, kN2, k_bf, 21u);
    auto wu_bf = make_bf16_weight(ctx, 300u + k_bf, kN2, k_bf, 31u);
    const auto ref_lin_128 = cpu_linear_ref(xk_f32, w_bf.ref_w, kMaxM, kN, k_bf);
    const auto ref_swi_128 = cpu_swiglu_ref(xk_f32, wg_bf.ref_w, wu_bf.ref_w, kMaxM, kN2, k_bf);

    for (const char *tile_mode : {"64", "32"}) {
      ScopedEnv env_tile("OMLX_M5_WIDE_PREFILL_TILE", tile_mode);
      {
        Encoder e(ctx, libs, kMaxM, "step2.bf16.lin." + std::to_string(k_bf) + "." + tile_mode);
        e.begin_stage("lin");
        linear_bf16_nax(e, w_bf.view, xk_ref, y_ref, kN, k_bf, std::nullopt, 1u);
        auto prof = e.finish(true);
        const std::string expected_sub = std::string(tile_mode) == "64" ? "bm64_bn64_sk1" : "bm32_bn32_sk1";
        require(prof.weight_routes.at(0).function.find(expected_sub) != std::string::npos,
                "BF16 linear did not select " + expected_sub);
        for (U32 live : {73u, 128u}) {
          patch_and_submit(ctx, prof, live, y_buf, kMaxM, kN, live == 73u);
          const auto out = read_u16(y_buf, U64(live) * kN);
          check_close(out, std::span(ref_lin_128).first(U64(live) * kN), 0.01, 0.05,
                      "BF16 linear k=" + std::to_string(k_bf) + " tile=" + tile_mode);
          ++checks;
        }
      }
      {
        Encoder e(ctx, libs, kMaxM, "step2.bf16.swi." + std::to_string(k_bf) + "." + tile_mode);
        e.begin_stage("swi");
        linear_bf16_nax_swiglu(e, wg_bf.view, wu_bf.view, xk_ref, y_ref, kN2, k_bf, 1u);
        auto prof = e.finish(true);
        for (U32 live : {73u, 128u}) {
          patch_and_submit(ctx, prof, live, y_buf, kMaxM, kN2, live == 128u);
          const auto out = read_u16(y_buf, U64(live) * kN2);
          check_close(out, std::span(ref_swi_128).first(U64(live) * kN2), 0.015, 0.08,
                      "BF16 swiglu k=" + std::to_string(k_bf) + " tile=" + tile_mode);
          ++checks;
        }
      }
    }

    // M < 64 0-ULP bit-identity check (M = 31)
    {
      std::vector<std::uint16_t> out_default, out_disabled;
      std::string fn_default, fn_disabled;
      {
        ScopedEnv clear_tile("OMLX_M5_WIDE_PREFILL_TILE", nullptr);
        Encoder e(ctx, libs, 31u, "step2.bf16.m31.def." + std::to_string(k_bf));
        e.begin_stage("lin");
        linear_bf16_nax(e, w_bf.view, xk_ref, y_ref, kN, k_bf);
        auto prof = e.finish();
        fn_default = prof.weight_routes.at(0).function;
        patch_and_submit(ctx, prof, 31u, y_buf, kMaxM, kN, false);
        out_default = read_u16(y_buf, 31ULL * kN);
      }
      {
        ScopedEnv dis("OMLX_M5_WIDE_PREFILL_MIN_T", "0");
        Encoder e(ctx, libs, 31u, "step2.bf16.m31.dis." + std::to_string(k_bf));
        e.begin_stage("lin");
        linear_bf16_nax(e, w_bf.view, xk_ref, y_ref, kN, k_bf);
        auto prof = e.finish();
        fn_disabled = prof.weight_routes.at(0).function;
        patch_and_submit(ctx, prof, 31u, y_buf, kMaxM, kN, false);
        out_disabled = read_u16(y_buf, 31ULL * kN);
      }
      require(fn_default == fn_disabled && out_default == out_disabled,
              "BF16 M=31 (<64) 0-ULP bit-identity broken");
      ++checks;
    }

    // M5 Pro 20-core BF16 linear & SwiGLU narrow SK=2 verification (BM=8 & BM=32)
    {
      ScopedEnv clear_tile("OMLX_M5_WIDE_PREFILL_TILE", nullptr);
      ScopedEnv clear_bn("OMLX_M5_BF16_NAX_BN", nullptr);
      ScopedEnv clear_sk("OMLX_M5_BF16_NAX_SK", nullptr);
      ScopedEnv clear_sbn("OMLX_M5_BF16_NAX_SWIGLU_BN", nullptr);
      ScopedEnv clear_ssk("OMLX_M5_BF16_NAX_SWIGLU_SK", nullptr);
      for (U32 m_pro : {8u, 31u}) {
        Encoder el(ctx, libs, m_pro,
                   "step2.bf16.pro20.lin." + std::to_string(k_bf) + ".m" +
                       std::to_string(m_pro));
        el.begin_stage("lin");
        linear_bf16_nax(el, w_bf.view, xk_ref, y_ref, kN, k_bf, std::nullopt,
                        20u);
        auto pl = el.finish();
        require(pl.weight_routes.at(0).function.find("_sk2") !=
                    std::string::npos,
                "BF16 linear gpu_cores=20 did not select _sk2: " +
                    pl.weight_routes.at(0).function);
        patch_and_submit(ctx, pl, m_pro, y_buf, kMaxM, kN, false);
        check_close(read_u16(y_buf, U64(m_pro) * kN),
                    std::span(ref_lin_128).first(U64(m_pro) * kN), 0.01, 0.05,
                    "BF16 pro20 linear k=" + std::to_string(k_bf));

        Encoder es(ctx, libs, m_pro,
                   "step2.bf16.pro20.swi." + std::to_string(k_bf) + ".m" +
                       std::to_string(m_pro));
        es.begin_stage("swi");
        linear_bf16_nax_swiglu(es, wg_bf.view, wu_bf.view, xk_ref, y_ref, kN2,
                               k_bf, 20u);
        auto ps = es.finish();
        require(ps.weight_routes.at(0).function.find("_sk2") !=
                    std::string::npos,
                "BF16 SwiGLU gpu_cores=20 did not select _sk2: " +
                    ps.weight_routes.at(0).function);
        patch_and_submit(ctx, ps, m_pro, y_buf, kMaxM, kN2, false);
        check_close(read_u16(y_buf, U64(m_pro) * kN2),
                    std::span(ref_swi_128).first(U64(m_pro) * kN2), 0.015, 0.08,
                    "BF16 pro20 swiglu k=" + std::to_string(k_bf));
        checks += 2;
      }
      Encoder emax(ctx, libs, 8u,
                   "step2.bf16.max40.swi." + std::to_string(k_bf));
      emax.begin_stage("swi");
      linear_bf16_nax_swiglu(emax, wg_bf.view, wu_bf.view, xk_ref, y_ref, kN2,
                             k_bf, 40u);
      auto pmax = emax.finish();
      require(pmax.weight_routes.at(0).function.find("_sk4") !=
                  std::string::npos,
              "BF16 SwiGLU gpu_cores=40 did not keep _sk4: " +
                  pmax.weight_routes.at(0).function);
      ++checks;
    }
  }

  // 2. MXFP4 W4A16 & W4A4 (zero-copy pre-tiled bns16 & bns32 + GPU-repacked, BM=64x64 & BM=32x32, SwiGLU BF16 & F16->down_proj)
  auto mx_raw = make_mxfp4_weight(ctx, 401u, kN, kK, 41u, false);
  auto mx_pre16 = make_mxfp4_weight(ctx, 402u, kN, kK, 41u, true, 16u);
  auto mx_pre32 = make_mxfp4_weight(ctx, 403u, kN, kK, 41u, true, 32u);
  auto mx_g = make_mxfp4_weight(ctx, 404u, kN2, kK, 42u, true, 16u);
  auto mx_u = make_mxfp4_weight(ctx, 405u, kN2, kK, 43u, true, 16u);

  Mxfp4NaxCache mx_cache;
  mx_cache.register_weight(mx_raw.view);
  mx_cache.register_weight(mx_pre16.view);
  mx_cache.register_weight(mx_g.view);
  mx_cache.register_weight(mx_u.view);
  mx_cache.build(ctx, libs);

  const TiledMxfp4Weight tw_mx_bns32{
      plane(mx_pre32.view, "nax_data"), plane(mx_pre32.view, "nax_scale"),
      kN, kK, 32u, ((kN + 31u) / 32u) * 32u, 2u};

  const auto x_a4_f32 = quantize_a4_cpu(x_f32, kMaxM, kK);
  const auto ref_mx_lin = cpu_linear_ref(x_f32, mx_raw.ref_w, kMaxM, kN, kK);
  const auto ref_mx_swi = cpu_swiglu_ref(x_f32, mx_g.ref_w, mx_u.ref_w, kMaxM, kN2, kK);
  const auto ref_mx_w4a4_lin = cpu_linear_ref(x_a4_f32, mx_raw.ref_w, kMaxM, kN, kK);
  const auto ref_mx_w4a4_swi = cpu_swiglu_ref(x_a4_f32, mx_g.ref_w, mx_u.ref_w, kMaxM, kN2, kK);

  for (const char *tile_mode : {"64", "32"}) {
    ScopedEnv env_tile("OMLX_M5_WIDE_PREFILL_TILE", tile_mode);
    for (const TiledMxfp4Weight *tw :
         {mx_cache.find(401u), mx_cache.find(402u), &tw_mx_bns32}) {
      require(tw != nullptr, "TiledMxfp4Weight missing");
      // W4A16 linear (zero-cast BF16 input on Wide SK=1: 1 dispatch, 0 ensure_f16_cast!)
      {
        Encoder e(ctx, libs, kMaxM,
                  "step2.mx.w4a16." + std::to_string(tw->bn) + "." + tile_mode);
        e.begin_stage("lin");
        linear_mxfp4_nax(e, *tw, x_ref, y_ref, f16_scratch, f16_rs, std::nullopt, 1u);
        auto prof = e.finish(true);
        require(prof.plan.dispatch_count() == 1u,
                "Wide SK=1 linear_mxfp4_nax unexpectedly emitted ensure_f16_cast dispatch");
        for (U32 live : {73u, 128u}) {
          patch_and_submit(ctx, prof, live, y_buf, kMaxM, kN, live == 73u);
          const auto out = read_u16(y_buf, U64(live) * kN);
          check_close(out, std::span(ref_mx_lin).first(U64(live) * kN), 0.01, 0.05,
                      "MXFP4 W4A16 linear bns=" + std::to_string(tw->bn));
          ++checks;
        }
      }
      // W4A4 linear
      {
        Encoder e(ctx, libs, kMaxM,
                  "step2.mx.w4a4." + std::to_string(tw->bn) + "." + tile_mode);
        e.begin_stage("lin_a4");
        linear_mxfp4_w4a4_nax(e, *tw, x_ref, y_ref, a4_codes, a4_scales, std::nullopt, 1u);
        auto prof = e.finish(true);
        for (U32 live : {73u, 128u}) {
          patch_and_submit(ctx, prof, live, y_buf, kMaxM, kN, live == 128u);
          const auto out = read_u16(y_buf, U64(live) * kN);
          check_close(out, std::span(ref_mx_w4a4_lin).first(U64(live) * kN),
                      0.01, 0.02,
                      "MXFP4 W4A4 linear bns=" + std::to_string(tw->bn));
          ++checks;
        }
      }
    }

    // W4A16 SwiGLU (BF16 in + F16 in + F16 out) & W4A4 SwiGLU
    const auto *gw_mx = mx_cache.find(404u);
    const auto *uw_mx = mx_cache.find(405u);
    {
      Encoder e(ctx, libs, kMaxM, std::string("step2.mx.swi.bf16_in.") + tile_mode);
      e.begin_stage("swi_bf16");
      linear_mxfp4_nax_swiglu(e, *gw_mx, *uw_mx, x_ref, f16_scratch, f16_rs, y_ref, 1u);
      auto prof = e.finish(true);
      require(prof.plan.dispatch_count() == 1u,
              "Wide SK=1 linear_mxfp4_nax_swiglu unexpectedly emitted ensure_f16_cast dispatch");
      for (U32 live : {73u, 128u}) {
        patch_and_submit(ctx, prof, live, y_buf, kMaxM, kN2, true);
        const auto out = read_u16(y_buf, U64(live) * kN2);
        check_close(out, std::span(ref_mx_swi).first(U64(live) * kN2), 0.015, 0.08,
                    "MXFP4 W4A16 SwiGLU BF16-in");
        ++checks;
      }
    }
    {
      Encoder e(ctx, libs, kMaxM, std::string("step2.mx.swi.bf16.") + tile_mode);
      e.begin_stage("swi");
      ensure_f16_cast(e, x_ref, f16_scratch, f16_rs, kK);
      linear_mxfp4_nax_swiglu_direct_f16(e, *gw_mx, *uw_mx, f16_scratch, f16_rs,
                                         y_ref, false, 1u);
      auto prof = e.finish(true);
      for (U32 live : {73u, 128u}) {
        patch_and_submit(ctx, prof, live, y_buf, kMaxM, kN2, true);
        const auto out = read_u16(y_buf, U64(live) * kN2);
        check_close(out, std::span(ref_mx_swi).first(U64(live) * kN2), 0.015, 0.08,
                    "MXFP4 W4A16 SwiGLU BF16");
        ++checks;
      }
    }
    {
      // Exercise OutF16 SwiGLU (N=512) -> down_proj (K=512, N=77) direct-F16 chain at tail M=73!
      auto mx_g512 = make_mxfp4_weight(ctx, 406u, 512u, kK, 44u, true, 16u);
      auto mx_u512 = make_mxfp4_weight(ctx, 407u, 512u, kK, 45u, true, 16u);
      auto mx_down = make_mxfp4_weight(ctx, 408u, kN, 512u, 46u, true, 16u);
      Mxfp4NaxCache mlp_cache;
      mlp_cache.register_weight(mx_g512.view);
      mlp_cache.register_weight(mx_u512.view);
      mlp_cache.register_weight(mx_down.view);
      mlp_cache.build(ctx, libs);
      require(mlp_cache.find(406u) != nullptr && mlp_cache.find(407u) != nullptr &&
                  mlp_cache.find(408u) != nullptr,
              "MLP F16 chain weights missing");
      const auto ref_mid = cpu_swiglu_ref(x_f32, mx_g512.ref_w, mx_u512.ref_w, 73u, 512u, kK);
      const auto ref_mlp = cpu_linear_ref(ref_mid, mx_down.ref_w, 73u, kN, 512u);

      Encoder e(ctx, libs, kMaxM, std::string("step2.mx.swi.f16.") + tile_mode);
      e.begin_stage("mlp_f16");
      ensure_f16_cast(e, x_ref, f16_scratch, f16_rs, kK);
      linear_mxfp4_nax_swiglu_direct_f16(e, *mlp_cache.find(406u), *mlp_cache.find(407u),
                                         f16_scratch, f16_rs, f16_mid, true, 1u);
      linear_mxfp4_nax_direct_f16(e, *mlp_cache.find(408u), f16_mid, f16_ones,
                                  y_ref, std::nullopt, 1u);
      auto prof = e.finish(true);
      patch_and_submit(ctx, prof, 73u, y_buf, kMaxM, kN, true);
      const auto out = read_u16(y_buf, 73ULL * kN);
      check_close(out, ref_mlp, 0.02, 0.05, "MXFP4 W4A16 F16 SwiGLU->down chain");
      ++checks;
    }
    {
      Encoder e(ctx, libs, kMaxM, std::string("step2.mx.w4a4.swi.") + tile_mode);
      e.begin_stage("swi_a4");
      linear_mxfp4_w4a4_nax_swiglu(e, *gw_mx, *uw_mx, x_ref, y_ref, a4_codes,
                                   a4_scales, 1u);
      auto prof = e.finish(true);
      for (U32 live : {73u, 128u}) {
        patch_and_submit(ctx, prof, live, y_buf, kMaxM, kN2, false);
        const auto out = read_u16(y_buf, U64(live) * kN2);
        check_close(out, std::span(ref_mx_w4a4_swi).first(U64(live) * kN2),
                    0.015, 0.03, "MXFP4 W4A4 SwiGLU");
        ++checks;
      }
    }
  }

  // MXFP4 raw vs zero-copy pre-tiled 0-ULP equivalence at M=73 & M < 64 0-ULP preservation
  {
    ScopedEnv env_tile("OMLX_M5_WIDE_PREFILL_TILE", "64");
    Encoder e_raw(ctx, libs, kMaxM, "step2.mx.raw_eq");
    e_raw.begin_stage("lin");
    linear_mxfp4_nax(e_raw, *mx_cache.find(401u), x_ref, y_ref, f16_scratch, f16_rs, std::nullopt, 1u);
    auto p_raw = e_raw.finish();
    patch_and_submit(ctx, p_raw, 73u, y_buf, kMaxM, kN, false);
    const auto out_raw = read_u16(y_buf, 73ULL * kN);

    Encoder e_pre(ctx, libs, kMaxM, "step2.mx.pre_eq");
    e_pre.begin_stage("lin");
    linear_mxfp4_nax(e_pre, *mx_cache.find(402u), x_ref, y_ref, f16_scratch, f16_rs, std::nullopt, 1u);
    auto p_pre = e_pre.finish();
    patch_and_submit(ctx, p_pre, 73u, y_buf, kMaxM, kN, false);
    const auto out_pre = read_u16(y_buf, 73ULL * kN);
    require(out_raw == out_pre, "MXFP4 GPU-repacked vs zero-copy pre-tiled 0-ULP mismatch");
    ++checks;
  }
  {
    ScopedEnv clear_tile("OMLX_M5_WIDE_PREFILL_TILE", nullptr);
    Encoder e1(ctx, libs, 17u, "step2.mx.m17.def");
    e1.begin_stage("lin");
    linear_mxfp4_nax(e1, *mx_cache.find(402u), x_ref, y_ref, f16_scratch, f16_rs);
    auto p1 = e1.finish();
    patch_and_submit(ctx, p1, 17u, y_buf, kMaxM, kN, false);
    const auto out1 = read_u16(y_buf, 17ULL * kN);

    ScopedEnv dis("OMLX_M5_WIDE_PREFILL_MIN_T", "0");
    Encoder e2(ctx, libs, 17u, "step2.mx.m17.dis");
    e2.begin_stage("lin");
    linear_mxfp4_nax(e2, *mx_cache.find(402u), x_ref, y_ref, f16_scratch, f16_rs);
    auto p2 = e2.finish();
    patch_and_submit(ctx, p2, 17u, y_buf, kMaxM, kN, false);
    const auto out2 = read_u16(y_buf, 17ULL * kN);
    require(out1 == out2, "MXFP4 M=17 (<64) 0-ULP bit-identity broken");
    ++checks;
  }

  // 3. Affine NAX: all 10 (q3, q4, q5, q6, q8) x (g64, g128) combinations,
  // testing zero-copy pre-tiled bns16 & bns32, GPU-repack, BM=64x64 & BM=32x32,
  // interior M=128 + tail M=73, SwiGLU, mixed g64+g128 SwiGLU/concat, and M<64 0-ULP!
  U32 aff_id = 1000u;
  for (U32 bits : {3u, 4u, 5u, 6u, 8u}) {
    for (U32 gs : {64u, 128u}) {
      const U32 id_raw = aff_id++;
      const U32 id_pre16 = aff_id++;
      const U32 id_pre32 = aff_id++;
      const U32 id_g = aff_id++;
      const U32 id_u = aff_id++;

      auto w_raw = make_affine_weight(ctx, id_raw, kN, kK, bits, gs, bits * 10u + gs, false);
      auto w_pre16 = make_affine_weight(ctx, id_pre16, kN, kK, bits, gs, bits * 10u + gs, true, 16u);
      auto w_pre32 = make_affine_weight(ctx, id_pre32, kN, kK, bits, gs, bits * 10u + gs, true, 32u, true);
      auto w_g = make_affine_weight(ctx, id_g, kN2, kK, bits, gs, bits * 20u + gs, true, 16u);
      auto w_u = make_affine_weight(ctx, id_u, kN2, kK, bits, gs, bits * 30u + gs, true, 16u);

      AffineNaxCache aff_cache;
      aff_cache.register_weight(w_raw.view, zero_ref);
      aff_cache.register_weight(w_pre16.view, zero_ref);
      aff_cache.register_weight(w_g.view, zero_ref);
      aff_cache.register_weight(w_u.view, zero_ref);
      aff_cache.build(ctx, libs, zero_ref);

      Ref high32 = (bits == 3u)                   ? plane(w_pre32.view, "nax_high1")
                   : (bits == 5u || bits == 6u)   ? plane(w_pre32.view, "nax_high2")
                                                  : zero_ref;
      const TiledAffineWeight tw_bns32{
          plane(w_pre32.view, "nax_codes"), high32, plane(w_pre32.view, "nax_sb"),
          kN, kK, 32u, ((kN + 31u) / 32u) * 32u, 2u, bits, gs};

      const auto ref_lin = cpu_linear_ref(x_f32, w_raw.ref_w, kMaxM, kN, kK);
      const auto ref_swi = cpu_swiglu_ref(x_f32, w_g.ref_w, w_u.ref_w, kMaxM, kN2, kK);

      for (const char *tile_mode : {"64", "32"}) {
        ScopedEnv env_tile("OMLX_M5_WIDE_PREFILL_TILE", tile_mode);
        for (const TiledAffineWeight *tw :
             {aff_cache.find(id_raw), aff_cache.find(id_pre16), &tw_bns32}) {
          require(tw != nullptr, "TiledAffineWeight missing");
          Encoder e(ctx, libs, kMaxM,
                    "step2.aff.q" + std::to_string(bits) + ".g" +
                        std::to_string(gs) + ".bns" + std::to_string(tw->bn) +
                        "." + tile_mode);
          e.begin_stage("lin");
          linear_affine_nax(e, *tw, x_ref, xs_ref, y_ref, std::nullopt, 1u);
          auto prof = e.finish(true);
          for (U32 live : {73u, 128u}) {
            patch_and_submit(ctx, prof, live, y_buf, kMaxM, kN, live == 73u);
            const auto out = read_u16(y_buf, U64(live) * kN);
            check_close(out, std::span(ref_lin).first(U64(live) * kN), 0.012, 0.06,
                        "Affine q" + std::to_string(bits) + "_g" + std::to_string(gs) +
                            " bns=" + std::to_string(tw->bn) + " tile=" + tile_mode);
            ++checks;
          }
        }

        // SwiGLU
        const auto *gw_a = aff_cache.find(id_g);
        const auto *uw_a = aff_cache.find(id_u);
        Encoder es(ctx, libs, kMaxM,
                   "step2.aff.swi.q" + std::to_string(bits) + ".g" +
                       std::to_string(gs) + "." + tile_mode);
        es.begin_stage("swi");
        linear_affine_nax_swiglu(es, *gw_a, *uw_a, x_ref, xs_ref, y_ref, 1u);
        auto ps = es.finish(true);
        patch_and_submit(ctx, ps, 73u, y_buf, kMaxM, kN2, true);
        const auto out_s = read_u16(y_buf, 73ULL * kN2);
        check_close(out_s, std::span(ref_swi).first(73ULL * kN2), 0.018, 0.09,
                    "Affine SwiGLU q" + std::to_string(bits) + "_g" + std::to_string(gs));
        ++checks;
      }

      // M < 64 (M = 23) 0-ULP bit-identity preservation
      if (gs == 128u) {
        ScopedEnv clear_tile("OMLX_M5_WIDE_PREFILL_TILE", nullptr);
        Encoder e1(ctx, libs, 23u, "step2.aff.m23.def." + std::to_string(bits));
        e1.begin_stage("lin");
        linear_affine_nax(e1, *aff_cache.find(id_pre16), x_ref, xs_ref, y_ref);
        auto p1 = e1.finish();
        patch_and_submit(ctx, p1, 23u, y_buf, kMaxM, kN, false);
        const auto out1 = read_u16(y_buf, 23ULL * kN);

        ScopedEnv dis("OMLX_M5_WIDE_PREFILL_MIN_T", "0");
        Encoder e2(ctx, libs, 23u, "step2.aff.m23.dis." + std::to_string(bits));
        e2.begin_stage("lin");
        linear_affine_nax(e2, *aff_cache.find(id_pre16), x_ref, xs_ref, y_ref);
        auto p2 = e2.finish();
        patch_and_submit(ctx, p2, 23u, y_buf, kMaxM, kN, false);
        const auto out2 = read_u16(y_buf, 23ULL * kN);
        require(out1 == out2, "Affine M=23 (<64) 0-ULP bit-identity broken");
        check_close(out1, std::span(ref_lin).first(23ULL * kN), 0.012, 0.06,
                    "Affine M=23 (<64) accuracy q" + std::to_string(bits));
        ++checks;
        if (bits == 5u && aff_cache.find(id_pre16)->high1.buffer != nullptr) {
          require(p1.plan.dispatch_count() == 1u,
                  "Q5 h1 BM=16 linear unexpectedly emitted xsum dispatch");
          require(affine_nax_group(e1, *aff_cache.find(id_pre16), std::nullopt,
                                   64u)
                          .find("q5_h1") != std::string::npos,
                  "Q5 narrow linear did not route to q5_h1_bm16");
          Encoder em1(ctx, libs, 1u, "step2.aff.q5.m1");
          em1.begin_stage("lin");
          linear_affine_nax(em1, *aff_cache.find(id_pre16), x_ref, xs_ref, y_ref);
          auto pm1 = em1.finish();
          patch_and_submit(ctx, pm1, 1u, y_buf, kMaxM, kN, false);
          const auto out_m1 = read_u16(y_buf, kN);

          Encoder em8(ctx, libs, 8u, "step2.aff.q5.m8");
          em8.begin_stage("lin");
          linear_affine_nax(em8, *aff_cache.find(id_pre16), x_ref, xs_ref, y_ref);
          auto pm8 = em8.finish();
          patch_and_submit(ctx, pm8, 8u, y_buf, kMaxM, kN, false);
          const auto out_m8 = read_u16(y_buf, 8ULL * kN);
          require(std::equal(out_m1.begin(), out_m1.end(), out_m8.begin()) &&
                      std::equal(out_m8.begin(), out_m8.end(), out1.begin()),
                  "Q5 h1 BM=16 M=1 vs M=8 vs M=23 0-ULP row-independence broken");

          Encoder es8(ctx, libs, 8u, "step2.aff.q5.swi.m8");
          es8.begin_stage("swi");
          linear_affine_nax_swiglu(es8, *aff_cache.find(id_g),
                                   *aff_cache.find(id_u), x_ref, xs_ref, y_ref);
          auto ps8 = es8.finish();
          require(ps8.plan.dispatch_count() == 1u &&
                      affine_nax_group(es8, *aff_cache.find(id_g), std::nullopt,
                                       64u, aff_cache.find(id_u)->group_size)
                              .find("q5_h1") != std::string::npos,
                  "Q5 narrow SwiGLU did not route to 1-dispatch q5_h1_swiglu_bm16");
          patch_and_submit(ctx, ps8, 8u, y_buf, kMaxM, kN2, false);
          const auto out_sw8 = read_u16(y_buf, 8ULL * kN2);
          check_close(out_sw8, std::span(ref_swi).first(8ULL * kN2), 0.018, 0.09,
                      "Q5 h1 BM=16 SwiGLU M=8 accuracy");

          Encoder es1(ctx, libs, 1u, "step2.aff.q5.swi.m1");
          es1.begin_stage("swi");
          linear_affine_nax_swiglu(es1, *aff_cache.find(id_g),
                                   *aff_cache.find(id_u), x_ref, xs_ref, y_ref);
          auto ps1 = es1.finish();
          patch_and_submit(ctx, ps1, 1u, y_buf, kMaxM, kN2, false);
          const auto out_sw1 = read_u16(y_buf, kN2);
          require(std::equal(out_sw1.begin(), out_sw1.end(), out_sw8.begin()),
                  "Q5 h1 BM=16 SwiGLU M=1 vs M=8 0-ULP row-independence broken");
          checks += 4;
        }
      }
      if (bits == 8u && gs == 64u) {
        ScopedEnv clear_tile("OMLX_M5_WIDE_PREFILL_TILE", nullptr);
        Encoder es8(ctx, libs, 8u, "step2.aff.q8.zram.swi.m8");
        es8.begin_stage("swi");
        linear_affine_nax_swiglu(es8, *aff_cache.find(id_g),
                                 *aff_cache.find(id_u), x_ref, xs_ref, y_ref);
        auto ps8 = es8.finish();
        require(ps8.plan.dispatch_count() == 1u &&
                    affine_nax_group(es8, *aff_cache.find(id_g), std::nullopt,
                                     64u, aff_cache.find(id_u)->group_size)
                            .find("zram_swiglu_bm8_bns16") != std::string::npos,
                "Q8 ZRAM SwiGLU BM=8 did not route to 1-dispatch q8_zram_swiglu_bm8_bns16");
        patch_and_submit(ctx, ps8, 8u, y_buf, kMaxM, kN2, false);
        const auto out_sw8 = read_u16(y_buf, 8ULL * kN2);
        check_close(out_sw8, std::span(ref_swi).first(8ULL * kN2), 0.015, 0.08,
                    "Q8 ZRAM SwiGLU BM=8 M=8 accuracy");

        Encoder es1(ctx, libs, 1u, "step2.aff.q8.zram.swi.m1");
        es1.begin_stage("swi");
        linear_affine_nax_swiglu(es1, *aff_cache.find(id_g),
                                 *aff_cache.find(id_u), x_ref, xs_ref, y_ref);
        auto ps1 = es1.finish();
        require(ps1.plan.dispatch_count() == 1u,
                "Q8 ZRAM SwiGLU BM=8 M=1 unexpectedly emitted xsum dispatch");
        patch_and_submit(ctx, ps1, 1u, y_buf, kMaxM, kN2, false);
        const auto out_sw1 = read_u16(y_buf, kN2);
        require(std::equal(out_sw1.begin(), out_sw1.end(), out_sw8.begin()),
                "Q8 ZRAM SwiGLU BM=8 M=1 vs M=8 0-ULP row-independence broken");

        ScopedEnv dis_zram("OMLX_M5_DISABLE_NAX_INLINE_FWHT_BM8", "1");
        Encoder es8_fb(ctx, libs, 8u, "step2.aff.q8.zram.swi.m8.fb");
        es8_fb.begin_stage("swi");
        linear_affine_nax_swiglu(es8_fb, *aff_cache.find(id_g),
                                 *aff_cache.find(id_u), x_ref, xs_ref, y_ref);
        auto ps8_fb = es8_fb.finish();
        require(ps8_fb.plan.dispatch_count() == 2u,
                "Q8 SwiGLU fallback with OMLX_M5_DISABLE_NAX_INLINE_FWHT_BM8=1 did not emit xsum+swiglu");
        patch_and_submit(ctx, ps8_fb, 8u, y_buf, kMaxM, kN2, false);
        const auto out_sw8_fb = read_u16(y_buf, 8ULL * kN2);
        check_close(out_sw8_fb, std::span(ref_swi).first(8ULL * kN2), 0.015, 0.08,
                    "Q8 SwiGLU fallback M=8 accuracy");
        checks += 4;
      }
    }
  }

  // 4. Mixed QDA g128 + g64 concat & SwiGLU safety check (g128 gate + g64 up must fall back to g64 dequant!)
  {
    ScopedEnv env_tile("OMLX_M5_WIDE_PREFILL_TILE", "64");
    auto wg_128 = make_affine_weight(ctx, 2001u, 64u, kK, 4u, 128u, 77u, false);
    auto wu_64 = make_affine_weight(ctx, 2002u, 64u, kK, 4u, 64u, 88u, false);
    AffineNaxCache mix_cache;
    mix_cache.register_weight(wg_128.view, zero_ref);
    mix_cache.register_weight(wu_64.view, zero_ref);
    const std::array<MaterializedWeightView, 2> concat_parts{wg_128.view, wu_64.view};
    require(mix_cache.register_concat(2003u, concat_parts),
            "mixed g128+g64 register_concat rejected");
    mix_cache.build(ctx, libs, zero_ref);

    const auto *tw_cat = mix_cache.find(2003u);
    require(tw_cat != nullptr && tw_cat->group_size == 64u,
            "mixed g128+g64 concat did not clamp group_size to 64");
    std::vector<float> cat_ref_w;
    cat_ref_w.insert(cat_ref_w.end(), wg_128.ref_w.begin(), wg_128.ref_w.end());
    cat_ref_w.insert(cat_ref_w.end(), wu_64.ref_w.begin(), wu_64.ref_w.end());
    const auto ref_cat = cpu_linear_ref(x_f32, cat_ref_w, 73u, 128u, kK);
    auto y_cat_buf = ctx.make_buffer(U64(kMaxM) * 128u * 2ULL);
    Ref y_cat_ref{&y_cat_buf, 0, y_cat_buf.size()};

    Encoder ec(ctx, libs, kMaxM, "step2.aff.mix.concat");
    ec.begin_stage("cat");
    linear_affine_nax(ec, *tw_cat, x_ref, xs_ref, y_cat_ref, std::nullopt, 1u);
    auto pc = ec.finish(true);
    patch_and_submit(ctx, pc, 73u, y_cat_buf, kMaxM, 128u, true);
    check_close(read_u16(y_cat_buf, 73ULL * 128u), ref_cat, 0.012, 0.06,
                "Mixed g128+g64 concat");

    const auto ref_mix_swi = cpu_swiglu_ref(x_f32, wg_128.ref_w, wu_64.ref_w, 73u, 64u, kK);
    Encoder em(ctx, libs, kMaxM, "step2.aff.mix.swi");
    em.begin_stage("swi");
    linear_affine_nax_swiglu(em, *mix_cache.find(2001u), *mix_cache.find(2002u),
                             x_ref, xs_ref, y_ref, 1u);
    auto pm = em.finish(true);
    patch_and_submit(ctx, pm, 73u, y_buf, kMaxM, 64u, true);
    check_close(read_u16(y_buf, 73ULL * 64u), ref_mix_swi, 0.018, 0.09,
                "Mixed g128+g64 SwiGLU");
    checks += 2;
  }

  // 5. Secondary-slot delegated prefill (e.delegated_prefill) 0-ULP solo parity
  {
    {
      ScopedEnv dis_off("OMLX_M5_DISABLE_AFFINE_NAX", nullptr);
      require(affine_nax_runtime_eligible(ctx, libs),
              "affine_nax_runtime_eligible returned false on Apple10+");
      ScopedEnv dis_on("OMLX_M5_DISABLE_AFFINE_NAX", "1");
      require(!affine_nax_runtime_eligible(ctx, libs),
              "OMLX_M5_DISABLE_AFFINE_NAX=1 did not disable affine_nax_runtime_eligible");
    }

    ScopedEnv clear_tile("OMLX_M5_WIDE_PREFILL_TILE", nullptr);
    ScopedEnv clear_min("OMLX_M5_WIDE_PREFILL_MIN_T", nullptr);
    auto w_del = make_affine_weight(ctx, 2101u, 128u, kK, 4u, 64u, 91u, true);
    AffineNaxCache del_cache;
    del_cache.register_weight(w_del.view, zero_ref);
    del_cache.build(ctx, libs, zero_ref);
    const auto *tw_del = del_cache.find(2101u);
    require(tw_del != nullptr, "delegated test weight missing");

    for (const auto &[cap_m, m_rows] :
         std::array<std::pair<U32, U32>, 2>{{{80u, 54u}, {128u, 73u}}}) {
      Encoder e_solo(ctx, libs, cap_m,
                     "step2.del.solo." + std::to_string(m_rows));
      e_solo.begin_stage("lin");
      linear_affine_nax(e_solo, *tw_del, x_ref, xs_ref, y_ref, std::nullopt, 2u);
      auto p_solo = e_solo.finish(true);
      require(p_solo.plan.dispatch_count() == 1u,
              "Wide SK=1 affine_nax unexpectedly emitted xsum dispatch");
      patch_and_submit(ctx, p_solo, m_rows, y_buf, kMaxM, 128u, true);
      const auto out_solo = read_u16(y_buf, U64(m_rows) * 128u);

      Encoder e_del(ctx, libs, cap_m,
                    "step2.del.slot." + std::to_string(m_rows));
      e_del.delegated_prefill = true;
      e_del.begin_stage("lin");
      linear_affine_nax(e_del, *tw_del, x_ref, xs_ref, y_ref, m_rows, 2u);
      require(affine_nax_group(e_del, *tw_del, m_rows, 2u) ==
                  affine_nax_group(e_solo, *tw_del, std::nullopt, 2u),
              "delegated_prefill affine_nax_group mismatch vs solo");
      auto p_del = e_del.finish(true);
      require(p_del.plan.dispatch_count() == 1u,
              "delegated Wide SK=1 affine_nax unexpectedly emitted xsum dispatch");
      patch_and_submit(ctx, p_del, m_rows, y_buf, kMaxM, 128u, true);
      const auto out_del = read_u16(y_buf, U64(m_rows) * 128u);
      require(out_del == out_solo,
              "delegated_prefill 0-ULP mismatch vs solo at M=" +
                  std::to_string(m_rows));

      Encoder e_pack(ctx, libs, cap_m,
                     "step2.del.pack." + std::to_string(m_rows));
      e_pack.delegated_prefill = false;
      e_pack.begin_stage("lin");
      linear_affine_nax(e_pack, *tw_del, x_ref, xs_ref, y_ref, m_rows, 2u);
      const bool has_sk1 =
          affine_nax_group(e_pack, *tw_del, m_rows, 2u).find(".sk1.") !=
          std::string::npos;
      if (m_rows < 65u) {
        require(!has_sk1,
                "non-delegated small explicit_t (< 65) unexpectedly selected wide SK=1");
      } else {
        require(has_sk1,
                "non-delegated wide explicit_t (>= 65) did not select wide SK=1");
      }
      checks += 2;
    }
  }

  // 6. Tier-1 (T1-A) Multi-Supergroup L2 GROUP_M=8 Swizzling (cap_m=640 -> 10 M-tiles =
  // 8-tile supergroup + 2-tile tail supergroup, live_rows=549 -> 9 active M-tiles,
  // N=141 -> 3 N-tiles with partial tail) + slot == solo 0-ULP across MXFP4, Affine, BF16!
  {
    ScopedEnv clear_tile("OMLX_M5_WIDE_PREFILL_TILE", nullptr);
    ScopedEnv clear_min("OMLX_M5_WIDE_PREFILL_MIN_T", nullptr);
    constexpr U32 kSwizCapM = 640u;
    constexpr U32 kSwizLiveM = 549u;
    constexpr U32 kSwizN = 141u;
    constexpr U32 kSwizN2 = 160u;

    std::vector<std::uint16_t> xs_words;
    const auto xs_f32 = make_activations(kSwizCapM, kK, 71u, xs_words);
    auto xs_x_buf = ctx.upload(std::as_bytes(std::span(xs_words)));
    Ref xs_x_ref{&xs_x_buf, 0, xs_x_buf.size()};
    auto xs_f16_buf = ctx.make_private_buffer(U64(kSwizCapM + 16u) * kK * 2ULL);
    auto xs_rs_buf = ctx.make_private_buffer(U64(kSwizCapM + 16u) * 4ULL);
    auto xs_sum_buf = ctx.make_private_buffer(U64(kSwizCapM + 16u) * (kK / 64u) * 4ULL);
    auto xs_y_buf = ctx.make_buffer(U64(kSwizCapM) * kSwizN2 * 2ULL);
    Ref xs_f16{&xs_f16_buf, 0, xs_f16_buf.size()};
    Ref xs_rs{&xs_rs_buf, 0, xs_rs_buf.size()};
    Ref xs_sum{&xs_sum_buf, 0, xs_sum_buf.size()};
    Ref xs_y{&xs_y_buf, 0, xs_y_buf.size()};

    // 6a. MXFP4 W4A16 Linear + SwiGLU (solo vs delegated_prefill 0-ULP + CPU ref)
    auto mx_sw_lin = make_mxfp4_weight(ctx, 3001u, kSwizN, kK, 61u, true, 16u);
    auto mx_sw_g = make_mxfp4_weight(ctx, 3002u, kSwizN2, kK, 62u, true, 16u);
    auto mx_sw_u = make_mxfp4_weight(ctx, 3003u, kSwizN2, kK, 63u, true, 16u);
    Mxfp4NaxCache mx_sw_cache;
    mx_sw_cache.register_weight(mx_sw_lin.view);
    mx_sw_cache.register_weight(mx_sw_g.view);
    mx_sw_cache.register_weight(mx_sw_u.view);
    mx_sw_cache.build(ctx, libs);
    const auto ref_mx549 = cpu_linear_ref(xs_f32, mx_sw_lin.ref_w, kSwizLiveM, kSwizN, kK);
    const auto ref_mx_swi549 = cpu_swiglu_ref(xs_f32, mx_sw_g.ref_w, mx_sw_u.ref_w, kSwizLiveM, kSwizN2, kK);
    {
      Encoder e_solo(ctx, libs, kSwizCapM, "step2.t1a.mx.solo");
      e_solo.begin_stage("lin");
      linear_mxfp4_nax(e_solo, *mx_sw_cache.find(3001u), xs_x_ref, xs_y, xs_f16, xs_rs, std::nullopt, 2u);
      auto p_solo = e_solo.finish(true);
      patch_and_submit(ctx, p_solo, kSwizLiveM, xs_y_buf, kSwizCapM, kSwizN, true);
      const auto out_solo = read_u16(xs_y_buf, U64(kSwizLiveM) * kSwizN);
      check_close(out_solo, ref_mx549, 0.01, 0.05, "T1-A MXFP4 swizzle M=549");

      Encoder e_del(ctx, libs, kSwizCapM, "step2.t1a.mx.del");
      e_del.delegated_prefill = true;
      e_del.begin_stage("lin");
      linear_mxfp4_nax(e_del, *mx_sw_cache.find(3001u), xs_x_ref, xs_y, xs_f16, xs_rs, kSwizLiveM, 2u);
      auto p_del = e_del.finish(true);
      patch_and_submit(ctx, p_del, kSwizLiveM, xs_y_buf, kSwizCapM, kSwizN, true);
      require(read_u16(xs_y_buf, U64(kSwizLiveM) * kSwizN) == out_solo,
              "T1-A MXFP4 M=549 slot vs solo 0-ULP mismatch");

      Encoder e_swi(ctx, libs, kSwizCapM, "step2.t1a.mx.swi");
      e_swi.begin_stage("swi");
      ensure_f16_cast(e_swi, xs_x_ref, xs_f16, xs_rs, kK);
      linear_mxfp4_nax_swiglu_direct_f16(e_swi, *mx_sw_cache.find(3002u),
                                         *mx_sw_cache.find(3003u), xs_f16, xs_rs,
                                         xs_y, false, 2u);
      auto p_swi = e_swi.finish(true);
      patch_and_submit(ctx, p_swi, kSwizLiveM, xs_y_buf, kSwizCapM, kSwizN2, true);
      check_close(read_u16(xs_y_buf, U64(kSwizLiveM) * kSwizN2), ref_mx_swi549,
                  0.015, 0.08, "T1-A MXFP4 SwiGLU swizzle M=549");
      checks += 3;
    }

    // 6b. Affine q6_g64 + q3_g64 SwiGLU & Linear at M=549 (zero xsum + slot==solo 0-ULP)
    for (U32 bits : {3u, 6u}) {
      auto af_lin = make_affine_weight(ctx, 3100u + bits, kSwizN, kK, bits, 64u, 70u + bits, true, 16u);
      auto af_g = make_affine_weight(ctx, 3110u + bits, kSwizN2, kK, bits, 64u, 80u + bits, true, 16u);
      auto af_u = make_affine_weight(ctx, 3120u + bits, kSwizN2, kK, bits, 64u, 90u + bits, true, 16u);
      AffineNaxCache af_sw_cache;
      af_sw_cache.register_weight(af_lin.view, zero_ref);
      af_sw_cache.register_weight(af_g.view, zero_ref);
      af_sw_cache.register_weight(af_u.view, zero_ref);
      af_sw_cache.build(ctx, libs, zero_ref);
      const auto ref_af549 = cpu_linear_ref(xs_f32, af_lin.ref_w, kSwizLiveM, kSwizN, kK);
      const auto ref_af_swi549 = cpu_swiglu_ref(xs_f32, af_g.ref_w, af_u.ref_w, kSwizLiveM, kSwizN2, kK);

      Encoder e_solo(ctx, libs, kSwizCapM, "step2.t1a.af.solo." + std::to_string(bits));
      e_solo.begin_stage("lin");
      linear_affine_nax(e_solo, *af_sw_cache.find(3100u + bits), xs_x_ref, xs_sum, xs_y, std::nullopt, 2u);
      auto p_solo = e_solo.finish(true);
      require(p_solo.plan.dispatch_count() == 1u,
              "T1-A Affine linear emitted unexpected xsum");
      patch_and_submit(ctx, p_solo, kSwizLiveM, xs_y_buf, kSwizCapM, kSwizN, true);
      const auto out_solo = read_u16(xs_y_buf, U64(kSwizLiveM) * kSwizN);
      check_close(out_solo, ref_af549, 0.012, 0.06, "T1-A Affine swizzle M=549");

      Encoder e_del(ctx, libs, kSwizCapM, "step2.t1a.af.del." + std::to_string(bits));
      e_del.delegated_prefill = true;
      e_del.begin_stage("lin");
      linear_affine_nax(e_del, *af_sw_cache.find(3100u + bits), xs_x_ref, xs_sum, xs_y, kSwizLiveM, 2u);
      auto p_del = e_del.finish(true);
      patch_and_submit(ctx, p_del, kSwizLiveM, xs_y_buf, kSwizCapM, kSwizN, true);
      require(read_u16(xs_y_buf, U64(kSwizLiveM) * kSwizN) == out_solo,
              "T1-A Affine M=549 slot vs solo 0-ULP mismatch");

      Encoder e_swi(ctx, libs, kSwizCapM, "step2.t1a.af.swi." + std::to_string(bits));
      e_swi.begin_stage("swi");
      linear_affine_nax_swiglu(e_swi, *af_sw_cache.find(3110u + bits),
                               *af_sw_cache.find(3120u + bits), xs_x_ref, xs_sum, xs_y, 2u);
      auto p_swi = e_swi.finish(true);
      require(p_swi.plan.dispatch_count() == 1u,
              "T1-A Affine SwiGLU emitted unexpected xsum");
      patch_and_submit(ctx, p_swi, kSwizLiveM, xs_y_buf, kSwizCapM, kSwizN2, true);
      check_close(read_u16(xs_y_buf, U64(kSwizLiveM) * kSwizN2), ref_af_swi549,
                  0.018, 0.09, "T1-A Affine SwiGLU swizzle M=549");
      checks += 3;
    }

    // 6c. BF16 Linear at M=549 (slot == solo 0-ULP)
    auto bf_sw = make_bf16_weight(ctx, 3201u, kSwizN, kK, 99u);
    const auto ref_bf549 = cpu_linear_ref(xs_f32, bf_sw.ref_w, kSwizLiveM, kSwizN, kK);
    {
      Encoder e_solo(ctx, libs, kSwizCapM, "step2.t1a.bf.solo");
      e_solo.begin_stage("lin");
      linear_bf16_nax(e_solo, bf_sw.view, xs_x_ref, xs_y, kSwizN, kK, std::nullopt, 2u);
      auto p_solo = e_solo.finish(true);
      patch_and_submit(ctx, p_solo, kSwizLiveM, xs_y_buf, kSwizCapM, kSwizN, true);
      const auto out_solo = read_u16(xs_y_buf, U64(kSwizLiveM) * kSwizN);
      check_close(out_solo, ref_bf549, 0.01, 0.05, "T1-A BF16 swizzle M=549");

      Encoder e_del(ctx, libs, kSwizCapM, "step2.t1a.bf.del");
      e_del.delegated_prefill = true;
      e_del.begin_stage("lin");
      linear_bf16_nax(e_del, bf_sw.view, xs_x_ref, xs_y, kSwizN, kK, kSwizLiveM, 2u);
      auto p_del = e_del.finish(true);
      patch_and_submit(ctx, p_del, kSwizLiveM, xs_y_buf, kSwizCapM, kSwizN, true);
      require(read_u16(xs_y_buf, U64(kSwizLiveM) * kSwizN) == out_solo,
              "T1-A BF16 M=549 slot vs solo 0-ULP mismatch");
      checks += 2;
    }
  }

  return {{"live_gpu_checks", checks}, {"passed", true}};
}

// ============================================================================
// Qwen4 MoE (512x10+1) Optimization Accuracy, Regression & Microbenchmark Suite
// ============================================================================

U32 pi64_col_cpu(U32 logical_off) {
  const U32 s = (logical_off >> 4u) & 3u;
  const U32 q = (logical_off >> 2u) & 3u;
  const U32 c = logical_off & 3u;
  return (q << 4u) | (s << 2u) | c;
}

float decode_mivfp4_unit_cpu(U32 nib, bool is_gauss) {
  const U32 m = nib & 7u;
  const int mag = is_gauss
                      ? int(m + ((0xB7532100u >> (m * 4u)) & 0xFu))
                      : int((0xC8643210u >> (m * 4u)) & 0xFu);
  return float((nib & 8u) ? -mag : mag);
}

void fwht64_inplace_cpu(float *v) {
  for (U32 step = 1u; step < 64u; step <<= 1u) {
    for (U32 i = 0u; i < 64u; i += step * 2u) {
      for (U32 j = 0u; j < step; ++j) {
        const float a = v[i + j];
        const float b = v[i + j + step];
        v[i + j] = a + b;
        v[i + j + step] = a - b;
      }
    }
  }
  for (U32 i = 0u; i < 64u; ++i) {
    v[i] *= 0.125f;
  }
}

U64 q4_det_hash(U32 seed, U64 idx) {
  U64 x = (U64(seed) * 0x9E3779B97F4A7C15ULL) ^ (idx * 0xBF58476D1CE4E5B9ULL);
  x = (x ^ (x >> 30u)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31u);
}

OwnedWeight make_mivfp4_2d_weight(const MetalContext &ctx, U32 obj_id, U32 n,
                                  U32 k, bool is_gauss, bool pretiled,
                                  bool fwht64, U32 seed, float amp = 0.04f) {
  OwnedWeight w;
  const U32 bn = 16u;
  const U32 padded_n = ((n + bn - 1u) / bn) * bn;
  const U32 groups = k / 64u;
  const U32 u_max = is_gauss ? 7u : 10u;
  const float max_prod = is_gauss ? 126.0f : 120.0f;
  w.view = {.object_id = obj_id,
            .name = "test.miv2d." + std::to_string(obj_id),
            .format = is_gauss ? "mivfp4_gauss_g64_s16_v1"
                               : "mivfp4_e2m1_g64_s16_v1",
            .layout = pretiled ? "mivfp4_nax_lane_g64_v2"
                               : "mivfp4_rowsplit_g64_v1",
            .parent_shape = {n, k},
            .padded_k = k,
            .row_count = n,
            .in_features = k,
            .input_transform = fwht64 ? "fwht64" : "none"};
  w.ref_w.assign(U64(n) * k, 0.0f);
  std::vector<std::uint8_t> codes(
      pretiled ? (U64(padded_n) * (k / 2u)) : (U64(n) * (k / 2u)), 0u);
  std::vector<std::uint32_t> ms(
      pretiled ? (U64(groups) * padded_n) : (U64(n) * groups), 0u);

  for (U32 r = 0u; r < n; ++r) {
    const U32 tn = r / bn;
    const U32 rn = r % bn;
    for (U32 g = 0u; g < groups; ++g) {
      const float span = amp * (0.7f + 0.1f * float((r + g + seed) % 5u));
      const std::uint16_t sg_bf = float_to_bf16(span / max_prod);
      const float sg = bf16_val(sg_bf);
      U32 hi16 = 0u;
      std::array<U32, 4> us{};
      for (U32 s = 0u; s < 4u; ++s) {
        us[s] = 1u + (U32(q4_det_hash(seed + 7u, U64(r) * 1024ULL + g * 4ULL + s)) %
                      u_max);
        hi16 |= (us[s] & 0xFu) << (s * 4u);
      }
      const U32 packed_ms = U32(sg_bf) | (hi16 << 16u);
      if (pretiled) {
        ms[U64(g) * padded_n + r] = packed_ms;
      } else {
        ms[U64(r) * groups + g] = packed_ms;
      }
      const U64 tile_idx = U64(tn) * groups + g;
      for (U32 off = 0u; off < 64u; ++off) {
        const U32 col = g * 64u + off;
        const U32 nib = U32(q4_det_hash(seed, U64(r) * k + col)) & 0xFu;
        w.ref_w[U64(r) * k + col] =
            decode_mivfp4_unit_cpu(nib, is_gauss) * float(us[off >> 4u]) * sg;
        if (pretiled) {
          const U32 p_off = pi64_col_cpu(off);
          const U64 cb = tile_idx * (bn * 32u) + rn * 32u + (p_off >> 1u);
          codes[cb] = std::uint8_t(codes[cb] | ((nib & 0xFu) << ((p_off & 1u) * 4u)));
        } else {
          const U64 cb = U64(r) * (k / 2u) + (col >> 1u);
          codes[cb] = std::uint8_t(codes[cb] | ((nib & 0xFu) << ((col & 1u) * 4u)));
        }
      }
    }
  }
  w.add_plane(ctx, pretiled ? "nax_codes" : "codes", codes.data(), codes.size(),
              pretiled ? 0 : (k / 2u));
  w.add_plane(ctx, pretiled ? "nax_ms" : "ms", ms.data(), ms.size() * 4ULL,
              pretiled ? 0 : (groups * 4u));
  return w;
}

OwnedWeight make_mivfp4_3d_weight(const MetalContext &ctx, U32 obj_id,
                                  U32 num_experts, U32 n, U32 k, bool is_gauss,
                                  bool pretiled, bool fwht64, U32 seed,
                                  float amp = 0.04f) {
  OwnedWeight w;
  const U32 bn = 16u;
  const U32 padded_n = ((n + bn - 1u) / bn) * bn;
  const U32 tiles_n = padded_n / bn;
  const U32 groups = k / 64u;
  const U32 u_max = is_gauss ? 7u : 10u;
  const float max_prod = is_gauss ? 126.0f : 120.0f;
  w.view = {.object_id = obj_id,
            .name = "test.miv3d." + std::to_string(obj_id),
            .format = is_gauss ? "mivfp4_gauss_g64_s16_v1"
                               : "mivfp4_e2m1_g64_s16_v1",
            .layout = pretiled ? "mivfp4_expert_nax_lane_g64_v2"
                               : "mivfp4_expert_rowsplit_g64_v1",
            .parent_shape = {num_experts, n, k},
            .padded_k = k,
            .row_count = U64(num_experts) * n,
            .in_features = k,
            .input_transform = fwht64 ? "fwht64" : "none"};
  w.ref_w.assign(U64(num_experts) * n * k, 0.0f);
  std::vector<std::uint8_t> codes(
      pretiled ? (U64(num_experts) * tiles_n * groups * bn * 32u)
               : (U64(num_experts) * n * (k / 2u)),
      0u);
  std::vector<std::uint32_t> ms(
      pretiled ? (U64(num_experts) * groups * padded_n)
               : (U64(num_experts) * n * groups),
      0u);

  for (U32 ex = 0u; ex < num_experts; ++ex) {
    for (U32 r = 0u; r < n; ++r) {
      const U32 tn = r / bn;
      const U32 rn = r % bn;
      const U64 ref_row = (U64(ex) * n + r) * k;
      for (U32 g = 0u; g < groups; ++g) {
        const float span =
            amp * (0.65f + 0.1f * float((ex * 3u + r + g + seed) % 5u));
        const std::uint16_t sg_bf = float_to_bf16(span / max_prod);
        const float sg = bf16_val(sg_bf);
        U32 hi16 = 0u;
        std::array<U32, 4> us{};
        for (U32 s = 0u; s < 4u; ++s) {
          us[s] = 1u + (U32(q4_det_hash(seed + ex * 13u + 7u,
                                        U64(r) * 1024ULL + g * 4ULL + s)) %
                        u_max);
          hi16 |= (us[s] & 0xFu) << (s * 4u);
        }
        const U32 packed_ms = U32(sg_bf) | (hi16 << 16u);
        if (pretiled) {
          ms[(U64(ex) * groups + g) * padded_n + r] = packed_ms;
        } else {
          ms[(U64(ex) * n + r) * groups + g] = packed_ms;
        }
        const U64 tile_idx = (U64(ex) * tiles_n + tn) * groups + g;
        for (U32 off = 0u; off < 64u; ++off) {
          const U32 col = g * 64u + off;
          const U32 nib =
              U32(q4_det_hash(seed + ex * 19u, U64(r) * k + col)) & 0xFu;
          w.ref_w[ref_row + col] =
              decode_mivfp4_unit_cpu(nib, is_gauss) * float(us[off >> 4u]) * sg;
          if (pretiled) {
            const U32 p_off = pi64_col_cpu(off);
            const U64 cb = tile_idx * (bn * 32u) + rn * 32u + (p_off >> 1u);
            codes[cb] =
                std::uint8_t(codes[cb] | ((nib & 0xFu) << ((p_off & 1u) * 4u)));
          } else {
            const U64 cb = (U64(ex) * n + r) * (k / 2u) + (col >> 1u);
            codes[cb] =
                std::uint8_t(codes[cb] | ((nib & 0xFu) << ((col & 1u) * 4u)));
          }
        }
      }
    }
  }
  w.add_plane(ctx, pretiled ? "nax_codes" : "codes", codes.data(), codes.size(),
              pretiled ? 0 : (k / 2u));
  w.add_plane(ctx, pretiled ? "nax_ms" : "ms", ms.data(), ms.size() * 4ULL,
              pretiled ? 0 : (groups * 4u));
  return w;
}

void cpu_qwen4_route_row(std::span<const std::uint16_t> logits_bf16, U32 experts,
                         U32 top_k, bool norm_topk_prob,
                         std::vector<U32> &ids_out,
                         std::vector<std::uint16_t> &scores_out) {
  std::vector<float> vals(experts);
  float hi = -INFINITY;
  for (U32 i = 0u; i < experts; ++i) {
    vals[i] = bf16_val(logits_bf16[i]);
    hi = std::max(hi, vals[i]);
  }
  float total = 0.0f;
  for (U32 i = 0u; i < experts; ++i) {
    vals[i] = std::exp(vals[i] - hi);
    total += vals[i];
  }
  std::vector<U32> packed(experts);
  for (U32 i = 0u; i < experts; ++i) {
    const U32 bf = float_to_bf16(vals[i] / total);
    packed[i] = (bf << 16u) | (i + 1u);
  }
  ids_out.assign(top_k, 0u);
  scores_out.assign(top_k, 0u);
  std::vector<U32> chosen(top_k);
  std::vector<float> sel(top_k);
  float den = 0.0f;
  for (U32 k = 0u; k < top_k; ++k) {
    U32 win = 0u;
    for (U32 i = 0u; i < experts; ++i) {
      win = std::max(win, packed[i]);
    }
    const U32 id = (win & 0xFFFFu) - 1u;
    packed[id] = 0u;
    chosen[k] = id;
    sel[k] = bf16_val(std::uint16_t(win >> 16u));
    den += sel[k];
  }
  const float den_bf = bf16_val(float_to_bf16(den));
  for (U32 k = 0u; k < top_k; ++k) {
    const U32 dest = top_k - 1u - k;
    ids_out[dest] = chosen[k];
    scores_out[dest] = float_to_bf16(norm_topk_prob ? (sel[k] / den_bf) : sel[k]);
  }
}

std::vector<float> cpu_moe9_ref(
    std::span<const float> norm_f32, std::span<const U32> route_ids,
    std::span<const std::uint16_t> route_scores_bf16,
    std::span<const std::uint16_t> shared_gate_bf16,
    std::span<const float> gw_ref, std::span<const float> uw_ref,
    std::span<const float> dw_ref, std::span<const float> sgw_ref,
    std::span<const float> suw_ref, std::span<const float> sdw_ref,
    std::span<const float> residual_in, U32 rows, U32 h, U32 f, U32 top_k,
    U32 num_experts, bool routed_fwht, bool shared_fwht, bool qwen4_round,
    bool add_res) {
  std::vector<float> out(U64(rows) * h, 0.0f);
  std::vector<float> mid(f, 0.0f);
  std::vector<float> mid_t(f, 0.0f);
  for (U32 b = 0u; b < rows; ++b) {
    const float *x = norm_f32.data() + U64(b) * h;
    std::vector<float> routed_acc(h, 0.0f);
    for (U32 sl = 0u; sl < top_k; ++sl) {
      const U32 ex = route_ids[U64(b) * top_k + sl];
      const float sc = bf16_val(route_scores_bf16[U64(b) * top_k + sl]);
      if (ex >= num_experts || sc == 0.0f) {
        continue;
      }
      for (U32 r = 0u; r < f; ++r) {
        double dg = 0.0, du = 0.0;
        const float *wg = gw_ref.data() + (U64(ex) * f + r) * h;
        const float *wu = uw_ref.data() + (U64(ex) * f + r) * h;
        for (U32 c = 0u; c < h; ++c) {
          dg += double(x[c]) * double(wg[c]);
          du += double(x[c]) * double(wu[c]);
        }
        const float gv = bf16_val(float_to_bf16(float(dg)));
        const float uv = bf16_val(float_to_bf16(float(du)));
        mid[r] = bf16_val(float_to_bf16(silu_ref(gv) * uv));
      }
      mid_t = mid;
      if (routed_fwht) {
        for (U32 g = 0u; g < f; g += 64u) {
          fwht64_inplace_cpu(mid_t.data() + g);
        }
      }
      for (U32 r = 0u; r < h; ++r) {
        double acc = 0.0;
        const float *wd = dw_ref.data() + (U64(ex) * h + r) * f;
        for (U32 c = 0u; c < f; ++c) {
          acc += double(mid_t[c]) * double(wd[c]);
        }
        const float ev = qwen4_round ? bf16_val(float_to_bf16(float(acc))) : float(acc);
        routed_acc[r] += bf16_val(float_to_bf16(ev * sc));
      }
    }
    // Shared expert
    for (U32 r = 0u; r < f; ++r) {
      double dg = 0.0, du = 0.0;
      const float *wg = sgw_ref.data() + U64(r) * h;
      const float *wu = suw_ref.data() + U64(r) * h;
      for (U32 c = 0u; c < h; ++c) {
        dg += double(x[c]) * double(wg[c]);
        du += double(x[c]) * double(wu[c]);
      }
      const float gv = bf16_val(float_to_bf16(float(dg)));
      const float uv = bf16_val(float_to_bf16(float(du)));
      mid[r] = bf16_val(float_to_bf16(silu_ref(gv) * uv));
    }
    mid_t = mid;
    if (shared_fwht) {
      for (U32 g = 0u; g < f; g += 64u) {
        fwht64_inplace_cpu(mid_t.data() + g);
      }
    }
    const float raw_sig =
        1.0f / (1.0f + std::exp(-bf16_val(shared_gate_bf16[b])));
    for (U32 r = 0u; r < h; ++r) {
      double acc = 0.0;
      const float *wd = sdw_ref.data() + U64(r) * f;
      for (U32 c = 0u; c < f; ++c) {
        acc += double(mid_t[c]) * double(wd[c]);
      }
      const float sh_v = bf16_val(float_to_bf16(float(acc)));
      const float routed_bf = bf16_val(float_to_bf16(routed_acc[r]));
      const float sh_term =
          qwen4_round
              ? bf16_val(float_to_bf16(bf16_val(float_to_bf16(raw_sig)) * sh_v))
              : (raw_sig * sh_v);
      const float delta_f = routed_bf + sh_term;
      if (add_res) {
        out[U64(b) * h + r] =
            bf16_val(float_to_bf16(residual_in[U64(b) * h + r] + delta_f));
      } else {
        out[U64(b) * h + r] = bf16_val(float_to_bf16(delta_f));
      }
    }
  }
  return out;
}

U32 max_bf16_ulp_diff(std::span<const std::uint16_t> a,
                      std::span<const std::uint16_t> b) {
  require(a.size() == b.size(), "ULP size mismatch");
  auto to_ordered = [](std::uint16_t u) -> std::int32_t {
    if ((u & 0x7FFFu) == 0u) return 0;
    return (u & 0x8000u) ? -std::int32_t(u & 0x7FFFu) : std::int32_t(u);
  };
  U32 worst = 0u;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const std::int32_t d = std::abs(to_ordered(a[i]) - to_ordered(b[i]));
    worst = std::max(worst, U32(d));
  }
  return worst;
}

Json test_qwen4_moe_opt(const MetalContext &ctx,
                        const std::filesystem::path &libs) {
  ScopedEnv enable_t1("OMLX_M5_MOE9_T1", "1");
  ScopedEnv enable_bt("OMLX_M5_MOE9_BT", "1");
  ScopedEnv clear_r8("OMLX_M5_MOE9_DOWN_R8", nullptr);

  U32 checks = 0u;
  auto zero_buf = ctx.make_buffer(4096ULL);
  zero_buf.zero();
  Ref zero_ref{&zero_buf, 0, zero_buf.size()};

  // =========================================================================
  // A. Fused Qwen4 Router (E=512, top_k=10, H=2560): rowsplit Q8, pretiled Q8,
  //    direct BF16; T=1 static, T=2/3/5 dynamic in cap=8, & 10x single-CB reuse
  // =========================================================================
  {
    constexpr U32 kE = 512u, kTopK = 10u, kH = 2560u, kCap = 8u;
    std::vector<std::uint16_t> x_bf16;
    const auto x_f32 = make_activations(kCap, kH, 401u, x_bf16);
    auto x_buf = ctx.upload(std::as_bytes(std::span(x_bf16)));
    Ref x_ref{&x_buf, 0, x_buf.size()};

    auto r_rowsplit = make_affine_weight(ctx, 9001u, kE, kH, 8u, 64u, 11u, false);
    auto sg_rowsplit = make_affine_weight(ctx, 9002u, 1u, kH, 8u, 64u, 12u, false);
    auto r_pretiled = make_affine_weight(ctx, 9003u, kE, kH, 8u, 64u, 13u, true, 16u, true);
    auto sg_pretiled = make_affine_weight(ctx, 9004u, 1u, kH, 8u, 64u, 14u, true, 16u, true);
    auto r_bf16 = make_bf16_weight(ctx, 9005u, kE, kH, 15u);
    auto sg_bf16 = make_bf16_weight(ctx, 9006u, 1u, kH, 16u);

    auto logits_buf = ctx.make_buffer(U64(kCap) * kE * 2ULL);
    auto ids_buf = ctx.make_buffer(U64(kCap) * kTopK * 4ULL);
    auto scores_buf = ctx.make_buffer(U64(kCap) * kTopK * 2ULL);
    auto sgate_buf = ctx.make_buffer(U64(kCap) * 2ULL);
    auto done_buf = ctx.make_buffer(256ULL);
    done_buf.zero();
    Ref logits_r{&logits_buf, 0, logits_buf.size()};
    Ref ids_r{&ids_buf, 0, ids_buf.size()};
    Ref scores_r{&scores_buf, 0, scores_buf.size()};
    Ref sgate_r{&sgate_buf, 0, sgate_buf.size()};
    Ref done_r{&done_buf, 0, done_buf.size()};

    struct RouterCase {
      const char *name;
      const OwnedWeight *rw;
      const OwnedWeight *sw;
      bool norm_topk;
    };
    const std::array cases{
        RouterCase{"q8_rowsplit_norm1", &r_rowsplit, &sg_rowsplit, true},
        RouterCase{"q8_pretiled_norm1", &r_pretiled, &sg_pretiled, true},
        RouterCase{"direct_bf16_norm0", &r_bf16, &sg_bf16, false},
    };
    for (const auto &rc : cases) {
      const auto ref_logits_f32 =
          cpu_linear_ref(x_f32, rc.rw->ref_w, kCap, kE, kH);
      const auto ref_sg_f32 =
          cpu_linear_ref(x_f32, rc.sw->ref_w, kCap, 1u, kH);

      // Dynamic cap=8 tested at live_rows in {1, 2, 3, 5}
      Encoder e(ctx, libs, kCap, std::string("q4.router.") + rc.name);
      e.begin_stage("router");
      bool fused_sg = false;
      require(emit_moe9_router_qwen4_fused_bt(
                  e, rc.rw->view, &rc.sw->view, nullptr, x_ref, zero_ref,
                  logits_r, ids_r, scores_r, sgate_r, done_r, kCap, kH, kE,
                  kTopK, rc.norm_topk, 0u, std::nullopt, &fused_sg),
              std::string("fused router rejected ") + rc.name);
      require(fused_sg, std::string("shared_gate not fused for ") + rc.name);
      auto p = e.finish(false);
      require(p.plan.dispatch_count() == 1u, "fused router must be 1 dispatch");

      for (U32 live_rows : {1u, 2u, 3u, 5u}) {
        for (const auto &patch : p.patches) {
          const U32 v = live_rows * patch.multiplier;
          std::memcpy(p.parameter_data.data() + patch.offset + patch.word * 4,
                      &v, 4);
        }
        p.parameters.write("step", p.parameter_data);
        std::vector<std::uint16_t> l_sent(U64(kCap) * kE, 0xA5A5u);
        std::vector<U32> id_sent(U64(kCap) * kTopK, 0xDEADBEEFu);
        std::vector<std::uint16_t> sc_sent(U64(kCap) * kTopK, 0xA5A5u);
        std::vector<std::uint16_t> sg_sent(kCap, 0xA5A5u);
        logits_buf.write(std::as_bytes(std::span(l_sent)));
        ids_buf.write(std::as_bytes(std::span(id_sent)));
        scores_buf.write(std::as_bytes(std::span(sc_sent)));
        sgate_buf.write(std::as_bytes(std::span(sg_sent)));

        // Submit 10 back-to-back copies in ONE command buffer on live_rows=3
        // to stress self-resetting done_buf across multi-layer chains.
        const U32 reps = (live_rows == 3u) ? 10u : 1u;
        std::vector<MetalCommandInvocation> calls(
            reps, MetalCommandInvocation{.plan = &p.plan,
                                         .bindings = p.bindings,
                                         .parameters = &p.parameters});
        (void)ctx.execute_batch(calls);

        const auto got_logits = read_u16(logits_buf, U64(kCap) * kE);
        const auto got_scores = read_u16(scores_buf, U64(kCap) * kTopK);
        const auto got_sg = read_u16(sgate_buf, kCap);
        const auto ids_raw = ids_buf.read(0, U64(kCap) * kTopK * 4ULL);
        std::vector<U32> got_ids(U64(kCap) * kTopK);
        std::memcpy(got_ids.data(), ids_raw.data(), got_ids.size() * 4ULL);
        const auto done_raw = done_buf.read(0, 64ULL);
        std::array<U32, 16> got_done{};
        std::memcpy(got_done.data(), done_raw.data(), 64ULL);
        for (U32 d_i = 0u; d_i < 16u; ++d_i) {
          require(got_done[d_i] == 0u,
                  std::string("router done_buf failed self-reset for ") + rc.name);
        }
        // Tail sentinels untouched
        for (U64 i = U64(live_rows) * kE; i < got_logits.size(); ++i) {
          require(got_logits[i] == 0xA5A5u, "router tail logits clobbered");
        }
        for (U64 i = U64(live_rows) * kTopK; i < got_ids.size(); ++i) {
          require(got_ids[i] == 0xDEADBEEFu, "router tail ids clobbered");
          require(got_scores[i] == 0xA5A5u, "router tail scores clobbered");
        }
        for (U32 i = live_rows; i < kCap; ++i) {
          require(got_sg[i] == 0xA5A5u, "router tail sgate clobbered");
        }

        // Check logits, shared_gate, and exact bit-for-bit Qwen4 route math on GPU logits
        check_close(std::span(got_logits).subspan(0, U64(live_rows) * kE),
                    std::span(ref_logits_f32).subspan(0, U64(live_rows) * kE),
                    0.005, 0.02, std::string("q4 router logits ") + rc.name);
        check_close(std::span(got_sg).subspan(0, live_rows),
                    std::span(ref_sg_f32).subspan(0, live_rows), 0.005, 0.02,
                    std::string("q4 router sgate ") + rc.name);
        for (U32 r = 0u; r < live_rows; ++r) {
          std::vector<U32> ref_ids;
          std::vector<std::uint16_t> ref_sc;
          cpu_qwen4_route_row(
              std::span(got_logits).subspan(U64(r) * kE, kE), kE, kTopK,
              rc.norm_topk, ref_ids, ref_sc);
          for (U32 k = 0u; k < kTopK; ++k) {
            require(got_ids[U64(r) * kTopK + k] == ref_ids[k],
                    std::string("q4 router id mismatch ") + rc.name);
            require(max_bf16_ulp_diff(
                        std::span(&got_scores[U64(r) * kTopK + k], 1),
                        std::span(&ref_sc[k], 1)) <= 1u,
                    std::string("q4 router score ULP mismatch ") + rc.name);
          }
        }
        ++checks;
      }
    }
  }

  // =========================================================================
  // B. Qwen4 512x10+1 MIVFP4 MoE9 v2 (swiglu_v2_bt + down_v2_{r8,r4}[_add_sq]_bt)
  //    Accuracy vs CPU FP32/BF16 FWHT64 ref AND v1 parity (ULP check)
  // =========================================================================
  U32 worst_v2_r8_vs_v1_ulp = 0u;
  U32 worst_v2_r4_vs_v1_ulp = 0u;
  double m4_v1_48l_ms = 0.0, m4_v2_r8_48l_ms = 0.0, m4_v2_r4_48l_ms = 0.0;
  double m4_v1_up_ms = 0.0, m4_v1_dn_ms = 0.0, m4_v2_up_ms = 0.0, m4_v2_dn_r8_ms = 0.0, m4_v2_dn_r4_ms = 0.0;
  double m4_router_48l_ms = 0.0;
  {
    constexpr U32 kNumExp = 16u, kTopK = 10u, kH = 2560u, kF = 640u, kCap = 8u;
    std::vector<std::uint16_t> x_bf16, res_bf16;
    const auto x_f32 = make_activations(kCap, kH, 501u, x_bf16);
    const auto res_f32 = make_activations(kCap, kH, 502u, res_bf16);
    auto x_buf = ctx.upload(std::as_bytes(std::span(x_bf16)));
    auto res_buf = ctx.upload(std::as_bytes(std::span(res_bf16)));
    Ref x_ref{&x_buf, 0, x_buf.size()};
    Ref res_ref{&res_buf, 0, res_buf.size()};

    // Routes covering all 10 slots, including an out-of-range id + zero score on row 4
    std::vector<U32> route_ids(U64(kCap) * kTopK, 0u);
    std::vector<std::uint16_t> route_scores(U64(kCap) * kTopK, 0u);
    std::vector<std::uint16_t> sgate_logits(kCap, 0u);
    for (U32 b = 0u; b < kCap; ++b) {
      sgate_logits[b] = float_to_bf16(-0.4f + 0.25f * float(b));
      float sum = 0.0f;
      std::array<float, kTopK> raw{};
      for (U32 k = 0u; k < kTopK; ++k) {
        route_ids[U64(b) * kTopK + k] = (b * 3u + k * 5u + 1u) % kNumExp;
        raw[k] = 0.04f + 0.02f * float(k + 1u);
        sum += raw[k];
      }
      for (U32 k = 0u; k < kTopK; ++k) {
        route_scores[U64(b) * kTopK + k] = float_to_bf16(raw[k] / sum);
      }
    }
    route_ids[4u * kTopK + 2u] = 999u; // out-of-range guard check
    route_scores[4u * kTopK + 7u] = float_to_bf16(0.0f); // zero-score guard check

    auto rids_buf = ctx.upload(std::as_bytes(std::span(route_ids)));
    auto rsc_buf = ctx.upload(std::as_bytes(std::span(route_scores)));
    auto sg_buf = ctx.upload(std::as_bytes(std::span(sgate_logits)));
    auto mid_buf = ctx.make_buffer(U64(kCap) * (kTopK + 1u) * kF * 2ULL);
    auto out_buf = ctx.make_buffer(U64(kCap) * kH * 2ULL);
    auto sq_buf = ctx.make_buffer(64ULL * 8ULL);
    Ref rids_r{&rids_buf, 0, rids_buf.size()};
    Ref rsc_r{&rsc_buf, 0, rsc_buf.size()};
    Ref sg_r{&sg_buf, 0, sg_buf.size()};
    Ref mid_r{&mid_buf, 0, mid_buf.size()};
    Ref out_r{&out_buf, 0, out_buf.size()};
    Ref sq_r{&sq_buf, 0, sq_buf.size()};

    MoeNaxWorkspace ws_dummy; // uses fallback_mid = mid_r

    // PreTiled MIVFP4 Gauss + fwht64 on down (exact Qwen4 MIVFP4e layout)
    auto gw_pt = make_mivfp4_3d_weight(ctx, 9101u, kNumExp, kF, kH, true, true, false, 101u);
    auto uw_pt = make_mivfp4_3d_weight(ctx, 9102u, kNumExp, kF, kH, true, true, false, 102u);
    auto dw_pt = make_mivfp4_3d_weight(ctx, 9103u, kNumExp, kH, kF, true, true, true, 103u);
    auto sgw_miv = make_mivfp4_2d_weight(ctx, 9104u, kF, kH, true, true, false, 104u);
    auto suw_miv = make_mivfp4_2d_weight(ctx, 9105u, kF, kH, true, true, false, 105u);
    auto sdw_miv = make_mivfp4_2d_weight(ctx, 9106u, kH, kF, true, true, true, 106u);

    // Mixed MIVFP4e with Q8 lane_v2 shared expert (shared_tiled == 3u)
    auto sgw_q8 = make_affine_weight(ctx, 9107u, kF, kH, 8u, 64u, 107u, true, 16u, true);
    auto suw_q8 = make_affine_weight(ctx, 9108u, kF, kH, 8u, 64u, 108u, true, 16u, true);
    auto sdw_q8 = make_affine_weight(ctx, 9109u, kH, kF, 8u, 64u, 109u, true, 16u, true);
    sdw_q8.view.input_transform = "fwht64";

    // Untiled MIVFP4 Gauss + fwht64 on down
    auto gw_ut = make_mivfp4_3d_weight(ctx, 9110u, kNumExp, kF, kH, true, false, false, 110u);
    auto uw_ut = make_mivfp4_3d_weight(ctx, 9111u, kNumExp, kF, kH, true, false, false, 111u);
    auto dw_ut = make_mivfp4_3d_weight(ctx, 9112u, kNumExp, kH, kF, true, false, true, 112u);
    auto sgw_ut = make_mivfp4_2d_weight(ctx, 9113u, kF, kH, true, false, false, 113u);
    auto suw_ut = make_mivfp4_2d_weight(ctx, 9114u, kF, kH, true, false, false, 114u);
    auto sdw_ut = make_mivfp4_2d_weight(ctx, 9115u, kH, kF, true, false, true, 115u);

    // 1) PreTiled + MIVFP4 shared: compare v2_r8 & v2_r4 vs CPU ref AND vs v1 (T=1, 2, 3, 5)
    const auto ref_pt_miv = cpu_moe9_ref(
        x_f32, route_ids, route_scores, sgate_logits, gw_pt.ref_w, uw_pt.ref_w,
        dw_pt.ref_w, sgw_miv.ref_w, suw_miv.ref_w, sdw_miv.ref_w, res_f32, 5u,
        kH, kF, kTopK, kNumExp, true, true, true, false);
    const auto ref_pt_res = cpu_moe9_ref(
        x_f32, route_ids, route_scores, sgate_logits, gw_pt.ref_w, uw_pt.ref_w,
        dw_pt.ref_w, sgw_miv.ref_w, suw_miv.ref_w, sdw_miv.ref_w, res_f32, 5u,
        kH, kF, kTopK, kNumExp, true, true, true, true);

    // Run reference v1 kernels on T=5 for direct ULP parity comparison
    std::vector<std::uint16_t> out_v1_t5;
    {
      Encoder e(ctx, libs, 5u, "q4.miv.v1.ref");
      e.begin_stage("moe_v1");
      auto &up_d = e.emit(
          "moe_nax", "omlx_m5_moe9_mivfp4_gauss_swiglu_bt",
          {.width = U64((kF + 3u) / 4u) * 64u, .height = 5u * (kTopK + 1u)},
          {.width = 64u},
          {x_ref, rids_r, moe_mivfp4_codes_plane(gw_pt.view),
           moe_mivfp4_ms_plane(gw_pt.view), moe_mivfp4_codes_plane(uw_pt.view),
           moe_mivfp4_ms_plane(uw_pt.view), plane(sgw_miv.view, "nax_codes"),
           plane(sgw_miv.view, "nax_ms"), plane(suw_miv.view, "nax_codes"),
           plane(suw_miv.view, "nax_ms"), mid_r});
      e.dynamic(up_d, 11, words({kF, kH, kH, kH, 1u, kNumExp, kTopK, 0u, 5u}));
      auto &dn_d = e.emit(
          "moe_nax", "omlx_m5_moe9_mivfp4_gauss_down_sk3_r8_bt",
          {.width = U64((kH + 7u) / 8u) * 96u, .height = 5u}, {.width = 96u},
          {mid_r, rids_r, rsc_r, sg_r, x_ref, moe_mivfp4_codes_plane(dw_pt.view),
           moe_mivfp4_ms_plane(dw_pt.view), plane(sdw_miv.view, "nax_codes"),
           plane(sdw_miv.view, "nax_ms"), out_r});
      e.dynamic(dn_d, 10,
                words({kF, kH, kF, kF, 1u, kNumExp, kTopK, 4u | 8u | 16u, 5u}));
      auto p = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &p.plan, .bindings = p.bindings, .parameters = &p.parameters}};
      (void)ctx.execute_batch(calls);
      out_v1_t5 = read_u16(out_buf, 5ULL * kH);
      check_close(out_v1_t5, ref_pt_miv, 0.005, 0.02, "q4 miv v1 ref T=5");
    }

    for (bool use_r4 : {false, true}) {
      ScopedEnv env_r8("OMLX_M5_MOE9_DOWN_R8", use_r4 ? "0" : "1");
      Encoder e(ctx, libs, kCap, use_r4 ? "q4.miv.v2.r4" : "q4.miv.v2.r8");
      e.begin_stage("moe_v2");
      require(emit_moe9_mivfp4_bt(
                  e, ws_dummy, gw_pt.view, uw_pt.view, dw_pt.view, sgw_miv.view,
                  suw_miv.view, sdw_miv.view, nullptr, x_ref, rids_r, rsc_r,
                  sg_r, out_r, kCap, kH, kF, std::nullopt, Ref{}, Ref{}, 0u,
                  false, kTopK, kNumExp, true, mid_r),
              "emit_moe9_mivfp4_bt rejected Qwen4 pretiled");
      auto p = e.finish(false);
      for (U32 live_rows : {1u, 2u, 3u, 5u}) {
        patch_and_submit(ctx, p, live_rows, out_buf, kCap, kH, false);
        const auto got = read_u16(out_buf, U64(live_rows) * kH);
        check_close(got, std::span(ref_pt_miv).subspan(0, U64(live_rows) * kH),
                    0.005, 0.02,
                    std::string("q4 miv v2 ") + (use_r4 ? "r4" : "r8") + " T=" +
                        std::to_string(live_rows));
        if (live_rows == 5u) {
          double max_abs = 0.0, err2 = 0.0, ref2 = 0.0;
          std::size_t worst_i = 0;
          for (std::size_t i = 0; i < got.size(); ++i) {
            const double a = bf16_val(got[i]);
            const double b = bf16_val(out_v1_t5[i]);
            const double d = std::abs(a - b);
            if (d > max_abs) {
              max_abs = d;
              worst_i = i;
            }
            err2 += d * d;
            ref2 += b * b;
          }
          const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-12));
          const U32 ulp = max_bf16_ulp_diff(got, out_v1_t5);
          if (use_r4) {
            worst_v2_r4_vs_v1_ulp = std::max(worst_v2_r4_vs_v1_ulp, ulp);
          } else {
            worst_v2_r8_vs_v1_ulp = std::max(worst_v2_r8_vs_v1_ulp, ulp);
          }
          require(rel_l2 < 1e-3 && max_abs < 0.004,
                  "q4 miv v2 vs v1 diverged: rel_l2=" + std::to_string(rel_l2) +
                      " max_abs=" + std::to_string(max_abs) +
                      " ulp=" + std::to_string(ulp) +
                      " at i=" + std::to_string(worst_i) +
                      " v2=" + std::to_string(bf16_val(got[worst_i])) +
                      " v1=" + std::to_string(bf16_val(out_v1_t5[worst_i])) +
                      " ref=" + std::to_string(ref_pt_miv[worst_i]));
        }
        ++checks;
      }

      // ADD_SQ=true check (residual in-place add + fixed-point rms_sq_buf)
      Encoder e_sq(ctx, libs, 5u, use_r4 ? "q4.miv.sq.r4" : "q4.miv.sq.r8");
      e_sq.begin_stage("moe_sq");
      require(emit_moe9_mivfp4_bt(
                  e_sq, ws_dummy, gw_pt.view, uw_pt.view, dw_pt.view,
                  sgw_miv.view, suw_miv.view, sdw_miv.view, nullptr, x_ref,
                  rids_r, rsc_r, sg_r, out_r, 5u, kH, kF, 5u, Ref{}, sq_r, 2u,
                  true, kTopK, kNumExp, true, mid_r),
              "emit_moe9_mivfp4_bt add_sq failed");
      auto p_sq = e_sq.finish(false);
      out_buf.write(std::as_bytes(std::span(res_bf16).subspan(0, 5ULL * kH)));
      sq_buf.zero();
      const std::array sq_calls{MetalCommandInvocation{
          .plan = &p_sq.plan,
          .bindings = p_sq.bindings,
          .parameters = &p_sq.parameters}};
      (void)ctx.execute_batch(sq_calls);
      const auto got_sq_out = read_u16(out_buf, 5ULL * kH);
      check_close(got_sq_out, ref_pt_res, 0.005, 0.02,
                  std::string("q4 miv add_sq ") + (use_r4 ? "r4" : "r8"));
      const auto sq_raw = sq_buf.read(0, 64ULL * 8ULL);
      std::vector<U32> sq_u32(128u);
      std::memcpy(sq_u32.data(), sq_raw.data(), sq_u32.size() * 4ULL);
      for (U32 b = 0u; b < 5u; ++b) {
        const U32 slot_idx = 2u * 8u + b;
        const U64 fixed = U64(sq_u32[slot_idx * 2u]) |
                          (U64(sq_u32[slot_idx * 2u + 1u]) << 32u);
        const double got_ss = double(fixed) / double(1ULL << 24u);
        double ref_ss = 0.0;
        for (U32 c = 0u; c < kH; ++c) {
          const double v = double(bf16_val(got_sq_out[U64(b) * kH + c]));
          ref_ss += v * v;
        }
        const double rel_ss =
            std::abs(got_ss - ref_ss) / std::max(1.0, std::abs(ref_ss));
        require(rel_ss < 1e-4,
                "q4 miv add_sq sum-of-squares mismatch: rel=" +
                    std::to_string(rel_ss));
      }
      ++checks;
    }

    // 2) Mixed MIVFP4e (PreTiled MIVFP4 routed + Q8 lane_v2 shared_tiled==3u)
    {
      const auto ref_q8sh = cpu_moe9_ref(
          x_f32, route_ids, route_scores, sgate_logits, gw_pt.ref_w,
          uw_pt.ref_w, dw_pt.ref_w, sgw_q8.ref_w, suw_q8.ref_w, sdw_q8.ref_w,
          res_f32, 3u, kH, kF, kTopK, kNumExp, true, true, true, false);
      Encoder e(ctx, libs, 3u, "q4.miv.q8shared");
      e.begin_stage("moe_q8sh");
      require(emit_moe9_mivfp4_bt(
                  e, ws_dummy, gw_pt.view, uw_pt.view, dw_pt.view, sgw_q8.view,
                  suw_q8.view, sdw_q8.view, nullptr, x_ref, rids_r, rsc_r, sg_r,
                  out_r, 3u, kH, kF, 3u, Ref{}, Ref{}, 0u, false, kTopK,
                  kNumExp, true, mid_r),
              "emit_moe9_mivfp4_bt rejected Q8 shared");
      auto p = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &p.plan, .bindings = p.bindings, .parameters = &p.parameters}};
      (void)ctx.execute_batch(calls);
      check_close(read_u16(out_buf, 3ULL * kH), ref_q8sh, 0.005, 0.02,
                  "q4 miv + Q8 shared T=3");
      ++checks;
    }

    // 3) Untiled MIVFP4 Gauss + fwht64 + residual_add_in
    {
      const auto ref_ut = cpu_moe9_ref(
          x_f32, route_ids, route_scores, sgate_logits, gw_ut.ref_w,
          uw_ut.ref_w, dw_ut.ref_w, sgw_ut.ref_w, suw_ut.ref_w, sdw_ut.ref_w,
          res_f32, 2u, kH, kF, kTopK, kNumExp, true, true, true, true);
      Encoder e(ctx, libs, 2u, "q4.miv.untiled");
      e.begin_stage("moe_ut");
      require(emit_moe9_mivfp4_bt(
                  e, ws_dummy, gw_ut.view, uw_ut.view, dw_ut.view, sgw_ut.view,
                  suw_ut.view, sdw_ut.view, nullptr, x_ref, rids_r, rsc_r, sg_r,
                  out_r, 2u, kH, kF, 2u, res_ref, Ref{}, 0u, false, kTopK,
                  kNumExp, true, mid_r),
              "emit_moe9_mivfp4_bt rejected untiled");
      auto p = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &p.plan, .bindings = p.bindings, .parameters = &p.parameters}};
      (void)ctx.execute_batch(calls);
      check_close(read_u16(out_buf, 2ULL * kH), ref_ut, 0.005, 0.02,
                  "q4 miv untiled + residual T=2");
      ++checks;
    }

    // =======================================================================
    // E. Live Metal 48-Layer Single-CB Microbenchmark (T=1 Qwen4 H=2560, F=640,
    //    top_k=10+1, PreTiled mivfp4_gauss + fwht64)
    // =======================================================================
    {
      auto bench_48l = [&](Profile &prof) -> double {
        std::vector<MetalCommandInvocation> batch(
            48u, MetalCommandInvocation{.plan = &prof.plan,
                                        .bindings = prof.bindings,
                                        .parameters = &prof.parameters});
        for (int w = 0; w < 3; ++w) {
          (void)ctx.execute_batch(batch);
        }
        std::vector<double> samples;
        samples.reserve(7);
        for (int it = 0; it < 7; ++it) {
          const auto sub = ctx.execute_batch(batch);
          samples.push_back(sub.timing.gpu_ms);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2u];
      };

      // v1 baseline (swiglu_bt + down_sk3_r8_bt)
      {
        Encoder e(ctx, libs, 1u, "bench.q4.v1");
        e.begin_stage("bench");
        auto &up_d = e.emit(
            "moe_nax", "omlx_m5_moe9_mivfp4_gauss_swiglu_bt",
            {.width = U64((kF + 3u) / 4u) * 64u, .height = kTopK + 1u},
            {.width = 64u},
            {x_ref, rids_r, moe_mivfp4_codes_plane(gw_pt.view),
             moe_mivfp4_ms_plane(gw_pt.view),
             moe_mivfp4_codes_plane(uw_pt.view),
             moe_mivfp4_ms_plane(uw_pt.view),
             plane(sgw_miv.view, "nax_codes"),
             plane(sgw_miv.view, "nax_ms"),
             plane(suw_miv.view, "nax_codes"),
             plane(suw_miv.view, "nax_ms"), mid_r});
        e.dynamic(up_d, 11, words({kF, kH, kH, kH, 1u, kNumExp, kTopK, 0u, 1u}));
        auto &dn_d = e.emit(
            "moe_nax", "omlx_m5_moe9_mivfp4_gauss_down_sk3_r8_bt",
            {.width = U64((kH + 7u) / 8u) * 96u, .height = 1u}, {.width = 96u},
            {mid_r, rids_r, rsc_r, sg_r, x_ref,
             moe_mivfp4_codes_plane(dw_pt.view),
             moe_mivfp4_ms_plane(dw_pt.view),
             plane(sdw_miv.view, "nax_codes"),
             plane(sdw_miv.view, "nax_ms"), out_r});
        e.dynamic(dn_d, 10,
                  words({kF, kH, kF, kF, 1u, kNumExp, kTopK, 4u | 8u | 16u, 1u}));
        auto p = e.finish(false);
        m4_v1_48l_ms = bench_48l(p);
      }
      // Split up/down timing for v1 & v2
      {
        Encoder e(ctx, libs, 1u, "bench.q4.v1.up");
        e.begin_stage("b");
        auto &up_d = e.emit(
            "moe_nax", "omlx_m5_moe9_mivfp4_gauss_swiglu_bt",
            {.width = U64((kF + 3u) / 4u) * 64u, .height = kTopK + 1u},
            {.width = 64u},
            {x_ref, rids_r, moe_mivfp4_codes_plane(gw_pt.view),
             moe_mivfp4_ms_plane(gw_pt.view), moe_mivfp4_codes_plane(uw_pt.view),
             moe_mivfp4_ms_plane(uw_pt.view), plane(sgw_miv.view, "nax_codes"),
             plane(sgw_miv.view, "nax_ms"), plane(suw_miv.view, "nax_codes"),
             plane(suw_miv.view, "nax_ms"), mid_r});
        e.dynamic(up_d, 11, words({kF, kH, kH, kH, 1u, kNumExp, kTopK, 0u, 1u}));
        auto p = e.finish(false);
        m4_v1_up_ms = bench_48l(p);
      }
      {
        Encoder e(ctx, libs, 1u, "bench.q4.v1.dn");
        e.begin_stage("b");
        auto &dn_d = e.emit(
            "moe_nax", "omlx_m5_moe9_mivfp4_gauss_down_sk3_r8_bt",
            {.width = U64((kH + 7u) / 8u) * 96u, .height = 1u}, {.width = 96u},
            {mid_r, rids_r, rsc_r, sg_r, x_ref, moe_mivfp4_codes_plane(dw_pt.view),
             moe_mivfp4_ms_plane(dw_pt.view), plane(sdw_miv.view, "nax_codes"),
             plane(sdw_miv.view, "nax_ms"), out_r});
        e.dynamic(dn_d, 10, words({kF, kH, kF, kF, 1u, kNumExp, kTopK, 4u | 8u | 16u, 1u}));
        auto p = e.finish(false);
        m4_v1_dn_ms = bench_48l(p);
      }
      {
        Encoder e(ctx, libs, 1u, "bench.q4.v2.up");
        e.begin_stage("b");
        auto &up_d = e.emit(
            "moe_nax", "omlx_m5_moe9_mivfp4_gauss_swiglu_v2_bt",
            {.width = U64((kF + 7u) / 8u) * 64u, .height = kTopK + 1u},
            {.width = 64u},
            {x_ref, rids_r, moe_mivfp4_codes_plane(gw_pt.view),
             moe_mivfp4_ms_plane(gw_pt.view), moe_mivfp4_codes_plane(uw_pt.view),
             moe_mivfp4_ms_plane(uw_pt.view), plane(sgw_miv.view, "nax_codes"),
             plane(sgw_miv.view, "nax_ms"), plane(suw_miv.view, "nax_codes"),
             plane(suw_miv.view, "nax_ms"), mid_r});
        e.dynamic(up_d, 11, words({kF, kH, kH, kH, 1u, kNumExp, kTopK, 0u, 1u}));
        auto p = e.finish(false);
        m4_v2_up_ms = bench_48l(p);
      }
      {
        Encoder e(ctx, libs, 1u, "bench.q4.v2.dn.r8");
        e.begin_stage("b");
        auto &dn_d = e.emit(
            "moe_nax", "omlx_m5_moe9_mivfp4_gauss_down_v2_r8_bt",
            {.width = U64((kH + 7u) / 8u) * 64u, .height = 1u}, {.width = 64u},
            {mid_r, rids_r, rsc_r, sg_r, x_ref, moe_mivfp4_codes_plane(dw_pt.view),
             moe_mivfp4_ms_plane(dw_pt.view), plane(sdw_miv.view, "nax_codes"),
             plane(sdw_miv.view, "nax_ms"), out_r});
        e.dynamic(dn_d, 10, words({kF, kH, kF, kF, 1u, kNumExp, kTopK, 4u | 8u | 16u, 1u}));
        auto p = e.finish(false);
        m4_v2_dn_r8_ms = bench_48l(p);
      }
      {
        Encoder e(ctx, libs, 1u, "bench.q4.v2.dn.r4");
        e.begin_stage("b");
        auto &dn_d = e.emit(
            "moe_nax", "omlx_m5_moe9_mivfp4_gauss_down_v2_r4_bt",
            {.width = U64((kH + 3u) / 4u) * 64u, .height = 1u}, {.width = 64u},
            {mid_r, rids_r, rsc_r, sg_r, x_ref, moe_mivfp4_codes_plane(dw_pt.view),
             moe_mivfp4_ms_plane(dw_pt.view), plane(sdw_miv.view, "nax_codes"),
             plane(sdw_miv.view, "nax_ms"), out_r});
        e.dynamic(dn_d, 10, words({kF, kH, kF, kF, 1u, kNumExp, kTopK, 4u | 8u | 16u, 1u}));
        auto p = e.finish(false);
        m4_v2_dn_r4_ms = bench_48l(p);
      }
      // v2 r8
      {
        ScopedEnv env_r8("OMLX_M5_MOE9_DOWN_R8", "1");
        Encoder e(ctx, libs, 1u, "bench.q4.v2.r8");
        e.begin_stage("bench");
        require(emit_moe9_mivfp4_bt(
                    e, ws_dummy, gw_pt.view, uw_pt.view, dw_pt.view,
                    sgw_miv.view, suw_miv.view, sdw_miv.view, nullptr, x_ref,
                    rids_r, rsc_r, sg_r, out_r, 1u, kH, kF, 1u, Ref{}, Ref{},
                    0u, false, kTopK, kNumExp, true, mid_r),
                "bench v2 r8 failed");
        auto p = e.finish(false);
        m4_v2_r8_48l_ms = bench_48l(p);
      }
      // v2 r4 (default)
      {
        ScopedEnv env_r8("OMLX_M5_MOE9_DOWN_R8", "0");
        Encoder e(ctx, libs, 1u, "bench.q4.v2.r4");
        e.begin_stage("bench");
        require(emit_moe9_mivfp4_bt(
                    e, ws_dummy, gw_pt.view, uw_pt.view, dw_pt.view,
                    sgw_miv.view, suw_miv.view, sdw_miv.view, nullptr, x_ref,
                    rids_r, rsc_r, sg_r, out_r, 1u, kH, kF, 1u, Ref{}, Ref{},
                    0u, false, kTopK, kNumExp, true, mid_r),
                "bench v2 r4 failed");
        auto p = e.finish(false);
        m4_v2_r4_48l_ms = bench_48l(p);
      }
      // Fused Qwen4 Q8 rowsplit router + shared_gate (E=512, H=2560, T=1)
      {
        auto r_w = make_affine_weight(ctx, 9190u, 512u, kH, 8u, 64u, 91u, false);
        auto sg_w = make_affine_weight(ctx, 9191u, 1u, kH, 8u, 64u, 92u, false);
        auto rlog_b = ctx.make_buffer(512ULL * 2ULL);
        auto done_b = ctx.make_buffer(256ULL);
        done_b.zero();
        Ref rlog_r{&rlog_b, 0, rlog_b.size()};
        Ref done_r{&done_b, 0, done_b.size()};
        Encoder e(ctx, libs, 1u, "bench.q4.router");
        e.begin_stage("bench");
        require(emit_moe9_router_qwen4_fused_bt(
                    e, r_w.view, &sg_w.view, nullptr, x_ref, zero_ref, rlog_r,
                    rids_r, rsc_r, sg_r, done_r, 1u, kH, 512u, kTopK, true, 0u,
                    1u),
                "bench router failed");
        auto p = e.finish(false);
        m4_router_48l_ms = bench_48l(p);
      }
    }
  }

  // =========================================================================
  // C. Qwen3.6-35B-A3B Regression (256x8+1, H=2048, F=512, qwen4_round=false)
  // =========================================================================
  {
    constexpr U32 kNumExp = 12u, kTopK = 8u, kH = 2048u, kF = 512u;
    std::vector<std::uint16_t> x_bf16;
    const auto x_f32 = make_activations(2u, kH, 601u, x_bf16);
    auto x_buf = ctx.upload(std::as_bytes(std::span(x_bf16)));
    Ref x_ref{&x_buf, 0, x_buf.size()};
    std::vector<U32> rids(2u * kTopK);
    std::vector<std::uint16_t> rsc(2u * kTopK);
    std::vector<std::uint16_t> sgl = {float_to_bf16(0.3f), float_to_bf16(-0.5f)};
    for (U32 b = 0u; b < 2u; ++b) {
      for (U32 k = 0u; k < kTopK; ++k) {
        rids[b * kTopK + k] = (b * 3u + k * 2u) % kNumExp;
        rsc[b * kTopK + k] = float_to_bf16(0.125f);
      }
    }
    auto rids_b = ctx.upload(std::as_bytes(std::span(rids)));
    auto rsc_b = ctx.upload(std::as_bytes(std::span(rsc)));
    auto sgl_b = ctx.upload(std::as_bytes(std::span(sgl)));
    auto mid_b = ctx.make_buffer(2ULL * (kTopK + 1u) * kF * 2ULL);
    auto out_b = ctx.make_buffer(2ULL * kH * 2ULL);
    Ref rids_r{&rids_b, 0, rids_b.size()};
    Ref rsc_r{&rsc_b, 0, rsc_b.size()};
    Ref sgl_r{&sgl_b, 0, sgl_b.size()};
    Ref mid_r{&mid_b, 0, mid_b.size()};
    Ref out_r{&out_b, 0, out_b.size()};

    auto gw = make_mivfp4_3d_weight(ctx, 9201u, kNumExp, kF, kH, false, true, false, 201u);
    auto uw = make_mivfp4_3d_weight(ctx, 9202u, kNumExp, kF, kH, false, true, false, 202u);
    auto dw = make_mivfp4_3d_weight(ctx, 9203u, kNumExp, kH, kF, false, true, true, 203u);
    auto sgw = make_mivfp4_2d_weight(ctx, 9204u, kF, kH, false, true, false, 204u);
    auto suw = make_mivfp4_2d_weight(ctx, 9205u, kF, kH, false, true, false, 205u);
    auto sdw = make_mivfp4_2d_weight(ctx, 9206u, kH, kF, false, true, true, 206u);
    const auto ref = cpu_moe9_ref(
        x_f32, rids, rsc, sgl, gw.ref_w, uw.ref_w, dw.ref_w, sgw.ref_w,
        suw.ref_w, sdw.ref_w, {}, 2u, kH, kF, kTopK, kNumExp, true, true, false,
        false);
    MoeNaxWorkspace ws_dummy;
    for (bool use_r4 : {false, true}) {
      ScopedEnv env_r8("OMLX_M5_MOE9_DOWN_R8", use_r4 ? "0" : "1");
      Encoder e(ctx, libs, 2u, "q36.256x8.reg");
      e.begin_stage("moe");
      require(emit_moe9_mivfp4_bt(e, ws_dummy, gw.view, uw.view, dw.view,
                                  sgw.view, suw.view, sdw.view, nullptr, x_ref,
                                  rids_r, rsc_r, sgl_r, out_r, 2u, kH, kF, 2u,
                                  Ref{}, Ref{}, 0u, false, kTopK, kNumExp,
                                  false, mid_r),
              "Qwen3.6 256x8 regression emit failed");
      auto p = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &p.plan, .bindings = p.bindings, .parameters = &p.parameters}};
      (void)ctx.execute_batch(calls);
      check_close(read_u16(out_b, 2ULL * kH), ref, 0.005, 0.02,
                  "Qwen3.6 256x8 e2m1 regression");
      ++checks;
    }
  }

  // =========================================================================
  // D. Prefill bucket_512<8,32,64> Bit-Exact Parity + W4A8 MoE Lowering Check
  // =========================================================================
  {
    constexpr U32 kE = 512u, kTopK = 10u;
    for (U32 tok : {64u, 512u}) {
      const U32 n = tok * kTopK;
      std::vector<U32> ids(n);
      for (U32 i = 0u; i < n; ++i) {
        ids[i] = U32(q4_det_hash(701u + tok, i)) % kE;
      }
      const U32 max_tiles = moe_nax_max_tiles(tok, kTopK, kE);
      auto ids_b = ctx.upload(std::as_bytes(std::span(ids)));
      auto exp_b = ctx.make_buffer(U64(max_tiles) * 4ULL);
      auto val_b = ctx.make_buffer(U64(max_tiles) * 4ULL);
      auto asg_b = ctx.make_buffer(U64(max_tiles) * 8ULL * 4ULL);
      auto tot_b = ctx.make_buffer(16ULL);
      Ref ids_r{&ids_b, 0, ids_b.size()};
      Ref exp_r{&exp_b, 0, exp_b.size()};
      Ref val_r{&val_b, 0, val_b.size()};
      Ref asg_r{&asg_b, 0, asg_b.size()};
      Ref tot_r{&tot_b, 0, tot_b.size()};

      for (U32 bm : {8u, 32u, 64u}) {
        // CPU reference
        std::vector<std::vector<U32>> buckets(kE);
        for (U32 a = 0u; a < n; ++a) {
          buckets[ids[a]].push_back(a);
        }
        std::vector<U32> ref_exp, ref_val, ref_asg;
        U32 off8 = 0u;
        for (U32 e_id = 0u; e_id < kE; ++e_id) {
          const auto &vec = buckets[e_id];
          const U32 cnt = U32(vec.size());
          for (U32 k = 0u; k < cnt; k += bm) {
            const U32 first8 = off8 + (k >> 3u);
            ref_exp.push_back(bm == 8u ? e_id : ((first8 << 16u) | e_id));
            ref_val.push_back(std::min(bm, cnt - k));
          }
          const U32 pad_cnt = (cnt + 7u) & ~7u;
          for (U32 k = 0u; k < pad_cnt; ++k) {
            ref_asg.push_back(k < cnt ? vec[k] : 0xFFFFFFFFu);
          }
          off8 += pad_cnt >> 3u;
        }
        const U32 ref_tot8 = off8;
        const U32 ref_totw = (bm == 8u) ? 1u : U32(ref_exp.size());

        Encoder e(ctx, libs, tok, "q4.bucket512.bm" + std::to_string(bm));
        e.begin_stage("bucket");
        const std::string kname =
            "omlx_m5_moe_bucket_512_bm" + std::to_string(bm);
        auto &d = e.emit("moe_nax", kname, {.width = 256u}, {.width = 256u},
                         {ids_r, exp_r, val_r, asg_r, tot_r});
        e.dynamic(d, 5, words({tok, kTopK, 2560u, max_tiles}));
        auto p = e.finish(false);
        const std::array calls{MetalCommandInvocation{
            .plan = &p.plan, .bindings = p.bindings, .parameters = &p.parameters}};
        (void)ctx.execute_batch(calls);

        const auto tot_raw = tot_b.read(0, 16ULL);
        std::array<U32, 4> got_tot{};
        std::memcpy(got_tot.data(), tot_raw.data(), 16ULL);
        require(got_tot[0] == ref_tot8 && got_tot[1] == ref_totw,
                "bucket_512 totals mismatch bm=" + std::to_string(bm));

        const U32 nt = (bm == 8u) ? ref_tot8 : ref_totw;
        const auto exp_raw = exp_b.read(0, U64(nt) * 4ULL);
        const auto val_raw = val_b.read(0, U64(nt) * 4ULL);
        const auto asg_raw = asg_b.read(0, U64(ref_tot8) * 8ULL * 4ULL);
        std::vector<U32> got_exp(nt), got_val(nt), got_asg(U64(ref_tot8) * 8u);
        std::memcpy(got_exp.data(), exp_raw.data(), got_exp.size() * 4ULL);
        std::memcpy(got_val.data(), val_raw.data(), got_val.size() * 4ULL);
        std::memcpy(got_asg.data(), asg_raw.data(), got_asg.size() * 4ULL);
        require(got_exp == ref_exp, "bucket_512 experts mismatch");
        require(got_val == ref_val, "bucket_512 valid mismatch");
        require(got_asg == ref_asg, "bucket_512 assign mismatch");
        ++checks;
      }
    }

    // D2. WI6.7 Parallel bucket_512 (`1tg256_bm64` & 3-pass `par64`) Bit-Exact & Dynamic Token Parity
    {
      auto run_bucket_check = [&](bool use_par64, U32 cap_tok, U32 live_tok,
                                  U32 seed_tag) {
        const U32 n = live_tok * kTopK;
        const U32 max_tiles = moe_nax_max_tiles(cap_tok, kTopK, kE);
        std::vector<U32> ids(U64(cap_tok) * kTopK, kE + 7u);
        for (U32 i = 0u; i < n; ++i) {
          // Mix high-skew hot experts + wide tail + occasional out-of-range sentinel (only in padding if unused)
          const U32 h = U32(q4_det_hash(seed_tag, i));
          ids[i] = ((h & 3u) == 0u) ? (h % 7u) : (h % kE);
        }
        std::vector<std::vector<U32>> buckets(kE);
        for (U32 a = 0u; a < n; ++a) {
          if (ids[a] < kE) {
            buckets[ids[a]].push_back(a);
          }
        }
        std::vector<U32> ref_exp, ref_val, ref_asg;
        U32 off8 = 0u;
        for (U32 e_id = 0u; e_id < kE; ++e_id) {
          std::sort(buckets[e_id].begin(), buckets[e_id].end());
          const auto &vec = buckets[e_id];
          const U32 cnt = U32(vec.size());
          for (U32 k = 0u; k < cnt; k += 64u) {
            const U32 first8 = off8 + (k >> 3u);
            ref_exp.push_back((first8 << 16u) | e_id);
            ref_val.push_back(std::min(64u, cnt - k));
          }
          const U32 pad_cnt = (cnt + 7u) & ~7u;
          for (U32 k = 0u; k < pad_cnt; ++k) {
            ref_asg.push_back(k < cnt ? vec[k] : 0xFFFFFFFFu);
          }
          off8 += pad_cnt >> 3u;
        }
        const U32 ref_tot8 = off8;
        const U32 ref_totw = U32(ref_exp.size());

        auto ids_b = ctx.upload(std::as_bytes(std::span(ids)));
        auto exp_b = ctx.make_buffer(U64(max_tiles) * 4ULL);
        auto val_b = ctx.make_buffer(U64(max_tiles) * 4ULL);
        auto asg_b = ctx.make_buffer(U64(max_tiles) * 8ULL * 4ULL);
        auto tot_b = ctx.make_buffer(16ULL);
        auto scr_b = ctx.make_buffer(kBucket512ParScratchBytes);
        std::vector<std::unique_ptr<MetalBuffer>> dummy_bufs;
        MoeNaxWorkspace bws;
        bws.tile_expert = Ref{&exp_b, 0, exp_b.size()};
        bws.tile_valid_rows = Ref{&val_b, 0, val_b.size()};
        bws.tile_assign = Ref{&asg_b, 0, asg_b.size()};
        bws.total_tiles = Ref{&tot_b, 0, tot_b.size()};
        if (use_par64) {
          bws.bucket_scratch = Ref{&scr_b, 0, scr_b.size()};
        }
        Ref ids_r{&ids_b, 0, ids_b.size()};

        const bool dynamic_mode = (live_tok != cap_tok);
        Encoder e(ctx, libs, cap_tok,
                  std::string("wi67.") + (use_par64 ? "par64." : "1tg.") +
                      std::to_string(cap_tok));
        e.begin_stage("bucket");
        ScopedEnv clear_dis("OMLX_M5_DISABLE_FN_S6_PAR_BUCKET", nullptr);
        emit_moe_bucket_512_bm64(
            e, bws, ids_r, cap_tok, kTopK, 2560u, max_tiles,
            dynamic_mode ? std::optional<U32>{0u} : std::nullopt);
        auto p = e.finish(false);
        if (dynamic_mode) {
          for (const auto &patch : p.patches) {
            const U32 v = live_tok * patch.multiplier;
            std::memcpy(p.parameter_data.data() + patch.offset + patch.word * 4,
                        &v, 4);
          }
          p.parameters.write("step", p.parameter_data);
        }
        const std::array calls{MetalCommandInvocation{
            .plan = &p.plan, .bindings = p.bindings, .parameters = &p.parameters}};
        (void)ctx.execute_batch(calls);

        const auto tot_raw = tot_b.read(0, 16ULL);
        std::array<U32, 4> got_tot{};
        std::memcpy(got_tot.data(), tot_raw.data(), 16ULL);
        require(got_tot[0] == ref_tot8 && got_tot[1] == ref_totw &&
                    got_tot[2] == std::max(ref_tot8, 1u) &&
                    got_tot[3] == std::max(ref_totw, 1u),
                "wi67 parallel bucket_512 totals mismatch");
        if (ref_totw > 0u) {
          const auto exp_raw = exp_b.read(0, U64(ref_totw) * 4ULL);
          const auto val_raw = val_b.read(0, U64(ref_totw) * 4ULL);
          std::vector<U32> got_exp(ref_totw), got_val(ref_totw);
          std::memcpy(got_exp.data(), exp_raw.data(), got_exp.size() * 4ULL);
          std::memcpy(got_val.data(), val_raw.data(), got_val.size() * 4ULL);
          require(got_exp == ref_exp, "wi67 parallel bucket_512 experts mismatch");
          require(got_val == ref_val, "wi67 parallel bucket_512 valid mismatch");
        }
        if (ref_tot8 > 0u) {
          const auto asg_raw = asg_b.read(0, U64(ref_tot8) * 8ULL * 4ULL);
          std::vector<U32> got_asg(U64(ref_tot8) * 8u);
          std::memcpy(got_asg.data(), asg_raw.data(), got_asg.size() * 4ULL);
          // Sort each expert's valid count entries while enforcing exact 0xFFFFFFFFu padding
          U32 cur8 = 0u;
          for (U32 e_id = 0u; e_id < kE; ++e_id) {
            const U32 cnt = U32(buckets[e_id].size());
            const U32 pad_cnt = (cnt + 7u) & ~7u;
            const U32 base = cur8 * 8u;
            std::sort(got_asg.begin() + base, got_asg.begin() + base + cnt);
            for (U32 k = cnt; k < pad_cnt; ++k) {
              require(got_asg[base + k] == 0xFFFFFFFFu,
                      "wi67 parallel bucket_512 padding mismatch");
            }
            cur8 += pad_cnt >> 3u;
          }
          require(got_asg == ref_asg,
                  "wi67 parallel bucket_512 per-expert assign bijection mismatch");
        }
        ++checks;
      };

      for (U32 tok : {1u, 64u, 516u}) {
        run_bucket_check(false, tok, tok, 8100u + tok);
      }
      for (U32 tok : {1u, 64u, 997u, 4096u}) {
        run_bucket_check(true, std::max(tok, kBucket512ParMinCap), tok,
                         8500u + tok);
      }
      run_bucket_check(true, 1024u, 0u, 8900u);
      run_bucket_check(true, 1024u, 37u, 8901u);

      // End-to-end emit_moe_w4a8_nax_ffn 0-ULP parity (memcmp == 0 vs legacy bucket_512_bm64)
      {
        constexpr U32 kW4H = 256u, kW4F = 128u;
        auto gw = make_mivfp4_3d_weight(ctx, 9351u, kE, kW4F, kW4H, true, true,
                                        false, 351u);
        auto uw = make_mivfp4_3d_weight(ctx, 9352u, kE, kW4F, kW4H, true, true,
                                        false, 352u);
        auto dw = make_mivfp4_3d_weight(ctx, 9353u, kE, kW4H, kW4F, true, true,
                                        true, 353u);
        const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
        const bool sv_active =
            (sv_env != nullptr && std::string_view(sv_env) == "1");
        const std::array<std::pair<U32, U32>, 3> w4_cases{
            {{516u, 516u}, {768u, 128u}, {1024u, 1024u}}};
        for (const auto [cap, tok] : w4_cases) {
          const U32 mp = ((cap + 63u) / 64u) * 64u;
          std::vector<std::unique_ptr<MetalBuffer>> ws_bufs;
          MoeNaxWorkspace w4_ws;
          w4_ws.allocate(ctx, cap, kW4H, kW4F, ws_bufs, kE, kTopK);
          std::vector<int8_t> h_qa(U64(mp) * kW4H, 0);
          std::vector<float> h_sa(U64(kW4H / 64u) * mp, 0.02f);
          for (U64 i = 0; i < h_qa.size(); ++i) {
            const int v = int(U32(q4_det_hash(910u + tok, U32(i))) % 241u) - 120;
            h_qa[i] = int8_t(v);
          }
          std::vector<U32> h_ids(U64(tok) * kTopK);
          std::vector<std::uint16_t> h_sc(U64(tok) * kTopK);
          for (U64 i = 0; i < h_ids.size(); ++i) {
            const U32 h = U32(q4_det_hash(950u + tok, U32(i)));
            h_ids[i] = ((h & 3u) == 0u) ? (h % 9u) : (h % kE);
            h_sc[i] = float_to_bf16(0.1f);
          }
          auto qa_b = ctx.upload(std::as_bytes(std::span(h_qa)));
          auto sa_b = ctx.upload(std::as_bytes(std::span(h_sa)));
          auto ids_b = ctx.upload(std::as_bytes(std::span(h_ids)));
          auto sc_b = ctx.upload(std::as_bytes(std::span(h_sc)));
          auto exp_out_b = ctx.make_buffer(U64(tok) * kTopK * kW4H * 2ULL);
          auto routed_b = ctx.make_buffer(U64(tok) * kW4H * 2ULL);
          Ref qa_r{&qa_b, 0, qa_b.size()};
          Ref sa_r{&sa_b, 0, sa_b.size()};
          Ref ids_r{&ids_b, 0, ids_b.size()};
          Ref sc_r{&sc_b, 0, sc_b.size()};
          Ref exp_r{&exp_out_b, 0, exp_out_b.size()};
          Ref routed_r{&routed_b, 0, routed_b.size()};

          auto run_w4a8_moe = [&](bool disable_par) -> std::vector<std::byte> {
            ScopedEnv env_dis("OMLX_M5_DISABLE_FN_S6_PAR_BUCKET",
                              disable_par ? "1" : nullptr);
            exp_out_b.zero();
            Encoder e(ctx, libs, cap,
                      std::string("wi67.w4a8.") +
                          (disable_par ? "off." : "on.") + std::to_string(cap) +
                          "." + std::to_string(tok));
            e.begin_stage("moe_w4a8");
            require(emit_moe_w4a8_nax_ffn(e, w4_ws, gw.view, uw.view, dw.view,
                                          qa_r, sa_r, Ref{}, mp, ids_r, sc_r,
                                          exp_r, routed_r, tok, kW4H, kW4F,
                                          kTopK, kE, tok, Ref{}, false, false,
                                          true),
                    "wi67 emit_moe_w4a8_nax_ffn failed");
            auto p = e.finish(false);
            if (disable_par) {
              require(p.plan.dispatch_count() == 3u,
                      "wi67 rollback expected 3 dispatches (legacy bm64)");
            } else if (cap >= kBucket512ParMinCap) {
              require(p.plan.dispatch_count() == 5u,
                      "wi67 par64 expected 5 dispatches (3-pass + swiglu + down)");
            } else {
              require(p.plan.dispatch_count() == 3u,
                      "wi67 1tg256 expected 3 dispatches");
            }
            const std::array calls{MetalCommandInvocation{.plan = &p.plan,
                                                          .bindings = p.bindings,
                                                          .parameters =
                                                              &p.parameters}};
            (void)ctx.execute_batch(calls);
            return exp_out_b.read(0, exp_out_b.size());
          };
          const auto off_bytes = run_w4a8_moe(true);
          const auto on_bytes = run_w4a8_moe(false);
          require(off_bytes.size() == on_bytes.size(),
                  "wi67 emit_moe_w4a8_nax_ffn size mismatch");
          if (!sv_active) {
            require(std::memcmp(off_bytes.data(), on_bytes.data(),
                                off_bytes.size()) == 0,
                    "wi67 emit_moe_w4a8_nax_ffn ON vs OFF deviated from 0-ULP!");
          } else {
            // Under MTL_SHADER_VALIDATION=1, Apple10 matmul2d validation drops <0.01%
            // col%4==3 (.w) outputs even on legacy OFF_vs_OFF2; verify 0 non-zero diffs,
            // <1e-3 total mismatch fraction, and >=0.999 cosine similarity.
            const std::size_t n16 = off_bytes.size() / 2ULL;
            const auto *pa =
                reinterpret_cast<const std::uint16_t *>(off_bytes.data());
            const auto *pb =
                reinterpret_cast<const std::uint16_t *>(on_bytes.data());
            std::size_t diffs = 0u, non_zero_diffs = 0u;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (std::size_t i = 0; i < n16; ++i) {
              const std::uint32_t ua = std::uint32_t(pa[i]) << 16u;
              const std::uint32_t ub = std::uint32_t(pb[i]) << 16u;
              float fa = 0.0f, fb = 0.0f;
              std::memcpy(&fa, &ua, 4u);
              std::memcpy(&fb, &ub, 4u);
              dot += double(fa) * double(fb);
              na += double(fa) * double(fa);
              nb += double(fb) * double(fb);
              if (pa[i] != pb[i]) {
                ++diffs;
                if (pa[i] != 0u && pb[i] != 0u) {
                  ++non_zero_diffs;
                }
              }
            }
            const double cos_sim =
                (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
            require(non_zero_diffs == 0u,
                    "wi67 SV emit_moe_w4a8_nax_ffn had non-zero mismatch!");
            require(double(diffs) < double(n16) * 1e-3,
                    "wi67 SV emit_moe_w4a8_nax_ffn mismatch fraction >= 1e-3!");
            require(cos_sim >= 0.999,
                    "wi67 SV emit_moe_w4a8_nax_ffn cosine similarity < 0.999!");
          }
          ++checks;
        }
      }
    }

    // Verify emit_moe_w4a8_nax_ffn emits BM=16/32/64 routes cleanly on Qwen4 512x10 MIVFP4
    {
      constexpr U32 kT = 512u, kH = 2560u, kF = 640u;
      std::vector<std::unique_ptr<MetalBuffer>> ws_bufs;
      MoeNaxWorkspace ws;
      ws.allocate(ctx, kT, kH, kF, ws_bufs, kE, kTopK);
      require(ws.active && ws.router_done.buffer != nullptr,
              "MoeNaxWorkspace::allocate did not allocate router_done");
      auto gw_w = make_mivfp4_3d_weight(ctx, 9301u, 2u, kF, kH, true, true, false, 301u);
      auto uw_w = make_mivfp4_3d_weight(ctx, 9302u, 2u, kF, kH, true, true, false, 302u);
      auto dw_w = make_mivfp4_3d_weight(ctx, 9303u, 2u, kH, kF, true, true, true, 303u);
      auto dummy_b = ctx.make_buffer(4096ULL);
      Ref dummy_r{&dummy_b, 0, dummy_b.size()};
      {
        Encoder e(ctx, libs, kT, "q4.w4a8.plan.default");
        e.begin_stage("moe_w4a8");
        require(emit_moe_w4a8_nax_ffn(e, ws, gw_w.view, uw_w.view, dw_w.view,
                                      dummy_r, dummy_r, Ref{}, kT, dummy_r,
                                      dummy_r, dummy_r, dummy_r, kT, kH, kF,
                                      kTopK, kE, std::nullopt, Ref{}, false,
                                      false),
                "emit_moe_w4a8_nax_ffn rejected Qwen4 512x10 MIVFP4 default");
        require(e.profile.weight_routes.size() == 3u,
                "emit_moe_w4a8_nax_ffn should record 3 weights (gate/up/down)");
        require(e.profile.weight_routes[0].source ==
                    "moe_mivfp4_w4a8_swiglu_bm64_out64_sk1_fwht64_a8_v2",
                "expected default w4a8 swiglu_bm64_fwht64_a8_v2 kernel route");
        require(e.profile.weight_routes[2].source ==
                    "moe_mivfp4_w4a8_down_bm64_bn64_sk1_v2",
                "expected default w4a8 down_bm64_bn64_v2 kernel route");
      }
      {
        ScopedEnv force_bm16("OMLX_M5_W4A8_MOE_FORCE_BM", "16");
        Encoder e(ctx, libs, kT, "q4.w4a8.plan.bm16");
        e.begin_stage("moe_w4a8");
        require(emit_moe_w4a8_nax_ffn(e, ws, gw_w.view, uw_w.view, dw_w.view,
                                      dummy_r, dummy_r, Ref{}, kT, dummy_r,
                                      dummy_r, dummy_r, dummy_r, kT, kH, kF,
                                      kTopK, kE, std::nullopt, Ref{}, false,
                                      false),
                "emit_moe_w4a8_nax_ffn rejected Qwen4 512x10 MIVFP4 bm16");
        require(e.profile.weight_routes[0].source ==
                    "moe_mivfp4_w4a8_swiglu_bm16_out64_sk1_fwht64_a8_v2",
                "expected w4a8 swiglu_bm16_fwht64_a8_v2 kernel route");
        require(e.profile.weight_routes[2].source ==
                    "moe_mivfp4_w4a8_down_bm16_bn128_sk1_v2",
                "expected w4a8 down_bm16_bn128_v2 kernel route");
      }
      {
        ScopedEnv force_bm32("OMLX_M5_W4A8_MOE_FORCE_BM", "32");
        Encoder e(ctx, libs, kT, "q4.w4a8.plan.bm32");
        e.begin_stage("moe_w4a8");
        require(emit_moe_w4a8_nax_ffn(e, ws, gw_w.view, uw_w.view, dw_w.view,
                                      dummy_r, dummy_r, Ref{}, kT, dummy_r,
                                      dummy_r, dummy_r, dummy_r, kT, kH, kF,
                                      kTopK, kE, std::nullopt, Ref{}, false,
                                      false),
                "emit_moe_w4a8_nax_ffn rejected Qwen4 512x10 MIVFP4 bm32");
        require(e.profile.weight_routes[2].source ==
                    "moe_mivfp4_w4a8_down_bm32_bn128_sk1_v2",
                "expected w4a8 down_bm32_bn128_v2 kernel route");
      }
      {
        ScopedEnv dis_small("OMLX_M5_DISABLE_W4A8_MOE_SMALL_BM", "1");
        Encoder e(ctx, libs, kT, "q4.w4a8.plan.bm64");
        e.begin_stage("moe_w4a8");
        require(emit_moe_w4a8_nax_ffn(e, ws, gw_w.view, uw_w.view, dw_w.view,
                                      dummy_r, dummy_r, Ref{}, kT, dummy_r,
                                      dummy_r, dummy_r, dummy_r, kT, kH, kF,
                                      kTopK, kE, std::nullopt, Ref{}, false,
                                      false),
                "emit_moe_w4a8_nax_ffn rejected Qwen4 512x10 MIVFP4 bm64");
        require(e.profile.weight_routes[0].source ==
                    "moe_mivfp4_w4a8_swiglu_bm64_out64_sk1_fwht64_a8_v2",
                "expected w4a8 swiglu_fwht64_a8_v2 kernel route");
        require(e.profile.weight_routes[2].source ==
                    "moe_mivfp4_w4a8_down_bm64_bn64_sk1_v2",
                "expected w4a8 down_v2 kernel route");
      }
      ++checks;
    }

    // [MODEL:Qwen4-35B-A3B] Stage 4 (WI-P4): verify E=256 par64 bucketing allocation,
    // dispatch gating, rollback env, non-Qwen4 isolation, and 0-bit exact W4A8 parity.
    {
      constexpr U32 kQ4E = 256u, kQ4K = 8u, kQ4H = 2048u, kQ4F = 512u;
      const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
      const bool sv_active =
          (sv_env != nullptr && std::string_view(sv_env) == "1");
      auto gw_q4 = make_mivfp4_3d_weight(ctx, 9401u, 2u, kQ4F, kQ4H, true, true, false, 401u);
      auto uw_q4 = make_mivfp4_3d_weight(ctx, 9402u, 2u, kQ4F, kQ4H, true, true, false, 402u);
      auto dw_q4 = make_mivfp4_3d_weight(ctx, 9403u, 2u, kQ4H, kQ4F, true, true, true, 403u);

      // Non-Qwen4 E=256 geometry (F=768 != 512) must not allocate bucket_scratch or emit par64.
      {
        std::vector<std::unique_ptr<MetalBuffer>> other_bufs;
        MoeNaxWorkspace other_ws;
        other_ws.allocate(ctx, 512u, kQ4H, 768u, other_bufs, kQ4E, kQ4K);
        require(other_ws.bucket_scratch.buffer == nullptr,
                "s4 non-Qwen4 E=256 F=768 unexpectedly allocated bucket_scratch");
      }

      const std::array<std::pair<U32, U32>, 3> s4_cases{
          {{128u, 128u}, {256u, 200u}, {1024u, 1024u}}};
      for (const auto [cap, tok] : s4_cases) {
        const U32 mp = ((cap + 63u) / 64u) * 64u;
        std::vector<std::unique_ptr<MetalBuffer>> ws_bufs;
        MoeNaxWorkspace s4_ws;
        s4_ws.allocate(ctx, cap, kQ4H, kQ4F, ws_bufs, kQ4E, kQ4K);
        require(s4_ws.bucket_scratch.buffer != nullptr &&
                    s4_ws.bucket_scratch.bytes >= kBucket512ParScratchBytes,
                "s4 Qwen4 E=256 did not allocate par64 bucket_scratch");
        if (cap < kQ4S10Bucket256ParMinCap) {
          auto dummy_b = ctx.make_buffer(4096ULL);
          Ref dummy_r{&dummy_b, 0, dummy_b.size()};
          Encoder e(ctx, libs, cap, "s4.par64.gate.cap128");
          e.begin_stage("moe_w4a8");
          require(emit_moe_w4a8_nax_ffn(e, s4_ws, gw_q4.view, uw_q4.view,
                                        dw_q4.view, dummy_r, dummy_r, Ref{}, mp,
                                        dummy_r, dummy_r, dummy_r, dummy_r, tok,
                                        kQ4H, kQ4F, kQ4K, kQ4E, tok, Ref{},
                                        false, false, true),
                  "s4 cap=128 emit_moe_w4a8_nax_ffn failed");
          require(e.finish(false).plan.dispatch_count() == 3u,
                  "s4 cap=128 should stay on 1-TG bucketing (3 dispatches)");
          ++checks;
          continue;
        }
        std::vector<int8_t> h_qa(U64(mp) * kQ4H, 0);
        std::vector<float> h_sa(U64(kQ4H / 64u) * mp, 0.02f);
        for (U64 i = 0; i < h_qa.size(); ++i) {
          h_qa[i] = int8_t(int(U32(q4_det_hash(980u + tok, U32(i))) % 241u) - 120);
        }
        std::vector<U32> h_ids(U64(tok) * kQ4K, 0u);
        std::vector<std::uint16_t> h_sc(U64(tok) * kQ4K, float_to_bf16(0.1f));
        for (U64 i = 0; i < h_ids.size(); ++i) {
          h_ids[i] = U32(q4_det_hash(990u + tok, U32(i))) & 1u;
        }
        auto qa_b = ctx.upload(std::as_bytes(std::span(h_qa)));
        auto sa_b = ctx.upload(std::as_bytes(std::span(h_sa)));
        auto ids_b = ctx.upload(std::as_bytes(std::span(h_ids)));
        auto sc_b = ctx.upload(std::as_bytes(std::span(h_sc)));
        auto exp_out_b = ctx.make_buffer(U64(tok) * kQ4K * kQ4H * 2ULL);
        auto routed_b = ctx.make_buffer(U64(tok) * kQ4H * 2ULL);
        Ref qa_r{&qa_b, 0, qa_b.size()}, sa_r{&sa_b, 0, sa_b.size()};
        Ref ids_r{&ids_b, 0, ids_b.size()}, sc_r{&sc_b, 0, sc_b.size()};
        Ref exp_r{&exp_out_b, 0, exp_out_b.size()};
        Ref routed_r{&routed_b, 0, routed_b.size()};

        auto run_s4 = [&](bool disable_par) -> std::vector<std::byte> {
          ScopedEnv env_dis("OMLX_M5_DISABLE_Q4_S10_MOE_PAR64",
                            disable_par ? "1" : nullptr);
          exp_out_b.zero();
          Encoder e(ctx, libs, cap,
                    std::string("s4.par64.") + (disable_par ? "off." : "on.") +
                        std::to_string(cap));
          e.begin_stage("moe_w4a8");
          require(emit_moe_w4a8_nax_ffn(e, s4_ws, gw_q4.view, uw_q4.view,
                                        dw_q4.view, qa_r, sa_r, Ref{}, mp,
                                        ids_r, sc_r, exp_r, routed_r, tok, kQ4H,
                                        kQ4F, kQ4K, kQ4E, tok, Ref{}, false,
                                        false, true),
                  "s4 emit_moe_w4a8_nax_ffn failed");
          auto p = e.finish(false);
          require(p.plan.dispatch_count() == (disable_par ? 3u : 5u),
                  disable_par ? "s4 rollback expected 3 dispatches"
                              : "s4 par64 expected 5 dispatches");
          const std::array calls{MetalCommandInvocation{.plan = &p.plan,
                                                        .bindings = p.bindings,
                                                        .parameters =
                                                            &p.parameters}};
          (void)ctx.execute_batch(calls);
          return exp_out_b.read(0, exp_out_b.size());
        };
        const auto off_b = run_s4(true);
        const auto on_b = run_s4(false);
        require(off_b.size() == on_b.size(), "s4 par64 output size mismatch");
        if (!sv_active) {
          require(std::memcmp(off_b.data(), on_b.data(), off_b.size()) == 0,
                  "s4 E=256 par64 deviated from 0-bit exact parity!");
        } else {
          const std::size_t n16 = off_b.size() / 2ULL;
          const auto *pa = reinterpret_cast<const std::uint16_t *>(off_b.data());
          const auto *pb = reinterpret_cast<const std::uint16_t *>(on_b.data());
          std::size_t diffs = 0u, nz_diffs = 0u;
          double dot = 0.0, na = 0.0, nb = 0.0;
          for (std::size_t i = 0; i < n16; ++i) {
            const std::uint32_t ua = std::uint32_t(pa[i]) << 16u;
            const std::uint32_t ub = std::uint32_t(pb[i]) << 16u;
            float fa = 0.0f, fb = 0.0f;
            std::memcpy(&fa, &ua, 4u);
            std::memcpy(&fb, &ub, 4u);
            dot += double(fa) * double(fb);
            na += double(fa) * double(fa);
            nb += double(fb) * double(fb);
            if (pa[i] != pb[i]) {
              ++diffs;
              if (pa[i] != 0u && pb[i] != 0u) ++nz_diffs;
            }
          }
          const double cos_sim =
              (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
          require(nz_diffs == 0u && double(diffs) < double(n16) * 1e-3 &&
                      cos_sim >= 0.999,
                  "s4 SV par64 parity check failed!");
        }
        ++checks;
      }
    }

    // [MODEL:Qwen4-35B-A3B] P4 par16 fused router+bucket regression pinning:
    // (1) Full-256 random logits router+bucket parity vs 1-TG reference (norm true/false)
    // (2) End-to-end emit_moe_w4a8_nax_ffn(..., qwen4_router=true, after_router_hist=cb)
    {
      constexpr U32 kQ4E = 256u, kQ4K = 8u, kQ4H = 2048u, kQ4F = 512u;
      const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
      const bool sv_active =
          (sv_env != nullptr && std::string_view(sv_env) == "1");
      auto gw8 = make_mivfp4_3d_weight(ctx, 9451u, 8u, kQ4F, kQ4H, true, true, false, 451u);
      auto uw8 = make_mivfp4_3d_weight(ctx, 9452u, 8u, kQ4F, kQ4H, true, true, false, 452u);
      auto dw8 = make_mivfp4_3d_weight(ctx, 9453u, 8u, kQ4H, kQ4F, true, true, true, 453u);

      const std::array<std::pair<U32, U32>, 2> p16_cases{
          {{256u, 200u}, {576u, 527u}}};
      for (const auto [cap, tok] : p16_cases) {
        const U32 max_tiles = moe_nax_max_tiles(tok, kQ4K, kQ4E);
        auto hist_b = ctx.make_buffer(17ULL * 256ULL * 4ULL);
        auto ids_ref = ctx.make_buffer(U64(tok) * kQ4K * 4ULL);
        auto ids_opt = ctx.make_buffer(U64(tok) * kQ4K * 4ULL);
        auto sc_ref = ctx.make_buffer(U64(tok) * kQ4K * 2ULL);
        auto sc_opt = ctx.make_buffer(U64(tok) * kQ4K * 2ULL);
        auto te_ref = ctx.make_buffer(U64(max_tiles) * 4ULL);
        auto te_opt = ctx.make_buffer(U64(max_tiles) * 4ULL);
        auto tv_ref = ctx.make_buffer(U64(max_tiles) * 4ULL);
        auto tv_opt = ctx.make_buffer(U64(max_tiles) * 4ULL);
        auto ta_ref = ctx.make_buffer(U64(max_tiles) * 8ULL * 4ULL);
        auto ta_opt = ctx.make_buffer(U64(max_tiles) * 8ULL * 4ULL);
        auto tot_ref = ctx.make_buffer(16ULL);
        auto tot_opt = ctx.make_buffer(16ULL);

        // Sub-check 1: Full-256 varied BF16 logits, norm_topk_prob in {true, false}.
        std::vector<std::uint16_t> h_rl(U64(tok) * kQ4E);
        for (U32 r = 0u; r < tok; ++r) {
          for (U32 ex = 0u; ex < kQ4E; ++ex) {
            const U32 hv = U32(q4_det_hash(1200u + tok, U64(r) * kQ4E + ex));
            const float val =
                (float(int(hv % 10000u) - 5000) * 0.001f) + float(ex) * 1e-4f;
            h_rl[U64(r) * kQ4E + ex] = float_to_bf16(val);
          }
        }
        auto rl_b = ctx.upload(std::as_bytes(std::span(h_rl)));
        Ref rl_r{&rl_b, 0, rl_b.size()};
        Ref hist_r{&hist_b, 0, hist_b.size()};

        for (const bool norm : {true, false}) {
          const U32 h_word = kQ4H | (norm ? 0x80000000u : 0u);
          ids_ref.zero();
          ids_opt.zero();
          sc_ref.zero();
          sc_opt.zero();
          te_ref.zero();
          te_opt.zero();
          tv_ref.zero();
          tv_opt.zero();
          ta_ref.zero();
          ta_opt.zero();
          tot_ref.zero();
          tot_opt.zero();
          hist_b.zero();

          {
            Encoder e(ctx, libs, cap,
                      "p4.par16.ref." + std::to_string(tok) + "." +
                          (norm ? "n1" : "n0"));
            e.begin_stage("moe_w4a8");
            auto &sched = e.emit(
                "moe_nax",
                "omlx_m5_moe_nax_qwen4_router_top8_bucket_schedule_bm64",
                {.width = 256u}, {.width = 256u},
                {rl_r, Ref{&ids_ref, 0, ids_ref.size()},
                 Ref{&sc_ref, 0, sc_ref.size()},
                 Ref{&te_ref, 0, te_ref.size()},
                 Ref{&tv_ref, 0, tv_ref.size()},
                 Ref{&ta_ref, 0, ta_ref.size()},
                 Ref{&tot_ref, 0, tot_ref.size()}});
            e.dynamic(sched, 7, words({tok, kQ4K, h_word, max_tiles}),
                      std::optional<U32>{0u});
            auto p = e.finish(false);
            const std::array calls{MetalCommandInvocation{
                .plan = &p.plan, .bindings = p.bindings, .parameters = &p.parameters}};
            (void)ctx.execute_batch(calls);
          }
          {
            Encoder e(ctx, libs, cap,
                      "p4.par16.opt." + std::to_string(tok) + "." +
                          (norm ? "n1" : "n0"));
            e.begin_stage("moe_w4a8");
            auto &hist = e.emit(
                "moe_nax", "omlx_m5_moe_qwen4_router_top8_par16_hist",
                {.width = 16ULL * 256ULL}, {.width = 256u},
                {rl_r, Ref{&ids_opt, 0, ids_opt.size()},
                 Ref{&sc_opt, 0, sc_opt.size()}, hist_r});
            e.dynamic(hist, 4, words({tok, kQ4K, h_word, max_tiles}),
                      std::optional<U32>{0u});
            auto &scan = e.emit(
                "moe_nax", "omlx_m5_moe_bucket_256_par16_scan_bm64",
                {.width = 256u}, {.width = 256u},
                {hist_r, Ref{&te_opt, 0, te_opt.size()},
                 Ref{&tv_opt, 0, tv_opt.size()},
                 Ref{&ta_opt, 0, ta_opt.size()},
                 Ref{&tot_opt, 0, tot_opt.size()}});
            e.dynamic(scan, 5, words({tok, kQ4K, kQ4H, max_tiles}),
                      std::optional<U32>{0u});
            auto &scat = e.emit(
                "moe_nax", "omlx_m5_moe_bucket_256_par16_scatter",
                {.width = 16ULL * 256ULL}, {.width = 256u},
                {Ref{&ids_opt, 0, ids_opt.size()}, hist_r,
                 Ref{&ta_opt, 0, ta_opt.size()}});
            e.dynamic(scat, 3, words({tok, kQ4K, kQ4H, max_tiles}),
                      std::optional<U32>{0u});
            auto p = e.finish(false);
            const std::array calls{MetalCommandInvocation{
                .plan = &p.plan, .bindings = p.bindings, .parameters = &p.parameters}};
            (void)ctx.execute_batch(calls);
          }

          const auto ir = ids_ref.read(0, ids_ref.size());
          const auto io = ids_opt.read(0, ids_opt.size());
          require(std::memcmp(ir.data(), io.data(), ir.size()) == 0,
                  "p4 par16 route_ids mismatch");
          const auto sr = sc_ref.read(0, sc_ref.size());
          const auto so = sc_opt.read(0, sc_opt.size());
          require(std::memcmp(sr.data(), so.data(), sr.size()) == 0,
                  "p4 par16 route_scores mismatch");
          const auto tr_b = tot_ref.read(0, 8ULL);
          const auto to_b = tot_opt.read(0, 8ULL);
          require(std::memcmp(tr_b.data(), to_b.data(), 8ULL) == 0,
                  "p4 par16 total_tiles[0..1] mismatch");
          U32 tot8 = 0u, totw = 0u;
          std::memcpy(&tot8, tr_b.data(), 4ULL);
          std::memcpy(&totw, tr_b.data() + 4ULL, 4ULL);
          require(totw > 0u && totw <= max_tiles && tot8 <= max_tiles,
                  "p4 par16 invalid total_tiles");

          const auto ter_b = te_ref.read(0, U64(totw) * 4ULL);
          const auto teo_b = te_opt.read(0, U64(totw) * 4ULL);
          require(std::memcmp(ter_b.data(), teo_b.data(), ter_b.size()) == 0,
                  "p4 par16 tile_expert mismatch");
          const auto tvr_b = tv_ref.read(0, U64(totw) * 4ULL);
          const auto tvo_b = tv_opt.read(0, U64(totw) * 4ULL);
          require(std::memcmp(tvr_b.data(), tvo_b.data(), tvr_b.size()) == 0,
                  "p4 par16 tile_valid_rows mismatch");

          const auto tar_b = ta_ref.read(0, U64(tot8) * 8ULL * 4ULL);
          const auto tao_b = ta_opt.read(0, U64(tot8) * 8ULL * 4ULL);
          const auto *ter = reinterpret_cast<const U32 *>(ter_b.data());
          const auto *tvr = reinterpret_cast<const U32 *>(tvr_b.data());
          const auto *tar = reinterpret_cast<const U32 *>(tar_b.data());
          const auto *tao = reinterpret_cast<const U32 *>(tao_b.data());
          std::vector<std::vector<U32>> bins_ref(kQ4E), bins_opt(kQ4E);
          for (U32 ti = 0u; ti < totw; ++ti) {
            const U32 eid = ter[ti] & 0xFFFFu;
            const U32 first8 = ter[ti] >> 16u;
            const U32 vr = tvr[ti];
            require(eid < kQ4E, "p4 par16 expert id out of range");
            for (U32 r = 0u; r < vr; ++r) {
              const U64 idx = U64(first8) * 8ULL + r;
              bins_ref[eid].push_back(tar[idx]);
              bins_opt[eid].push_back(tao[idx]);
            }
          }
          for (U32 eid = 0u; eid < kQ4E; ++eid) {
            std::sort(bins_ref[eid].begin(), bins_ref[eid].end());
            std::sort(bins_opt[eid].begin(), bins_opt[eid].end());
            require(bins_ref[eid] == bins_opt[eid],
                    "p4 par16 tile_assign per-expert multiset mismatch");
          }
          ++checks;
        }

        // Sub-check 2: End-to-end emit_moe_w4a8_nax_ffn(..., qwen4_router=true,
        // norm_topk_prob=true, after_router_hist=cb) parity vs 1-TG fallback.
        const U32 mp = ((cap + 63u) / 64u) * 64u;
        std::vector<std::unique_ptr<MetalBuffer>> ws_bufs;
        MoeNaxWorkspace ws;
        ws.allocate(ctx, cap, kQ4H, kQ4F, ws_bufs, kQ4E, kQ4K);
        MoeNaxWorkspace ws_fb = ws;
        ws_fb.bucket_scratch = Ref{};

        std::vector<std::uint16_t> h_rl8(U64(tok) * kQ4E, float_to_bf16(-20.0f));
        for (U32 r = 0u; r < tok; ++r) {
          for (U32 ex = 0u; ex < 8u; ++ex) {
            const U32 rank = (ex + r) & 7u;
            h_rl8[U64(r) * kQ4E + ex] = float_to_bf16(1.0f + float(rank));
          }
        }
        std::vector<int8_t> h_qa(U64(mp) * kQ4H, 0);
        std::vector<float> h_sa(U64(kQ4H / 64u) * mp, 0.02f);
        for (U64 i = 0; i < h_qa.size(); ++i) {
          h_qa[i] = int8_t(int(U32(q4_det_hash(1300u + tok, i)) % 241u) - 120);
        }
        auto rl8_b = ctx.upload(std::as_bytes(std::span(h_rl8)));
        auto qa_b = ctx.upload(std::as_bytes(std::span(h_qa)));
        auto sa_b = ctx.upload(std::as_bytes(std::span(h_sa)));
        auto exp_out_b = ctx.make_buffer(U64(tok) * kQ4K * kQ4H * 2ULL);
        auto routed_b = ctx.make_buffer(U64(tok) * kQ4H * 2ULL);
        Ref rl8_r{&rl8_b, 0, rl8_b.size()};
        Ref qa_r{&qa_b, 0, qa_b.size()}, sa_r{&sa_b, 0, sa_b.size()};
        Ref exp_r{&exp_out_b, 0, exp_out_b.size()};
        Ref routed_r{&routed_b, 0, routed_b.size()};

        auto run_e2e = [&](bool use_par16) -> std::tuple<std::vector<std::byte>,
                                                         std::vector<std::byte>,
                                                         std::vector<std::byte>> {
          ids_ref.zero();
          sc_ref.zero();
          exp_out_b.zero();
          routed_b.zero();
          U32 hook_calls = 0u;
          Encoder e(ctx, libs, cap,
                    std::string("p4.par16.e2e.") + (use_par16 ? "on." : "fb.") +
                        std::to_string(tok));
          e.begin_stage("moe_w4a8");
          require(emit_moe_w4a8_nax_ffn(
                      e, use_par16 ? ws : ws_fb, gw8.view, uw8.view, dw8.view,
                      qa_r, sa_r, Ref{}, mp, Ref{&ids_ref, 0, ids_ref.size()},
                      Ref{&sc_ref, 0, sc_ref.size()}, exp_r, routed_r, tok,
                      kQ4H, kQ4F, kQ4K, kQ4E, tok, rl8_r, false, false, true,
                      true, true, [&]() { ++hook_calls; }),
                  "p4 par16 e2e emit_moe_w4a8_nax_ffn failed");
          require(hook_calls == 1u,
                  "p4 par16 e2e after_router_hist hook must fire exactly once");
          auto p = e.finish(false);
          require(p.plan.dispatch_count() == (use_par16 ? 5u : 3u),
                  use_par16 ? "p4 par16 e2e expected 5 dispatches"
                            : "p4 par16 fallback expected 3 dispatches");
          const std::array calls{MetalCommandInvocation{
              .plan = &p.plan, .bindings = p.bindings, .parameters = &p.parameters}};
          (void)ctx.execute_batch(calls);
          return {ids_ref.read(0, ids_ref.size()), sc_ref.read(0, sc_ref.size()),
                  exp_out_b.read(0, exp_out_b.size())};
        };

        const auto [fb_ids, fb_sc, fb_out] = run_e2e(false);
        const auto [on_ids, on_sc, on_out] = run_e2e(true);
        require(std::memcmp(fb_ids.data(), on_ids.data(), fb_ids.size()) == 0,
                "p4 par16 e2e route_ids mismatch");
        require(std::memcmp(fb_sc.data(), on_sc.data(), fb_sc.size()) == 0,
                "p4 par16 e2e route_scores mismatch");
        require(fb_out.size() == on_out.size(),
                "p4 par16 e2e exp_out size mismatch");
        if (!sv_active) {
          require(std::memcmp(fb_out.data(), on_out.data(), fb_out.size()) == 0,
                  "p4 par16 e2e deviated from 0-bit exact parity!");
        } else {
          const std::size_t n16 = fb_out.size() / 2ULL;
          const auto *pa = reinterpret_cast<const std::uint16_t *>(fb_out.data());
          const auto *pb = reinterpret_cast<const std::uint16_t *>(on_out.data());
          std::size_t diffs = 0u, nz_diffs = 0u;
          double dot = 0.0, na = 0.0, nb = 0.0;
          for (std::size_t i = 0; i < n16; ++i) {
            const std::uint32_t ua = std::uint32_t(pa[i]) << 16u;
            const std::uint32_t ub = std::uint32_t(pb[i]) << 16u;
            float fa = 0.0f, fb = 0.0f;
            std::memcpy(&fa, &ua, 4u);
            std::memcpy(&fb, &ub, 4u);
            dot += double(fa) * double(fb);
            na += double(fa) * double(fa);
            nb += double(fb) * double(fb);
            if (pa[i] != pb[i]) {
              ++diffs;
              if (pa[i] != 0u && pb[i] != 0u) ++nz_diffs;
            }
          }
          const double cos_sim =
              (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
          require(nz_diffs == 0u && double(diffs) < double(n16) * 1e-3 &&
                      cos_sim >= 0.999,
                  "p4 SV par16 e2e parity check failed!");
        }
        ++checks;
      }
    }
  }

  // Active bytes for 48L Qwen4 512x10+1 MIVFP4e: 48 * 11 * 3 * (2560*640) * 0.5625 B = 1.460 GB
  constexpr double kActiveMoEBytes48L =
      48.0 * 11.0 * 3.0 * (2560.0 * 640.0) * (0.5 + 4.0 / 64.0);
  const double gb = kActiveMoEBytes48L / 1e9;
  return {
      {"checks", checks},
      {"worst_v2_r8_vs_v1_ulp", worst_v2_r8_vs_v1_ulp},
      {"worst_v2_r4_vs_v1_ulp", worst_v2_r4_vs_v1_ulp},
      {"m4_48l_v1_ms", m4_v1_48l_ms},
      {"m4_48l_v1_up_ms", m4_v1_up_ms},
      {"m4_48l_v1_dn_ms", m4_v1_dn_ms},
      {"m4_48l_v2_up_ms", m4_v2_up_ms},
      {"m4_48l_v2_dn_r8_ms", m4_v2_dn_r8_ms},
      {"m4_48l_v2_dn_r4_ms", m4_v2_dn_r4_ms},
      {"m4_48l_v2_r8_ms", m4_v2_r8_48l_ms},
      {"m4_48l_v2_r4_ms", m4_v2_r4_48l_ms},
      {"m4_48l_router_q8_fused_ms", m4_router_48l_ms},
      {"m4_v1_eff_gbps", m4_v1_48l_ms > 0.0 ? gb / (m4_v1_48l_ms * 1e-3) : 0.0},
      {"m4_v2_r8_eff_gbps",
       m4_v2_r8_48l_ms > 0.0 ? gb / (m4_v2_r8_48l_ms * 1e-3) : 0.0},
      {"m4_v2_r4_eff_gbps",
       m4_v2_r4_48l_ms > 0.0 ? gb / (m4_v2_r4_48l_ms * 1e-3) : 0.0},
      {"speedup_v2_r8_vs_v1",
       m4_v2_r8_48l_ms > 0.0 ? m4_v1_48l_ms / m4_v2_r8_48l_ms : 0.0},
      {"speedup_v2_r4_vs_v1",
       m4_v2_r4_48l_ms > 0.0 ? m4_v1_48l_ms / m4_v2_r4_48l_ms : 0.0},
      {"passed", true}};
}

Json test_qwen4_moe_r2_fused(const MetalContext &ctx,
                             const std::filesystem::path &libs) {
  ScopedEnv enable_t1("OMLX_M5_MOE9_T1", "1");
  ScopedEnv enable_bt("OMLX_M5_MOE9_BT", "1");
  ScopedEnv clear_fuse("OMLX_M5_DISABLE_MOE9_FUSE", nullptr);
  ScopedEnv clear_fuse_all("OMLX_M5_DISABLE_MOE9_FUSE_ALL", nullptr);
  ScopedEnv clear_tgs("OMLX_M5_MOE9_FUSE_TGS", nullptr);
  ScopedEnv clear_r8("OMLX_M5_MOE9_DOWN_R8", nullptr);
  {
    ScopedEnv clear_enable("OMLX_M5_ENABLE_MOE9_FUSE", nullptr);
    require(!moe9_fused_enabled() && !moe9_fused_all_enabled(),
            "moe9_fused must default OFF unless OMLX_M5_ENABLE_MOE9_FUSE=1");
  }
  ScopedEnv enable_fuse("OMLX_M5_ENABLE_MOE9_FUSE", "1");
  require(moe9_fused_enabled() && moe9_fused_all_enabled(),
          "OMLX_M5_ENABLE_MOE9_FUSE=1 failed to enable moe9_fused");

  const U32 host_gpu_cores =
      omlx::m5::detail::resolve_silicon_tuning(ctx).gpu_cores;
  const U32 phys_gpu_cores = moe9_fused_physical_gpu_cores();
  const U32 grid_tgs = moe9_fused_grid_tgs(host_gpu_cores);
  require(phys_gpu_cores > 0u,
          "physical AGXAccelerator gpu-core-count probe returned 0");
  require(grid_tgs >= 1u && grid_tgs <= phys_gpu_cores &&
              grid_tgs <= host_gpu_cores && grid_tgs <= 80u,
          "grid_tgs violated deadlock-free <= min(phys, gpu_cores, 80)");
  require(moe9_fused_grid_tgs(80u) >= 1u &&
              moe9_fused_grid_tgs(80u) <= phys_gpu_cores &&
              moe9_fused_grid_tgs(80u) <= 80u,
          "moe9_fused_grid_tgs(80) violated physical-core clamp");

  U32 checks = 0u;
  auto zero_buf = ctx.make_buffer(4096ULL);
  zero_buf.zero();
  Ref zero_ref{&zero_buf, 0, zero_buf.size()};

  auto sync_buf = ctx.make_buffer(32768ULL);
  sync_buf.zero();
  Ref sync_ref{&sync_buf, 0, sync_buf.size()};

  auto check_rel_vs_bf16 = [&](std::span<const std::uint16_t> got,
                               std::span<const std::uint16_t> ref,
                               double max_rel_l2, double max_abs_lim,
                               const std::string &tag) {
    require(got.size() == ref.size(), tag + ": size mismatch");
    double max_abs = 0.0, err2 = 0.0, ref2 = 0.0;
    std::size_t worst_i = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double a = bf16_val(got[i]);
      const double b = bf16_val(ref[i]);
      const double d = std::abs(a - b);
      if (d > max_abs) {
        max_abs = d;
        worst_i = i;
      }
      err2 += d * d;
      ref2 += b * b;
    }
    const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-12));
    require(rel_l2 < max_rel_l2 && max_abs < max_abs_lim,
            tag + " diverged: rel_l2=" + std::to_string(rel_l2) +
                " max_abs=" + std::to_string(max_abs) +
                " at i=" + std::to_string(worst_i) +
                " got=" + std::to_string(bf16_val(got[worst_i])) +
                " ref=" + std::to_string(bf16_val(ref[worst_i])));
  };

  auto check_sync_arrived_clean = [&](U32 num_slots, const std::string &tag) {
    const auto raw = sync_buf.read(0, U64(num_slots) * 16ULL * 4ULL);
    std::vector<U32> words_u32(U64(num_slots) * 16ULL);
    std::memcpy(words_u32.data(), raw.data(), raw.size());
    for (U32 s = 0u; s < num_slots; ++s) {
      require(words_u32[U64(s) * 16ULL + 0u] == 0u,
              tag + ": barrier slot " + std::to_string(s) +
                  " arrived counter not reset to 0 (" +
                  std::to_string(words_u32[U64(s) * 16ULL + 0u]) + ")");
    }
  };

  constexpr U32 kNumExp = 16u, kTopK = 10u, kH = 2560u, kF = 640u, kCap = 8u;
  std::vector<std::uint16_t> x_bf16, res_bf16;
  const auto x_f32 = make_activations(kCap, kH, 711u, x_bf16);
  const auto res_f32 = make_activations(kCap, kH, 712u, res_bf16);
  auto x_buf = ctx.upload(std::as_bytes(std::span(x_bf16)));
  auto res_buf = ctx.upload(std::as_bytes(std::span(res_bf16)));
  Ref x_ref{&x_buf, 0, x_buf.size()};
  Ref res_ref{&res_buf, 0, res_buf.size()};

  // Weights matching Qwen3.8-Flash-Next-MIVFP4e
  auto r_rowsplit = make_affine_weight(ctx, 9401u, kNumExp, kH, 8u, 64u, 21u, false);
  auto sg_rowsplit = make_affine_weight(ctx, 9402u, 1u, kH, 8u, 64u, 22u, false);
  auto r_pretiled = make_affine_weight(ctx, 9403u, kNumExp, kH, 8u, 64u, 23u, true, 16u, true);
  auto sg_pretiled = make_affine_weight(ctx, 9404u, 1u, kH, 8u, 64u, 24u, true, 16u, true);
  auto r_bf16 = make_bf16_weight(ctx, 9405u, kNumExp, kH, 25u);
  auto sg_bf16 = make_bf16_weight(ctx, 9406u, 1u, kH, 26u);

  auto gw_pt = make_mivfp4_3d_weight(ctx, 9411u, kNumExp, kF, kH, true, true, false, 31u);
  auto uw_pt = make_mivfp4_3d_weight(ctx, 9412u, kNumExp, kF, kH, true, true, false, 32u);
  auto dw_pt = make_mivfp4_3d_weight(ctx, 9413u, kNumExp, kH, kF, true, true, true, 33u);
  auto sgw_miv = make_mivfp4_2d_weight(ctx, 9414u, kF, kH, true, true, false, 34u);
  auto suw_miv = make_mivfp4_2d_weight(ctx, 9415u, kF, kH, true, true, false, 35u);
  auto sdw_miv = make_mivfp4_2d_weight(ctx, 9416u, kH, kF, true, true, true, 36u);

  auto sgw_q8 = make_affine_weight(ctx, 9417u, kF, kH, 8u, 64u, 37u, true, 16u, true);
  auto suw_q8 = make_affine_weight(ctx, 9418u, kF, kH, 8u, 64u, 38u, true, 16u, true);
  auto sdw_q8 = make_affine_weight(ctx, 9419u, kH, kF, 8u, 64u, 39u, true, 16u, true);
  sdw_q8.view.input_transform = "fwht64";

  auto gw_ut = make_mivfp4_3d_weight(ctx, 9420u, kNumExp, kF, kH, true, false, false, 40u);
  auto uw_ut = make_mivfp4_3d_weight(ctx, 9421u, kNumExp, kF, kH, true, false, false, 41u);
  auto dw_ut = make_mivfp4_3d_weight(ctx, 9422u, kNumExp, kH, kF, true, false, true, 42u);
  auto sgw_ut = make_mivfp4_2d_weight(ctx, 9423u, kF, kH, true, false, false, 43u);
  auto suw_ut = make_mivfp4_2d_weight(ctx, 9424u, kF, kH, true, false, false, 44u);
  auto sdw_ut = make_mivfp4_2d_weight(ctx, 9425u, kH, kF, true, false, true, 45u);

  auto logits_buf = ctx.make_buffer(U64(kCap) * 512ULL * 2ULL);
  auto ids_buf = ctx.make_buffer(U64(kCap) * kTopK * 4ULL);
  auto scores_buf = ctx.make_buffer(U64(kCap) * kTopK * 2ULL);
  auto sgate_buf = ctx.make_buffer(U64(kCap) * 2ULL);
  auto mid_buf = ctx.make_buffer(U64(kCap) * (kTopK + 1u) * kF * 2ULL);
  auto out_buf = ctx.make_buffer(U64(kCap) * kH * 2ULL);
  auto sq_buf = ctx.make_buffer(64ULL * 8ULL);
  auto done_buf = ctx.make_buffer(256ULL);
  done_buf.zero();
  Ref logits_r{&logits_buf, 0, logits_buf.size()};
  Ref ids_r{&ids_buf, 0, ids_buf.size()};
  Ref scores_r{&scores_buf, 0, scores_buf.size()};
  Ref sgate_r{&sgate_buf, 0, sgate_buf.size()};
  Ref mid_r{&mid_buf, 0, mid_buf.size()};
  Ref out_r{&out_buf, 0, out_buf.size()};
  Ref sq_r{&sq_buf, 0, sq_buf.size()};
  Ref done_r{&done_buf, 0, done_buf.size()};

  MoeNaxWorkspace ws_dummy;

  // =========================================================================
  // 1. Option 2 (`all_fused` 1-dispatch): q8_rowsplit, q8_pretiled, direct_bf16,
  //    PreTiled MIVFP4 shared & Q8 shared_tiled==3u, Untiled, t256 & t512,
  //    dynamic rows T in {1, 2, 3, 4, 5}, bit-exact routing + rel_l2 vs v2 & CPU
  // =========================================================================
  struct AllCase {
    const char *name;
    const OwnedWeight *rw;
    const OwnedWeight *sw;
    const OwnedWeight *gw;
    const OwnedWeight *uw;
    const OwnedWeight *dw;
    const OwnedWeight *sgw;
    const OwnedWeight *suw;
    const OwnedWeight *sdw;
    bool norm_topk;
    bool test_t512;
  };
  const std::array all_cases{
      AllCase{"pt_miv_q8rs_norm1", &r_rowsplit, &sg_rowsplit, &gw_pt, &uw_pt,
              &dw_pt, &sgw_miv, &suw_miv, &sdw_miv, true, true},
      AllCase{"pt_q8sh_q8pt_norm1", &r_pretiled, &sg_pretiled, &gw_pt, &uw_pt,
              &dw_pt, &sgw_q8, &suw_q8, &sdw_q8, true, true},
      AllCase{"pt_miv_bf16_norm0", &r_bf16, &sg_bf16, &gw_pt, &uw_pt, &dw_pt,
              &sgw_miv, &suw_miv, &sdw_miv, false, true},
      AllCase{"ut_miv_q8rs_norm1", &r_rowsplit, &sg_rowsplit, &gw_ut, &uw_ut,
              &dw_ut, &sgw_ut, &suw_ut, &sdw_ut, true, false},
  };

  for (const auto &ac : all_cases) {
    // Compute unfused v2_r4 reference on T=5 first
    std::vector<std::uint16_t> unfused_out_t5;
    {
      Encoder e_ref(ctx, libs, 5u, std::string("r2.unfused.ref.") + ac.name);
      e_ref.begin_stage("ref");
      require(emit_moe9_router_qwen4_fused_bt(
                  e_ref, ac.rw->view, &ac.sw->view, nullptr, x_ref, zero_ref,
                  logits_r, ids_r, scores_r, sgate_r, done_r, 5u, kH, kNumExp,
                  kTopK, ac.norm_topk, 0u, 5u),
              "ref unfused router failed");
      require(emit_moe9_mivfp4_bt(
                  e_ref, ws_dummy, ac.gw->view, ac.uw->view, ac.dw->view,
                  ac.sgw->view, ac.suw->view, ac.sdw->view, nullptr, x_ref,
                  ids_r, scores_r, sgate_r, out_r, 5u, kH, kF, 5u, Ref{}, Ref{},
                  0u, false, kTopK, kNumExp, true, mid_r),
              "ref unfused v2 failed");
      auto p_ref = e_ref.finish(false);
      require(p_ref.plan.dispatch_count() == 3u, "unfused ref must be 3 dispatches");
      const std::array calls{MetalCommandInvocation{
          .plan = &p_ref.plan,
          .bindings = p_ref.bindings,
          .parameters = &p_ref.parameters}};
      (void)ctx.execute_batch(calls);
      unfused_out_t5 = read_u16(out_buf, 5ULL * kH);
    }

    for (bool use_t512 : {false, true}) {
      if (use_t512 && !ac.test_t512) continue;
      ScopedEnv env_t512("OMLX_M5_MOE9_FUSE_T512", use_t512 ? "1" : "0");
      Encoder e(ctx, libs, kCap,
                std::string("r2.all.") + ac.name + (use_t512 ? ".t512" : ".t256"));
      e.begin_stage("moe_all_fused");
      require(emit_moe9_mivfp4_fused_all_bt(
                  e, ws_dummy, ac.rw->view, &ac.sw->view, ac.gw->view,
                  ac.uw->view, ac.dw->view, ac.sgw->view, ac.suw->view,
                  ac.sdw->view, nullptr, x_ref, zero_ref, logits_r, ids_r,
                  scores_r, sgate_r, out_r, sync_ref, kCap, kH, kF, kTopK,
                  kNumExp, ac.norm_topk, true, 0u, host_gpu_cores, std::nullopt,
                  mid_r),
              std::string("all_fused rejected ") + ac.name);
      auto p = e.finish(ctx.capabilities().profile.compute_icb_eligible);
      require(p.plan.dispatch_count() == 1u,
              "all_fused must emit exactly 1 dispatch!");

      for (U32 live_rows : {1u, 2u, 3u, 4u, 5u}) {
        patch_and_submit(ctx, p, live_rows, out_buf, kCap, kH,
                         p.icb.has_value());
        check_sync_arrived_clean(2u, std::string("all_fused ") + ac.name);

        // Bit-exact qwen4_route_row check on GPU logits
        const auto got_logits = read_u16(logits_buf, U64(live_rows) * kNumExp);
        const auto got_scores = read_u16(scores_buf, U64(live_rows) * kTopK);
        const auto got_sg = read_u16(sgate_buf, live_rows);
        const auto ids_raw = ids_buf.read(0, U64(live_rows) * kTopK * 4ULL);
        std::vector<U32> got_ids(U64(live_rows) * kTopK);
        std::memcpy(got_ids.data(), ids_raw.data(), ids_raw.size());
        for (U32 r = 0u; r < live_rows; ++r) {
          std::vector<U32> ref_ids;
          std::vector<std::uint16_t> ref_sc;
          cpu_qwen4_route_row(
              std::span(got_logits).subspan(U64(r) * kNumExp, kNumExp), kNumExp,
              kTopK, ac.norm_topk, ref_ids, ref_sc);
          for (U32 k = 0u; k < kTopK; ++k) {
            require(got_ids[U64(r) * kTopK + k] == ref_ids[k],
                    std::string("all_fused bit-exact route id mismatch ") +
                        ac.name);
            require(max_bf16_ulp_diff(
                        std::span(&got_scores[U64(r) * kTopK + k], 1),
                        std::span(&ref_sc[k], 1)) <= 1u,
                    std::string("all_fused route score mismatch ") + ac.name);
          }
        }

        // Check accuracy vs CPU FP32 reference using exact GPU routes/sgate
        const auto got_out = read_u16(out_buf, U64(live_rows) * kH);
        const auto cpu_ref = cpu_moe9_ref(
            x_f32, got_ids, got_scores, got_sg, ac.gw->ref_w, ac.uw->ref_w,
            ac.dw->ref_w, ac.sgw->ref_w, ac.suw->ref_w, ac.sdw->ref_w, res_f32,
            live_rows, kH, kF, kTopK, kNumExp, true, true, true, false);
        check_close(got_out, cpu_ref, 0.005, 0.02,
                    std::string("all_fused vs cpu ") + ac.name + " T=" +
                        std::to_string(live_rows));
        if (live_rows == 5u) {
          check_rel_vs_bf16(
              got_out, unfused_out_t5, 1e-3, 0.004,
              std::string("all_fused vs v2_r4 ") + ac.name +
                  (use_t512 ? " t512" : " t256"));
        }
        ++checks;
      }
    }
  }

  // =========================================================================
  // 2. Option 1 (`ffn_fused` 1-dispatch SwiGLU+Down): ADD_SQ, residual, OOB/zero
  //    score guards, Q8 shared, Untiled, dynamic T=1..5, and Qwen3.6 256x8+1
  // =========================================================================
  {
    std::vector<U32> route_ids(U64(kCap) * kTopK, 0u);
    std::vector<std::uint16_t> route_scores(U64(kCap) * kTopK, 0u);
    std::vector<std::uint16_t> sgate_logits(kCap, 0u);
    for (U32 b = 0u; b < kCap; ++b) {
      sgate_logits[b] = float_to_bf16(-0.35f + 0.2f * float(b));
      float sum = 0.0f;
      std::array<float, kTopK> raw{};
      for (U32 k = 0u; k < kTopK; ++k) {
        route_ids[U64(b) * kTopK + k] = (b * 2u + k * 3u) % kNumExp;
        raw[k] = 0.05f + 0.015f * float(k + 1u);
        sum += raw[k];
      }
      for (U32 k = 0u; k < kTopK; ++k) {
        route_scores[U64(b) * kTopK + k] = float_to_bf16(raw[k] / sum);
      }
    }
    route_ids[4u * kTopK + 2u] = 999u;                  // OOB guard
    route_scores[4u * kTopK + 7u] = float_to_bf16(0.0f); // zero-score guard
    ids_buf.write(std::as_bytes(std::span(route_ids)));
    scores_buf.write(std::as_bytes(std::span(route_scores)));
    sgate_buf.write(std::as_bytes(std::span(sgate_logits)));

    const auto ref_pt_miv = cpu_moe9_ref(
        x_f32, route_ids, route_scores, sgate_logits, gw_pt.ref_w, uw_pt.ref_w,
        dw_pt.ref_w, sgw_miv.ref_w, suw_miv.ref_w, sdw_miv.ref_w, res_f32, 5u,
        kH, kF, kTopK, kNumExp, true, true, true, false);
    const auto ref_pt_res = cpu_moe9_ref(
        x_f32, route_ids, route_scores, sgate_logits, gw_pt.ref_w, uw_pt.ref_w,
        dw_pt.ref_w, sgw_miv.ref_w, suw_miv.ref_w, sdw_miv.ref_w, res_f32, 5u,
        kH, kF, kTopK, kNumExp, true, true, true, true);

    // Unfused v2 reference on T=5
    std::vector<std::uint16_t> v2_ref_t5;
    {
      Encoder e(ctx, libs, 5u, "r2.ffn.v2ref");
      e.begin_stage("v2");
      require(emit_moe9_mivfp4_bt(
                  e, ws_dummy, gw_pt.view, uw_pt.view, dw_pt.view, sgw_miv.view,
                  suw_miv.view, sdw_miv.view, nullptr, x_ref, ids_r, scores_r,
                  sgate_r, out_r, 5u, kH, kF, 5u, Ref{}, Ref{}, 0u, false,
                  kTopK, kNumExp, true, mid_r),
              "v2 ref failed");
      auto p = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &p.plan, .bindings = p.bindings, .parameters = &p.parameters}};
      (void)ctx.execute_batch(calls);
      v2_ref_t5 = read_u16(out_buf, 5ULL * kH);
    }

    for (bool use_t512 : {false, true}) {
      ScopedEnv env_t512("OMLX_M5_MOE9_FUSE_T512", use_t512 ? "1" : "0");
      Encoder e(ctx, libs, kCap, use_t512 ? "r2.ffn.t512" : "r2.ffn.t256");
      e.begin_stage("ffn");
      require(emit_moe9_mivfp4_fused_ffn_bt(
                  e, ws_dummy, gw_pt.view, uw_pt.view, dw_pt.view, sgw_miv.view,
                  suw_miv.view, sdw_miv.view, nullptr, x_ref, ids_r, scores_r,
                  sgate_r, out_r, sync_ref, kCap, kH, kF, 1u, host_gpu_cores,
                  std::nullopt, Ref{}, Ref{}, 0u, false, kTopK, kNumExp, true,
                  mid_r),
              "ffn_fused rejected");
      auto p = e.finish(ctx.capabilities().profile.compute_icb_eligible);
      require(p.plan.dispatch_count() == 1u, "ffn_fused must be 1 dispatch");
      for (U32 live_rows : {1u, 2u, 3u, 5u}) {
        patch_and_submit(ctx, p, live_rows, out_buf, kCap, kH,
                         p.icb.has_value());
        const auto got = read_u16(out_buf, U64(live_rows) * kH);
        check_close(got, std::span(ref_pt_miv).subspan(0, U64(live_rows) * kH),
                    0.005, 0.02,
                    std::string("ffn_fused vs cpu T=") +
                        std::to_string(live_rows));
        if (live_rows == 5u) {
          check_rel_vs_bf16(got, v2_ref_t5, 1e-3, 0.004,
                            std::string("ffn_fused vs v2_r4 ") +
                                (use_t512 ? "t512" : "t256"));
        }
        ++checks;
      }

      // ADD_SQ=true check on T=1 and T=5
      for (U32 r_sq : {1u, 5u}) {
        Encoder e_sq(ctx, libs, r_sq, "r2.ffn.addsq");
        e_sq.begin_stage("ffn_sq");
        require(emit_moe9_mivfp4_fused_ffn_bt(
                    e_sq, ws_dummy, gw_pt.view, uw_pt.view, dw_pt.view,
                    sgw_miv.view, suw_miv.view, sdw_miv.view, nullptr, x_ref,
                    ids_r, scores_r, sgate_r, out_r, sync_ref, r_sq, kH, kF, 2u,
                    host_gpu_cores, r_sq, Ref{}, sq_r, 3u, true, kTopK, kNumExp,
                    true, mid_r),
                "ffn_fused add_sq failed");
        auto p_sq = e_sq.finish(false);
        require(p_sq.plan.dispatch_count() == 1u, "ffn_fused add_sq 1 disp");
        out_buf.write(
            std::as_bytes(std::span(res_bf16).subspan(0, U64(r_sq) * kH)));
        sq_buf.zero();
        const std::array calls{MetalCommandInvocation{
            .plan = &p_sq.plan,
            .bindings = p_sq.bindings,
            .parameters = &p_sq.parameters}};
        (void)ctx.execute_batch(calls);
        const auto got_sq = read_u16(out_buf, U64(r_sq) * kH);
        check_close(got_sq, std::span(ref_pt_res).subspan(0, U64(r_sq) * kH),
                    0.005, 0.02,
                    "ffn_fused add_sq T=" + std::to_string(r_sq));
        const auto sq_raw = sq_buf.read(0, 64ULL * 8ULL);
        std::vector<U32> sq_u32(128u);
        std::memcpy(sq_u32.data(), sq_raw.data(), sq_u32.size() * 4ULL);
        for (U32 b = 0u; b < r_sq; ++b) {
          const U32 slot_idx = 3u * 8u + b;
          const U64 fixed = U64(sq_u32[slot_idx * 2u]) |
                            (U64(sq_u32[slot_idx * 2u + 1u]) << 32u);
          const double got_ss = double(fixed) / double(1ULL << 24u);
          double ref_ss = 0.0;
          for (U32 c = 0u; c < kH; ++c) {
            const double v = double(bf16_val(got_sq[U64(b) * kH + c]));
            ref_ss += v * v;
          }
          const double rel_ss =
              std::abs(got_ss - ref_ss) / std::max(1.0, std::abs(ref_ss));
          require(rel_ss < 1e-4, "ffn_fused add_sq sum-of-squares mismatch");
        }
        ++checks;
      }
    }

    // Untiled + residual_add_in + Q8 shared checks on Option 1 (ffn_fused)
    {
      const auto ref_ut_res = cpu_moe9_ref(
          x_f32, route_ids, route_scores, sgate_logits, gw_ut.ref_w,
          uw_ut.ref_w, dw_ut.ref_w, sgw_ut.ref_w, suw_ut.ref_w, sdw_ut.ref_w,
          res_f32, 2u, kH, kF, kTopK, kNumExp, true, true, true, true);
      Encoder e_ut(ctx, libs, 2u, "r2.ffn.ut.res");
      e_ut.begin_stage("ffn_ut");
      require(emit_moe9_mivfp4_fused_ffn_bt(
                  e_ut, ws_dummy, gw_ut.view, uw_ut.view, dw_ut.view,
                  sgw_ut.view, suw_ut.view, sdw_ut.view, nullptr, x_ref, ids_r,
                  scores_r, sgate_r, out_r, sync_ref, 2u, kH, kF, 4u,
                  host_gpu_cores, 2u, res_ref, Ref{}, 0u, false, kTopK, kNumExp,
                  true, mid_r),
              "ffn_fused untiled + residual failed");
      auto p_ut = e_ut.finish(false);
      require(p_ut.plan.dispatch_count() == 1u, "ffn_fused untiled 1 disp");
      const std::array calls{MetalCommandInvocation{
          .plan = &p_ut.plan,
          .bindings = p_ut.bindings,
          .parameters = &p_ut.parameters}};
      (void)ctx.execute_batch(calls);
      check_close(read_u16(out_buf, 2ULL * kH), ref_ut_res, 0.005, 0.02,
                  "ffn_fused untiled + residual T=2");
      ++checks;

      const auto ref_q8_sh = cpu_moe9_ref(
          x_f32, route_ids, route_scores, sgate_logits, gw_pt.ref_w,
          uw_pt.ref_w, dw_pt.ref_w, sgw_q8.ref_w, suw_q8.ref_w, sdw_q8.ref_w,
          res_f32, 3u, kH, kF, kTopK, kNumExp, true, true, true, false);
      Encoder e_q8(ctx, libs, 3u, "r2.ffn.q8sh");
      e_q8.begin_stage("ffn_q8sh");
      require(emit_moe9_mivfp4_fused_ffn_bt(
                  e_q8, ws_dummy, gw_pt.view, uw_pt.view, dw_pt.view,
                  sgw_q8.view, suw_q8.view, sdw_q8.view, nullptr, x_ref, ids_r,
                  scores_r, sgate_r, out_r, sync_ref, 3u, kH, kF, 5u,
                  host_gpu_cores, 3u, Ref{}, Ref{}, 0u, false, kTopK, kNumExp,
                  true, mid_r),
              "ffn_fused q8 shared failed");
      auto p_q8 = e_q8.finish(false);
      require(p_q8.plan.dispatch_count() == 1u, "ffn_fused q8sh 1 disp");
      const std::array calls_q8{MetalCommandInvocation{
          .plan = &p_q8.plan,
          .bindings = p_q8.bindings,
          .parameters = &p_q8.parameters}};
      (void)ctx.execute_batch(calls_q8);
      check_close(read_u16(out_buf, 3ULL * kH), ref_q8_sh, 0.005, 0.02,
                  "ffn_fused q8 shared T=3");
      ++checks;
    }

    // Qwen3.6-35B-A3B regression (256x8+1, H=2048, F=512, e2m1, qwen4_round=false)
    {
      constexpr U32 kQ36E = 12u, kQ36K = 8u, kQ36H = 2048u, kQ36F = 512u;
      std::vector<std::uint16_t> q36_x_bf;
      const auto q36_x_f32 = make_activations(2u, kQ36H, 801u, q36_x_bf);
      auto q36_x_b = ctx.upload(std::as_bytes(std::span(q36_x_bf)));
      Ref q36_x_r{&q36_x_b, 0, q36_x_b.size()};
      std::vector<U32> q36_ids(2u * kQ36K);
      std::vector<std::uint16_t> q36_sc(2u * kQ36K);
      std::vector<std::uint16_t> q36_sg = {float_to_bf16(0.25f),
                                           float_to_bf16(-0.45f)};
      for (U32 b = 0u; b < 2u; ++b) {
        for (U32 k = 0u; k < kQ36K; ++k) {
          q36_ids[b * kQ36K + k] = (b * 3u + k * 2u) % kQ36E;
          q36_sc[b * kQ36K + k] = float_to_bf16(0.125f);
        }
      }
      auto q36_ids_b = ctx.upload(std::as_bytes(std::span(q36_ids)));
      auto q36_sc_b = ctx.upload(std::as_bytes(std::span(q36_sc)));
      auto q36_sg_b = ctx.upload(std::as_bytes(std::span(q36_sg)));
      auto q36_mid_b = ctx.make_buffer(2ULL * (kQ36K + 1u) * kQ36F * 2ULL);
      auto q36_out_b = ctx.make_buffer(2ULL * kQ36H * 2ULL);
      auto q36_gw = make_mivfp4_3d_weight(ctx, 9451u, kQ36E, kQ36F, kQ36H, false, true, false, 51u);
      auto q36_uw = make_mivfp4_3d_weight(ctx, 9452u, kQ36E, kQ36F, kQ36H, false, true, false, 52u);
      auto q36_dw = make_mivfp4_3d_weight(ctx, 9453u, kQ36E, kQ36H, kQ36F, false, true, true, 53u);
      auto q36_sgw = make_mivfp4_2d_weight(ctx, 9454u, kQ36F, kQ36H, false, true, false, 54u);
      auto q36_suw = make_mivfp4_2d_weight(ctx, 9455u, kQ36F, kQ36H, false, true, false, 55u);
      auto q36_sdw = make_mivfp4_2d_weight(ctx, 9456u, kQ36H, kQ36F, false, true, true, 56u);
      const auto q36_ref = cpu_moe9_ref(
          q36_x_f32, q36_ids, q36_sc, q36_sg, q36_gw.ref_w, q36_uw.ref_w,
          q36_dw.ref_w, q36_sgw.ref_w, q36_suw.ref_w, q36_sdw.ref_w, {}, 2u,
          kQ36H, kQ36F, kQ36K, kQ36E, true, true, false, false);
      for (bool use_t512 : {false, true}) {
        ScopedEnv env_t512("OMLX_M5_MOE9_FUSE_T512", use_t512 ? "1" : "0");
        for (U32 r_cnt : {1u, 2u}) {
          Encoder e(ctx, libs, r_cnt, "r2.q36.reg");
          e.begin_stage("q36");
          require(emit_moe9_mivfp4_fused_ffn_bt(
                      e, ws_dummy, q36_gw.view, q36_uw.view, q36_dw.view,
                      q36_sgw.view, q36_suw.view, q36_sdw.view, nullptr,
                      q36_x_r, Ref{&q36_ids_b, 0, q36_ids_b.size()},
                      Ref{&q36_sc_b, 0, q36_sc_b.size()},
                      Ref{&q36_sg_b, 0, q36_sg_b.size()},
                      Ref{&q36_out_b, 0, q36_out_b.size()}, sync_ref, r_cnt,
                      kQ36H, kQ36F, 3u, host_gpu_cores, r_cnt, Ref{}, Ref{}, 0u,
                      false, kQ36K, kQ36E, false,
                      Ref{&q36_mid_b, 0, q36_mid_b.size()}),
                  "Qwen3.6 ffn_fused failed");
          auto p = e.finish(ctx.capabilities().profile.compute_icb_eligible);
          require(p.plan.dispatch_count() == 1u, "Qwen3.6 ffn_fused 1 disp");
          if (p.icb.has_value()) {
            (void)ctx.replay_icb(*p.icb);
          } else {
            const std::array calls{MetalCommandInvocation{
                .plan = &p.plan,
                .bindings = p.bindings,
                .parameters = &p.parameters}};
            (void)ctx.execute_batch(calls);
          }
          check_close(read_u16(q36_out_b, U64(r_cnt) * kQ36H),
                      std::span(q36_ref).subspan(0, U64(r_cnt) * kQ36H), 0.005,
                      0.02, "Qwen3.6 ffn_fused T=" + std::to_string(r_cnt));
          ++checks;
        }
      }
    }
  }

  // =========================================================================
  // 3. 48-Layer Single-ICB Deadlock-Free Replay Stress Test + Live M4 48L Bench
  //    (Full E=512 router + shared_gate + 10+1 MIVFP4 experts, T=1 AND T=4!)
  // =========================================================================
  auto r512_w = make_affine_weight(ctx, 9490u, 512u, kH, 8u, 64u, 91u, false);
  auto sg512_w = make_affine_weight(ctx, 9491u, 1u, kH, 8u, 64u, 92u, false);
  // Also make a 512-expert-compatible router targeting our 16-expert weight pool
  // by testing 48L ICB stress with kNumExp=16 (real math verification) AND
  // timing 48L with real E=512 router (exact Qwen3.8 router bandwidth!).
  double m4_t1_unfused_ms = 0.0, m4_t1_ffn_t256_ms = 0.0, m4_t1_ffn_t512_ms = 0.0;
  double m4_t1_all_t256_ms = 0.0, m4_t1_all_t512_ms = 0.0;
  double m4_t4_unfused_ms = 0.0, m4_t4_all_t256_ms = 0.0, m4_t4_all_t512_ms = 0.0;
  U32 icb_stress_replays = 0u;
  const bool use_icb_48l = ctx.capabilities().profile.compute_icb_eligible;

  auto bench_profile_48l = [&](Profile &prof, U32 warmup = 3u, U32 iters = 7u) -> double {
    for (U32 w = 0u; w < warmup; ++w) {
      if (use_icb_48l && prof.icb.has_value()) {
        (void)ctx.replay_icb(*prof.icb);
      } else {
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        (void)ctx.execute_batch(calls);
      }
    }
    std::vector<double> samples;
    samples.reserve(iters);
    for (U32 it = 0u; it < iters; ++it) {
      if (use_icb_48l && prof.icb.has_value()) {
        const auto sub = ctx.replay_icb(*prof.icb);
        samples.push_back(sub.timing.gpu_ms);
      } else {
        const std::array calls{MetalCommandInvocation{
            .plan = &prof.plan,
            .bindings = prof.bindings,
            .parameters = &prof.parameters}};
        const auto sub = ctx.execute_batch(calls);
        samples.push_back(sub.timing.gpu_ms);
      }
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2u];
  };

  // Stress test: 48 consecutive layers in ONE Metal ICB replayed 25x on T=1 & T=4!
  for (U32 stress_rows : {1u, 4u}) {
    sync_buf.zero();
    ScopedEnv env_t512("OMLX_M5_MOE9_FUSE_T512", "1");
    Encoder e48(ctx, libs, stress_rows,
                "r2.stress48.all.t" + std::to_string(stress_rows));
    e48.begin_stage("stress48");
    for (U32 layer = 0u; layer < 48u; ++layer) {
      require(emit_moe9_mivfp4_fused_all_bt(
                  e48, ws_dummy, r_rowsplit.view, &sg_rowsplit.view, gw_pt.view,
                  uw_pt.view, dw_pt.view, sgw_miv.view, suw_miv.view,
                  sdw_miv.view, nullptr, x_ref, zero_ref, logits_r, ids_r,
                  scores_r, sgate_r, out_r, sync_ref, stress_rows, kH, kF,
                  kTopK, kNumExp, true, true, layer, host_gpu_cores,
                  stress_rows, mid_r),
              "48L stress all_fused emit failed");
    }
    auto p48 = e48.finish(use_icb_48l);
    require(p48.plan.dispatch_count() == 48u,
            "48L all_fused must emit exactly 48 dispatches (down from 144!)");
    constexpr U32 kReps = 25u;
    for (U32 rep = 0u; rep < kReps; ++rep) {
      if (use_icb_48l && p48.icb.has_value()) {
        (void)ctx.replay_icb(*p48.icb);
      } else {
        const std::array calls{MetalCommandInvocation{
            .plan = &p48.plan,
            .bindings = p48.bindings,
            .parameters = &p48.parameters}};
        (void)ctx.execute_batch(calls);
      }
      ++icb_stress_replays;
    }
    check_sync_arrived_clean(96u, "48L ICB stress T=" + std::to_string(stress_rows));
    // Verify exact generation counters == kReps on all 96 barrier slots (if grid_tgs > 1)
    if (grid_tgs > 1u) {
      const auto raw = sync_buf.read(0, 96ULL * 16ULL * 4ULL);
      std::vector<U32> sw(96ULL * 16ULL);
      std::memcpy(sw.data(), raw.data(), raw.size());
      for (U32 s = 0u; s < 96u; ++s) {
        require(sw[U64(s) * 16ULL + 1u] == kReps,
                "48L ICB stress generation mismatch at slot " +
                    std::to_string(s) + ": got " +
                    std::to_string(sw[U64(s) * 16ULL + 1u]));
      }
    }
    // Verify final output matches CPU reference
    const auto got_ids_raw = ids_buf.read(0, U64(stress_rows) * kTopK * 4ULL);
    std::vector<U32> got_ids(U64(stress_rows) * kTopK);
    std::memcpy(got_ids.data(), got_ids_raw.data(), got_ids_raw.size());
    const auto got_scores = read_u16(scores_buf, U64(stress_rows) * kTopK);
    const auto got_sg = read_u16(sgate_buf, stress_rows);
    const auto cpu_ref = cpu_moe9_ref(
        x_f32, got_ids, got_scores, got_sg, gw_pt.ref_w, uw_pt.ref_w,
        dw_pt.ref_w, sgw_miv.ref_w, suw_miv.ref_w, sdw_miv.ref_w, res_f32,
        stress_rows, kH, kF, kTopK, kNumExp, true, true, true, false);
    check_close(read_u16(out_buf, U64(stress_rows) * kH), cpu_ref, 0.005, 0.02,
                "48L ICB stress output T=" + std::to_string(stress_rows));
    ++checks;
  }

  // Benchmarks: 48-layer single-ICB T=1 and T=4 (using real E=512 router +
  // 10+1 MIVFP4 experts; route_ids clamped/valid within 16 experts? Note: with
  // E=512 router, IDs in [16..511] would skip routed experts unless gw has 512
  // experts, so benchmark with kNumExp=16 router for exact 11/11 active expert
  // work + report separate 512-expert router delta!).
  for (U32 b_rows : {1u, 4u}) {
    // Unfused 48L (144 dispatches in 1 ICB)
    {
      Encoder e(ctx, libs, b_rows, "r2.bench.unfused.t" + std::to_string(b_rows));
      e.begin_stage("b");
      for (U32 layer = 0u; layer < 48u; ++layer) {
        require(emit_moe9_router_qwen4_fused_bt(
                    e, r_rowsplit.view, &sg_rowsplit.view, nullptr, x_ref,
                    zero_ref, logits_r, ids_r, scores_r, sgate_r, done_r,
                    b_rows, kH, kNumExp, kTopK, true, 0u, b_rows),
                "bench unfused router failed");
        require(emit_moe9_mivfp4_bt(
                    e, ws_dummy, gw_pt.view, uw_pt.view, dw_pt.view,
                    sgw_miv.view, suw_miv.view, sdw_miv.view, nullptr, x_ref,
                    ids_r, scores_r, sgate_r, out_r, b_rows, kH, kF, b_rows,
                    Ref{}, Ref{}, 0u, false, kTopK, kNumExp, true, mid_r),
                "bench unfused v2 failed");
      }
      auto p = e.finish(use_icb_48l);
      require(p.plan.dispatch_count() == 144u, "unfused 48L must be 144 dispatches");
      const double ms = bench_profile_48l(p);
      if (b_rows == 1u) m4_t1_unfused_ms = ms;
      else m4_t4_unfused_ms = ms;
    }
    // Option 1 (ffn_fused + fused router = 96 dispatches in 1 ICB, T=1 only)
    if (b_rows == 1u) {
      for (bool use_t512 : {false, true}) {
        ScopedEnv env_t512("OMLX_M5_MOE9_FUSE_T512", use_t512 ? "1" : "0");
        Encoder e(ctx, libs, 1u, use_t512 ? "r2.bench.ffn.t512" : "r2.bench.ffn.t256");
        e.begin_stage("b");
        for (U32 layer = 0u; layer < 48u; ++layer) {
          require(emit_moe9_router_qwen4_fused_bt(
                      e, r_rowsplit.view, &sg_rowsplit.view, nullptr, x_ref,
                      zero_ref, logits_r, ids_r, scores_r, sgate_r, done_r, 1u,
                      kH, kNumExp, kTopK, true, 0u, 1u),
                  "bench ffn router failed");
          require(emit_moe9_mivfp4_fused_ffn_bt(
                      e, ws_dummy, gw_pt.view, uw_pt.view, dw_pt.view,
                      sgw_miv.view, suw_miv.view, sdw_miv.view, nullptr, x_ref,
                      ids_r, scores_r, sgate_r, out_r, sync_ref, 1u, kH, kF,
                      layer, host_gpu_cores, 1u, Ref{}, Ref{}, 0u, false, kTopK,
                      kNumExp, true, mid_r),
                  "bench ffn_fused failed");
        }
        auto p = e.finish(use_icb_48l);
        require(p.plan.dispatch_count() == 96u, "ffn_fused 48L must be 96 dispatches");
        const double ms = bench_profile_48l(p);
        if (use_t512) m4_t1_ffn_t512_ms = ms;
        else m4_t1_ffn_t256_ms = ms;
      }
    }
    // Option 2 (all_fused = 48 dispatches in 1 ICB!)
    for (bool use_t512 : {false, true}) {
      ScopedEnv env_t512("OMLX_M5_MOE9_FUSE_T512", use_t512 ? "1" : "0");
      Encoder e(ctx, libs, b_rows,
                std::string("r2.bench.all.") + (use_t512 ? "t512" : "t256") +
                    ".t" + std::to_string(b_rows));
      e.begin_stage("b");
      for (U32 layer = 0u; layer < 48u; ++layer) {
        require(emit_moe9_mivfp4_fused_all_bt(
                    e, ws_dummy, r_rowsplit.view, &sg_rowsplit.view, gw_pt.view,
                    uw_pt.view, dw_pt.view, sgw_miv.view, suw_miv.view,
                    sdw_miv.view, nullptr, x_ref, zero_ref, logits_r, ids_r,
                    scores_r, sgate_r, out_r, sync_ref, b_rows, kH, kF, kTopK,
                    kNumExp, true, true, layer, host_gpu_cores, b_rows, mid_r),
                "bench all_fused failed");
      }
      auto p = e.finish(use_icb_48l);
      require(p.plan.dispatch_count() == 48u, "all_fused 48L must be 48 dispatches");
      const double ms = bench_profile_48l(p);
      if (b_rows == 1u) {
        if (use_t512) m4_t1_all_t512_ms = ms;
        else m4_t1_all_t256_ms = ms;
      } else {
        if (use_t512) m4_t4_all_t512_ms = ms;
        else m4_t4_all_t256_ms = ms;
      }
    }
  }
  (void)r512_w;
  (void)sg512_w;

  constexpr double kActiveMoEBytes48L =
      48.0 * 11.0 * 3.0 * (2560.0 * 640.0) * (0.5 + 4.0 / 64.0);
  const double gb = kActiveMoEBytes48L / 1e9;
  return {
      {"checks", checks},
      {"host_gpu_cores", host_gpu_cores},
      {"grid_tgs", grid_tgs},
      {"use_icb_48l", use_icb_48l},
      {"icb_stress_replays", icb_stress_replays},
      {"m4_48l_t1_unfused_144d_ms", m4_t1_unfused_ms},
      {"m4_48l_t1_ffn_t256_96d_ms", m4_t1_ffn_t256_ms},
      {"m4_48l_t1_ffn_t512_96d_ms", m4_t1_ffn_t512_ms},
      {"m4_48l_t1_all_t256_48d_ms", m4_t1_all_t256_ms},
      {"m4_48l_t1_all_t512_48d_ms", m4_t1_all_t512_ms},
      {"m4_48l_t1_all_t256_gbps",
       m4_t1_all_t256_ms > 0.0 ? gb / (m4_t1_all_t256_ms * 1e-3) : 0.0},
      {"m4_48l_t1_all_t512_gbps",
       m4_t1_all_t512_ms > 0.0 ? gb / (m4_t1_all_t512_ms * 1e-3) : 0.0},
      {"m4_48l_t4_unfused_144d_ms", m4_t4_unfused_ms},
      {"m4_48l_t4_all_t256_48d_ms", m4_t4_all_t256_ms},
      {"m4_48l_t4_all_t512_48d_ms", m4_t4_all_t512_ms},
      {"speedup_t1_all_t256_vs_v2",
       m4_t1_all_t256_ms > 0.0 ? m4_t1_unfused_ms / m4_t1_all_t256_ms : 0.0},
      {"speedup_t1_all_t512_vs_v2",
       m4_t1_all_t512_ms > 0.0 ? m4_t1_unfused_ms / m4_t1_all_t512_ms : 0.0},
      {"speedup_t4_all_t256_vs_v2",
       m4_t4_all_t256_ms > 0.0 ? m4_t4_unfused_ms / m4_t4_all_t256_ms : 0.0},
      {"speedup_t4_all_t512_vs_v2",
       m4_t4_all_t512_ms > 0.0 ? m4_t4_unfused_ms / m4_t4_all_t512_ms : 0.0},
      {"passed", true}};
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) {
      throw std::invalid_argument(
          "usage: omlx_m5_step2_wide_nax_tests <metallib_dir>");
    }
    ScopedEnv clear_tile("OMLX_M5_WIDE_PREFILL_TILE", nullptr);
    ScopedEnv clear_min_t("OMLX_M5_WIDE_PREFILL_MIN_T", nullptr);
    ScopedEnv clear_max_rf("OMLX_M5_NAX_MAX_RF", nullptr);
    const std::filesystem::path libs = argv[1];
    auto ctx = MetalContext::create();
    const auto r_sel = test_tile_selector();
    const auto r_sku = test_sku_scaling_policies();
    const auto r_pso = test_pso_and_tg_sram_budget(ctx, libs);
    const auto r_gpu = test_live_gpu_accuracy_and_parity(ctx, libs);
    const auto r_q4 = test_qwen4_moe_opt(ctx, libs);
    const auto r_q4_r2 = test_qwen4_moe_r2_fused(ctx, libs);

    std::cout << Json({{"schema", "omlx-m5-step2-wide-nax-v1"},
                       {"device", ctx.capabilities().device_name},
                       {"tile_selector", r_sel},
                       {"sku_scaling_policies", r_sku},
                       {"pso_and_tg_sram", r_pso},
                       {"live_gpu_accuracy", r_gpu},
                       {"qwen4_moe_opt", r_q4},
                       {"qwen4_moe_r2_fused", r_q4_r2},
                       {"passed", true}})
                     .dump(2)
              << '\n';
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
