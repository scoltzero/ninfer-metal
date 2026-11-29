#pragma once

#include "affine_nax_cache.h"
#include "forward_plan.h"
#include "omlx_m5/safetensors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace omlx::m5::detail::forward {

// Shared singleton cache of SpinQuant R_1 boundary adapters (`emb_unrot_w`,
// `head_rot_w`, and unabsorbed `norm.final`) used by both DFlashForward and
// unrotated MtpForward when paired with a SpinQuant-rotated target artifact.
class SpinQuantR1Cache final {
public:
  static std::shared_ptr<SpinQuantR1Cache>
  acquire(const std::filesystem::path &basis_path, const MetalContext &ctx,
          const std::filesystem::path &libs, Ref zero, U32 h) {
    static std::mutex mu;
    static std::map<std::string, std::weak_ptr<SpinQuantR1Cache>> pool;
    const bool force_bf16 = []() noexcept {
      const char *env = std::getenv("OMLX_M5_DFLASH_R1_BF16");
      return env != nullptr && std::string_view(env) == "1";
    }();
    const bool use_q8 = !force_bf16 && h >= 512U && (h % 128U) == 0U;
    const bool use_nax = use_q8 && affine_nax_runtime_eligible(ctx, libs);
    const std::string key = basis_path.string() + "#" + std::to_string(h) +
                            (use_q8 ? "#q8" : "#bf16") +
                            (use_nax ? "#nax" : "");
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = pool.find(key); it != pool.end()) {
      if (auto sp = it->second.lock()) {
        return sp;
      }
    }
    const SafeTensorModel basis = SafeTensorModel::open_file(basis_path);
    const auto names_vec = basis.tensor_names();
    const std::set<std::string> names(names_vec.begin(), names_vec.end());
    if (!names.contains("spinquant.r1")) {
      return nullptr;
    }
    const TensorView r1_tv = basis.tensor("spinquant.r1");
    if (r1_tv.info == nullptr || r1_tv.data == nullptr ||
        r1_tv.info->dtype != TensorDType::f32 ||
        r1_tv.info->shape.size() != 2U || r1_tv.info->shape[0] != h ||
        r1_tv.info->shape[1] != h) {
      throw std::runtime_error(
          "SpinQuantR1Cache: spinquant.r1 must be F32 [H, H]");
    }
    const std::size_t hh = std::size_t(h) * std::size_t(h);
    std::vector<float> r1(hh);
    std::memcpy(r1.data(), r1_tv.data, hh * sizeof(float));

    std::vector<float> gamma_final(h, 1.0f);
    std::vector<float> inv_gamma(h, 1.0f);
    bool has_norm_final = false;
    if (names.contains("norm.final")) {
      const TensorView nf_tv = basis.tensor("norm.final");
      if (nf_tv.info != nullptr && nf_tv.data != nullptr &&
          nf_tv.info->dtype == TensorDType::f32 &&
          nf_tv.info->shape.size() == 1U && nf_tv.info->shape[0] == h) {
        std::memcpy(gamma_final.data(), nf_tv.data, std::size_t(h) * sizeof(float));
        has_norm_final = true;
        for (U32 c = 0; c < h; ++c) {
          inv_gamma[c] =
              (std::abs(gamma_final[c]) > 1e-4f) ? (1.0f / gamma_final[c]) : 1.0f;
        }
      }
    }

    auto f32_to_bf16 = [](float v) noexcept -> std::uint16_t {
      std::uint32_t u = 0;
      std::memcpy(&u, &v, 4);
      const std::uint32_t lsb = (u >> 16U) & 1U;
      u += 0x7FFFU + lsb;
      return static_cast<std::uint16_t>(u >> 16U);
    };
    auto bf16_to_f32 = [](std::uint16_t b) noexcept -> float {
      const std::uint32_t u = std::uint32_t(b) << 16U;
      float f = 0.0f;
      std::memcpy(&f, &u, 4);
      return f;
    };

    auto sp = std::make_shared<SpinQuantR1Cache>();
    sp->has_norm_final = has_norm_final;
    {
      std::vector<std::uint16_t> nf_u16(h);
      for (U32 c = 0; c < h; ++c) {
        nf_u16[c] = f32_to_bf16(gamma_final[c]);
      }
      const U64 nf_bytes = U64(h) * 2ULL;
      auto nf_buf = std::make_unique<MetalBuffer>(ctx.make_buffer(nf_bytes));
      nf_buf->write(std::as_bytes(std::span(nf_u16)));
      sp->norm_final_ref = Ref{nf_buf.get(), 0, nf_bytes};
      sp->norm_final_w.name = "spinquant.norm_final";
      sp->norm_final_w.object_id = ~3U;
      sp->norm_final_w.format = "direct_bf16_v1";
      sp->norm_final_w.layout = "contiguous_le_v1";
      sp->norm_final_w.parent_shape = {U64(h)};
      sp->norm_final_w.row_count = h;
      sp->norm_final_w.in_features = 1;
      sp->norm_final_w.padded_k = 1;
      sp->norm_final_w.planes.push_back(MaterializedPlaneView{
          .kind = "data", .buffer = nf_buf.get(), .offset = 0, .bytes = nf_bytes});
      sp->owned_buffers.push_back(std::move(nf_buf));
    }

    if (use_q8) {
      constexpr U32 kGroup = 64U;
      const U32 groups = h / kGroup;
      const std::size_t sb_count = std::size_t(h) * std::size_t(groups);
      auto build_q8_weight = [&](std::string nm, U32 oid, bool transpose_inv_g,
                                 std::vector<std::unique_ptr<MetalBuffer>> &out_bufs)
          -> MaterializedWeightView {
        std::vector<std::uint8_t> codes(hh);
        std::vector<std::uint16_t> scales(sb_count);
        std::vector<std::uint16_t> biases(sb_count);
        std::array<float, kGroup> vals{};
        for (U32 r = 0; r < h; ++r) {
          for (U32 g = 0; g < groups; ++g) {
            const U32 c0 = g * kGroup;
            float lo = std::numeric_limits<float>::infinity();
            float hi = -std::numeric_limits<float>::infinity();
            for (U32 j = 0; j < kGroup; ++j) {
              const U32 c = c0 + j;
              const float v = transpose_inv_g
                                  ? (r1[std::size_t(c) * h + r] * inv_gamma[c])
                                  : r1[std::size_t(r) * h + c];
              vals[j] = v;
              if (v < lo) lo = v;
              if (v > hi) hi = v;
            }
            const float span = hi - lo;
            const std::uint16_t s_u16 =
                f32_to_bf16((span > 0.0f) ? (span / 255.0f) : 0.0f);
            const std::uint16_t b_u16 = f32_to_bf16(lo);
            const std::size_t sb_idx = std::size_t(r) * groups + g;
            scales[sb_idx] = s_u16;
            biases[sb_idx] = b_u16;
            const float s_f = bf16_to_f32(s_u16);
            const float b_f = bf16_to_f32(b_u16);
            std::uint8_t *dst = codes.data() + std::size_t(r) * h + c0;
            if (s_f > 0.0f) {
              const float inv_s = 1.0f / s_f;
              for (U32 j = 0; j < kGroup; ++j) {
                const long q = std::lround((vals[j] - b_f) * inv_s);
                dst[j] = static_cast<std::uint8_t>(std::clamp<long>(q, 0L, 255L));
              }
            } else {
              std::memset(dst, 0, kGroup);
            }
          }
        }
        const U64 code_bytes = U64(hh);
        const U64 sb_bytes = U64(sb_count) * 2ULL;
        auto code_buf = std::make_unique<MetalBuffer>(ctx.make_buffer(code_bytes));
        auto scale_buf = std::make_unique<MetalBuffer>(ctx.make_buffer(sb_bytes));
        auto bias_buf = std::make_unique<MetalBuffer>(ctx.make_buffer(sb_bytes));
        code_buf->write(std::as_bytes(std::span(codes)));
        scale_buf->write(std::as_bytes(std::span(scales)));
        bias_buf->write(std::as_bytes(std::span(biases)));

        MaterializedWeightView mv;
        mv.name = std::move(nm);
        mv.object_id = oid;
        mv.format = "oq_affine_q8_g64_bf16_v1";
        mv.layout = "oq_rowsplit_k128_v1";
        mv.parent_shape = {U64(h), U64(h)};
        mv.row_count = h;
        mv.in_features = h;
        mv.padded_k = h;
        mv.planes.push_back(MaterializedPlaneView{
            .kind = "code", .buffer = code_buf.get(), .offset = 0, .bytes = code_bytes});
        mv.planes.push_back(MaterializedPlaneView{
            .kind = "scale", .buffer = scale_buf.get(), .offset = 0, .bytes = sb_bytes});
        mv.planes.push_back(MaterializedPlaneView{
            .kind = "bias", .buffer = bias_buf.get(), .offset = 0, .bytes = sb_bytes});
        out_bufs.push_back(std::move(code_buf));
        out_bufs.push_back(std::move(scale_buf));
        out_bufs.push_back(std::move(bias_buf));
        return mv;
      };

      std::vector<std::unique_ptr<MetalBuffer>> staging_bufs;
      sp->emb_unrot_w = build_q8_weight("spinquant_r1_emb_unrot",
                                        ~1U, false, staging_bufs);
      sp->head_rot_w = build_q8_weight("spinquant_r1_head_rot",
                                       ~2U, true, staging_bufs);
      if (use_nax) {
        auto nax = std::make_unique<AffineNaxCache>();
        nax->set_target_split_k(8U);
        nax->register_weight(sp->emb_unrot_w, zero);
        nax->register_weight(sp->head_rot_w, zero);
        nax->build(ctx, libs, zero);
        const auto *emb_tw = nax->find(sp->emb_unrot_w.object_id);
        const auto *head_tw = nax->find(sp->head_rot_w.object_id);
        if (emb_tw != nullptr && head_tw != nullptr) {
          auto rebind_pretiled = [](MaterializedWeightView &mv,
                                    const TiledAffineWeight &tw) {
            mv.layout = "oq_nax_lane_g64_v2";
            mv.planes.clear();
            mv.planes.push_back(MaterializedPlaneView{
                .kind = "nax_codes",
                .buffer = tw.codes.buffer,
                .offset = tw.codes.offset,
                .bytes = tw.codes.bytes});
            mv.planes.push_back(MaterializedPlaneView{
                .kind = "nax_sb",
                .buffer = tw.sb.buffer,
                .offset = tw.sb.offset,
                .bytes = tw.sb.bytes});
            if (tw.sb_tiled.buffer != nullptr && tw.sb_tiled.bytes > 0) {
              mv.planes.push_back(MaterializedPlaneView{
                  .kind = "nax_sb_tiled",
                  .buffer = tw.sb_tiled.buffer,
                  .offset = tw.sb_tiled.offset,
                  .bytes = tw.sb_tiled.bytes});
            }
          };
          rebind_pretiled(sp->emb_unrot_w, *emb_tw);
          rebind_pretiled(sp->head_rot_w, *head_tw);
          sp->emb_unrot_tw = emb_tw;
          sp->head_rot_tw = head_tw;
          sp->nax_cache = std::move(nax);
          staging_bufs.clear();
        }
      }
      if (!staging_bufs.empty()) {
        for (auto &b : staging_bufs) {
          sp->owned_buffers.push_back(std::move(b));
        }
      }
      pool[key] = sp;
      return sp;
    }

    std::vector<std::uint16_t> emb_u16(hh);
    std::vector<std::uint16_t> head_u16(hh);
    for (U32 r = 0; r < h; ++r) {
      for (U32 c = 0; c < h; ++c) {
        emb_u16[std::size_t(r) * h + c] =
            f32_to_bf16(r1[std::size_t(r) * h + c]);
        head_u16[std::size_t(r) * h + c] =
            f32_to_bf16(r1[std::size_t(c) * h + r] * inv_gamma[c]);
      }
    }

    const U64 bytes = U64(hh) * 2ULL;
    auto emb_buf = std::make_unique<MetalBuffer>(ctx.make_buffer(bytes));
    auto head_buf = std::make_unique<MetalBuffer>(ctx.make_buffer(bytes));
    emb_buf->write(std::as_bytes(std::span(emb_u16)));
    head_buf->write(std::as_bytes(std::span(head_u16)));

    auto make_view = [&](std::string nm, U32 oid,
                         MetalBuffer *buf) -> MaterializedWeightView {
      MaterializedWeightView mv;
      mv.name = std::move(nm);
      mv.object_id = oid;
      mv.format = "direct_bf16_v1";
      mv.layout = "contiguous_le_v1";
      mv.parent_shape = {U64(h), U64(h)};
      mv.row_count = h;
      mv.in_features = h;
      mv.padded_k = h;
      mv.planes.push_back(MaterializedPlaneView{
          .kind = "data", .buffer = buf, .offset = 0, .bytes = bytes});
      return mv;
    };
    sp->emb_unrot_w =
        make_view("spinquant_r1_emb_unrot", ~1U, emb_buf.get());
    sp->head_rot_w =
        make_view("spinquant_r1_head_rot", ~2U, head_buf.get());
    sp->owned_buffers.push_back(std::move(emb_buf));
    sp->owned_buffers.push_back(std::move(head_buf));
    pool[key] = sp;
    return sp;
  }

  bool nax_active() const noexcept {
    return emb_unrot_tw != nullptr && head_rot_tw != nullptr;
  }

  std::vector<std::unique_ptr<MetalBuffer>> owned_buffers;
  std::unique_ptr<AffineNaxCache> nax_cache;
  const TiledAffineWeight *emb_unrot_tw = nullptr;
  const TiledAffineWeight *head_rot_tw = nullptr;
  MaterializedWeightView emb_unrot_w;
  MaterializedWeightView head_rot_w;
  MaterializedWeightView norm_final_w;
  Ref norm_final_ref{};
  bool has_norm_final = false;
};

} // namespace omlx::m5::detail::forward
