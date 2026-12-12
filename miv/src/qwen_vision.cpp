#include "qwen_vision.h"

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "forward_plan.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/safetensors.h"

namespace omlx::m5 {
namespace {

using namespace detail::forward;

struct VisionGemmParamsHost {
  U32 m = 0;
  U32 n = 0;
  U32 k = 0;
  U32 epilogue = 0;
};

struct VisionLayerNormParamsHost {
  U32 rows = 0;
  U32 dim = 0;
  float eps = 1e-6F;
};

struct VisionQkvRopeParamsHost {
  U32 patches = 0;
  U32 num_heads = 0;
  U32 head_dim = 0;
  float rope_theta = 10000.0F;
};

struct VisionFlashAttnParamsHost {
  U32 patches = 0;
  U32 num_heads = 0;
  U32 head_dim = 0;
  U32 num_images = 0;
  float scale = 1.0F;
};

template <class T>
std::vector<std::byte> pod_bytes(const T &v) {
  const auto b = std::as_bytes(std::span(&v, 1));
  return {b.begin(), b.end()};
}

[[nodiscard]] inline float bf16_to_float(std::uint16_t bits) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

[[nodiscard]] inline std::uint16_t float_to_bf16(float value) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
    return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
  }
  const std::uint32_t lsb = (bits >> 16) & 1U;
  return static_cast<std::uint16_t>((bits + 0x7FFFU + lsb) >> 16);
}

[[nodiscard]] std::uint64_t checked_product(
    std::span<const std::uint64_t> dims, std::string_view label) {
  if (dims.empty()) {
    throw std::invalid_argument(std::string(label) + ": empty shape");
  }
  std::uint64_t total = 1;
  for (const auto d : dims) {
    if (d == 0) {
      throw std::invalid_argument(std::string(label) + ": zero dimension");
    }
    if (total > std::numeric_limits<std::uint64_t>::max() / d) {
      throw std::overflow_error(std::string(label) + ": shape overflow");
    }
    total *= d;
  }
  return total;
}

[[nodiscard]] const ArtifactObject &require_bf16_object(
    const std::unordered_map<std::string_view, const ArtifactObject *> &objs,
    const std::string &name, std::uint64_t expected_elements) {
  const auto it = objs.find(name);
  if (it == objs.end()) {
    throw std::runtime_error("missing required vision tensor: " + name);
  }
  const auto &obj = *it->second;
  if (obj.format != "direct_bf16_v1") {
    throw std::invalid_argument("vision tensor '" + obj.name +
                                "' must be direct_bf16_v1, got " + obj.format);
  }
  const auto elem_count = checked_product(obj.shape, obj.name);
  if (elem_count != expected_elements) {
    throw std::invalid_argument(
        "vision tensor '" + obj.name + "' element count mismatch: expected " +
        std::to_string(expected_elements) + ", got " +
        std::to_string(elem_count));
  }
  return obj;
}

[[nodiscard]] std::vector<std::uint16_t> read_direct_bf16(
    const ArtifactModel &artifact, const ArtifactObject &obj,
    std::uint64_t expected_elements) {
  const auto bytes =
      artifact.plane_bytes(obj, artifact.plane(obj, "data"));
  const std::size_t expected_bytes =
      static_cast<std::size_t>(expected_elements) * sizeof(std::uint16_t);
  if (bytes.size() != expected_bytes) {
    throw std::invalid_argument(
        "vision tensor '" + obj.name + "' byte length mismatch: expected " +
        std::to_string(expected_bytes) + ", got " +
        std::to_string(bytes.size()));
  }
  std::vector<std::uint16_t> out(static_cast<std::size_t>(expected_elements));
  std::memcpy(out.data(), bytes.data(), expected_bytes);
  return out;
}

[[nodiscard]] MetalBuffer upload_bf16_object(
    const MetalContext &context, const ArtifactModel &artifact,
    const std::unordered_map<std::string_view, const ArtifactObject *> &objs,
    const std::string &name, std::uint64_t expected_elements,
    std::uint64_t &total_bytes) {
  const auto &obj = require_bf16_object(objs, name, expected_elements);
  const auto bytes =
      artifact.plane_bytes(obj, artifact.plane(obj, "data"));
  const std::size_t expected_bytes =
      static_cast<std::size_t>(expected_elements) * sizeof(std::uint16_t);
  if (bytes.size() != expected_bytes) {
    throw std::invalid_argument("vision tensor '" + obj.name +
                                "' plane size mismatch");
  }
  total_bytes += bytes.size();
  return context.upload(bytes);
}

[[nodiscard]] MetalBuffer upload_bf16_vec(
    const MetalContext &context, std::span<const std::uint16_t> vec,
    std::uint64_t expected_elements, std::string_view label,
    std::uint64_t &total_bytes) {
  if (vec.size() != expected_elements) {
    throw std::invalid_argument(std::string(label) + " size mismatch");
  }
  const auto bytes = std::as_bytes(vec);
  total_bytes += bytes.size();
  return context.upload(bytes);
}

[[nodiscard]] std::filesystem::path resolve_rotation_basis_path(
    const ArtifactModel &artifact, const std::filesystem::path &model_dir) {
  const auto &summary = artifact.summary();
  const std::string basis_filename =
      summary.rotation_basis_file.empty()
          ? std::string("miv_rotation_basis.safetensors")
          : summary.rotation_basis_file;
  const std::filesystem::path rel(basis_filename);
  if (rel.is_absolute() && std::filesystem::is_regular_file(rel)) {
    return rel;
  }
  const auto by_artifact = artifact.path().parent_path() / rel;
  if (std::filesystem::is_regular_file(by_artifact)) {
    return by_artifact;
  }
  const auto by_model_dir = model_dir / rel;
  if (std::filesystem::is_regular_file(by_model_dir)) {
    return by_model_dir;
  }
  throw std::runtime_error(
      "[miv_rotation_basis_missing] SpinQuant R1 artifact requires rotation "
      "basis file '" +
      basis_filename + "' near '" + model_dir.string() + "'");
}

[[nodiscard]] std::vector<float> load_spinquant_r1_f32(
    const std::filesystem::path &basis_path, std::uint32_t expected_h) {
  const SafeTensorModel basis = SafeTensorModel::open_file(basis_path);
  const auto name_vec = basis.tensor_names();
  const std::set<std::string> names(name_vec.begin(), name_vec.end());
  if (!names.contains("spinquant.r1")) {
    throw std::runtime_error(
        "[miv_rotation_basis_incomplete] spinquant.r1 is missing from " +
        basis_path.string());
  }
  const TensorView tv = basis.tensor("spinquant.r1");
  if (tv.info == nullptr || tv.info->shape.size() != 2 ||
      tv.info->shape[0] != expected_h || tv.info->shape[1] != expected_h) {
    throw std::runtime_error("spinquant.r1 shape mismatch in " +
                             basis_path.string());
  }
  const std::size_t count =
      static_cast<std::size_t>(expected_h) * static_cast<std::size_t>(expected_h);
  std::vector<float> r1(count);
  switch (tv.info->dtype) {
    case TensorDType::f32:
      std::memcpy(r1.data(), tv.data, count * sizeof(float));
      break;
    case TensorDType::bf16:
      for (std::size_t i = 0; i < count; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, tv.data + i * sizeof(std::uint16_t),
                    sizeof(std::uint16_t));
        r1[i] = bf16_to_float(bits);
      }
      break;
    case TensorDType::f16:
      throw std::runtime_error(
          "spinquant.r1 f16 dtype unsupported for vision R1 fold");
    default:
      throw std::runtime_error("unsupported spinquant.r1 dtype in " +
                               basis_path.string());
  }
  return r1;
}

// Compute fast_pos_embed_interpolate indices/weights and 2D RoPE coords in
// exact spatial-merge patch order matching mlx_vlm/models/qwen3_vl/vision.py.
void build_vision_geometry_tables(
    std::span<const PreprocessedVisionImage> images,
    const QwenVisionConfig &cfg, std::vector<std::uint32_t> &pos_idx4,
    std::vector<float> &pos_wgt4, std::vector<std::int32_t> &rope_hw,
    std::vector<std::uint32_t> &cu_seqlens) {
  const std::int32_t merge = cfg.spatial_merge_size;
  const std::int32_t side = static_cast<std::int32_t>(
      std::llround(std::sqrt(static_cast<double>(cfg.num_position_embeddings))));
  if (side <= 0 || side * side != cfg.num_position_embeddings) {
    throw std::invalid_argument(
        "num_position_embeddings must be a positive square");
  }

  std::size_t total_patches = 0;
  std::size_t total_frames = 0;
  for (const auto &im : images) {
    if (im.grid_t <= 0 || im.grid_h <= 0 || im.grid_w <= 0 ||
        (im.grid_h % merge) != 0 || (im.grid_w % merge) != 0) {
      throw std::invalid_argument("invalid vision image grid_thw dimensions");
    }
    const std::size_t expected_elems =
        im.num_patches() * static_cast<std::size_t>(cfg.patch_dim());
    if (im.patches_bf16.size() != expected_elems) {
      throw std::invalid_argument("vision image patches_bf16 size mismatch");
    }
    total_patches += im.num_patches();
    total_frames += static_cast<std::size_t>(im.grid_t);
  }

  pos_idx4.resize(total_patches * 4U);
  pos_wgt4.resize(total_patches * 4U);
  rope_hw.resize(total_patches * 2U);
  cu_seqlens.clear();
  cu_seqlens.reserve(total_frames + 1U);
  cu_seqlens.push_back(0U);

  std::size_t patch_cursor = 0;
  for (const auto &im : images) {
    const std::int32_t T = im.grid_t;
    const std::int32_t H = im.grid_h;
    const std::int32_t W = im.grid_w;
    const std::int32_t mh = H / merge;
    const std::int32_t mw = W / merge;

    std::vector<float> dh_vec(static_cast<std::size_t>(H));
    std::vector<std::int32_t> h0_vec(static_cast<std::size_t>(H));
    std::vector<std::int32_t> h1_vec(static_cast<std::size_t>(H));
    for (std::int32_t r = 0; r < H; ++r) {
      const float val = (H > 1)
                            ? (static_cast<float>(r) * static_cast<float>(side - 1) /
                               static_cast<float>(H - 1))
                            : 0.0F;
      const std::int32_t f = static_cast<std::int32_t>(std::floor(val));
      h0_vec[static_cast<std::size_t>(r)] = f;
      h1_vec[static_cast<std::size_t>(r)] = std::min(f + 1, side - 1);
      dh_vec[static_cast<std::size_t>(r)] = val - static_cast<float>(f);
    }

    std::vector<float> dw_vec(static_cast<std::size_t>(W));
    std::vector<std::int32_t> w0_vec(static_cast<std::size_t>(W));
    std::vector<std::int32_t> w1_vec(static_cast<std::size_t>(W));
    for (std::int32_t c = 0; c < W; ++c) {
      const float val = (W > 1)
                            ? (static_cast<float>(c) * static_cast<float>(side - 1) /
                               static_cast<float>(W - 1))
                            : 0.0F;
      const std::int32_t f = static_cast<std::int32_t>(std::floor(val));
      w0_vec[static_cast<std::size_t>(c)] = f;
      w1_vec[static_cast<std::size_t>(c)] = std::min(f + 1, side - 1);
      dw_vec[static_cast<std::size_t>(c)] = val - static_cast<float>(f);
    }

    for (std::int32_t t = 0; t < T; ++t) {
      for (std::int32_t by = 0; by < mh; ++by) {
        for (std::int32_t bx = 0; bx < mw; ++bx) {
          for (std::int32_t my = 0; my < merge; ++my) {
            for (std::int32_t mx = 0; mx < merge; ++mx) {
              const std::int32_t r = by * merge + my;
              const std::int32_t c = bx * merge + mx;
              const std::int32_t h0 = h0_vec[static_cast<std::size_t>(r)];
              const std::int32_t h1 = h1_vec[static_cast<std::size_t>(r)];
              const std::int32_t w0 = w0_vec[static_cast<std::size_t>(c)];
              const std::int32_t w1 = w1_vec[static_cast<std::size_t>(c)];
              const float dh = dh_vec[static_cast<std::size_t>(r)];
              const float dw = dw_vec[static_cast<std::size_t>(c)];

              const std::size_t i4 = patch_cursor * 4U;
              pos_idx4[i4 + 0U] = static_cast<std::uint32_t>(h0 * side + w0);
              pos_idx4[i4 + 1U] = static_cast<std::uint32_t>(h0 * side + w1);
              pos_idx4[i4 + 2U] = static_cast<std::uint32_t>(h1 * side + w0);
              pos_idx4[i4 + 3U] = static_cast<std::uint32_t>(h1 * side + w1);

              pos_wgt4[i4 + 0U] = (1.0F - dh) * (1.0F - dw);
              pos_wgt4[i4 + 1U] = (1.0F - dh) * dw;
              pos_wgt4[i4 + 2U] = dh * (1.0F - dw);
              pos_wgt4[i4 + 3U] = dh * dw;

              rope_hw[patch_cursor * 2U + 0U] = r;
              rope_hw[patch_cursor * 2U + 1U] = c;
              ++patch_cursor;
            }
          }
        }
      }
      cu_seqlens.push_back(cu_seqlens.back() +
                           static_cast<std::uint32_t>(H * W));
    }
  }
}

void ensure_buffer_capacity(const MetalContext &context, MetalBuffer &buf,
                            std::uint64_t required_bytes) {
  if (required_bytes == 0ULL) {
    return;
  }
  if (buf.size() < required_bytes) {
    buf = context.make_buffer(required_bytes);
  }
}

}  // namespace

struct QwenVisionEngine::Impl {
  const MetalContext &context;
  QwenVisionConfig config;
  std::filesystem::path libraries_dir;
  std::uint64_t weight_bytes = 0;
  bool r1_folded = false;
  bool merger_postshuffle_norm = false;

  MetalBuffer patch_embed_weight;
  MetalBuffer patch_embed_bias;
  MetalBuffer pos_embed_weight;
  std::vector<QwenVisionBlockWeights> blocks;
  MetalBuffer merger_norm_weight;
  MetalBuffer merger_norm_bias;
  MetalBuffer merger_fc1_weight;
  MetalBuffer merger_fc1_bias;
  MetalBuffer merger_fc2_weight;
  MetalBuffer merger_fc2_bias;

  std::mutex scratch_mutex;
  MetalBuffer patches_in_buf;
  MetalBuffer hidden_a_buf;
  MetalBuffer hidden_b_buf;
  MetalBuffer norm_buf;
  MetalBuffer qkv_buf;
  MetalBuffer q_buf;
  MetalBuffer k_buf;
  MetalBuffer v_buf;
  MetalBuffer attn_out_buf;
  MetalBuffer mlp_mid_buf;
  MetalBuffer merger_mid_buf;
  MetalBuffer pos_idx4_buf;
  MetalBuffer pos_wgt4_buf;
  MetalBuffer rope_hw_buf;
  MetalBuffer cu_seqlens_buf;

  Impl(const MetalContext &ctx, QwenVisionConfig cfg,
       std::filesystem::path libs)
      : context(ctx), config(cfg), libraries_dir(std::move(libs)) {}
};

QwenVisionEngine::QwenVisionEngine(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

QwenVisionEngine::~QwenVisionEngine() = default;

const QwenVisionConfig &QwenVisionEngine::config() const noexcept {
  return impl_->config;
}

std::uint64_t QwenVisionEngine::weight_bytes() const noexcept {
  return impl_->weight_bytes;
}

bool QwenVisionEngine::r1_folded() const noexcept { return impl_->r1_folded; }

bool QwenVisionEngine::merger_postshuffle_norm() const noexcept {
  return impl_->merger_postshuffle_norm;
}

bool has_vision_weights(const ArtifactModel &artifact) {
  for (const auto &obj : artifact.objects()) {
    if (obj.name == "model.visual.patch_embed.proj.weight" ||
        obj.name == "visual.patch_embed.proj.weight") {
      return true;
    }
  }
  return false;
}

std::uint64_t estimate_vision_weight_bytes(const ArtifactModel &artifact) {
  std::uint64_t total = 0;
  for (const auto &obj : artifact.objects()) {
    if (classify_model_component(obj.name) == ModelComponent::vision) {
      total += obj.object_bytes;
    }
  }
  return total;
}

void fold_spinquant_r1_into_linear_bf16(
    std::span<const float> r1_hh, std::span<const std::uint16_t> w_bf16,
    std::span<const std::uint16_t> b_bf16, std::uint32_t out_h,
    std::uint32_t in_k, std::vector<std::uint16_t> &out_w_bf16,
    std::vector<std::uint16_t> &out_b_bf16) {
  if (out_h == 0 || in_k == 0) {
    throw std::invalid_argument(
        "fold_spinquant_r1_into_linear_bf16: empty dimension");
  }
  const std::size_t h_sz = out_h;
  const std::size_t k_sz = in_k;
  if (r1_hh.size() != h_sz * h_sz || w_bf16.size() != h_sz * k_sz ||
      b_bf16.size() != h_sz) {
    throw std::invalid_argument(
        "fold_spinquant_r1_into_linear_bf16: buffer size mismatch");
  }

  std::vector<float> w_f32(h_sz * k_sz);
  for (std::size_t i = 0; i < w_bf16.size(); ++i) {
    w_f32[i] = bf16_to_float(w_bf16[i]);
  }
  std::vector<float> out_w_f32(h_sz * k_sz, 0.0F);
  cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
              static_cast<int>(out_h), static_cast<int>(in_k),
              static_cast<int>(out_h), 1.0F, r1_hh.data(),
              static_cast<int>(out_h), w_f32.data(), static_cast<int>(in_k),
              0.0F, out_w_f32.data(), static_cast<int>(in_k));

  std::vector<float> b_f32(h_sz);
  for (std::size_t i = 0; i < h_sz; ++i) {
    b_f32[i] = bf16_to_float(b_bf16[i]);
  }
  std::vector<float> out_b_f32(h_sz, 0.0F);
  cblas_sgemv(CblasRowMajor, CblasTrans, static_cast<int>(out_h),
              static_cast<int>(out_h), 1.0F, r1_hh.data(),
              static_cast<int>(out_h), b_f32.data(), 1, 0.0F,
              out_b_f32.data(), 1);

  out_w_bf16.resize(h_sz * k_sz);
  for (std::size_t i = 0; i < out_w_f32.size(); ++i) {
    out_w_bf16[i] = float_to_bf16(out_w_f32[i]);
  }
  out_b_bf16.resize(h_sz);
  for (std::size_t i = 0; i < out_b_f32.size(); ++i) {
    out_b_bf16[i] = float_to_bf16(out_b_f32[i]);
  }
}

std::unique_ptr<QwenVisionEngine> QwenVisionEngine::create(
    const MetalContext &context, const ArtifactModel &artifact,
    const QwenModelConfig &config, const std::filesystem::path &model_dir,
    const std::filesystem::path &libraries_dir) {
  if (!config.has_vision() || !has_vision_weights(artifact)) {
    return nullptr;
  }
  const auto &vc = config.vision_config;
  std::unordered_map<std::string_view, const ArtifactObject *> objs;
  objs.reserve(artifact.objects().size());
  for (const auto &obj : artifact.objects()) {
    objs.emplace(obj.name, &obj);
  }

  std::string prefix;
  if (objs.contains("model.visual.patch_embed.proj.weight")) {
    prefix = "model.visual.";
  } else if (objs.contains("visual.patch_embed.proj.weight")) {
    prefix = "visual.";
  } else {
    return nullptr;
  }

  auto impl =
      std::make_unique<Impl>(context, config.vision_config, libraries_dir);

  const std::uint64_t h_v = static_cast<std::uint64_t>(vc.hidden_size);
  const std::uint64_t i_v = static_cast<std::uint64_t>(vc.intermediate_size);
  const std::uint64_t patch_dim = static_cast<std::uint64_t>(vc.patch_dim());
  const std::uint64_t pos_rows =
      static_cast<std::uint64_t>(vc.num_position_embeddings);
  const std::uint64_t merge_k =
      h_v * static_cast<std::uint64_t>(vc.merge_unit());
  const std::uint64_t h_out = static_cast<std::uint64_t>(vc.out_hidden_size);

  impl->patch_embed_weight = upload_bf16_object(
      context, artifact, objs, prefix + "patch_embed.proj.weight",
      h_v * patch_dim, impl->weight_bytes);
  impl->patch_embed_bias = upload_bf16_object(
      context, artifact, objs, prefix + "patch_embed.proj.bias", h_v,
      impl->weight_bytes);
  impl->pos_embed_weight = upload_bf16_object(
      context, artifact, objs, prefix + "pos_embed.weight", pos_rows * h_v,
      impl->weight_bytes);

  impl->blocks.reserve(static_cast<std::size_t>(vc.depth));
  for (std::int32_t li = 0; li < vc.depth; ++li) {
    const std::string bp = prefix + "blocks." + std::to_string(li) + ".";
    QwenVisionBlockWeights bw;
    bw.norm1_weight = upload_bf16_object(
        context, artifact, objs, bp + "norm1.weight", h_v, impl->weight_bytes);
    bw.norm1_bias = upload_bf16_object(
        context, artifact, objs, bp + "norm1.bias", h_v, impl->weight_bytes);
    bw.attn_qkv_weight = upload_bf16_object(context, artifact, objs,
                                            bp + "attn.qkv.weight",
                                            3ULL * h_v * h_v, impl->weight_bytes);
    bw.attn_qkv_bias = upload_bf16_object(
        context, artifact, objs, bp + "attn.qkv.bias", 3ULL * h_v,
        impl->weight_bytes);
    bw.attn_proj_weight = upload_bf16_object(
        context, artifact, objs, bp + "attn.proj.weight", h_v * h_v,
        impl->weight_bytes);
    bw.attn_proj_bias = upload_bf16_object(
        context, artifact, objs, bp + "attn.proj.bias", h_v, impl->weight_bytes);
    bw.norm2_weight = upload_bf16_object(
        context, artifact, objs, bp + "norm2.weight", h_v, impl->weight_bytes);
    bw.norm2_bias = upload_bf16_object(
        context, artifact, objs, bp + "norm2.bias", h_v, impl->weight_bytes);
    bw.mlp_fc1_weight = upload_bf16_object(
        context, artifact, objs, bp + "mlp.linear_fc1.weight", i_v * h_v,
        impl->weight_bytes);
    bw.mlp_fc1_bias = upload_bf16_object(
        context, artifact, objs, bp + "mlp.linear_fc1.bias", i_v,
        impl->weight_bytes);
    bw.mlp_fc2_weight = upload_bf16_object(
        context, artifact, objs, bp + "mlp.linear_fc2.weight", h_v * i_v,
        impl->weight_bytes);
    bw.mlp_fc2_bias = upload_bf16_object(
        context, artifact, objs, bp + "mlp.linear_fc2.bias", h_v,
        impl->weight_bytes);
    impl->blocks.push_back(std::move(bw));
  }

  const auto mnw_it = objs.find(prefix + "merger.norm.weight");
  if (mnw_it == objs.end()) {
    throw std::runtime_error("missing required vision tensor: " + prefix +
                             "merger.norm.weight");
  }
  const std::uint64_t mn_elems =
      checked_product(mnw_it->second->shape, mnw_it->second->name);
  if (mn_elems == merge_k) {
    impl->merger_postshuffle_norm = true;
  } else if (mn_elems == h_v) {
    impl->merger_postshuffle_norm = false;
  } else {
    throw std::invalid_argument(
        "unexpected merger.norm.weight element count: " +
        std::to_string(mn_elems));
  }
  impl->merger_norm_weight = upload_bf16_object(
      context, artifact, objs, prefix + "merger.norm.weight", mn_elems,
      impl->weight_bytes);
  impl->merger_norm_bias = upload_bf16_object(
      context, artifact, objs, prefix + "merger.norm.bias", mn_elems,
      impl->weight_bytes);

  impl->merger_fc1_weight = upload_bf16_object(
      context, artifact, objs, prefix + "merger.linear_fc1.weight",
      merge_k * merge_k, impl->weight_bytes);
  impl->merger_fc1_bias = upload_bf16_object(
      context, artifact, objs, prefix + "merger.linear_fc1.bias", merge_k,
      impl->weight_bytes);

  if (artifact.summary().spinquant_r1) {
    const auto &fc2_w_obj = require_bf16_object(
        objs, prefix + "merger.linear_fc2.weight", h_out * merge_k);
    const auto &fc2_b_obj = require_bf16_object(
        objs, prefix + "merger.linear_fc2.bias", h_out);
    const auto w_bf16 = read_direct_bf16(artifact, fc2_w_obj, h_out * merge_k);
    const auto b_bf16 = read_direct_bf16(artifact, fc2_b_obj, h_out);
    const auto basis_path = resolve_rotation_basis_path(artifact, model_dir);
    const auto r1 = load_spinquant_r1_f32(basis_path,
                                          static_cast<std::uint32_t>(h_out));
    std::vector<std::uint16_t> rot_w_bf16;
    std::vector<std::uint16_t> rot_b_bf16;
    fold_spinquant_r1_into_linear_bf16(
        r1, w_bf16, b_bf16, static_cast<std::uint32_t>(h_out),
        static_cast<std::uint32_t>(merge_k), rot_w_bf16, rot_b_bf16);
    const auto w_bytes = std::as_bytes(std::span<const std::uint16_t>(rot_w_bf16));
    const auto b_bytes = std::as_bytes(std::span<const std::uint16_t>(rot_b_bf16));
    impl->weight_bytes += w_bytes.size() + b_bytes.size();
    impl->merger_fc2_weight = context.upload(w_bytes);
    impl->merger_fc2_bias = context.upload(b_bytes);
    impl->r1_folded = true;
  } else {
    impl->merger_fc2_weight = upload_bf16_object(
        context, artifact, objs, prefix + "merger.linear_fc2.weight",
        h_out * merge_k, impl->weight_bytes);
    impl->merger_fc2_bias = upload_bf16_object(
        context, artifact, objs, prefix + "merger.linear_fc2.bias", h_out,
        impl->weight_bytes);
  }

  return std::unique_ptr<QwenVisionEngine>(new QwenVisionEngine(std::move(impl)));
}

std::unique_ptr<QwenVisionEngine> QwenVisionEngine::create_synthetic(
    const MetalContext &context, const QwenVisionConfig &config,
    const SyntheticWeights &weights,
    const std::filesystem::path &libraries_dir) {
  if (weights.blocks.size() != static_cast<std::size_t>(config.depth)) {
    throw std::invalid_argument("synthetic block count mismatch");
  }
  auto impl = std::make_unique<Impl>(context, config, libraries_dir);
  impl->merger_postshuffle_norm = weights.merger_postshuffle_norm;

  const U64 h_v = static_cast<U64>(config.hidden_size);
  const U64 i_v = static_cast<U64>(config.intermediate_size);
  const U64 patch_dim = static_cast<U64>(config.patch_dim());
  const U64 pos_rows = static_cast<U64>(config.num_position_embeddings);
  const U64 merge_k = h_v * static_cast<U64>(config.merge_unit());
  const U64 h_out = static_cast<U64>(config.out_hidden_size);

  impl->patch_embed_weight = upload_bf16_vec(
      context, weights.patch_embed_weight, h_v * patch_dim,
      "patch_embed.weight", impl->weight_bytes);
  impl->patch_embed_bias = upload_bf16_vec(
      context, weights.patch_embed_bias, h_v, "patch_embed.bias",
      impl->weight_bytes);
  impl->pos_embed_weight = upload_bf16_vec(
      context, weights.pos_embed_weight, pos_rows * h_v, "pos_embed.weight",
      impl->weight_bytes);

  impl->blocks.reserve(weights.blocks.size());
  for (const auto &sb : weights.blocks) {
    QwenVisionBlockWeights bw;
    bw.norm1_weight = upload_bf16_vec(context, sb.norm1_weight, h_v,
                                      "norm1.weight", impl->weight_bytes);
    bw.norm1_bias = upload_bf16_vec(context, sb.norm1_bias, h_v, "norm1.bias",
                                    impl->weight_bytes);
    bw.attn_qkv_weight = upload_bf16_vec(context, sb.attn_qkv_weight,
                                         3ULL * h_v * h_v, "attn.qkv.weight",
                                         impl->weight_bytes);
    bw.attn_qkv_bias = upload_bf16_vec(context, sb.attn_qkv_bias, 3ULL * h_v,
                                       "attn.qkv.bias", impl->weight_bytes);
    bw.attn_proj_weight = upload_bf16_vec(context, sb.attn_proj_weight,
                                          h_v * h_v, "attn.proj.weight",
                                          impl->weight_bytes);
    bw.attn_proj_bias = upload_bf16_vec(context, sb.attn_proj_bias, h_v,
                                        "attn.proj.bias", impl->weight_bytes);
    bw.norm2_weight = upload_bf16_vec(context, sb.norm2_weight, h_v,
                                      "norm2.weight", impl->weight_bytes);
    bw.norm2_bias = upload_bf16_vec(context, sb.norm2_bias, h_v, "norm2.bias",
                                    impl->weight_bytes);
    bw.mlp_fc1_weight = upload_bf16_vec(context, sb.mlp_fc1_weight, i_v * h_v,
                                        "mlp.fc1.weight", impl->weight_bytes);
    bw.mlp_fc1_bias = upload_bf16_vec(context, sb.mlp_fc1_bias, i_v,
                                      "mlp.fc1.bias", impl->weight_bytes);
    bw.mlp_fc2_weight = upload_bf16_vec(context, sb.mlp_fc2_weight, h_v * i_v,
                                        "mlp.fc2.weight", impl->weight_bytes);
    bw.mlp_fc2_bias = upload_bf16_vec(context, sb.mlp_fc2_bias, h_v,
                                      "mlp.fc2.bias", impl->weight_bytes);
    impl->blocks.push_back(std::move(bw));
  }

  const U64 norm_dim = impl->merger_postshuffle_norm ? merge_k : h_v;
  impl->merger_norm_weight = upload_bf16_vec(
      context, weights.merger_norm_weight, norm_dim, "merger.norm.weight",
      impl->weight_bytes);
  impl->merger_norm_bias = upload_bf16_vec(
      context, weights.merger_norm_bias, norm_dim, "merger.norm.bias",
      impl->weight_bytes);
  impl->merger_fc1_weight = upload_bf16_vec(
      context, weights.merger_fc1_weight, merge_k * merge_k, "merger.fc1.w",
      impl->weight_bytes);
  impl->merger_fc1_bias = upload_bf16_vec(
      context, weights.merger_fc1_bias, merge_k, "merger.fc1.b",
      impl->weight_bytes);
  impl->merger_fc2_weight = upload_bf16_vec(
      context, weights.merger_fc2_weight, h_out * merge_k, "merger.fc2.w",
      impl->weight_bytes);
  impl->merger_fc2_bias = upload_bf16_vec(
      context, weights.merger_fc2_bias, h_out, "merger.fc2.b",
      impl->weight_bytes);

  return std::unique_ptr<QwenVisionEngine>(new QwenVisionEngine(std::move(impl)));
}

MetalBuffer QwenVisionEngine::encode_images(
    std::span<const PreprocessedVisionImage> images) {
  if (images.empty()) {
    throw std::invalid_argument(
        "QwenVisionEngine::encode_images: empty image list");
  }
  if (impl_->libraries_dir.empty()) {
    throw std::runtime_error(
        "QwenVisionEngine::encode_images: libraries_dir not configured");
  }

  std::vector<std::uint32_t> pos_idx4;
  std::vector<float> pos_wgt4;
  std::vector<std::int32_t> rope_hw;
  std::vector<std::uint32_t> cu_seqlens;
  build_vision_geometry_tables(images, impl_->config, pos_idx4, pos_wgt4,
                               rope_hw, cu_seqlens);

  const auto &vc = impl_->config;
  const U32 total_patches = static_cast<U32>(rope_hw.size() / 2U);
  const U32 merge_unit = static_cast<U32>(vc.merge_unit());
  if (total_patches == 0U || (total_patches % merge_unit) != 0U) {
    throw std::invalid_argument(
        "QwenVisionEngine::encode_images: patch count not divisible by merge");
  }
  const U32 vis_tokens = total_patches / merge_unit;
  const U32 num_images = static_cast<U32>(cu_seqlens.size() - 1U);
  const U32 h_v = static_cast<U32>(vc.hidden_size);
  const U32 i_v = static_cast<U32>(vc.intermediate_size);
  const U32 num_heads = static_cast<U32>(vc.num_heads);
  const U32 head_dim = static_cast<U32>(vc.head_dim());
  const U32 patch_dim = static_cast<U32>(vc.patch_dim());
  const U32 merge_k = h_v * merge_unit;
  const U32 h_out = static_cast<U32>(vc.out_hidden_size);

  std::lock_guard<std::mutex> lock(impl_->scratch_mutex);

  const U64 patches_bytes = U64(total_patches) * U64(patch_dim) * 2ULL;
  const U64 hidden_bytes = U64(total_patches) * U64(h_v) * 2ULL;
  const U64 qkv_bytes = U64(total_patches) * U64(3U * h_v) * 2ULL;
  const U64 mlp_bytes = U64(total_patches) * U64(i_v) * 2ULL;
  const U64 merger_mid_bytes = U64(vis_tokens) * U64(merge_k) * 2ULL;
  const U64 out_bytes = U64(vis_tokens) * U64(h_out) * 2ULL;

  ensure_buffer_capacity(impl_->context, impl_->patches_in_buf, patches_bytes);
  ensure_buffer_capacity(impl_->context, impl_->hidden_a_buf, hidden_bytes);
  ensure_buffer_capacity(impl_->context, impl_->hidden_b_buf, hidden_bytes);
  ensure_buffer_capacity(impl_->context, impl_->norm_buf, hidden_bytes);
  ensure_buffer_capacity(impl_->context, impl_->qkv_buf, qkv_bytes);
  ensure_buffer_capacity(impl_->context, impl_->q_buf, hidden_bytes);
  ensure_buffer_capacity(impl_->context, impl_->k_buf, hidden_bytes);
  ensure_buffer_capacity(impl_->context, impl_->v_buf, hidden_bytes);
  ensure_buffer_capacity(impl_->context, impl_->attn_out_buf, hidden_bytes);
  ensure_buffer_capacity(impl_->context, impl_->mlp_mid_buf, mlp_bytes);
  ensure_buffer_capacity(impl_->context, impl_->merger_mid_buf,
                         merger_mid_bytes);
  ensure_buffer_capacity(impl_->context, impl_->pos_idx4_buf,
                         pos_idx4.size() * sizeof(std::uint32_t));
  ensure_buffer_capacity(impl_->context, impl_->pos_wgt4_buf,
                         pos_wgt4.size() * sizeof(float));
  ensure_buffer_capacity(impl_->context, impl_->rope_hw_buf,
                         rope_hw.size() * sizeof(std::int32_t));
  ensure_buffer_capacity(impl_->context, impl_->cu_seqlens_buf,
                         cu_seqlens.size() * sizeof(std::uint32_t));

  U64 patch_off = 0;
  for (const auto &im : images) {
    const auto span_bytes =
        std::as_bytes(std::span<const std::uint16_t>(im.patches_bf16));
    impl_->context.upload_into(impl_->patches_in_buf, span_bytes, patch_off);
    patch_off += span_bytes.size();
  }
  impl_->context.upload_into(
      impl_->pos_idx4_buf,
      std::as_bytes(std::span<const std::uint32_t>(pos_idx4)));
  impl_->context.upload_into(
      impl_->pos_wgt4_buf, std::as_bytes(std::span<const float>(pos_wgt4)));
  impl_->context.upload_into(
      impl_->rope_hw_buf,
      std::as_bytes(std::span<const std::int32_t>(rope_hw)));
  impl_->context.upload_into(
      impl_->cu_seqlens_buf,
      std::as_bytes(std::span<const std::uint32_t>(cu_seqlens)));

  MetalBuffer output_buf = impl_->context.make_buffer(out_bytes);

  Encoder e(impl_->context, impl_->libraries_dir, total_patches,
            "qwen.vision.p" + std::to_string(total_patches) + ".i" +
                std::to_string(num_images) + ".d" +
                std::to_string(vc.depth) + ".o" + std::to_string(h_out) +
                (impl_->merger_postshuffle_norm ? ".ps" : ""));

  auto ref = [](const MetalBuffer &b, U64 bytes) -> Ref {
    return Ref{&b, 0ULL, bytes};
  };
  const Ref pos_embed_ref =
      ref(impl_->pos_embed_weight, impl_->pos_embed_weight.size());
  const Ref pos_idx_ref =
      ref(impl_->pos_idx4_buf, pos_idx4.size() * sizeof(std::uint32_t));
  const Ref pos_wgt_ref =
      ref(impl_->pos_wgt4_buf, pos_wgt4.size() * sizeof(float));
  const Ref rope_hw_ref =
      ref(impl_->rope_hw_buf, rope_hw.size() * sizeof(std::int32_t));
  const Ref cu_seq_ref =
      ref(impl_->cu_seqlens_buf, cu_seqlens.size() * sizeof(std::uint32_t));
  const Ref qkv_ref = ref(impl_->qkv_buf, qkv_bytes);
  const Ref q_ref = ref(impl_->q_buf, hidden_bytes);
  const Ref k_ref = ref(impl_->k_buf, hidden_bytes);
  const Ref v_ref = ref(impl_->v_buf, hidden_bytes);
  const Ref attn_out_ref = ref(impl_->attn_out_buf, hidden_bytes);

  auto emit_gemm = [&](const MetalBuffer &x_b, U64 x_bytes,
                       const MetalBuffer &w_b, const MetalBuffer &b_b,
                       const MetalBuffer &res_b, U64 res_bytes,
                       const MetalBuffer &y_b, U64 y_bytes, U32 m, U32 n, U32 k,
                       U32 epilogue) {
    auto &cmd = e.emit(
        "qwen_vision", "omlx_m5_vision_bf16_gemm_bias",
        {.width = U64((n + 31U) / 32U) * 128U, .height = U64((m + 31U) / 32U)},
        {.width = 128U},
        {ref(x_b, x_bytes), ref(w_b, w_b.size()), ref(b_b, b_b.size()),
         ref(res_b, res_bytes), ref(y_b, y_bytes)});
    e.dynamic(cmd, 5,
              pod_bytes(VisionGemmParamsHost{
                  .m = m, .n = n, .k = k, .epilogue = epilogue}));
  };

  auto emit_ln = [&](const MetalBuffer &src_b, const MetalBuffer &w_b,
                     const MetalBuffer &b_b, const MetalBuffer &dst_b,
                     U64 io_bytes, U32 rows, U32 dim) {
    auto &cmd = e.emit(
        "qwen_vision", "omlx_m5_vision_layernorm_bf16",
        {.width = U64(rows) * 256U, .height = 1U}, {.width = 256U},
        {ref(src_b, io_bytes), ref(w_b, w_b.size()), ref(b_b, b_b.size()),
         ref(dst_b, io_bytes)});
    e.dynamic(cmd, 4,
              pod_bytes(VisionLayerNormParamsHost{
                  .rows = rows, .dim = dim, .eps = float(vc.norm_eps)}));
  };

  // 1. PatchEmbed + bilinear pos_embed add into hidden_a.
  e.begin_stage("vision.patch_embed");
  emit_gemm(impl_->patches_in_buf, patches_bytes, impl_->patch_embed_weight,
            impl_->patch_embed_bias, impl_->patches_in_buf, patches_bytes,
            impl_->hidden_a_buf, hidden_bytes, total_patches, h_v, patch_dim,
            0U);
  {
    const std::array<U32, 2> dims{total_patches, h_v};
    auto &pe = e.emit("qwen_vision", "omlx_m5_vision_pos_embed_add_bf16",
                      {.width = U64((h_v + 63U) / 64U) * 64U,
                       .height = U64(total_patches)},
                      {.width = 64U},
                      {ref(impl_->hidden_a_buf, hidden_bytes), pos_embed_ref,
                       pos_idx_ref, pos_wgt_ref});
    e.dynamic(pe, 4, pod_bytes(dims));
  }

  // Ping-pong active hidden buffer between hidden_a and hidden_b across blocks.
  const MetalBuffer *cur_hidden = &impl_->hidden_a_buf;
  const MetalBuffer *nxt_hidden = &impl_->hidden_b_buf;

  const U32 qkv_pairs = num_heads * (head_dim / 2U);
  const float attn_scale = 1.0F / std::sqrt(static_cast<float>(head_dim));

  for (std::size_t li = 0; li < impl_->blocks.size(); ++li) {
    const auto &blk = impl_->blocks[li];
    e.begin_stage("vision.block." + std::to_string(li));

    // norm1 -> qkv -> 2D RoPE -> Flash-Attention -> proj + residual -> nxt_hidden
    emit_ln(*cur_hidden, blk.norm1_weight, blk.norm1_bias, impl_->norm_buf,
            hidden_bytes, total_patches, h_v);
    emit_gemm(impl_->norm_buf, hidden_bytes, blk.attn_qkv_weight,
              blk.attn_qkv_bias, impl_->norm_buf, hidden_bytes, impl_->qkv_buf,
              qkv_bytes, total_patches, 3U * h_v, h_v, 0U);
    {
      auto &rk = e.emit("qwen_vision", "omlx_m5_vision_qkv_rope_bf16",
                        {.width = U64((qkv_pairs + 63U) / 64U) * 64U,
                         .height = U64(total_patches)},
                        {.width = 64U},
                        {qkv_ref, rope_hw_ref, q_ref, k_ref, v_ref});
      e.dynamic(rk, 5,
                pod_bytes(VisionQkvRopeParamsHost{.patches = total_patches,
                                                  .num_heads = num_heads,
                                                  .head_dim = head_dim,
                                                  .rope_theta = 10000.0F}));
    }
    {
      auto &fa = e.emit("qwen_vision", "omlx_m5_vision_flash_attn_bf16",
                        {.width = U64((total_patches + 3U) / 4U) * 128U,
                         .height = U64(num_heads)},
                        {.width = 128U},
                        {q_ref, k_ref, v_ref, cu_seq_ref, attn_out_ref});
      e.dynamic(fa, 5,
                pod_bytes(VisionFlashAttnParamsHost{.patches = total_patches,
                                                    .num_heads = num_heads,
                                                    .head_dim = head_dim,
                                                    .num_images = num_images,
                                                    .scale = attn_scale}));
    }
    emit_gemm(impl_->attn_out_buf, hidden_bytes, blk.attn_proj_weight,
              blk.attn_proj_bias, *cur_hidden, hidden_bytes, *nxt_hidden,
              hidden_bytes, total_patches, h_v, h_v, 1U);

    // norm2 -> mlp.fc1 (gelu_tanh) -> mlp.fc2 + residual -> cur_hidden
    emit_ln(*nxt_hidden, blk.norm2_weight, blk.norm2_bias, impl_->norm_buf,
            hidden_bytes, total_patches, h_v);
    emit_gemm(impl_->norm_buf, hidden_bytes, blk.mlp_fc1_weight,
              blk.mlp_fc1_bias, impl_->norm_buf, hidden_bytes,
              impl_->mlp_mid_buf, mlp_bytes, total_patches, i_v, h_v, 2U);
    emit_gemm(impl_->mlp_mid_buf, mlp_bytes, blk.mlp_fc2_weight,
              blk.mlp_fc2_bias, *nxt_hidden, hidden_bytes, *cur_hidden,
              hidden_bytes, total_patches, h_v, i_v, 1U);
  }

  // 3. PatchMerger: norm -> fc1 (exact GELU) -> fc2 -> output_buf
  e.begin_stage("vision.merger");
  if (impl_->merger_postshuffle_norm) {
    emit_ln(*cur_hidden, impl_->merger_norm_weight, impl_->merger_norm_bias,
            impl_->norm_buf, hidden_bytes, vis_tokens, merge_k);
  } else {
    emit_ln(*cur_hidden, impl_->merger_norm_weight, impl_->merger_norm_bias,
            impl_->norm_buf, hidden_bytes, total_patches, h_v);
  }
  emit_gemm(impl_->norm_buf, hidden_bytes, impl_->merger_fc1_weight,
            impl_->merger_fc1_bias, impl_->norm_buf, hidden_bytes,
            impl_->merger_mid_buf, merger_mid_bytes, vis_tokens, merge_k,
            merge_k, 3U);
  emit_gemm(impl_->merger_mid_buf, merger_mid_bytes, impl_->merger_fc2_weight,
            impl_->merger_fc2_bias, impl_->merger_mid_buf, merger_mid_bytes,
            output_buf, out_bytes, vis_tokens, h_out, merge_k, 0U);

  Profile profile = e.finish(/*prepare_icb=*/false);
  (void)impl_->context.execute(profile.plan, profile.bindings,
                               &profile.parameters);
  return output_buf;
}

}  // namespace omlx::m5
