#include "qwen_vision.h"
#include "vision_preprocess.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void expect(bool cond, const char *msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

float bf16_to_f32(std::uint16_t b) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}

std::uint16_t f32_to_bf16(float v) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
  const std::uint32_t lsb = (bits >> 16) & 1U;
  return static_cast<std::uint16_t>((bits + 0x7FFFU + lsb) >> 16);
}

std::vector<std::uint16_t> make_pattern_bf16(std::size_t n, std::uint32_t seed,
                                             float scale = 0.05F) {
  std::vector<std::uint16_t> out(n);
  std::uint32_t s = seed;
  for (std::size_t i = 0; i < n; ++i) {
    s = s * 1664525U + 1013904223U;
    const float v =
        (static_cast<float>((s >> 16) & 0xFFFFU) / 32768.0F - 1.0F) * scale;
    out[i] = f32_to_bf16(v);
  }
  return out;
}

std::vector<float> to_f32(const std::vector<std::uint16_t> &v) {
  std::vector<float> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
  return out;
}

void ref_linear(const std::vector<float> &x, const std::vector<float> &w,
                const std::vector<float> &b, std::vector<float> &y, int M,
                int N, int K) {
  y.resize(static_cast<std::size_t>(M) * N);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double acc = b[n];
      for (int k = 0; k < K; ++k) {
        acc += static_cast<double>(x[m * K + k]) * w[n * K + k];
      }
      y[m * N + n] = static_cast<float>(acc);
    }
  }
}

void ref_layernorm(const std::vector<float> &x, const std::vector<float> &w,
                   const std::vector<float> &b, std::vector<float> &y, int rows,
                   int dim, float eps) {
  y.resize(x.size());
  for (int r = 0; r < rows; ++r) {
    double sum = 0.0, sq = 0.0;
    for (int d = 0; d < dim; ++d) {
      const double v = x[r * dim + d];
      sum += v;
      sq += v * v;
    }
    const double mean = sum / dim;
    const double var = std::max(0.0, sq / dim - mean * mean);
    const double inv = 1.0 / std::sqrt(var + eps);
    for (int d = 0; d < dim; ++d) {
      const double norm = (x[r * dim + d] - mean) * inv;
      y[r * dim + d] = static_cast<float>(norm * w[d] + b[d]);
    }
  }
}

std::vector<float> run_cpu_reference(
    const omlx::m5::QwenVisionConfig &cfg,
    const omlx::m5::QwenVisionEngine::SyntheticWeights &weights,
    const std::vector<omlx::m5::PreprocessedVisionImage> &images) {
  const int H = cfg.hidden_size;
  const int I = cfg.intermediate_size;
  const int P = cfg.patch_dim();
  const int nh = cfg.num_heads;
  const int hd = cfg.head_dim();
  const int merge = cfg.spatial_merge_size;
  const int side = static_cast<int>(std::llround(std::sqrt(cfg.num_position_embeddings)));
  const int merge_k = H * merge * merge;

  int total_patches = 0;
  for (const auto &im : images) total_patches += static_cast<int>(im.num_patches());

  std::vector<float> patches_f32;
  patches_f32.reserve(static_cast<std::size_t>(total_patches) * P);
  for (const auto &im : images) {
    for (auto u : im.patches_bf16) patches_f32.push_back(bf16_to_f32(u));
  }

  std::vector<float> hidden;
  ref_linear(patches_f32, to_f32(weights.patch_embed_weight),
             to_f32(weights.patch_embed_bias), hidden, total_patches, H, P);

  // pos_embed + coords + cu_seqlens
  const auto pe_w = to_f32(weights.pos_embed_weight);
  std::vector<int> cu{0};
  std::vector<std::pair<int, int>> coords;
  int patch_idx = 0;
  for (const auto &im : images) {
    const int mh = im.grid_h / merge;
    const int mw = im.grid_w / merge;
    for (int by = 0; by < mh; ++by) {
      for (int bx = 0; bx < mw; ++bx) {
        for (int my = 0; my < merge; ++my) {
          for (int mx = 0; mx < merge; ++mx) {
            const int r = by * merge + my;
            const int c = bx * merge + mx;
            const float hv = im.grid_h > 1 ? float(r) * (side - 1) / float(im.grid_h - 1) : 0.0F;
            const float wv = im.grid_w > 1 ? float(c) * (side - 1) / float(im.grid_w - 1) : 0.0F;
            const int h0 = int(std::floor(hv)), h1 = std::min(h0 + 1, side - 1);
            const int w0 = int(std::floor(wv)), w1 = std::min(w0 + 1, side - 1);
            const float dh = hv - h0, dw = wv - w0;
            const int idx[4] = {h0 * side + w0, h0 * side + w1, h1 * side + w0, h1 * side + w1};
            const float wgt[4] = {(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw};
            for (int d = 0; d < H; ++d) {
              float add = 0.0F;
              for (int k = 0; k < 4; ++k) add += wgt[k] * pe_w[idx[k] * H + d];
              hidden[patch_idx * H + d] += add;
            }
            coords.push_back({r, c});
            ++patch_idx;
          }
        }
      }
    }
    cu.push_back(cu.back() + im.grid_h * im.grid_w);
  }

  for (std::size_t li = 0; li < weights.blocks.size(); ++li) {
    const auto &blk = weights.blocks[li];
    std::vector<float> normed, qkv, q, k, v, attn_out, proj_out;
    ref_layernorm(hidden, to_f32(blk.norm1_weight), to_f32(blk.norm1_bias),
                  normed, total_patches, H, float(cfg.norm_eps));
    ref_linear(normed, to_f32(blk.attn_qkv_weight), to_f32(blk.attn_qkv_bias),
               qkv, total_patches, 3 * H, H);
    q.assign(total_patches * H, 0.0F);
    k.assign(total_patches * H, 0.0F);
    v.assign(total_patches * H, 0.0F);
    const int half = hd / 2;
    const int qtr = half / 2;
    for (int n = 0; n < total_patches; ++n) {
      for (int h = 0; h < nh; ++h) {
        const int qb = (n * 3 * nh + h) * hd;
        const int kb = ((n * 3 + 1) * nh + h) * hd;
        const int vb = ((n * 3 + 2) * nh + h) * hd;
        const int ob = (n * nh + h) * hd;
        for (int pair = 0; pair < half; ++pair) {
          const int pos = pair < qtr ? coords[n].first : coords[n].second;
          const int fidx = pair < qtr ? pair : (pair - qtr);
          const float freq = 1.0F / std::pow(10000.0F, float(2 * fidx) / float(half));
          const float cs = std::cos(pos * freq);
          const float sn = std::sin(pos * freq);
          const float q0 = qkv[qb + pair], q1 = qkv[qb + pair + half];
          q[ob + pair] = q0 * cs - q1 * sn;
          q[ob + pair + half] = q1 * cs + q0 * sn;
          const float k0 = qkv[kb + pair], k1 = qkv[kb + pair + half];
          k[ob + pair] = k0 * cs - k1 * sn;
          k[ob + pair + half] = k1 * cs + k0 * sn;
          v[ob + pair] = qkv[vb + pair];
          v[ob + pair + half] = qkv[vb + pair + half];
        }
      }
    }
    attn_out.assign(total_patches * H, 0.0F);
    const float scale = 1.0F / std::sqrt(float(hd));
    for (std::size_t im = 0; im + 1 < cu.size(); ++im) {
      for (int h = 0; h < nh; ++h) {
        for (int qi = cu[im]; qi < cu[im + 1]; ++qi) {
          std::vector<float> logits(cu[im + 1] - cu[im]);
          float mx = -1e30F;
          for (int ki = cu[im]; ki < cu[im + 1]; ++ki) {
            double s = 0.0;
            for (int d = 0; d < hd; ++d) {
              s += double(q[(qi * nh + h) * hd + d]) * k[(ki * nh + h) * hd + d];
            }
            logits[ki - cu[im]] = float(s) * scale;
            mx = std::max(mx, logits[ki - cu[im]]);
          }
          double sum_e = 0.0;
          for (float &x : logits) {
            x = std::exp(x - mx);
            sum_e += x;
          }
          for (int ki = cu[im]; ki < cu[im + 1]; ++ki) {
            const float p = float(logits[ki - cu[im]] / sum_e);
            for (int d = 0; d < hd; ++d) {
              attn_out[(qi * nh + h) * hd + d] += p * v[(ki * nh + h) * hd + d];
            }
          }
        }
      }
    }
    ref_linear(attn_out, to_f32(blk.attn_proj_weight),
               to_f32(blk.attn_proj_bias), proj_out, total_patches, H, H);
    for (std::size_t idx = 0; idx < hidden.size(); ++idx) hidden[idx] += proj_out[idx];

    std::vector<float> mid, mlp_out;
    ref_layernorm(hidden, to_f32(blk.norm2_weight), to_f32(blk.norm2_bias),
                  normed, total_patches, H, float(cfg.norm_eps));
    ref_linear(normed, to_f32(blk.mlp_fc1_weight), to_f32(blk.mlp_fc1_bias),
               mid, total_patches, I, H);
    for (float &x : mid) {
      const float inner = 0.7978845608F * (x + 0.044715F * x * x * x);
      x = 0.5F * x * (1.0F + std::tanh(inner));
    }
    ref_linear(mid, to_f32(blk.mlp_fc2_weight), to_f32(blk.mlp_fc2_bias),
               mlp_out, total_patches, H, I);
    for (std::size_t idx = 0; idx < hidden.size(); ++idx) hidden[idx] += mlp_out[idx];
  }

  const int vis_tokens = total_patches / (merge * merge);
  std::vector<float> m_normed;
  if (weights.merger_postshuffle_norm) {
    ref_layernorm(hidden, to_f32(weights.merger_norm_weight),
                  to_f32(weights.merger_norm_bias), m_normed, vis_tokens,
                  merge_k, float(cfg.norm_eps));
  } else {
    ref_layernorm(hidden, to_f32(weights.merger_norm_weight),
                  to_f32(weights.merger_norm_bias), m_normed, total_patches, H,
                  float(cfg.norm_eps));
  }
  std::vector<float> m_mid, m_out;
  ref_linear(m_normed, to_f32(weights.merger_fc1_weight),
             to_f32(weights.merger_fc1_bias), m_mid, vis_tokens, merge_k,
             merge_k);
  for (float &x : m_mid) {
    x = 0.5F * x * (1.0F + std::erff(x * 0.7071067811865475F));
  }
  ref_linear(m_mid, to_f32(weights.merger_fc2_weight),
             to_f32(weights.merger_fc2_bias), m_out, vis_tokens,
             cfg.out_hidden_size, merge_k);
  return m_out;
}

void run_parity_case(const omlx::m5::MetalContext &ctx,
                     const std::filesystem::path &lib_dir,
                     bool postshuffle_norm) {
  omlx::m5::QwenVisionConfig cfg;
  cfg.enabled = true;
  cfg.hidden_size = 144;         // num_heads=2, head_dim=72
  cfg.intermediate_size = 288;
  cfg.num_heads = 2;
  cfg.depth = 2;
  cfg.in_channels = 3;
  cfg.patch_size = 4;            // patch_dim = 3 * 2 * 4 * 4 = 96
  cfg.temporal_patch_size = 2;
  cfg.spatial_merge_size = 2;
  cfg.num_position_embeddings = 16;  // 4x4 grid
  cfg.out_hidden_size = 160;
  cfg.image_token_id = 248056;
  cfg.vision_start_token_id = 248053;
  cfg.vision_end_token_id = 248054;
  cfg.use_postshuffle_norm = postshuffle_norm;

  const int H = cfg.hidden_size;
  const int I = cfg.intermediate_size;
  const int merge_k = H * cfg.merge_unit();
  omlx::m5::QwenVisionEngine::SyntheticWeights w;
  w.merger_postshuffle_norm = postshuffle_norm;
  w.patch_embed_weight = make_pattern_bf16(H * cfg.patch_dim(), 1U);
  w.patch_embed_bias = make_pattern_bf16(H, 2U, 0.02F);
  w.pos_embed_weight = make_pattern_bf16(cfg.num_position_embeddings * H, 3U);
  for (int li = 0; li < cfg.depth; ++li) {
    omlx::m5::QwenVisionEngine::SyntheticWeights::Block b;
    b.norm1_weight = make_pattern_bf16(H, 10U + li * 20U, 0.5F);
    b.norm1_bias = make_pattern_bf16(H, 11U + li * 20U, 0.05F);
    b.attn_qkv_weight = make_pattern_bf16(3 * H * H, 12U + li * 20U);
    b.attn_qkv_bias = make_pattern_bf16(3 * H, 13U + li * 20U, 0.02F);
    b.attn_proj_weight = make_pattern_bf16(H * H, 14U + li * 20U);
    b.attn_proj_bias = make_pattern_bf16(H, 15U + li * 20U, 0.02F);
    b.norm2_weight = make_pattern_bf16(H, 16U + li * 20U, 0.5F);
    b.norm2_bias = make_pattern_bf16(H, 17U + li * 20U, 0.05F);
    b.mlp_fc1_weight = make_pattern_bf16(I * H, 18U + li * 20U);
    b.mlp_fc1_bias = make_pattern_bf16(I, 19U + li * 20U, 0.02F);
    b.mlp_fc2_weight = make_pattern_bf16(H * I, 20U + li * 20U);
    b.mlp_fc2_bias = make_pattern_bf16(H, 21U + li * 20U, 0.02F);
    w.blocks.push_back(std::move(b));
  }
  const int mn_dim = postshuffle_norm ? merge_k : H;
  w.merger_norm_weight = make_pattern_bf16(mn_dim, 200U, 0.5F);
  w.merger_norm_bias = make_pattern_bf16(mn_dim, 201U, 0.05F);
  w.merger_fc1_weight = make_pattern_bf16(merge_k * merge_k, 202U, 0.02F);
  w.merger_fc1_bias = make_pattern_bf16(merge_k, 203U, 0.02F);
  w.merger_fc2_weight = make_pattern_bf16(cfg.out_hidden_size * merge_k, 204U, 0.02F);
  w.merger_fc2_bias = make_pattern_bf16(cfg.out_hidden_size, 205U, 0.02F);

  omlx::m5::PreprocessedVisionImage img1, img2;
  img1.grid_t = 1;
  img1.grid_h = 4;
  img1.grid_w = 4;
  img1.patches_bf16 = make_pattern_bf16(img1.num_patches() * cfg.patch_dim(), 300U, 0.4F);
  img2.grid_t = 1;
  img2.grid_h = 4;
  img2.grid_w = 6;
  img2.patches_bf16 = make_pattern_bf16(img2.num_patches() * cfg.patch_dim(), 301U, 0.4F);
  const std::vector<omlx::m5::PreprocessedVisionImage> imgs{img1, img2};

  auto engine = omlx::m5::QwenVisionEngine::create_synthetic(ctx, cfg, w, lib_dir);
  const auto out_buf = engine->encode_images(imgs);
  const std::size_t expected_elems =
      (img1.num_visual_tokens(cfg.spatial_merge_size) +
       img2.num_visual_tokens(cfg.spatial_merge_size)) *
      static_cast<std::size_t>(cfg.out_hidden_size);
  expect(out_buf.size() == expected_elems * sizeof(std::uint16_t),
         "output MetalBuffer byte size mismatch");

  const auto raw = out_buf.read(0, out_buf.size());
  std::vector<float> got(expected_elems);
  for (std::size_t i = 0; i < expected_elems; ++i) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, raw.data() + i * 2U, 2U);
    got[i] = bf16_to_f32(bits);
  }
  const auto ref = run_cpu_reference(cfg, w, imgs);
  expect(got.size() == ref.size(), "ref size mismatch");

  double dot = 0.0, ng = 0.0, nr = 0.0;
  float max_diff = 0.0F;
  for (std::size_t i = 0; i < got.size(); ++i) {
    dot += double(got[i]) * ref[i];
    ng += double(got[i]) * got[i];
    nr += double(ref[i]) * ref[i];
    max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
  }
  const double cos = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-12);
  std::cout << "  postshuffle=" << postshuffle_norm << " cosine=" << cos
            << " max_abs_diff=" << max_diff << "\n";
  expect(cos > 0.9995, "Metal ViT cosine similarity below 0.9995");
  expect(max_diff < 0.05F, "Metal ViT max_abs_diff too large");
}

int run_encode_image_cli(const std::filesystem::path &model_dir,
                         const std::filesystem::path &lib_dir,
                         const std::filesystem::path &image_path,
                         const std::filesystem::path &out_bin,
                         std::int64_t max_pixels) {
  auto cfg = omlx::m5::load_qwen_model_config(model_dir / "config.json");
  omlx::m5::apply_qwen_preprocessor_config(cfg, model_dir);
  if (max_pixels > 0) {
    cfg.vision_config.max_pixels = max_pixels;
  }
  const auto miv_path = model_dir / "model.miv";
  auto artifact = omlx::m5::ArtifactModel::open(miv_path, true);
  omlx::m5::reconcile_qwen_config_with_artifact(cfg, artifact);
  const auto ctx = omlx::m5::MetalContext::create();
  auto engine =
      omlx::m5::QwenVisionEngine::create(ctx, artifact, cfg, model_dir, lib_dir);
  expect(engine != nullptr, "model has no vision weights");

  std::ifstream in(image_path, std::ios::binary | std::ios::ate);
  expect(in.is_open(), "failed to open image_path");
  const auto sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::vector<std::byte> bytes(static_cast<std::size_t>(sz));
  in.read(reinterpret_cast<char *>(bytes.data()), sz);

  const auto pre = omlx::m5::preprocess_vision_image(bytes, cfg.vision_config);
  const std::vector<omlx::m5::PreprocessedVisionImage> imgs{pre};
  const auto out_buf = engine->encode_images(imgs);
  const auto raw = out_buf.read(0, out_buf.size());
  const std::size_t count = raw.size() / sizeof(std::uint16_t);
  std::vector<float> out_f32(count);
  for (std::size_t i = 0; i < count; ++i) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, raw.data() + i * 2U, 2U);
    out_f32[i] = bf16_to_f32(bits);
  }
  std::ofstream out(out_bin, std::ios::binary | std::ios::trunc);
  expect(out.is_open(), "failed to open out_bin");
  out.write(reinterpret_cast<const char *>(out_f32.data()),
            static_cast<std::streamsize>(out_f32.size() * sizeof(float)));

  const std::size_t vis_tokens =
      pre.num_visual_tokens(cfg.vision_config.spatial_merge_size);
  std::cout << "grid=" << pre.grid_t << "," << pre.grid_h << "," << pre.grid_w
            << " vis_tokens=" << vis_tokens
            << " out_hidden=" << cfg.vision_config.out_hidden_size
            << " r1_folded=" << engine->r1_folded() << "\n";
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc >= 6 && std::string_view(argv[1]) == "--encode-image") {
    const std::int64_t mp =
        (argc >= 7) ? std::stoll(argv[6]) : 0LL;
    return run_encode_image_cli(argv[2], argv[3], argv[4], argv[5], mp);
  }
  if (argc < 2) {
    throw std::runtime_error("usage: omlx_m5_qwen_vision_tests <metallib_dir>");
  }
  const std::filesystem::path lib_dir(argv[1]);
  const auto ctx = omlx::m5::MetalContext::create();
  run_parity_case(ctx, lib_dir, false);
  run_parity_case(ctx, lib_dir, true);
  std::cout << "omlx_m5_qwen_vision_tests: PASS\n";
  return 0;
}
