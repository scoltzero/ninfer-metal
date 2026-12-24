#include "actkv_manager.h"
#include "native_request_controls.h"
#include "nvme_kv_tier.h"
#include "omlx_m5/artifact.h"
#include "omlx_m5/dflash2.h"
#include "omlx_m5/dflash_forward.h"
#include "omlx_m5/engine.h"
#include "omlx_m5/execution_contract.h"
#include "omlx_m5/kv_accel.h"
#include "omlx_m5/kv_page_pool.h"
#include "omlx_m5/layer_schedule.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/mtp_forward.h"
#include "omlx_m5/qwen_forward.h"
#include "omlx_m5/types.h"
#include "omlx_m5/uma_memory_arbiter.h"
#include "shared_prefix_cache.h"

#include <nlohmann/json.hpp>

#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace omlx::m5;
using Json = nlohmann::json;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

void require(bool cond, std::string_view msg) {
  if (!cond) {
    throw std::runtime_error("KV-ACCEL-RUNTIME FAIL: " + std::string(msg));
  }
}

void test_thinking_budget_frontier() {
  for (int budget : {0, 1, 7, 8}) {
    SubmitRequest request{};
    request.thinking_budget = ThinkingBudget{
        .budget = budget,
        .start_in_thinking = true,
        .start_token_ids = {3, 4},
        .end_token_ids = {5, 6},
        .force_token_ids = {7, 8, 9},
    };
    detail::RequestControlState control(request, 64);
    const auto free_tokens = std::max(0, budget - 1);
    for (int consumed = 0; consumed <= free_tokens; ++consumed) {
      auto trial = control;
      for (std::size_t lookahead = 1; lookahead <= 8; ++lookahead) {
        require(control.needs_intervention_within(lookahead) ==
                    (lookahead > std::size_t(free_tokens - consumed)),
                "thinking boundary must trigger on the first forced token");
      }
      for (int i = consumed; i < free_tokens; ++i)
        trial.accept(10);
      for (std::uint32_t forced : {7, 8, 9}) {
        require(trial.forced_token() == forced,
                "thinking close must emit the exact multi-token correction");
        trial.accept(11);
        require(trial.forced_token() == forced,
                "a rejected proposal may not consume a forced token");
        trial.accept(static_cast<std::int32_t>(forced));
      }
      require(!trial.forced_token(),
              "completed forced marker must leave thinking");
      require(control.forced_token().has_value() == (consumed == free_tokens),
              "speculative trial must not mutate the committed thinking state");
      if (consumed < free_tokens)
        control.accept(10);
    }
    control.accept(7);
    control.accept(8);
    control.accept(9);
    control.accept(3);
    require(!control.forced_token(), "an incomplete open marker must not reopen thinking");
    control.accept(4);
    require(control.needs_intervention_within(std::size_t(free_tokens + 1)),
            "split open marker must restore the thinking budget on the next token");
  }
}

struct TempDirGuard {
  std::filesystem::path path;
  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

std::uint16_t f32_to_bf16(float v) {
  const U32 bits = std::bit_cast<U32>(v);
  const U32 lsb = (bits >> 16U) & 1U;
  return static_cast<std::uint16_t>((bits + 0x7FFFU + lsb) >> 16U);
}

U64 det_hash(U32 seed, U64 idx) {
  U64 x = (U64(seed) * 0x9E3779B97F4A7C15ULL) ^ (idx * 0xBF58476D1CE4E5B9ULL);
  x = (x ^ (x >> 30U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

float det_val(U32 seed, U64 idx, float amp = 0.04F) {
  const U64 x = det_hash(seed, idx);
  const float u =
      static_cast<float>(static_cast<std::int32_t>(x & 0xFFFFU) - 32768) /
      32768.0F;
  return u * amp;
}

std::string hex_crc32(U32 crc) {
  std::ostringstream out;
  out << std::hex << std::nouppercase << std::setfill('0') << std::setw(8)
      << crc;
  return out.str();
}

void append_u32(std::vector<std::byte> &out, U32 v) {
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFU));
  }
}

void append_u64(std::vector<std::byte> &out, U64 v) {
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFU));
  }
}

void write_binary_file(const std::filesystem::path &path,
                       std::span<const std::byte> bytes) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  require(out.good(), "failed to open file for write: " + path.string());
  out.write(reinterpret_cast<const char *>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  require(out.good(), "failed writing file: " + path.string());
}

void write_text_file(const std::filesystem::path &path, std::string_view text) {
  write_binary_file(
      path, std::as_bytes(std::span<const char>(text.data(), text.size())));
}

double cosine_similarity_f32(std::span<const float> a,
                             std::span<const float> b) {
  require(a.size() == b.size() && !a.empty(), "cosine size mismatch");
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]),
            "non-finite value in logit comparison");
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  const double denom = std::sqrt(na) * std::sqrt(nb);
  return denom > 0.0 ? (dot / denom) : 0.0;
}

float max_abs_diff_f32(std::span<const float> a, std::span<const float> b) {
  require(a.size() == b.size() && !a.empty(), "max_abs_diff size mismatch");
  float m = 0.0F;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]),
            "non-finite value in diff comparison");
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

void require_all_finite(std::span<const float> xs, std::string_view tag) {
  require(!xs.empty(), std::string(tag) + ": empty tensor");
  for (std::size_t i = 0; i < xs.size(); ++i) {
    if (!std::isfinite(xs[i])) {
      throw std::runtime_error("KV-ACCEL-RUNTIME FAIL: " + std::string(tag) +
                               " non-finite at " + std::to_string(i));
    }
  }
}

void require_bit_identical(std::span<const float> a, std::span<const float> b,
                           std::string_view tag) {
  require(a.size() == b.size() && !a.empty(),
          std::string(tag) + ": size mismatch");
  for (std::size_t i = 0; i < a.size(); ++i) {
    const U32 ba = std::bit_cast<U32>(a[i]);
    const U32 bb = std::bit_cast<U32>(b[i]);
    if (ba != bb) {
      throw std::runtime_error("KV-ACCEL-RUNTIME FAIL: " + std::string(tag) +
                               " 0-ULP mismatch at idx " + std::to_string(i) +
                               " (" + std::to_string(a[i]) + " vs " +
                               std::to_string(b[i]) + ")");
    }
  }
}

// ============================================================================
// Pure-C++20 Synthetic .miv Artifact Builder (Zero Python / Zero MLX)
// ============================================================================

struct BuiltPlane {
  std::string kind;
  std::vector<std::byte> bytes;
};

struct BuiltObject {
  U32 id = 0;
  std::string name;
  std::string format;
  std::string layout;
  std::vector<U64> shape;
  std::vector<BuiltPlane> planes;
  std::string binding_use;
};

class SimpleMivBuilder {
public:
  U32 add_bf16_raw(std::string name, std::vector<U64> shape,
                   const std::vector<float> &vals,
                   std::string binding_use = "") {
    U64 count = 1ULL;
    for (U64 d : shape) {
      count *= d;
    }
    require(vals.size() == count, "add_bf16_raw count mismatch for " + name);
    std::vector<std::uint16_t> words(count);
    for (U64 i = 0; i < count; ++i) {
      words[i] = f32_to_bf16(vals[i]);
    }
    const auto raw = std::as_bytes(std::span<const std::uint16_t>(words));
    objects_.push_back(BuiltObject{
        .id = static_cast<U32>(objects_.size()),
        .name = std::move(name),
        .format = "direct_bf16_v1",
        .layout = "contiguous_le_v1",
        .shape = std::move(shape),
        .planes = {{.kind = "data", .bytes = {raw.begin(), raw.end()}}},
        .binding_use = std::move(binding_use),
    });
    return objects_.back().id;
  }

  U32 add_norm(std::string name, U32 width, U32 seed, float base = 1.0F) {
    std::vector<float> vals(width);
    for (U32 i = 0; i < width; ++i) {
      vals[i] = base + det_val(seed, i, 0.06F);
    }
    return add_bf16_raw(std::move(name), {width}, vals);
  }

  U32 add_mat(std::string name, U32 n, U32 k, U32 seed, float amp = 0.05F,
              std::string binding_use = "") {
    std::vector<float> vals(std::size_t(n) * k);
    for (std::size_t i = 0; i < vals.size(); ++i) {
      vals[i] = det_val(seed, i, amp);
    }
    return add_bf16_raw(std::move(name), {n, k}, vals, std::move(binding_use));
  }

  U32 add_tensor(std::string name, std::vector<U64> shape, U32 seed,
                 float base = 0.0F, float amp = 0.04F) {
    U64 count = 1ULL;
    for (U64 d : shape) {
      count *= d;
    }
    std::vector<float> vals(count);
    for (U64 i = 0; i < count; ++i) {
      vals[i] = base + det_val(seed, i, amp);
    }
    return add_bf16_raw(std::move(name), std::move(shape), vals);
  }

  std::vector<std::byte> serialize(std::string_view source_profile) const {
    std::vector<std::byte> payload;
    const auto align_payload = [&](std::size_t align) {
      while ((payload.size() % align) != 0U) {
        payload.push_back(std::byte{0});
      }
    };

    Json j_objects = Json::array();
    Json j_bindings = Json::array();
    for (const auto &obj : objects_) {
      align_payload(256U);
      const U64 obj_offset = payload.size();
      Json j_planes = Json::array();
      for (std::size_t pi = 0; pi < obj.planes.size(); ++pi) {
        if (pi > 0U) {
          align_payload(256U);
        }
        const auto &pl = obj.planes[pi];
        const U64 p_off = payload.size();
        payload.insert(payload.end(), pl.bytes.begin(), pl.bytes.end());
        j_planes.push_back({
            {"alignment", 256},
            {"bytes", pl.bytes.size()},
            {"crc32", hex_crc32(artifact_crc32(pl.bytes))},
            {"kind", pl.kind},
            {"offset", p_off},
            {"sha256", artifact_sha256_hex(pl.bytes)},
        });
      }
      const U64 obj_bytes = payload.size() - obj_offset;
      const auto obj_sha = artifact_sha256_hex(
          std::span<const std::byte>(payload).subspan(obj_offset, obj_bytes));
      j_objects.push_back({
          {"format", obj.format},
          {"id", obj.id},
          {"layout", obj.layout},
          {"name", obj.name},
          {"object_bytes", obj_bytes},
          {"object_offset", obj_offset},
          {"object_sha256", obj_sha},
          {"planes", std::move(j_planes)},
          {"shape", obj.shape},
          {"source_tensors", {obj.name}},
      });
      if (!obj.binding_use.empty() && obj.shape.size() >= 2U) {
        j_bindings.push_back({
            {"activation_policy", "A16Only"},
            {"format", obj.format},
            {"in_features", obj.shape.back()},
            {"leading_shape", Json::array()},
            {"name", obj.name},
            {"object_id", obj.id},
            {"out_features", obj.shape[obj.shape.size() - 2U]},
            {"use", obj.binding_use},
        });
      }
    }

    Json manifest = {
        {"bindings", std::move(j_bindings)},
        {"container_version", 1},
        {"model",
         {{"source_profile", source_profile},
          {"source_repo", "test/kv_accel_runtime"},
          {"source_revision", "rev1"}}},
        {"objects", std::move(j_objects)},
        {"payload_bytes", payload.size()},
        {"schema", std::string(kArtifactSchemaV1)},
        {"views", Json::array()},
    };
    const std::string manifest_str = manifest.dump();
    const auto manifest_bytes = std::as_bytes(
        std::span<const char>(manifest_str.data(), manifest_str.size()));
    const U64 raw_end = 64ULL + manifest_bytes.size();
    const U64 payload_offset = (raw_end + 16383ULL) & ~16383ULL;
    const U32 manifest_crc = artifact_crc32(manifest_bytes);

    std::vector<std::byte> file;
    file.reserve(payload_offset + payload.size());
    for (char c : kArtifactMagic) {
      file.push_back(static_cast<std::byte>(c));
    }
    append_u32(file, 1U);
    append_u32(file, 64U);
    append_u64(file, 64ULL);
    append_u64(file, manifest_bytes.size());
    append_u64(file, payload_offset);
    append_u64(file, payload.size());
    append_u32(file, static_cast<U32>(objects_.size()));
    append_u32(file, manifest_crc);
    const U32 hdr_crc =
        artifact_crc32(std::span<const std::byte>(file.data(), 56U));
    append_u32(file, hdr_crc);
    append_u32(file, 0U);
    file.insert(file.end(), manifest_bytes.begin(), manifest_bytes.end());
    file.resize(static_cast<std::size_t>(payload_offset), std::byte{0});
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
  }

private:
  std::vector<BuiltObject> objects_;
};

struct LoadedSyntheticModel {
  std::filesystem::path dir;
  std::filesystem::path artifact_path;
  QwenModelConfig config;
  ArtifactModel artifact;
  MaterializedModel weights;
  QwenLayerCatalog catalog;
};

LoadedSyntheticModel build_pure_full_attn_model(const MetalContext &ctx,
                                                const std::filesystem::path &dir,
                                                U32 max_context,
                                                U32 head_dim = 128U) {
  std::filesystem::create_directories(dir);
  constexpr U32 H = 256U;
  constexpr U32 F = 256U;
  constexpr U32 V = 128U;
  constexpr U32 QH = 4U;
  constexpr U32 KVH = 2U;
  const U32 HD = head_dim;

  Json cfg_json = {
      {"model_type", "llama"},
      {"dtype", "bfloat16"},
      {"hidden_size", H},
      {"intermediate_size", F},
      {"vocab_size", V},
      {"num_hidden_layers", 2},
      {"num_attention_heads", QH},
      {"num_key_value_heads", KVH},
      {"head_dim", HD},
      {"rms_norm_eps", 1e-6},
      {"rope_theta", 100000.0},
      {"tie_word_embeddings", false},
  };
  write_text_file(dir / "config.json", cfg_json.dump(2));

  SimpleMivBuilder b;
  U32 seed = 1001U;
  b.add_mat("model.embed_tokens.weight", V, H, seed++, 0.12F, "embedding");
  for (U32 li = 0; li < 2U; ++li) {
    const std::string lp = "model.layers." + std::to_string(li) + ".";
    b.add_norm(lp + "input_layernorm.weight", H, seed++);
    b.add_mat(lp + "self_attn.q_proj.weight", QH * HD, H, seed++);
    b.add_mat(lp + "self_attn.k_proj.weight", KVH * HD, H, seed++);
    b.add_mat(lp + "self_attn.v_proj.weight", KVH * HD, H, seed++);
    b.add_mat(lp + "self_attn.o_proj.weight", H, QH * HD, seed++);
    b.add_norm(lp + "post_attention_layernorm.weight", H, seed++);
    b.add_mat(lp + "mlp.gate_proj.weight", F, H, seed++);
    b.add_mat(lp + "mlp.up_proj.weight", F, H, seed++);
    b.add_mat(lp + "mlp.down_proj.weight", H, F, seed++);
  }
  b.add_norm("model.norm.weight", H, seed++);
  b.add_mat("lm_head.weight", V, H, seed++, 0.08F, "lm_head");

  const auto art_path = dir / "model.miv";
  write_binary_file(art_path, b.serialize("pure_full_attn_bf16"));

  auto art = ArtifactModel::open(art_path, true);
  auto cfg = load_qwen_model_config(dir / "config.json");
  reconcile_qwen_config_with_artifact(cfg, art);
  auto weights =
      materialize_model(art, plan_model_materialization(art, ctx), ctx);
  auto catalog = build_qwen_layer_catalog(art, cfg, max_context);
  return {dir, art_path, std::move(cfg), std::move(art), std::move(weights),
          std::move(catalog)};
}

LoadedSyntheticModel build_hybrid_gdn_full_attn_model(
    const MetalContext &ctx, const std::filesystem::path &dir, U32 max_context,
    bool include_mtp, U32 max_pos_emb = 0U) {
  std::filesystem::create_directories(dir);
  constexpr U32 H = 256U;
  constexpr U32 F = 256U;
  constexpr U32 V = 128U;
  constexpr U32 QH = 4U;
  constexpr U32 KVH = 2U;
  constexpr U32 HD = 128U;
  constexpr U32 GDN_KH = 2U;
  constexpr U32 GDN_VH = 4U;
  constexpr U32 GDN_KD = 64U;
  constexpr U32 GDN_VD = 32U;
  constexpr U32 GDN_CONV_K = 4U;
  constexpr U32 GDN_KEY_W = GDN_KH * GDN_KD;     // 128
  constexpr U32 GDN_VAL_W = GDN_VH * GDN_VD;     // 128
  constexpr U32 GDN_CONV_W = GDN_KEY_W * 2U + GDN_VAL_W; // 384

  Json cfg_json = {
      {"model_type", "qwen3_5"},
      {"dtype", "bfloat16"},
      {"hidden_size", H},
      {"intermediate_size", F},
      {"vocab_size", V},
      {"num_hidden_layers", 2},
      {"layer_types", {"linear_attention", "full_attention"}},
      {"num_attention_heads", QH},
      {"num_key_value_heads", KVH},
      {"head_dim", HD},
      {"linear_num_key_heads", GDN_KH},
      {"linear_num_value_heads", GDN_VH},
      {"linear_key_head_dim", GDN_KD},
      {"linear_value_head_dim", GDN_VD},
      {"linear_conv_kernel_dim", GDN_CONV_K},
      {"rms_norm_eps", 1e-6},
      {"rope_theta", 100000.0},
      {"partial_rotary_factor", 0.25},
      {"tie_word_embeddings", false},
  };
  if (max_pos_emb > 0U) {
    cfg_json["max_position_embeddings"] = max_pos_emb;
  }
  write_text_file(dir / "config.json", cfg_json.dump(2));

  SimpleMivBuilder b;
  U32 seed = 2001U;
  b.add_mat("model.embed_tokens.weight", V, H, seed++, 0.12F, "embedding");

  // Layer 0: linear_attention (GDN)
  {
    const std::string lp = "model.layers.0.";
    b.add_norm(lp + "input_layernorm.weight", H, seed++);
    b.add_mat(lp + "linear_attn.in_proj_qkv.weight", GDN_CONV_W, H, seed++);
    b.add_mat(lp + "linear_attn.in_proj_z.weight", GDN_VAL_W, H, seed++);
    b.add_mat(lp + "linear_attn.in_proj_a.weight", GDN_VH, H, seed++);
    b.add_mat(lp + "linear_attn.in_proj_b.weight", GDN_VH, H, seed++);
    // MLX layout {conv, kernel, 1} => source_norm_offset = 0.0 (already +1 shifted).
    b.add_tensor(lp + "linear_attn.conv1d.weight", {GDN_CONV_W, GDN_CONV_K, 1U},
                 seed++, 0.0F, 0.03F);
    b.add_tensor(lp + "linear_attn.A_log", {GDN_VH}, seed++, -1.5F, 0.1F);
    b.add_tensor(lp + "linear_attn.dt_bias", {GDN_VH}, seed++, -0.25F, 0.05F);
    b.add_norm(lp + "linear_attn.norm.weight", GDN_VD, seed++, 1.0F);
    b.add_mat(lp + "linear_attn.out_proj.weight", H, GDN_VAL_W, seed++);
    b.add_norm(lp + "post_attention_layernorm.weight", H, seed++);
    b.add_mat(lp + "mlp.gate_proj.weight", F, H, seed++);
    b.add_mat(lp + "mlp.up_proj.weight", F, H, seed++);
    b.add_mat(lp + "mlp.down_proj.weight", H, F, seed++);
  }

  // Layer 1: full_attention (gated Q + QK-norm)
  {
    const std::string lp = "model.layers.1.";
    b.add_norm(lp + "input_layernorm.weight", H, seed++);
    b.add_mat(lp + "self_attn.q_proj.weight", 2U * QH * HD, H, seed++);
    b.add_mat(lp + "self_attn.k_proj.weight", KVH * HD, H, seed++);
    b.add_mat(lp + "self_attn.v_proj.weight", KVH * HD, H, seed++);
    b.add_mat(lp + "self_attn.o_proj.weight", H, QH * HD, seed++);
    b.add_norm(lp + "self_attn.q_norm.weight", HD, seed++);
    b.add_norm(lp + "self_attn.k_norm.weight", HD, seed++);
    b.add_norm(lp + "post_attention_layernorm.weight", H, seed++);
    b.add_mat(lp + "mlp.gate_proj.weight", F, H, seed++);
    b.add_mat(lp + "mlp.up_proj.weight", F, H, seed++);
    b.add_mat(lp + "mlp.down_proj.weight", H, F, seed++);
  }

  b.add_norm("model.norm.weight", H, seed++);
  b.add_mat("lm_head.weight", V, H, seed++, 0.08F, "lm_head");

  if (include_mtp) {
    const std::string mp = "mtp.";
    b.add_norm(mp + "pre_fc_norm_embedding.weight", H, seed++);
    b.add_norm(mp + "pre_fc_norm_hidden.weight", H, seed++);
    b.add_mat(mp + "fc.weight", H, 2U * H, seed++);
    const std::string l0 = mp + "layers.0.";
    b.add_norm(l0 + "input_layernorm.weight", H, seed++);
    b.add_mat(l0 + "self_attn.q_proj.weight", 2U * QH * HD, H, seed++);
    b.add_mat(l0 + "self_attn.k_proj.weight", KVH * HD, H, seed++);
    b.add_mat(l0 + "self_attn.v_proj.weight", KVH * HD, H, seed++);
    b.add_mat(l0 + "self_attn.o_proj.weight", H, QH * HD, seed++);
    b.add_norm(l0 + "self_attn.q_norm.weight", HD, seed++);
    b.add_norm(l0 + "self_attn.k_norm.weight", HD, seed++);
    b.add_norm(l0 + "post_attention_layernorm.weight", H, seed++);
    b.add_mat(l0 + "mlp.gate_proj.weight", F, H, seed++);
    b.add_mat(l0 + "mlp.up_proj.weight", F, H, seed++);
    b.add_mat(l0 + "mlp.down_proj.weight", H, F, seed++);
    b.add_norm(mp + "norm.weight", H, seed++);
  }

  const auto art_path = dir / "model.miv";
  write_binary_file(art_path, b.serialize("hybrid_gdn_full_attn_bf16"));

  auto art = ArtifactModel::open(art_path, true);
  auto cfg = load_qwen_model_config(dir / "config.json");
  reconcile_qwen_config_with_artifact(cfg, art);
  MaterializationOptions mat_opts{};
  mat_opts.components = {ModelComponent::text};
  if (include_mtp) {
    mat_opts.components.push_back(ModelComponent::mtp);
  }
  auto weights =
      materialize_model(art, plan_model_materialization(art, ctx, mat_opts), ctx);
  auto catalog = build_qwen_layer_catalog(art, cfg, max_context);
  return {dir, art_path, std::move(cfg), std::move(art), std::move(weights),
          std::move(catalog)};
}

LoadedSyntheticModel build_mla_model(const MetalContext &ctx,
                                     const std::filesystem::path &dir,
                                     U32 max_context) {
  std::filesystem::create_directories(dir);
  constexpr U32 H = 128U;
  constexpr U32 DF = 128U;
  constexpr U32 V = 96U;
  constexpr U32 NH = 4U;
  constexpr U32 Q_RANK = 64U;
  constexpr U32 KV_RANK = 64U;
  constexpr U32 D_NOPE = 32U;
  constexpr U32 D_ROPE = 16U;
  constexpr U32 D_V = 32U;

  Json cfg_json = {
      {"model_type", "deepseek_v3"},
      {"hidden_size", H},
      {"intermediate_size", DF},
      {"num_hidden_layers", 2},
      {"first_k_dense_replace", 2},
      {"vocab_size", V},
      {"num_attention_heads", NH},
      {"num_key_value_heads", NH},
      {"q_lora_rank", Q_RANK},
      {"kv_lora_rank", KV_RANK},
      {"qk_nope_head_dim", D_NOPE},
      {"qk_rope_head_dim", D_ROPE},
      {"v_head_dim", D_V},
      {"rms_norm_eps", 1e-6},
      {"rope_theta", 10000.0},
      {"rope_interleaved", true},
      {"tie_word_embeddings", false},
  };
  write_text_file(dir / "config.json", cfg_json.dump(2));

  SimpleMivBuilder b;
  U32 seed = 3001U;
  b.add_mat("model.embed_tokens.weight", V, H, seed++, 0.16F, "embedding");
  b.add_norm("model.norm.weight", H, seed++);
  b.add_mat("lm_head.weight", V, H, seed++, 0.10F, "lm_head");
  for (U32 li = 0; li < 2U; ++li) {
    const std::string lp = "model.layers." + std::to_string(li) + ".";
    b.add_norm(lp + "input_layernorm.weight", H, seed++);
    b.add_norm(lp + "post_attention_layernorm.weight", H, seed++);
    const std::string ap = lp + "self_attn.";
    b.add_mat(ap + "q_a_proj", Q_RANK, H, seed++, 0.08F, "mla_q_a");
    b.add_norm(ap + "q_a_layernorm.weight", Q_RANK, seed++);
    b.add_mat(ap + "q_b_proj", NH * (D_NOPE + D_ROPE), Q_RANK, seed++, 0.08F,
              "mla_q_b");
    b.add_mat(ap + "kv_a_proj_with_mqa", KV_RANK + D_ROPE, H, seed++, 0.08F,
              "mla_kv_a");
    b.add_norm(ap + "kv_a_layernorm.weight", KV_RANK, seed++);
    b.add_mat(ap + "kv_b_proj", NH * (D_NOPE + D_V), KV_RANK, seed++, 0.08F,
              "mla_kv_b");
    b.add_mat(ap + "o_proj", H, NH * D_V, seed++, 0.08F, "attention_o");
    const std::string mp = lp + "mlp.";
    b.add_mat(mp + "gate_proj", DF, H, seed++, 0.08F, "mlp_gate");
    b.add_mat(mp + "up_proj", DF, H, seed++, 0.08F, "mlp_up");
    b.add_mat(mp + "down_proj", H, DF, seed++, 0.08F, "mlp_down");
  }

  const auto art_path = dir / "model.miv";
  write_binary_file(art_path, b.serialize("deepseek_mla_bf16"));

  auto art = ArtifactModel::open(art_path, true);
  auto cfg = load_qwen_model_config(dir / "config.json");
  reconcile_qwen_config_with_artifact(cfg, art);
  auto weights =
      materialize_model(art, plan_model_materialization(art, ctx), ctx);
  auto catalog = build_qwen_layer_catalog(art, cfg, max_context);
  return {dir, art_path, std::move(cfg), std::move(art), std::move(weights),
          std::move(catalog)};
}

struct LoadedDFlashDraft {
  std::filesystem::path dir;
  std::filesystem::path artifact_path;
  DFlash2ModelConfig config;
  ArtifactModel artifact;
  MaterializedModel weights;
};

LoadedDFlashDraft build_dflash2_draft(const MetalContext &ctx,
                                      const std::filesystem::path &dir,
                                      U32 hidden, U32 vocab,
                                      U32 sliding_window,
                                      U32 max_pos_emb = 2048U) {
  std::filesystem::create_directories(dir);
  constexpr U32 INTER = 256U;
  constexpr U32 QH = 4U;
  constexpr U32 KVH = 2U;
  constexpr U32 HD = 64U; // QH * HD = 256 <= hidden
  constexpr U32 CONV_G = 32U;
  constexpr U32 RANK = 32U;
  constexpr U32 TOP_K = 16U;
  constexpr U32 BLOCK = 8U;
  const U32 groups = hidden / CONV_G;

  Json cfg_json = {
      {"architectures", {"DFlash2DraftModel"}},
      {"model_type", "qwen3"},
      {"is_causal", false},
      {"hidden_size", hidden},
      {"intermediate_size", INTER},
      {"vocab_size", vocab},
      {"num_hidden_layers", 1},
      {"num_attention_heads", QH},
      {"num_key_value_heads", KVH},
      {"head_dim", HD},
      {"max_position_embeddings", max_pos_emb},
      {"sliding_window", sliding_window},
      {"layer_types", {"sliding_attention"}},
      {"rms_norm_eps", 1e-6},
      {"rope_parameters", {{"rope_theta", 100000.0}}},
      {"dflash_config",
       {
           {"block_size", BLOCK},
           {"conv_group_size", CONV_G},
           {"conv_kernel_size", 2},
           {"selector_rank", RANK},
           {"selector_top_k", TOP_K},
           {"mask_token_id", 0},
           {"target_layer_ids", {0, 1}},
       }},
  };
  write_text_file(dir / "config.json", cfg_json.dump(2));

  SimpleMivBuilder b;
  U32 seed = 5001U;
  b.add_mat("dflash2.fc.weight", hidden, 2U * hidden, seed++);
  b.add_norm("dflash2.hidden_norm.weight", hidden, seed++);
  b.add_norm("dflash2.norm.weight", hidden, seed++);
  b.add_mat("dflash2.candidate_selector.hidden_projection.weight", RANK, hidden,
            seed++);
  b.add_mat("dflash2.candidate_selector.predecessor_codebook", vocab, RANK,
            seed++);
  b.add_mat("dflash2.candidate_selector.successor_codebook", vocab, RANK,
            seed++);
  const std::string p = "dflash2.layers.0.";
  b.add_norm(p + "input_layernorm.weight", hidden, seed++);
  b.add_norm(p + "post_attention_layernorm.weight", hidden, seed++);
  b.add_mat(p + "self_attn.q_proj.weight", QH * HD, hidden, seed++);
  b.add_mat(p + "self_attn.k_proj.weight", KVH * HD, hidden, seed++);
  b.add_mat(p + "self_attn.v_proj.weight", KVH * HD, hidden, seed++);
  b.add_norm(p + "self_attn.q_norm.weight", HD, seed++);
  b.add_norm(p + "self_attn.k_norm.weight", HD, seed++);
  b.add_mat(p + "self_attn.o_proj.weight", hidden, QH * HD, seed++);
  b.add_mat(p + "mlp.gate_proj.weight", INTER, hidden, seed++);
  b.add_mat(p + "mlp.up_proj.weight", INTER, hidden, seed++);
  b.add_mat(p + "mlp.down_proj.weight", hidden, INTER, seed++);
  b.add_tensor(p + "attention_conv.base_kernel", {2U, 2U, hidden}, seed++,
               0.25F, 0.02F);
  b.add_mat(p + "attention_conv.kernel_projection.weight", 4U * groups, hidden,
            seed++);
  b.add_tensor(p + "mlp_conv.base_kernel", {2U, 2U, hidden}, seed++, 0.25F,
               0.02F);
  b.add_mat(p + "mlp_conv.kernel_projection.weight", 4U * groups, hidden,
            seed++);

  const auto art_path = dir / "draft.miv";
  write_binary_file(art_path, b.serialize("dflash2_draft_bf16"));

  auto cfg = load_dflash2_model_config(dir / "config.json");
  auto art = ArtifactModel::open(art_path, true);
  const auto valid = validate_dflash2_artifact(art, cfg, false);
  require(valid.companion_complete && !valid.shared_embedding_present &&
              !valid.proposal_head_present,
          "synthetic DFlash2 validation failed");
  MaterializationOptions mo{};
  mo.components = {ModelComponent::speculative};
  mo.require_verified_payload = true;
  auto weights = materialize_model(art, plan_model_materialization(art, ctx, mo),
                                   ctx);
  return {dir, art_path, std::move(cfg), std::move(art), std::move(weights)};
}

std::vector<U32> make_tokens(U32 count, U32 seed_off, U32 vocab) {
  std::vector<U32> out(count);
  for (U32 i = 0; i < count; ++i) {
    out[i] = (37U * (i + seed_off) + 11U) % vocab;
  }
  return out;
}

std::span<const float> last_row_logits(const std::vector<float> &all,
                                       U32 vocab) {
  require(all.size() >= vocab && (all.size() % vocab) == 0U,
          "unexpected logits buffer size");
  return std::span<const float>(all).last(vocab);
}

// ============================================================================
// Suite 1: Default `off` Zero-Regression (0-ULP) & Dynamic Adapter Binding
// ============================================================================
void test_off_mode_zero_regression_and_adapter_binding(
    const MetalContext &ctx, const std::filesystem::path &metallibs,
    const std::filesystem::path &tmp_root) {
  std::cout << "[1/7] Testing off-mode 0-ULP invariance & dynamic adapter binding...\n";

  constexpr U32 kMaxCtx = 512U;
  auto pure = build_pure_full_attn_model(ctx, tmp_root / "pure_full", kMaxCtx);
  auto hybrid = build_hybrid_gdn_full_attn_model(ctx, tmp_root / "hybrid_gdn",
                                                 kMaxCtx, false);

  const GpuSamplingOptions greedy{.temperature = 0.0F, .top_k = 1U, .top_p = 1.0F};
  const auto prompt = make_tokens(96U, 3U, 128U);
  const std::array<U32, 1> step1{42U};

  for (std::string_view kv_dtype : {"bf16", "affine4_g128"}) {
    // Pure Full-Attn: default options vs explicit kv_accel_mode = off
    QwenForward base_pure(ctx, pure.weights, pure.catalog, pure.config, kMaxCtx,
                          metallibs, {}, false, true, std::nullopt,
                          false, false, std::nullopt,
                          LinearNumericPolicy::Legacy,
                          SamplingContract::LegacyRejectionV1,
                          AttentionNumericPolicy::Legacy, false, kv_dtype);
    QwenPrefillOptions explicit_off{};
    explicit_off.kv_accel_config.mode = KvAccelMode::off;
    QwenForward off_pure(ctx, pure.weights, pure.catalog, pure.config, kMaxCtx,
                         metallibs, {}, false, true, std::nullopt, false,
                         false, std::nullopt, LinearNumericPolicy::Legacy,
                         SamplingContract::LegacyRejectionV1,
                         AttentionNumericPolicy::Legacy, false, kv_dtype,
                         nullptr, false, 0, nullptr, nullptr, explicit_off);

    require(off_pure.kv_arch_adapter().name() == "full_attention",
            "pure model adapter must be full_attention");
    require(!off_pure.kv_accel_resolution().active &&
                off_pure.kv_accel_resolution().effective_mode ==
                    KvAccelMode::off,
            "off mode must report inactive");

    const auto r0 = base_pure.run(prompt, greedy, /*inspect_tensors=*/true);
    const auto r1 = off_pure.run(prompt, greedy, /*inspect_tensors=*/true);
    require_bit_identical(r0.logits, r1.logits,
                          "pure_full prefill off 0-ULP (" +
                              std::string(kv_dtype) + ")");
    const auto d0 = base_pure.run(step1, greedy, /*inspect_tensors=*/true);
    const auto d1 = off_pure.run(step1, greedy, /*inspect_tensors=*/true);
    require_bit_identical(d0.logits, d1.logits,
                          "pure_full decode off 0-ULP (" +
                              std::string(kv_dtype) + ")");
    require(off_pure.active_kv_tokens() == off_pure.logical_rope_tokens() &&
                off_pure.logical_rope_tokens() == 97U,
            "off mode must keep active_kv_tokens == logical_rope_tokens");

    // Hybrid GDN + Full-Attn: default vs explicit off
    QwenForward base_hyb(ctx, hybrid.weights, hybrid.catalog, hybrid.config,
                         kMaxCtx, metallibs, {}, false, true,
                         std::nullopt, false, false, std::nullopt,
                         LinearNumericPolicy::Legacy,
                         SamplingContract::LegacyRejectionV1,
                         AttentionNumericPolicy::Legacy, false, kv_dtype);
    QwenForward off_hyb(ctx, hybrid.weights, hybrid.catalog, hybrid.config,
                        kMaxCtx, metallibs, {}, false, true,
                        std::nullopt, false, false, std::nullopt,
                        LinearNumericPolicy::Legacy,
                        SamplingContract::LegacyRejectionV1,
                        AttentionNumericPolicy::Legacy, false, kv_dtype,
                        nullptr, false, 0, nullptr, nullptr, explicit_off);

    require(off_hyb.kv_arch_adapter().name() == "hybrid_gdn_full_attn",
            "hybrid model adapter must be hybrid_gdn_full_attn");
    require(off_hyb.kv_arch_adapter().layer_policy(0U).exempt_from_eviction &&
                !off_hyb.kv_arch_adapter().layer_policy(1U).exempt_from_eviction,
            "GDN layer 0 must be exempt_from_eviction; full-attn layer 1 evictable");

    const auto h0 = base_hyb.run(prompt, greedy, /*inspect_tensors=*/true);
    const auto h1 = off_hyb.run(prompt, greedy, /*inspect_tensors=*/true);
    require_bit_identical(h0.logits, h1.logits,
                          "hybrid prefill off 0-ULP (" + std::string(kv_dtype) +
                              ")");
    const auto hd0 = base_hyb.run(step1, greedy, /*inspect_tensors=*/true);
    const auto hd1 = off_hyb.run(step1, greedy, /*inspect_tensors=*/true);
    require_bit_identical(hd0.logits, hd1.logits,
                          "hybrid decode off 0-ULP (" + std::string(kv_dtype) +
                              ")");

    if (kv_dtype == "affine4_g128") {
      QwenForward secondary(ctx, hybrid.weights, hybrid.catalog, hybrid.config,
                            kMaxCtx, metallibs, {}, false, true,
                            std::nullopt, false, false, std::nullopt,
                            LinearNumericPolicy::Legacy,
                            SamplingContract::LegacyRejectionV1,
                            AttentionNumericPolicy::Legacy, false, kv_dtype,
                            &off_hyb, false, 0, nullptr, nullptr, explicit_off);
      const auto boundary = secondary.memory_plan().workspace_rows;
      const auto input = make_tokens(boundary + 1U, 49U, 128U);
      const auto donor_position = off_hyb.position();
      for (U32 count : {boundary, boundary + 1U}) {
        base_hyb.reset();
        secondary.reset();
        const auto chunk = std::span(input).first(count);
        (void)base_hyb.run_trunk(prompt);
        (void)secondary.run_trunk(prompt);
        const auto work = secondary.run_trunk(chunk);
        (void)base_hyb.run_trunk(chunk);
        require(work.tokens == count && secondary.position() == prompt.size() + count &&
                    off_hyb.position() == donor_position,
                "secondary prefill must advance its own state across the workspace boundary");
        const auto ref = base_hyb.run(step1, greedy, /*inspect_tensors=*/true);
        const auto got = secondary.run(step1, greedy, /*inspect_tensors=*/true);
        require(cosine_similarity_f32(ref.logits, got.logits) > 0.999 &&
                    ref.token == got.token,
                "secondary prefill at workspace rows and workspace rows + 1 must preserve decode");
      }
    }
  }

  // Execution identity: `off` must NOT change canonical digest; active modes must isolate.
  const ExecutionIdentityFields base_fields = {
      {"model", "test_model_sha"},
      {"max_context", "262144"},
  };
  const std::string base_digest = execution_identity_digest(base_fields);

  LoadOptions lo_off{};
  lo_off.kv_accel_mode = KvAccelMode::off;
  ExecutionIdentityFields off_fields = base_fields;
  append_kv_accel_execution_identity_fields(lo_off, off_fields);
  require(execution_identity_digest(off_fields) == base_digest,
          "kv_accel_mode=off must preserve bit-identical execution_identity");

  LoadOptions lo_actkv{};
  lo_actkv.kv_accel_mode = KvAccelMode::actkv_lite;
  lo_actkv.actkv_budget_tokens = 16384U;
  lo_actkv.actkv_reserve_tokens = 2048U;
  ExecutionIdentityFields actkv_fields = base_fields;
  append_kv_accel_execution_identity_fields(lo_actkv, actkv_fields);
  require(execution_identity_digest(actkv_fields) != base_digest,
          "active actkv_lite must isolate execution_identity from off");
}

// ============================================================================
// Suite 2: P1 ActKV-Lite End-to-End GPU Execution, Safe Boundaries & GDN Safety
// ============================================================================
void test_p1_actkv_lite_hybrid_and_pure_full_attn_gpu(
    const MetalContext &ctx, const std::filesystem::path &metallibs,
    const std::filesystem::path &tmp_root) {
  std::cout << "[2/7] Testing P1 ActKV-Lite GPU decoupled RoPE/KV & safe boundaries...\n";

  constexpr U32 kMaxCtx = 512U;
  auto hybrid = build_hybrid_gdn_full_attn_model(
      ctx, tmp_root / "p1_hybrid", kMaxCtx, false);
  auto pure =
      build_pure_full_attn_model(ctx, tmp_root / "p1_pure", kMaxCtx);

  const GpuSamplingOptions greedy{.temperature = 0.0F, .top_k = 1U, .top_p = 1.0F};
  const auto prompt = make_tokens(320U, 7U, 128U); // 5 full pages (5 * 64 = 320)

  for (const bool use_hybrid : {true, false}) {
    const auto &mdl = use_hybrid ? hybrid : pure;
    for (std::string_view kv_dtype : {"bf16", "affine4_g128"}) {
      QwenPrefillOptions opts{};
      opts.kv_accel_config.mode = KvAccelMode::actkv_lite;
      opts.kv_accel_config.actkv_budget_tokens = 256U;  // 4 pages
      opts.kv_accel_config.actkv_reserve_tokens = 64U;  // 1 page
      opts.kv_accel_config.actkv_sink_pages = 1U;
      opts.kv_accel_config.actkv_lrfu_decay = 0.95F;
      opts.kv_accel_config.actkv_adaptive_budget = false;

      QwenForward fwd(ctx, mdl.weights, mdl.catalog, mdl.config, kMaxCtx,
                      metallibs, {}, false, /*speculative=*/true,
                      std::nullopt, /*enable_attention_split=*/true, false,
                      std::nullopt, LinearNumericPolicy::Legacy,
                      SamplingContract::LegacyRejectionV1,
                      AttentionNumericPolicy::Legacy, false, kv_dtype, nullptr,
                      false, 0, nullptr, nullptr, opts);

      const auto &res = fwd.kv_accel_resolution();
      require(res.active && res.effective_mode == KvAccelMode::actkv_lite,
              "P1 ActKV-Lite must activate on " + std::string(kv_dtype));
      require(res.resolved_budget_tokens == 256U &&
                  res.resolved_reserve_tokens == 64U,
              "resolved budget/reserve mismatch");

      const auto pf = fwd.run(prompt, greedy, /*inspect_tensors=*/true);
      require_all_finite(last_row_logits(pf.logits, 128U), "P1 prefill logits");
      require(fwd.logical_rope_tokens() == 320U &&
                  fwd.active_kv_tokens() == 320U,
              "pre-eviction logical & active tokens must equal 320");

      const auto gdn_before =
          use_hybrid ? fwd.inspect_recurrent_state() : std::vector<std::byte>{};

      // When allow_obs_window_fallback == false, non-evicting check must NOT
      // trigger observation-window scoring.
      const auto no_fb_scores = fwd.read_and_reset_kv_page_scores(false);
      require(no_fb_scores.size() == 5U, "expected 5 zero scores without fallback");
      for (float s : no_fb_scores) {
        require(s == 0.0F,
                "expected 0.0 scores when obs-window fallback is disabled");
      }

      const auto scores = fwd.read_and_reset_kv_page_scores(true);
      require(scores.size() == 5U, "expected 5 page scores after 320-token prefill");
      bool any_pos_score = false;
      for (float s : scores) {
        require(std::isfinite(s) && s >= 0.0F, "invalid page score");
        if (s > 0.0F) {
          any_pos_score = true;
        }
      }
      require(any_pos_score,
              "GPU obs-window page scorer must produce positive scores on " +
                  std::string(kv_dtype));

      // Verify per-layer alignment of query subband profiles across all full-attn layers!
      const auto q_profs_multi = fwd.read_last_query_subband_profiles();
      require(q_profs_multi.size() ==
                  std::size_t(mdl.config.full_attention_layers()) *
                      std::size_t(mdl.config.num_key_value_heads),
              "read_last_query_subband_profiles must return [n_full_attn_layers * kvh]");

      ActKvLiteManager actkv(opts.kv_accel_config, res.resolved_budget_tokens,
                             res.resolved_reserve_tokens, 64U);
      auto *pool = fwd.kv_page_pool();
      require(pool != nullptr, "expected non-null KvPagePool");
      actkv.observe_page_scores(scores, *pool);

      // Strict speculative boundary check: DraftVerifyInProgress MUST refuse eviction!
      const auto forbidden =
          actkv.plan_eviction(*pool, KvEvictionBoundary::DraftVerifyInProgress);
      require(!forbidden.should_evict && forbidden.evict_logical_pages.empty(),
              "DraftVerifyInProgress MUST NEVER trigger KV eviction");

      // Safe boundary: PrefillEnd triggers compaction!
      const auto comp = actkv.maybe_evict(*pool, KvEvictionBoundary::PrefillEnd);
      require(!comp.evicted_pages.empty(),
              "PrefillEnd must evict at least 1 page (5 active > 4 budget)");
      const U32 compacted_active = fwd.active_kv_tokens();
      require(compacted_active <= 256U && compacted_active >= 128U,
              "active_kv_tokens must compact into [128, 256]");
      require(fwd.logical_rope_tokens() == 320U && fwd.position() == 320U,
              "logical_rope_tokens must stay strictly monotonic at 320");

      if (use_hybrid) {
        const auto gdn_after = fwd.inspect_recurrent_state();
        require(gdn_after == gdn_before,
                "GDN recurrent state must remain bit-identical across KV eviction");
      }

      // Subsequent T=1 decode steps with decoupled logical_rope vs active_kv!
      for (U32 step = 0U; step < 4U; ++step) {
        const std::array<U32, 1> tok{(15U + step * 9U) % 128U};
        const auto dr = fwd.run(tok, greedy, /*inspect_tensors=*/true);
        require_all_finite(dr.logits, "P1 post-eviction decode");
        require(fwd.logical_rope_tokens() == 320U + step + 1U,
                "logical_rope_tokens failed to advance monotonically");
        require(fwd.active_kv_tokens() == compacted_active + step + 1U,
                "active_kv_tokens failed to track appended decode token");
      }

      // Speculative verify + commit round AFTER eviction!
      const std::array<U32, 3> ver_toks{5U, 19U, 33U};
      const auto vr = fwd.verify(ver_toks, greedy, /*inspect_tensors=*/true);
      require_all_finite(vr.logits, "P1 post-eviction verify");
      const auto during_verify =
          actkv.plan_eviction(*pool, KvEvictionBoundary::DraftVerifyInProgress);
      require(!during_verify.should_evict,
              "eviction must remain blocked during verify");
      (void)fwd.commit_prefix(3U);
      require(fwd.logical_rope_tokens() == 327U &&
                  fwd.active_kv_tokens() == compacted_active + 7U,
              "post-verify commit tokens mismatch");
    }
  }
}

// ============================================================================
// Suite 3: MLA Latent Adapter 64-Token Paged Virtualization & Explicit Fallback
// ============================================================================
void test_mla_latent_paged_runtime_and_explicit_fallback(
    const MetalContext &ctx, const std::filesystem::path &metallibs,
    const std::filesystem::path &tmp_root) {
  std::cout << "[3/7] Testing MLA latent paged virtualization & explicit fallback...\n";

  constexpr U32 kMaxCtx = 512U;
  auto mla = build_mla_model(ctx, tmp_root / "mla_model", kMaxCtx);
  const GpuSamplingOptions greedy{.temperature = 0.0F, .top_k = 1U, .top_p = 1.0F};

  // 1) Verify paged MLA matches contiguous unpaged MLA (`off`) before eviction.
  const auto prompt192 = make_tokens(192U, 13U, 96U);
  QwenForward mla_off(ctx, mla.weights, mla.catalog, mla.config, kMaxCtx,
                      metallibs);
  require(mla_off.kv_arch_adapter().name() == "mla_latent",
          "MLA model must bind MlaLatentAdapter");
  require(!mla_off.kv_accel_resolution().active,
          "MLA off mode must be inactive");

  QwenPrefillOptions paged_opts{};
  paged_opts.kv_accel_config.mode = KvAccelMode::actkv_lite;
  paged_opts.kv_accel_config.actkv_budget_tokens = 256U;
  paged_opts.kv_accel_config.actkv_reserve_tokens = 64U;
  paged_opts.kv_accel_config.actkv_sink_pages = 1U;
  paged_opts.kv_accel_config.actkv_adaptive_budget = false;

  QwenForward mla_paged(ctx, mla.weights, mla.catalog, mla.config, kMaxCtx,
                        metallibs, {}, false, false, std::nullopt, false,
                        false, std::nullopt, LinearNumericPolicy::Legacy,
                        SamplingContract::LegacyRejectionV1,
                        AttentionNumericPolicy::Legacy, false, "bf16", nullptr,
                        false, 0, nullptr, nullptr, paged_opts);
  require(mla_paged.kv_accel_resolution().active &&
              mla_paged.kv_accel_resolution().effective_mode ==
                  KvAccelMode::actkv_lite,
          "MLA actkv_lite must activate in BF16 paged latent mode");
  require(mla_paged.kv_page_pool() != nullptr,
          "MLA paged mode must allocate a KvPagePool");

  const auto ref_pf = mla_off.run(prompt192, greedy, /*inspect_tensors=*/true);
  const auto pg_pf = mla_paged.run(prompt192, greedy, /*inspect_tensors=*/true);
  const double pf_cos = cosine_similarity_f32(
      last_row_logits(ref_pf.logits, 96U), last_row_logits(pg_pf.logits, 96U));
  require(pf_cos > 0.999,
          "MLA paged prefill parity too low: cos=" + std::to_string(pf_cos));

  for (U32 step = 0U; step < 4U; ++step) {
    const std::array<U32, 1> tok{(21U + step * 5U) % 96U};
    const auto r_ref = mla_off.run(tok, greedy, /*inspect_tensors=*/true);
    const auto r_pg = mla_paged.run(tok, greedy, /*inspect_tensors=*/true);
    const double d_cos = cosine_similarity_f32(r_ref.logits, r_pg.logits);
    require(d_cos > 0.999,
            "MLA paged decode parity too low: cos=" + std::to_string(d_cos));
  }

  // 2) Prefill > budget (320 tokens = 5 pages > 4 budget pages) -> evict -> decode!
  mla_paged.reset();
  const auto prompt320 = make_tokens(320U, 29U, 96U);
  const auto pf320 = mla_paged.run(prompt320, greedy, /*inspect_tensors=*/true);
  require_all_finite(last_row_logits(pf320.logits, 96U), "MLA 320 prefill");
  const auto mla_scores = mla_paged.read_and_reset_kv_page_scores(true);
  require(mla_scores.size() == 5U, "expected 5 MLA latent page scores");
  bool mla_any_pos = false;
  for (float s : mla_scores) {
    require(std::isfinite(s) && s >= 0.0F, "invalid MLA page score");
    if (s > 0.0F) {
      mla_any_pos = true;
    }
  }
  require(mla_any_pos, "MLA GPU obs-window scorer must produce positive scores");
  const auto mla_q_profs = mla_paged.read_last_query_subband_profiles();
  require(mla_q_profs.size() == std::size_t(mla.config.mla_attention_layers()),
          "MLA query subband profiles must be layer-aligned [n_mla_layers]");

  ActKvLiteManager actkv(paged_opts.kv_accel_config, 256U, 64U, 64U);
  actkv.observe_page_scores(mla_scores, *mla_paged.kv_page_pool());
  const auto comp =
      actkv.maybe_evict(*mla_paged.kv_page_pool(), KvEvictionBoundary::PrefillEnd);
  require(!comp.evicted_pages.empty() && mla_paged.active_kv_tokens() <= 256U &&
              mla_paged.logical_rope_tokens() == 320U,
          "MLA latent eviction must compact active pages while keeping logical RoPE=320");

  const U32 mla_compacted = mla_paged.active_kv_tokens();
  for (U32 step = 0U; step < 4U; ++step) {
    const std::array<U32, 1> tok{(3U + step * 11U) % 96U};
    const auto dr = mla_paged.run(tok, greedy, /*inspect_tensors=*/true);
    require_all_finite(dr.logits, "MLA post-eviction decode");
    require(mla_paged.logical_rope_tokens() == 320U + step + 1U &&
                mla_paged.active_kv_tokens() == mla_compacted + step + 1U,
            "MLA post-eviction logical/active token tracking mismatch");
  }

  // 3) Unsupported MLA subpath (`affine4_g128`) must report explicit inactive_reason & fallback to off!
  QwenForward mla_fallback(ctx, mla.weights, mla.catalog, mla.config, kMaxCtx,
                           metallibs, {}, false, false, std::nullopt,
                           false, false, std::nullopt,
                           LinearNumericPolicy::Legacy,
                           SamplingContract::LegacyRejectionV1,
                           AttentionNumericPolicy::Legacy, false,
                           "affine4_g128", nullptr, false, 0, nullptr, nullptr,
                           paged_opts);
  const auto &fb_res = mla_fallback.kv_accel_resolution();
  require(!fb_res.active && fb_res.effective_mode == KvAccelMode::off &&
              !fb_res.inactive_reason.empty(),
          "unsupported MLA subpath must set explicit kv_accel_inactive_reason & fallback to off");
  const auto fb_out =
      mla_fallback.run(make_tokens(32U, 5U, 96U), greedy, /*inspect_tensors=*/true);
  require_all_finite(last_row_logits(fb_out.logits, 96U), "MLA fallback run");
}

// ============================================================================
// Suite 4: Speculative Isolation (DFlash2 sliding_window & MTP Checkpoint)
// ============================================================================
void test_speculative_isolation_dflash2_and_mtp(
    const MetalContext &ctx, const std::filesystem::path &metallibs,
    const std::filesystem::path &tmp_root) {
  std::cout << "[4/7] Testing DFlash2 ring-buffer isolation & MTP checkpoint roundtrip...\n";

  constexpr U32 kMaxCtx = 512U;
  auto hybrid = build_hybrid_gdn_full_attn_model(
      ctx, tmp_root / "spec_hybrid", kMaxCtx, /*include_mtp=*/true);
  auto draft_mdl = build_dflash2_draft(ctx, tmp_root / "spec_dflash2",
                                       U32(hybrid.config.hidden_size),
                                       U32(hybrid.config.vocab_size),
                                       /*sliding_window=*/128U);

  QwenPrefillOptions opts{};
  opts.kv_accel_config.mode = KvAccelMode::actkv_lite;
  opts.kv_accel_config.actkv_budget_tokens = 192U; // 3 pages
  opts.kv_accel_config.actkv_reserve_tokens = 64U; // 1 page
  opts.kv_accel_config.actkv_sink_pages = 1U;
  opts.kv_accel_config.actkv_adaptive_budget = false;

  const std::array<U32, 2> taps{0U, 1U};
  QwenForward target(ctx, hybrid.weights, hybrid.catalog, hybrid.config, kMaxCtx,
                     metallibs, taps, false, /*speculative=*/true,
                     std::nullopt, false, false, std::nullopt,
                     LinearNumericPolicy::Legacy,
                     SamplingContract::LegacyRejectionV1,
                     AttentionNumericPolicy::Legacy, false, "bf16", nullptr,
                     false, 0, nullptr, nullptr, opts);

  DFlashForward dflash(ctx, draft_mdl.weights, draft_mdl.config, kMaxCtx,
                       target.embedding_weight(), target.head_weight(),
                       target.feature_history(), metallibs);
  dflash.set_target_feature_epoch(target.feature_epoch());

  MtpForward mtp(ctx, hybrid.weights, hybrid.config, kMaxCtx,
                 target.embedding_weight(), target.head_weight(),
                 target.final_norm_weight(), target.trunk_hidden_buffer(),
                 target.normalization_weight_offset(), metallibs,
                 LinearNumericPolicy::Legacy,
                 SamplingContract::LegacyRejectionV1, "bf16", &hybrid.catalog,
                 &hybrid.weights, nullptr, nullptr, /*shared_kv_pages=*/32U);

  const GpuSamplingOptions greedy{.temperature = 0.0F, .top_k = 1U, .top_p = 1.0F};
  // Prefill 256 tokens (4 pages) in chunks <= 64 (MtpForward priming_cap = 64).
  const auto full_prompt = make_tokens(256U, 17U, 128U);
  for (U32 off = 0U; off < 256U; off += 64U) {
    const auto chunk = std::span<const U32>(full_prompt).subspan(off, 64U);
    (void)target.run(chunk, greedy);
    (void)mtp.prime_prefill_chunk(chunk, /*is_first_chunk=*/(off == 0U));
  }
  require(target.logical_rope_tokens() == 256U &&
              target.active_kv_tokens() == 256U,
          "target prefill position mismatch");
  require(mtp.committed_tokens() == 255U && mtp.has_pending_trunk(),
          "MTP priming state mismatch");

  // Run DFlash2 draft before eviction so its sliding_window context cache is warm.
  const auto df_before = dflash.propose(
      full_prompt.back(), target.logical_rope_tokens(), 4U,
      SamplingCouplingKey{.seed = 123U, .temperature = 0.0F});
  require(df_before.selection.tokens.size() == 4U, "DFlash2 draft width mismatch");
  const U32 cached_before = dflash.cached_context();
  require(cached_before > 0U, "DFlash2 sliding_window context must be populated");

  // Evict main-model KV pages (4 pages -> <= 3 pages) while keeping logical_rope == 256.
  const auto scores = target.read_and_reset_kv_page_scores();
  ActKvLiteManager actkv(opts.kv_accel_config, 192U, 64U, 64U);
  actkv.observe_page_scores(scores, *target.kv_page_pool());
  const auto comp =
      actkv.maybe_evict(*target.kv_page_pool(), KvEvictionBoundary::PrefillEnd);
  require(!comp.evicted_pages.empty() && target.active_kv_tokens() <= 192U &&
              target.logical_rope_tokens() == 256U,
          "target KV eviction failed");

  // Align DFlash2 with same epoch: sliding_window ring buffer MUST remain strictly isolated!
  dflash.align_after_target_kv_update(target.logical_rope_tokens(),
                                      target.feature_epoch());
  require(dflash.cached_context() == cached_before,
          "DFlash2 sliding_window cache must stay isolated from main-model KV eviction");
  const auto df_after = dflash.propose(
      full_prompt.back(), target.logical_rope_tokens(), 4U,
      SamplingCouplingKey{.seed = 123U, .temperature = 0.0F});
  require(df_after.selection.tokens == df_before.selection.tokens,
          "DFlash2 proposals must remain deterministic after main-model KV eviction");

  const U64 restored_epoch = target.feature_epoch() + 1ULL;
  require(!dflash.try_retain_frontier(249U, 250U, restored_epoch),
          "a rewind requiring overwritten left-window rows must rebuild");
  require(dflash.try_retain_frontier(250U, 256U, restored_epoch),
          "a proven prefix inside the resident ring should be reusable");
  const auto df_retained = dflash.propose(
      full_prompt.back(), 256U, 4U,
      SamplingCouplingKey{.seed = 123U, .temperature = 0.0F});
  require(df_retained.context_rows_projected == 6U &&
              df_retained.context_rows_reused > 0U &&
              df_retained.selection.tokens == df_before.selection.tokens,
          "LCP rewind reprojects only the delta, with identical draft tokens");

  // Epoch change (e.g. cold session restore) MUST reset DFlash2 cleanly.
  dflash.align_after_target_kv_update(target.logical_rope_tokens(),
                                      restored_epoch + 1ULL);
  require(dflash.cached_context() == 0U &&
              dflash.target_feature_epoch() == restored_epoch + 1ULL,
          "DFlash2 must reset cleanly on feature_epoch change");

  // MTP checkpoint binary serialization / restore roundtrip + corruption guard!
  const auto ckpt_opt = mtp.checkpoint_prefix();
  require(ckpt_opt.has_value(), "MTP checkpoint_prefix failed");
  const auto blob_from_ckpt = mtp.serialize_prefix_checkpoint(*ckpt_opt);
  const auto blob_live = mtp.serialize_live_prefix();
  require(!blob_from_ckpt.empty() && blob_from_ckpt == blob_live,
          "MTP serialized checkpoint and live prefix blobs must match");

  const U32 orig_committed = mtp.committed_tokens();
  mtp.reset();
  require(mtp.committed_tokens() == 0U && !mtp.has_pending_trunk(),
          "MTP reset failed");

  // Corrupted blob must fail safely without throwing.
  auto bad_blob = blob_from_ckpt;
  bad_blob[0] = std::byte{0xFF};
  require(!mtp.restore_serialized_prefix(bad_blob, orig_committed),
          "corrupted MTP blob must return false safely");

  // Valid blob restores committed tokens and pending trunk cleanly.
  require(mtp.restore_serialized_prefix(blob_from_ckpt, orig_committed),
          "valid MTP serialized restore failed");
  require(mtp.committed_tokens() == orig_committed && mtp.has_pending_trunk(),
          "MTP restored frontier mismatch");

  const std::array<U32, 1> next_committed{full_prompt.back()};
  const auto mtp_prop =
      mtp.propose(next_committed, target.logical_rope_tokens(), 3U, greedy);
  require(mtp_prop.selection.tokens.size() == 3U,
          "MTP propose after serialized restore failed");
}

// ============================================================================
// Suite 5: P2 KVMem Session-Level Cold Offload/Restore & CRC Degradation
// ============================================================================
void test_p2_kvmem_session_cold_offload_and_crc_degradation(
    const MetalContext &ctx, const std::filesystem::path &metallibs,
    const std::filesystem::path &tmp_root) {
  std::cout << "[5/7] Testing P2 KVMem session-level cold offload/restore & CRC safety...\n";

  constexpr U32 kMaxCtx = 512U;
  auto hybrid = build_hybrid_gdn_full_attn_model(
      ctx, tmp_root / "p2_sess_hybrid", kMaxCtx, /*include_mtp=*/true);

  QwenPrefillOptions opts{};
  opts.kv_accel_config.mode = KvAccelMode::kvmem;
  opts.kv_accel_nvme_ready = true;

  // Give the pool enough spare physical pages for prefix-cache leasing.
  QwenForward fwd(ctx, hybrid.weights, hybrid.catalog, hybrid.config, kMaxCtx,
                  metallibs, {}, false, /*speculative=*/true,
                  std::nullopt, false, false, std::nullopt,
                  LinearNumericPolicy::Legacy,
                  SamplingContract::LegacyRejectionV1,
                  AttentionNumericPolicy::Legacy, false, "bf16", nullptr, false,
                  /*kv_pool_pages=*/32U, nullptr, nullptr, opts);
  fwd.bind_execution_identity("kvmem_session_test_id_v1");

  MtpForward mtp(ctx, hybrid.weights, hybrid.config, kMaxCtx,
                 fwd.embedding_weight(), fwd.head_weight(),
                 fwd.final_norm_weight(), fwd.trunk_hidden_buffer(),
                 fwd.normalization_weight_offset(), metallibs,
                 LinearNumericPolicy::Legacy,
                 SamplingContract::LegacyRejectionV1, "bf16", &hybrid.catalog,
                 &hybrid.weights, nullptr, nullptr, /*shared_kv_pages=*/32U);

  NvmeKvTierConfig nvme_cfg{};
  nvme_cfg.disk_path = (tmp_root / "nvme_session_tier").string();
  nvme_cfg.quota_bytes_override = 64ULL << 20;
  nvme_cfg.io_threads = 2U;
  nvme_cfg.persist_on_shutdown = false;
  NvmeKvTier nvme(nvme_cfg);
  require(nvme.ready(), "NvmeKvTier failed to initialize");

  const GpuSamplingOptions greedy{.temperature = 0.0F, .top_k = 1U, .top_p = 1.0F};
  const auto session_a = make_tokens(128U, 5U, 128U);
  const auto session_b = make_tokens(128U, 71U, 128U);
  const std::array<U32, 1> probe_tok{99U};

  // Prefill Session A + prime MTP
  for (U32 off = 0U; off < 128U; off += 64U) {
    const auto chunk = std::span<const U32>(session_a).subspan(off, 64U);
    (void)fwd.run(chunk, greedy);
    (void)mtp.prime_prefill_chunk(chunk, /*is_first_chunk=*/(off == 0U));
  }
  const auto mtp_ckpt_a = mtp.checkpoint_prefix();
  require(mtp_ckpt_a.has_value(), "MTP checkpoint_prefix for Session A failed");

  // Size SharedPrefixCache budget to hold 1 entry so inserting Session B evicts Session A -> NVMe!
  const U64 one_entry_est =
      fwd.checkpoint_bytes() + mtp_ckpt_a->non_kv_bytes() +
      U64(mtp_ckpt_a->kv_pages.size()) * mtp_ckpt_a->kv_page_bytes + 65536ULL;
  detail::SharedPrefixCache<std::string> cache(one_entry_est);
  cache.attach_nvme_tier(
      &nvme, [&mtp](const MtpPrefixCheckpoint &c) {
        return mtp.serialize_prefix_checkpoint(c);
      });
  auto program_at = [&](std::size_t) -> QwenForward & { return fwd; };

  bool inserted_a = false;
  (void)cache.insert_checkpoint(0U, fwd.execution_identity(), session_a, "greedy",
                                0U, /*include_anchor_logits=*/true,
                                /*pin_entry=*/false, program_at, &inserted_a,
                                0U, mtp_ckpt_a);
  require(inserted_a && cache.size() == 1U,
          "Session A should occupy hot UMA prefix cache");

  // Compute live baseline next-token logits after Session A (for exact GDN+KV restore parity!)
  const auto ref_after_a = fwd.run(probe_tok, greedy, /*inspect_tensors=*/true);
  require_all_finite(ref_after_a.logits, "Session A baseline probe logits");

  // Now run Session B on the same slot & insert -> triggers hot UMA eviction of Session A -> NVMe!
  fwd.reset();
  mtp.reset();
  for (U32 off = 0U; off < 128U; off += 64U) {
    const auto chunk = std::span<const U32>(session_b).subspan(off, 64U);
    (void)fwd.run(chunk, greedy);
    (void)mtp.prime_prefill_chunk(chunk, /*is_first_chunk=*/(off == 0U));
  }
  const auto mtp_ckpt_b = mtp.checkpoint_prefix();
  bool inserted_b = false;
  (void)cache.insert_checkpoint(0U, fwd.execution_identity(), session_b, "greedy",
                                0U, /*include_anchor_logits=*/true,
                                /*pin_entry=*/false, program_at, &inserted_b,
                                0U, mtp_ckpt_b);
  require(inserted_b, "Session B insert failed");
  cache.flush_cold_writes();
  require(cache.cold_size() >= 1U,
          "Evicted Session A must be archived to NVMe cold tier");

  // Hot lookup for Session A should miss; cold NVMe lookup MUST hit!
  auto hot_hit = cache.find_best(fwd.execution_identity(), session_a,
                                 SamplingContract::LegacyRejectionV1, true);
  require(!hot_hit.has_value(), "Session A should have been evicted from hot UMA");
  auto cold_hit = cache.find_best_cold(fwd.execution_identity(), session_a,
                                       SamplingContract::LegacyRejectionV1,
                                       true);
  require(cold_hit.has_value() && cold_hit->matched_tokens == 128U &&
              cold_hit->exact_prompt,
          "Cold NVMe tier must hit evicted Session A");

  // Restore Session A from NVMe into slot 0 (which still holds Session B!) + restore MTP!
  mtp.reset();
  const auto restored =
      cache.restore_cold_into_slot(cold_hit->session_key, 0U, program_at);
  require(restored.restored && restored.tokens == session_a &&
              restored.has_mtp && !restored.mtp_serialized.empty(),
          "Cold NVMe session restore (with MTP) failed");
  require(cache.cold_session_restores_total() == 1U,
          "cold_session_restores_total must increment");
  require(fwd.position() == 128U && fwd.active_kv_tokens() == 128U,
          "restored QwenForward frontier mismatch");
  require(mtp.restore_serialized_prefix(restored.mtp_serialized,
                                        restored.mtp_tokens),
          "MTP restore from NVMe cold session blob failed");
  require(mtp.committed_tokens() == 127U && mtp.has_pending_trunk(),
          "restored MTP state mismatch");

  // Verify restored Hybrid GDN + Full-Attn next-step logits match live prefill baseline!
  const auto restored_probe =
      fwd.run(probe_tok, greedy, /*inspect_tensors=*/true);
  const float mad = max_abs_diff_f32(restored_probe.logits, ref_after_a.logits);
  const double cos =
      cosine_similarity_f32(restored_probe.logits, ref_after_a.logits);
  require(cos > 0.99999 && mad < 1e-4F,
          "Cold NVMe restored GDN+KV logits drifted: cos=" +
              std::to_string(cos) + " mad=" + std::to_string(mad));

  // Corrupt cold session file on disk -> verify safe graceful degradation on CRC mismatch!
  const auto sess_file = nvme.session_file_path(cold_hit->session_key);
  require(std::filesystem::exists(sess_file), "cold session file missing");
  {
    std::fstream fs(sess_file, std::ios::in | std::ios::out | std::ios::binary);
    require(fs.good(), "failed opening cold session file for corruption test");
    fs.seekg(0, std::ios::end);
    const auto fsize = fs.tellg();
    require(fsize > 64, "cold session file unexpectedly tiny");
    const std::streamoff pos = fsize / 2;
    fs.seekg(pos);
    char b = 0;
    fs.read(&b, 1);
    b = static_cast<char>(b ^ 0x5A);
    fs.seekp(pos);
    fs.write(&b, 1);
    fs.flush();
  }
  const auto corrupted_res =
      cache.restore_cold_into_slot(cold_hit->session_key, 0U, program_at);
  require(!corrupted_res.restored,
          "corrupted NVMe session file must degrade gracefully (restored=false)");
  require(nvme.stats().crc_errors >= 1U,
          "corrupted NVMe session must record CRC error");

  cache.clear_all(program_at);
  cache.detach_nvme_tier();
  nvme.shutdown();

  detail::SharedPrefixCache<std::string> resident(32ULL << 20);
  fwd.reset();
  for (U32 off = 0U; off < 128U; off += 64U) {
    (void)fwd.run(std::span<const U32>(session_a).subspan(off, 64U), greedy);
  }
  (void)resident.insert_checkpoint(0U, fwd.execution_identity(), session_a,
                                  "greedy", 0U, true, true, program_at);
  const auto first_non_kv_bytes = resident.cached_non_kv_bytes();
  const auto [pinned_before, warm_before] = resident.split_pinned_and_warm_bytes();
  require(pinned_before > 0 && pinned_before == resident.cached_bytes() &&
              warm_before == 0,
          "pinned-only residency accounting mismatch");
  (void)fwd.run(probe_tok, greedy);
  auto extended = session_a;
  extended.push_back(probe_tok.front());
  (void)resident.insert_checkpoint(0U, fwd.execution_identity(), extended,
                                  "greedy", 0U, false, false, program_at);
  const auto [pinned_bytes, warm_bytes] = resident.split_pinned_and_warm_bytes();
  require(pinned_bytes == pinned_before && warm_bytes > 0 &&
              pinned_bytes + warm_bytes == resident.cached_bytes(),
          "warm checkpoint changed pinned accounting for shared pages");
  (void)resident.insert_checkpoint(0U, fwd.execution_identity(), extended,
                                  "greedy", 0U, true, true, program_at);
  const auto [pinned_upgraded, warm_upgraded] =
      resident.split_pinned_and_warm_bytes();
  require(resident.pinned_count() == 2 && warm_upgraded == 0 &&
              pinned_upgraded == resident.cached_bytes() &&
              pinned_upgraded > pinned_before,
          "pinned replacement reused stale residency accounting");
  const auto upgraded_match =
      resident.find_best(fwd.execution_identity(), extended,
                         SamplingContract::LegacyRejectionV1);
  require(upgraded_match && upgraded_match->exact_prompt &&
              upgraded_match->matched_tokens == extended.size(),
          "checkpoint replacement preserved the token sequence after reusing storage");
  resident.clear_all(program_at);
  const auto [pinned_after, warm_after] = resident.split_pinned_and_warm_bytes();
  require(pinned_after == 0 && warm_after == 0,
          "empty cache retained pinned or warm byte accounting");

  detail::SharedPrefixCache<std::string> tight(pinned_upgraded + 4096U);
  fwd.reset();
  for (U32 off = 0U; off < 128U; off += 64U) {
    (void)fwd.run(std::span<const U32>(session_a).subspan(off, 64U), greedy);
  }
  (void)tight.insert_checkpoint(0U, fwd.execution_identity(), session_a,
                                "greedy", 0U, true, true, program_at);
  (void)fwd.run(probe_tok, greedy);
  (void)tight.insert_checkpoint(0U, fwd.execution_identity(), extended,
                                "greedy", 0U, true, true, program_at);
  const auto [pinned_after_demotion, warm_after_demotion] =
      tight.split_pinned_and_warm_bytes();
  require(tight.pinned_count() == 1 && tight.cached_bytes() == pinned_upgraded &&
              warm_after_demotion == first_non_kv_bytes &&
              pinned_after_demotion == pinned_upgraded - first_non_kv_bytes,
          "demotion must keep pages shared with the protected entry pinned");
  tight.clear_all(program_at);

  auto shared_tokens =
      std::make_shared<const std::vector<std::uint32_t>>(extended);
  const std::weak_ptr<const std::vector<std::uint32_t>> token_lifetime =
      shared_tokens;
  (void)resident.insert_checkpoint(
      0U, fwd.execution_identity(), *shared_tokens, "greedy", 0U,
      true, false, program_at, nullptr, 0, std::nullopt,
      PrefixCheckpointKind::SessionAnchor, 0, {}, nullptr, shared_tokens);
  shared_tokens.reset();
  require(!token_lifetime.expired(), "live checkpoint must own shared tokens");
  const auto shared_match =
      resident.find_best(fwd.execution_identity(), extended,
                         SamplingContract::LegacyRejectionV1);
  require(shared_match && shared_match->exact_prompt &&
              shared_match->matched_tokens == extended.size(),
          "checkpoint must match the immutable sequence after request retirement");
  resident.clear_all(program_at);
  require(token_lifetime.expired(), "cache clear must release shared tokens");

  nvme_cfg.disk_path = (tmp_root / "nvme_online_mirror").string();
  nvme_cfg.persist_on_shutdown = true;
  NvmeKvTier mirror_tier(nvme_cfg);
  detail::SharedPrefixCache<std::string> mirror(32ULL << 20);
  mirror.attach_nvme_tier(&mirror_tier);
  fwd.reset();
  for (U32 off = 0U; off < 128U; off += 64U) {
    (void)fwd.run(std::span<const U32>(session_a).subspan(off, 64U), greedy);
  }
  auto mirror_tokens = std::make_shared<const std::vector<std::uint32_t>>(extended);
  (void)mirror.insert_checkpoint(
      0U, fwd.execution_identity(),
      std::span<const U32>(*mirror_tokens).first(session_a.size()), "greedy", 0U,
      true, true, program_at, nullptr, 0, std::nullopt,
      PrefixCheckpointKind::SharedPinned, 0, {}, nullptr, mirror_tokens);
  mirror_tokens.reset();
  mirror.flush_cold_writes();
  const auto mirror_hit = mirror.find_best_cold(
      fwd.execution_identity(), session_a, SamplingContract::LegacyRejectionV1);
  require(mirror_hit && mirror_hit->exact_prompt,
          "online mirror must index only the checkpoint's token prefix");
  fwd.reset();
  const auto mirror_restore =
      mirror.restore_cold_into_slot(mirror_hit->session_key, 0U, program_at, false);
  require(mirror_restore.restored && mirror_restore.tokens == session_a,
          "online mirror must restore the shared prefix after request retirement");
  mirror.clear_all(program_at);
  mirror.detach_nvme_tier();
  mirror_tier.shutdown();
}

// ============================================================================
// Suite 6: P2 KVMem+ActKV Page-Level Offload & Semantic Recall (GDN Safe)
// ============================================================================
void test_p2_kvmem_actkv_page_offload_and_semantic_recall(
    const MetalContext &ctx, const std::filesystem::path &metallibs,
    const std::filesystem::path &tmp_root) {
  std::cout << "[6/7] Testing P2 kvmem_actkv page offload & semantic recall...\n";

  constexpr U32 kMaxCtx = 512U;
  auto hybrid = build_hybrid_gdn_full_attn_model(
      ctx, tmp_root / "p2_page_hybrid", kMaxCtx, false);

  const GpuSamplingOptions greedy{.temperature = 0.0F, .top_k = 1U, .top_p = 1.0F};
  const auto prompt = make_tokens(320U, 23U, 128U); // 5 full pages

  for (std::string_view kv_dtype : {"bf16", "affine4_g128"}) {
    NvmeKvTierConfig nvme_cfg{};
    nvme_cfg.disk_path =
        (tmp_root / ("nvme_page_tier_" + std::string(kv_dtype))).string();
    nvme_cfg.quota_bytes_override = 64ULL << 20;
    nvme_cfg.io_threads = 2U;
    nvme_cfg.persist_on_shutdown = false;
    NvmeKvTier nvme(nvme_cfg);
    require(nvme.ready(), "NvmeKvTier page tier failed to init");

    QwenPrefillOptions opts{};
    opts.kv_accel_config.mode = KvAccelMode::kvmem_actkv;
    opts.kv_accel_config.actkv_budget_tokens = 256U;  // B = 4 pages
    opts.kv_accel_config.actkv_reserve_tokens = 64U;  // R = 1 page (B+R = 5 pages)
    opts.kv_accel_config.actkv_sink_pages = 1U;
    opts.kv_accel_config.actkv_adaptive_budget = false;
    opts.kv_accel_config.kvmem_recall_top_pages = 2U;
    opts.kv_accel_nvme_ready = true;

    QwenForward fwd(ctx, hybrid.weights, hybrid.catalog, hybrid.config, kMaxCtx,
                    metallibs, {}, false, true, std::nullopt, true,
                    false, std::nullopt, LinearNumericPolicy::Legacy,
                    SamplingContract::LegacyRejectionV1,
                    AttentionNumericPolicy::Legacy, false, kv_dtype, nullptr,
                    false, /*kv_pool_pages=*/16U, nullptr, nullptr, opts);

    const auto &res = fwd.kv_accel_resolution();
    require(res.active && res.effective_mode == KvAccelMode::kvmem_actkv,
            "kvmem_actkv must activate on " + std::string(kv_dtype));

    (void)fwd.run(prompt, greedy, /*inspect_tensors=*/true);
    const auto gdn_snapshot = fwd.inspect_recurrent_state();

    auto *pool = fwd.kv_page_pool();
    require(pool != nullptr, "pool missing");
    const auto scores = fwd.read_and_reset_kv_page_scores();

    ActKvLiteManager actkv(opts.kv_accel_config, res.resolved_budget_tokens,
                           res.resolved_reserve_tokens, 64U);
    actkv.observe_page_scores(scores, *pool);

    const auto plan = actkv.plan_eviction(*pool, KvEvictionBoundary::PrefillEnd);
    require(plan.should_evict && !plan.evict_logical_pages.empty(),
            "kvmem_actkv PrefillEnd must plan page eviction");

    // Offload evicted cold pages to NVMe BEFORE compaction, retaining tiny UMA summaries.
    const auto mapped = pool->mapped_slots();
    const U32 kvh = U32(hybrid.config.num_key_value_heads);
    const U32 full_layers = U32(hybrid.config.full_attention_layers());
    std::vector<U32> evict_phys_slots;
    std::vector<U32> evict_valid_toks;
    evict_phys_slots.reserve(plan.evict_logical_pages.size());
    evict_valid_toks.reserve(plan.evict_logical_pages.size());
    for (U32 lp : plan.evict_logical_pages) {
      const auto meta = pool->page_meta(lp);
      evict_phys_slots.push_back(mapped.at(lp));
      evict_valid_toks.push_back(meta.token_count ? meta.token_count : 64U);
    }
    const bool is_affine4 = (std::string_view(kv_dtype) == "affine4_g128");
    if (is_affine4) {
      fwd.refresh_kv_page_summaries_gpu(evict_phys_slots, evict_valid_toks);
    }
    for (U32 lp : plan.evict_logical_pages) {
      const U32 phys = mapped.at(lp);
      const auto meta = pool->page_meta(lp);
      const U32 valid_tok = meta.token_count ? meta.token_count : 64U;
      const auto page_bytes = fwd.read_kv_physical_page_all_layers(phys);
      const auto handle = nvme.write_page_block(page_bytes);
      require(handle.valid(), "NVMe cold page write failed");

      const auto sums =
          fwd.extract_kv_page_summaries(phys, valid_tok, is_affine4);
      require(sums.size() == std::size_t(full_layers) * kvh,
              "extracted page summary count mismatch");
      if (is_affine4) {
        const auto cpu_sums =
            fwd.extract_kv_page_summaries(phys, valid_tok, false);
        require(cpu_sums.size() == sums.size(),
                "GPU vs CPU summary vector size mismatch");
        for (std::size_t si = 0; si < sums.size(); ++si) {
          for (U32 sb = 0U; sb < 8U; ++sb) {
            const int d_min = std::abs(int(sums[si].subband_min_f16[sb]) -
                                       int(cpu_sums[si].subband_min_f16[sb]));
            const int d_max = std::abs(int(sums[si].subband_max_f16[sb]) -
                                       int(cpu_sums[si].subband_max_f16[sb]));
            require(d_min <= 1 && d_max <= 1,
                    "GPU refreshed Affine4 page summary diverged from CPU reference");
          }
        }
      }
      ColdKvPageSummary cold{};
      cold.original_rope_pos = meta.original_rope_pos;
      cold.token_count = valid_tok;
      cold.last_lrfu_score = meta.lrfu_score;
      cold.action_span = meta.action_span;
      cold.nvme_handle = handle;
      cold.layer_count = full_layers;
      cold.kv_heads = kvh;
      cold.subband_minmax_f16.reserve(sums.size() * 16U);
      for (const auto &s : sums) {
        for (U32 sb = 0U; sb < 8U; ++sb) {
          cold.subband_minmax_f16.push_back(s.subband_min_f16[sb]);
        }
        for (U32 sb = 0U; sb < 8U; ++sb) {
          cold.subband_minmax_f16.push_back(s.subband_max_f16[sb]);
        }
      }
      actkv.register_cold_page(std::move(cold));
    }

    const auto comp = pool->compact_active_pages(plan.keep_logical_pages);
    require(comp.evicted_pages.size() == plan.evict_logical_pages.size(),
            "compaction evicted count mismatch");
    const U32 active_after_evict = fwd.active_kv_tokens();
    require(active_after_evict <= 256U && fwd.logical_rope_tokens() == 320U,
            "post-eviction active/logical token invariant failed");
    require(actkv.cold_page_count() >= 1U && nvme.stats().active_page_blocks >= 1U,
            "cold page index / NVMe active blocks missing");

    // Screen cold pages using live query subband profiles & recall within Budget B + Reserve R!
    const auto raw_q_profs = fwd.read_last_query_subband_profiles();
    require(raw_q_profs.size() == std::size_t(full_layers) * kvh,
            "query subband profile count must match [full_layers * kvh]");
    std::vector<QuerySubbandHeadProfile> q_profs(raw_q_profs.size());
    for (std::size_t h_i = 0; h_i < raw_q_profs.size(); ++h_i) {
      for (U32 sb = 0U; sb < 8U; ++sb) {
        q_profs[h_i].q_pos[sb] = raw_q_profs[h_i][sb];
        q_profs[h_i].q_neg[sb] = raw_q_profs[h_i][8U + sb];
      }
    }
    const U32 hard_cap_pages =
        (res.resolved_budget_tokens + res.resolved_reserve_tokens) / 64U;
    const U32 recall_room =
        hard_cap_pages > pool->active_pages()
            ? (hard_cap_pages - pool->active_pages())
            : 0U;
    require(recall_room >= 1U, "expected reserve headroom for recall");

    const auto candidates = actkv.screen_cold_pages(
        q_profs, fwd.logical_rope_tokens(), pool, recall_room);
    require(!candidates.empty(), "expected at least one cold recall candidate");

    std::vector<KvRecalledPage> recalled_pages;
    const U64 expected_page_bytes = fwd.kv_page_all_layers_bytes();
    for (const auto &cand : candidates) {
      auto slot_opt = pool->try_allocate_physical_page();
      require(slot_opt.has_value(), "failed to allocate slot for cold recall");
      std::vector<std::byte> buf(expected_page_bytes);
      require(nvme.read_page_block(cand.nvme_handle, buf),
              "NVMe cold page read failed");
      fwd.write_kv_physical_page_all_layers(*slot_opt, buf);
      KvPageMeta meta{};
      meta.original_rope_pos = cand.original_rope_pos;
      meta.token_count = cand.token_count;
      meta.action_span = cand.action_span;
      meta.lrfu_score = cand.screen_score;
      meta.nvme_handle = cand.nvme_handle;
      meta.flags = kv_page_flag::kArchivedNvme | kv_page_flag::kSummaryValid;
      meta.summary_dirty = false;
      recalled_pages.push_back(KvRecalledPage{
          .physical_slot = *slot_opt,
          .meta = meta,
          .transfer_ownership = true,
      });
    }
    const U32 spliced = pool->splice_recalled_pages(
        recalled_pages, res.resolved_sink_pages);
    require(spliced == recalled_pages.size() && spliced >= 1U,
            "splice_recalled_pages failed");
    actkv.record_recalled_pages(spliced);

    // Verify hard cap (<= Budget B + Reserve R), monotonic logical RoPE, and untouched GDN!
    require(fwd.active_kv_tokens() > active_after_evict &&
                fwd.active_kv_tokens() <=
                    res.resolved_budget_tokens + res.resolved_reserve_tokens,
            "recalled active_kv_tokens must stay within Budget B + Reserve R");
    require(fwd.logical_rope_tokens() == 320U,
            "logical_rope_tokens must stay strictly unchanged on cold recall");
    require(fwd.inspect_recurrent_state() == gdn_snapshot,
            "GDN recurrent state MUST NEVER backtrack on intra-session cold KV recall");

    // Continue decoding cleanly after cold recall!
    const std::array<U32, 1> next_tok{55U};
    const auto post_recall = fwd.run(next_tok, greedy, /*inspect_tensors=*/true);
    require_all_finite(post_recall.logits, "post-recall decode logits");
    require(fwd.logical_rope_tokens() == 321U,
            "logical_rope_tokens failed to advance after cold recall");

    nvme.shutdown();
  }
}

// ============================================================================
// Suite 7: mseries_backendd UDS SPI Wire Passthrough & --describe Contract
// ============================================================================
Json uds_rpc_raw(int fd, U64 id, const std::string &method,
                 const Json &params = Json::object()) {
  const std::string line =
      Json{{"id", id}, {"method", method}, {"params", params}}.dump() + "\n";
  std::size_t off = 0;
  while (off < line.size()) {
    const ssize_t n = ::send(fd, line.data() + off, line.size() - off, 0);
    if (n <= 0) {
      throw std::runtime_error("send to mseries_backendd failed");
    }
    off += static_cast<std::size_t>(n);
  }
  std::string resp;
  char ch = 0;
  for (;;) {
    const ssize_t n = ::recv(fd, &ch, 1, 0);
    if (n <= 0) {
      throw std::runtime_error("recv from mseries_backendd failed");
    }
    if (ch == '\n') {
      break;
    }
    resp.push_back(ch);
  }
  return Json::parse(resp);
}

Json uds_rpc_ok(int fd, U64 id, const std::string &method,
                const Json &params = Json::object()) {
  const Json doc = uds_rpc_raw(fd, id, method, params);
  if (!doc.value("ok", false)) {
    throw std::runtime_error("RPC error for " + method + ": " + doc.dump());
  }
  return doc.at("result");
}

void test_mseries_backendd_uds_spi_contract_and_passthrough(
    const std::filesystem::path &backendd_bin,
    const std::filesystem::path &tmp_root) {
  std::cout << "[7/7] Testing mseries_backendd --describe & UDS SPI kv_accel passthrough...\n";

  // 1) Inspect --describe JSON contract via POSIX pipe.
  int pipefd[2]{-1, -1};
  require(::pipe(pipefd) == 0, "pipe() failed");
  const pid_t dpid = ::fork();
  require(dpid >= 0, "fork() failed");
  if (dpid == 0) {
    ::close(pipefd[0]);
    ::dup2(pipefd[1], STDOUT_FILENO);
    ::close(pipefd[1]);
    ::execl(backendd_bin.c_str(), backendd_bin.c_str(), "--describe",
            static_cast<char *>(nullptr));
    ::_exit(127);
  }
  ::close(pipefd[1]);
  std::string out_str;
  std::array<char, 4096> buf{};
  for (;;) {
    const ssize_t n = ::read(pipefd[0], buf.data(), buf.size());
    if (n <= 0) {
      break;
    }
    out_str.append(buf.data(), static_cast<std::size_t>(n));
  }
  ::close(pipefd[0]);
  int dstatus = 0;
  require(::waitpid(dpid, &dstatus, 0) == dpid && WIFEXITED(dstatus) &&
              WEXITSTATUS(dstatus) == 0,
          "mseries_backendd --describe exited non-zero");

  const Json desc = Json::parse(out_str);
  const auto caps = desc.at("capabilities").get<std::vector<std::string>>();
  for (const std::string &need :
       {"kv_accel", "actkv_lite", "kvmem", "rope_dynamic_yarn",
        "kv_pool_decoupled"}) {
    require(std::ranges::find(caps, need) != caps.end(),
            "--describe missing capability: " + need);
  }
  // Ensure existing architecture_capabilities.topologies contract is preserved!
  require(desc.at("architecture_capabilities").at("topologies") ==
              Json::array({"gdn_hybrid_gqa", "pure_gqa_swiglu", "dflash2_draft",
                           "deepseek_v41_ced_moe384_engram_v1"}),
          "architecture_capabilities.topologies must match mseries_backendd contract");

  const auto &ld = desc.at("load_defaults");
  require(ld.at("kv_accel_mode") == "off" &&
              ld.at("actkv_budget_tokens").get<U32>() == 0U &&
              ld.at("actkv_reserve_tokens").get<U32>() == 2048U &&
              ld.at("actkv_sink_pages").get<U32>() == 2U &&
              std::abs(ld.at("actkv_lrfu_decay").get<double>() - 0.95) < 1e-9 &&
              ld.at("actkv_adaptive_budget").get<bool>() == true &&
              std::abs(ld.at("kvmem_disk_gb").get<double>() - (-1.0)) < 1e-9 &&
              ld.at("kvmem_disk_path").get<std::string>().empty() &&
              ld.at("kvmem_recall_top_pages").get<U32>() == 16U &&
              ld.at("rope_scaling_mode") == "off" &&
              std::abs(ld.at("rope_yarn_factor").get<double>() - 0.0) < 1e-9 &&
              ld.at("rope_yarn_original_max_position_embeddings").get<U32>() == 0U &&
              std::abs(ld.at("rope_yarn_beta_fast").get<double>() - 32.0) < 1e-9 &&
              std::abs(ld.at("rope_yarn_beta_slow").get<double>() - 1.0) < 1e-9 &&
              std::abs(ld.at("rope_yarn_mscale").get<double>() - 0.0) < 1e-9,
          "--describe load_defaults kv_accel_* / rope_scaling_* mismatch");

  std::map<std::string, Json> schema;
  for (const auto &item : desc.at("options_schema")) {
    schema[item.at("key").get<std::string>()] = item;
  }
  for (const char *key : {"kv_accel_mode", "actkv_budget_tokens",
                          "actkv_reserve_tokens", "actkv_sink_pages",
                          "actkv_lrfu_decay", "actkv_adaptive_budget",
                          "kvmem_disk_gb", "kvmem_disk_path",
                          "kvmem_recall_top_pages", "rope_scaling_mode",
                          "rope_yarn_factor",
                          "rope_yarn_original_max_position_embeddings",
                          "rope_yarn_beta_fast", "rope_yarn_beta_slow",
                          "rope_yarn_mscale"}) {
    require(schema.contains(key),
            std::string("--describe options_schema missing ") + key);
  }
  require(schema.at("kv_accel_mode").at("options") ==
              Json::array({"off", "actkv_lite", "kvmem", "kvmem_actkv"}),
          "options_schema.kv_accel_mode options mismatch");
  require(schema.at("rope_scaling_mode").at("options") ==
              Json::array({"off", "dynamic_yarn", "static_yarn"}),
          "options_schema.rope_scaling_mode options mismatch");

  // 2) Live UDS daemon: test all 4 modes + all 10 runtime stats + validation errors.
  // Keep UDS path under /tmp so long $TMPDIR values do not exceed macOS 104-byte sun_path.
  const std::filesystem::path sock_path =
      std::filesystem::path("/tmp") /
      ("miv_kv_spi_" + std::to_string(::getpid()) + ".sock");
  std::error_code ec;
  std::filesystem::remove(sock_path, ec);

  const pid_t pid = ::fork();
  require(pid >= 0, "fork() for daemon failed");
  if (pid == 0) {
    ::execl(backendd_bin.c_str(), backendd_bin.c_str(), "--socket",
            sock_path.c_str(), static_cast<char *>(nullptr));
    ::_exit(127);
  }

  int fd = -1;
  try {
    for (int attempt = 0; attempt < 200; ++attempt) {
      fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
      sockaddr_un addr{};
      addr.sun_family = AF_UNIX;
      std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
      if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) ==
          0) {
        break;
      }
      ::close(fd);
      fd = -1;
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    require(fd >= 0, "failed to connect to mseries_backendd socket");

    U64 next_id = 1U;
    const Json hello = uds_rpc_ok(fd, next_id++, "hello");
    require(hello.at("options_schema") == desc.at("options_schema"),
            "hello and --describe options_schema diverged");

    const std::string disk_dir = (tmp_root / "spi_kvmem_dir").string();
    for (const std::string &mode :
         {"off", "actkv_lite", "kvmem", "kvmem_actkv"}) {
      const Json load_res = uds_rpc_ok(
          fd, next_id++, "load",
          {
              {"fake", true},
              {"max_context", 32768},
              {"kv_accel_mode", mode},
              {"actkv_budget_tokens", 8192},
              {"actkv_reserve_tokens", 1024},
              {"actkv_sink_pages", 2},
              {"actkv_lrfu_decay", 0.92},
              {"actkv_adaptive_budget", true},
              {"kvmem_disk_gb", 8.0},
              {"kvmem_disk_path", disk_dir},
              {"kvmem_recall_top_pages", 12},
              {"rope_scaling_mode", mode == "off" ? "off" : "dynamic_yarn"},
              {"rope_yarn_factor", 0.0},
              {"rope_yarn_original_max_position_embeddings", 262144},
              {"rope_yarn_beta_fast", 32.0},
              {"rope_yarn_beta_slow", 1.0},
              {"rope_yarn_mscale", 1.0},
          });
      const Json st = uds_rpc_ok(fd, next_id++, "stats");
      for (const Json &rep : {load_res, st}) {
        require(rep.at("kv_accel_mode").get<std::string>() == mode,
                "kv_accel_mode roundtrip mismatch");
        require(rep.contains("kv_arch_adapter") &&
                    rep.contains("kv_accel_mode_effective") &&
                    rep.contains("kv_accel_active") &&
                    rep.contains("kv_accel_inactive_reason") &&
                    rep.contains("kv_active_pages") &&
                    rep.contains("kv_evicted_pages_total") &&
                    rep.contains("kvmem_offloaded_bytes") &&
                    rep.contains("kvmem_recalled_pages_total") &&
                    rep.contains("kvmem_session_restores_total") &&
                    rep.contains("rope_scaling_mode") &&
                    rep.contains("rope_yarn_factor_effective") &&
                    rep.contains("rope_yarn_active") &&
                    rep.contains("kv_physical_pool_pages") &&
                    rep.contains("kv_logical_max_pages"),
                "stats JSON missing required kv_accel_* / rope_scaling_* telemetry fields");
      }
    }

    // Invalid kv_accel_mode must be rejected cleanly with ok=false.
    const Json bad_mode = uds_rpc_raw(
        fd, next_id++, "load",
        {{"fake", true}, {"kv_accel_mode", "invalid_mode_xyz"}});
    require(!bad_mode.value("ok", true),
            "invalid kv_accel_mode must be rejected by daemon RPC");

    // Invalid reserve >= budget must be rejected cleanly with ok=false.
    const Json bad_budget = uds_rpc_raw(
        fd, next_id++, "load",
        {{"fake", true},
         {"kv_accel_mode", "actkv_lite"},
         {"actkv_budget_tokens", 1024},
         {"actkv_reserve_tokens", 1024}});
    require(!bad_budget.value("ok", true),
            "actkv_reserve_tokens >= actkv_budget_tokens must be rejected");

    (void)uds_rpc_ok(fd, next_id++, "shutdown");
    ::close(fd);
    fd = -1;
  } catch (...) {
    if (fd >= 0) {
      ::close(fd);
    }
    ::kill(pid, SIGTERM);
    int st = 0;
    ::waitpid(pid, &st, 0);
    std::filesystem::remove(sock_path, ec);
    throw;
  }

  int status = 0;
  ::waitpid(pid, &status, 0);
  std::filesystem::remove(sock_path, ec);
}

// ============================================================================
// Suite 8: Live Engine (NativeBackend) solo_async AR Decode Across Budget
//          Boundary — Verifies Zero Token Corruption & Zero Evict/Recall Thrash
// ============================================================================
class ScopedEnvGuard final {
public:
  ScopedEnvGuard(std::string key, std::optional<std::string> value)
      : key_(std::move(key)) {
    if (const char *prev = std::getenv(key_.c_str())) {
      had_prev_ = true;
      prev_ = prev;
    }
    if (value.has_value()) {
      ::setenv(key_.c_str(), value->c_str(), 1);
    } else {
      ::unsetenv(key_.c_str());
    }
  }
  ~ScopedEnvGuard() {
    if (had_prev_) {
      ::setenv(key_.c_str(), prev_.c_str(), 1);
    } else {
      ::unsetenv(key_.c_str());
    }
  }
  ScopedEnvGuard(const ScopedEnvGuard &) = delete;
  ScopedEnvGuard &operator=(const ScopedEnvGuard &) = delete;

private:
  std::string key_;
  bool had_prev_ = false;
  std::string prev_;
};

std::vector<std::int32_t>
run_engine_greedy(Engine &engine, std::span<const std::int32_t> prompt,
                  std::int32_t max_new_tokens) {
  using namespace std::chrono_literals;
  SubmitRequest req;
  req.prompt_tokens.assign(prompt.begin(), prompt.end());
  req.max_new_tokens = max_new_tokens;
  req.sampling.temperature = 0.0F;
  req.sampling.top_k = 1;
  req.sampling.top_p = 1.0F;
  const U64 req_id = engine.submit(std::move(req));

  std::vector<std::int32_t> out;
  const auto deadline = std::chrono::steady_clock::now() + 30s;
  while (std::chrono::steady_clock::now() < deadline) {
    const auto events = engine.poll_events(50ms);
    bool finished = false;
    for (const auto &ev : events) {
      if (ev.request_id != req_id) {
        continue;
      }
      if (ev.kind == EventKind::failed) {
        throw std::runtime_error("Engine request failed: " + ev.error);
      }
      if (!ev.tokens.empty()) {
        out.insert(out.end(), ev.tokens.begin(), ev.tokens.end());
      }
      if (ev.kind == EventKind::finished) {
        finished = true;
      }
    }
    if (finished) {
      return out;
    }
  }
  throw std::runtime_error("Engine greedy request timed out");
}

void test_engine_solo_async_ar_eviction_and_no_thrash(
    const MetalContext &ctx, const std::filesystem::path &metallibs,
    const std::filesystem::path &tmp_root) {
  std::cout << "[8/8] Testing live Engine solo_async AR decode across budget & zero kvmem_actkv thrash...\n";

  constexpr U32 kMaxCtx = 1024U;
  auto hybrid = build_hybrid_gdn_full_attn_model(
      ctx, tmp_root / "engine_solo_async_hybrid", kMaxCtx, false);

  // Prompt length = 304 (4*64 + 48 -> 5 pages).
  // Budget = 256 (4 pages), Reserve = 64 (1 page), Hard cap = 320 (5 pages).
  // At PrefillEnd: 5 -> 4 pages (active_kv_tokens = 240, 48 tokens in tail page).
  // During 32-token decode: step 17 opens page #5 (257 tokens > 256) mid-decode
  // inside solo_async! Must compact cleanly with ZERO lost/duplicate tokens!
  const auto raw_prompt = make_tokens(304U, 41U, 128U);
  std::vector<std::int32_t> prompt_t1;
  prompt_t1.reserve(raw_prompt.size());
  for (U32 t : raw_prompt) {
    prompt_t1.push_back(static_cast<std::int32_t>(t));
  }

  for (std::string_view kv_dtype : {"bf16", "affine4_g128"}) {
    for (const KvAccelMode mode :
         {KvAccelMode::actkv_lite, KvAccelMode::kvmem_actkv}) {
      const std::string tag =
          std::string(kv_dtype) + "/" + kv_accel_mode_to_string(mode);
      auto make_opts = [&](std::string_view suffix) {
        LoadOptions opts;
        opts.model_dir = hybrid.dir.string();
        opts.max_context = kMaxCtx;
        opts.max_concurrency = 1;
        opts.kv_dtype = std::string(kv_dtype);
        opts.sampling_contract = kDefaultServingSamplingContract;
        opts.path_overrides["prefix_cache_bytes"] = std::to_string(64ULL << 20);
        opts.path_overrides["rolling_prefix_cache"] = "on";
        opts.kv_accel_mode = mode;
        opts.actkv_budget_tokens = 256U;
        opts.actkv_reserve_tokens = 64U;
        opts.actkv_sink_pages = 1U;
        opts.actkv_adaptive_budget = false;
        opts.kvmem_disk_gb = 0.05;
        opts.kvmem_disk_path =
            (tmp_root / ("eng_nvme_" + std::string(kv_dtype) + "_" +
                         kv_accel_mode_to_string(mode) + "_" +
                         std::string(suffix)))
                .string();
        opts.kvmem_recall_top_pages = 2U;
        opts.path_overrides["artifact"] = hybrid.artifact_path.string();
        opts.path_overrides["kernel_directory"] = metallibs.string();
        return opts;
      };

      // 1) Sync AR reference (OMLX_M5_DISABLE_ASYNC_AR=1, no in_flight_ar_).
      std::vector<std::int32_t> sync_t1;
      {
        const ScopedEnvGuard disable_async("OMLX_M5_DISABLE_ASYNC_AR", "1");
        auto eng_sync = Engine::create(make_opts("sync"));
        sync_t1 = run_engine_greedy(*eng_sync, prompt_t1, 32);
        const StatsReport st = eng_sync->stats();
        eng_sync->shutdown();
        require(sync_t1.size() == 32U, tag + " sync T1 token count mismatch");
        require(st.kv_accel_active &&
                    st.kv_accel_mode_effective ==
                        kv_accel_mode_to_string(mode),
                tag + " sync kv_accel not active");
        require(st.kv_evicted_pages_total == 2U,
                tag + " sync T1 expected exactly 2 evicted pages (1 prefill + 1 decode), got " +
                    std::to_string(st.kv_evicted_pages_total));
        require(st.kvmem_recalled_pages_total == 0U,
                tag + " sync T1 must not same-call recall evicted pages, got " +
                    std::to_string(st.kvmem_recalled_pages_total));
      }

      // 2) Live solo_async AR path (OMLX_M5_DISABLE_ASYNC_AR unset).
      {
        const ScopedEnvGuard enable_async("OMLX_M5_DISABLE_ASYNC_AR",
                                          std::nullopt);
        auto eng_async = Engine::create(make_opts("async"));
        const auto async_t1 = run_engine_greedy(*eng_async, prompt_t1, 32);
        const StatsReport st1 = eng_async->stats();
        require(async_t1 == sync_t1,
                tag + " solo_async AR decode diverged from sync AR across eviction boundary");
        require(st1.kv_evicted_pages_total == 2U,
                tag + " solo_async T1 expected exactly 2 evicted pages, got " +
                    std::to_string(st1.kv_evicted_pages_total));
        require(st1.kvmem_recalled_pages_total == 0U,
                tag + " solo_async T1 must not thrash/recall same-call evicted pages, got " +
                    std::to_string(st1.kvmem_recalled_pages_total));

        // 3) Multi-turn follow-up under ample UMA headroom (BOTH actkv_lite and
        //    kvmem_actkv): Turn 1 parks evicted pages in L1 UMA with ZERO NVMe
        //    disk writes (`kvmem_offloaded_bytes == 0`), and Turn 2 recalls
        //    Turn 1's parked page zero-copy from L1 -> L0 (`kv_l1_recalled_pages_total >= 1`)
        //    with ZERO evict/recall thrashing!
        {
          require(st1.kvmem_offloaded_bytes == 0U,
                  tag + " unconstrained UMA Turn 1 must park in L1 with 0 NVMe writes, got " +
                      std::to_string(st1.kvmem_offloaded_bytes));

          std::vector<std::int32_t> prompt_t2 = prompt_t1;
          prompt_t2.insert(prompt_t2.end(), async_t1.begin(), async_t1.end());
          for (U32 k = 0U; k < 12U; ++k) {
            prompt_t2.push_back(static_cast<std::int32_t>((17U + k * 7U) % 128U));
          }
          const auto async_t2 = run_engine_greedy(*eng_async, prompt_t2, 24);
          const StatsReport st2 = eng_async->stats();
          require(async_t2.size() == 24U, tag + " Turn 2 token count mismatch");
          require(st2.kvmem_offloaded_bytes == 0U,
                  tag + " unconstrained UMA Turn 2 must keep 0 NVMe writes, got " +
                      std::to_string(st2.kvmem_offloaded_bytes));
          require(st2.kv_l1_recalled_pages_total >= 1U &&
                      st2.kv_l1_recalled_pages_total <= 2U,
                  tag + " Turn 2 expected bounded zero-copy L1->L0 recall (1..2 pages), got " +
                      std::to_string(st2.kv_l1_recalled_pages_total));
          require(st2.kv_evicted_pages_total == 2U,
                  tag + " Turn 2 decode must not re-evict recalled pages (thrash detected), got " +
                      std::to_string(st2.kv_evicted_pages_total));
        }

        eng_async->shutdown();
      }
    }
  }
}

// ============================================================================
// Suite 9: Dynamic YaRN Tier Switching, 0-ULP Parity (<= orig_max),
//          Multi-Turn Escalation Cache Isolation, and Native MTP Inheritance
// ============================================================================
void test_dynamic_yarn_tier_switching_cache_isolation_and_mtp_inheritance(
    const MetalContext &ctx, const std::filesystem::path &metallibs,
    const std::filesystem::path &tmp_root) {
  std::cout << "[9/11] Testing Dynamic YaRN tiering, 0-ULP parity, cache isolation & MTP inheritance...\n";

  // Execution identity isolation: rope_scaling_mode=off preserves baseline digest;
  // dynamic_yarn / static_yarn isolate cleanly from off and from each other.
  {
    const ExecutionIdentityFields base_fields = {
        {"model", "yarn_identity_sha"},
        {"max_context", "1048576"},
    };
    const std::string base_digest = execution_identity_digest(base_fields);

    LoadOptions lo_off{};
    lo_off.rope_scaling_mode = RopeScalingMode::off;
    ExecutionIdentityFields off_f = base_fields;
    append_rope_scaling_execution_identity_fields(lo_off, off_f);
    require(execution_identity_digest(off_f) == base_digest,
            "rope_scaling_mode=off must preserve bit-identical execution_identity");

    LoadOptions lo_dyn{};
    lo_dyn.rope_scaling_mode = RopeScalingMode::dynamic_yarn;
    lo_dyn.rope_yarn_original_max_position_embeddings = 262144U;
    ExecutionIdentityFields dyn_f = base_fields;
    append_rope_scaling_execution_identity_fields(lo_dyn, dyn_f);
    const std::string dyn_digest = execution_identity_digest(dyn_f);
    require(dyn_digest != base_digest,
            "dynamic_yarn must isolate execution_identity from off");

    LoadOptions lo_stat = lo_dyn;
    lo_stat.rope_scaling_mode = RopeScalingMode::static_yarn;
    lo_stat.rope_yarn_factor = 4.0F;
    ExecutionIdentityFields stat_f = base_fields;
    append_rope_scaling_execution_identity_fields(lo_stat, stat_f);
    const std::string stat_digest = execution_identity_digest(stat_f);
    require(stat_digest != base_digest && stat_digest != dyn_digest,
            "static_yarn must isolate execution_identity from off and dynamic_yarn");
  }

  constexpr U32 kOrigMax = 256U;
  constexpr U32 kMaxCtx = 1024U; // 4x native
  auto hybrid = build_hybrid_gdn_full_attn_model(
      ctx, tmp_root / "yarn_hybrid_mtp", kMaxCtx, /*include_mtp=*/true,
      kOrigMax);
  const GpuSamplingOptions greedy{.temperature = 0.0F, .top_k = 1U, .top_p = 1.0F};

  // 9a) Direct QwenForward + MtpForward 0-ULP parity when seq <= orig_max (1.0x inactive).
  const auto prompt192 = make_tokens(192U, 11U, 128U);
  const std::array<U32, 1> dec_tok{37U};
  for (std::string_view kv_dtype : {"bf16", "affine4_g128"}) {
    QwenPrefillOptions off_opts{};
    off_opts.rope_scaling_config.mode = RopeScalingMode::off;

    QwenPrefillOptions dyn_opts{};
    dyn_opts.rope_scaling_config.mode = RopeScalingMode::dynamic_yarn;
    dyn_opts.rope_scaling_config.original_max_position_embeddings = kOrigMax;

    QwenForward fwd_off(ctx, hybrid.weights, hybrid.catalog, hybrid.config,
                        kMaxCtx, metallibs, {}, false, true,
                        std::nullopt, false, false, std::nullopt,
                        LinearNumericPolicy::Legacy,
                        SamplingContract::LegacyRejectionV1,
                        AttentionNumericPolicy::Legacy, false, kv_dtype,
                        nullptr, false, 0, nullptr, nullptr, off_opts);
    QwenForward fwd_dyn(ctx, hybrid.weights, hybrid.catalog, hybrid.config,
                        kMaxCtx, metallibs, {}, false, true,
                        std::nullopt, false, false, std::nullopt,
                        LinearNumericPolicy::Legacy,
                        SamplingContract::LegacyRejectionV1,
                        AttentionNumericPolicy::Legacy, false, kv_dtype,
                        nullptr, false, 0, nullptr, nullptr, dyn_opts);

    const auto sc_1x = fwd_dyn.configure_rope_scaling_for_sequence(192U);
    require(sc_1x.active && !sc_1x.scaling_applied && sc_1x.tier_index == 0U &&
                std::abs(sc_1x.effective_factor - 1.0) < 1e-9 &&
                std::abs(sc_1x.effective_mscale - 1.0) < 1e-9,
            "dynamic_yarn at seq <= orig_max must stay armed at lossless 1.0x");

    const auto r_off = fwd_off.run(prompt192, greedy, /*inspect_tensors=*/true);
    const auto r_dyn = fwd_dyn.run(prompt192, greedy, /*inspect_tensors=*/true);
    require_bit_identical(r_off.logits, r_dyn.logits,
                          "dynamic_yarn <= orig_max prefill 0-ULP (" +
                              std::string(kv_dtype) + ")");

    const auto d_off = fwd_off.run(dec_tok, greedy, /*inspect_tensors=*/true);
    const auto d_dyn = fwd_dyn.run(dec_tok, greedy, /*inspect_tensors=*/true);
    require_bit_identical(d_off.logits, d_dyn.logits,
                          "dynamic_yarn <= orig_max decode 0-ULP (" +
                              std::string(kv_dtype) + ")");

    // MTP 0-ULP parity when inactive + finite active 4.0x YaRN!
    MtpForward mtp_off(ctx, hybrid.weights, hybrid.config, kMaxCtx,
                       fwd_off.embedding_weight(), fwd_off.head_weight(),
                       fwd_off.final_norm_weight(),
                       fwd_off.trunk_hidden_buffer(),
                       fwd_off.normalization_weight_offset(), metallibs,
                       LinearNumericPolicy::Legacy,
                       SamplingContract::LegacyRejectionV1, kv_dtype,
                       &hybrid.catalog, &hybrid.weights);
    MtpForward mtp_dyn(ctx, hybrid.weights, hybrid.config, kMaxCtx,
                       fwd_dyn.embedding_weight(), fwd_dyn.head_weight(),
                       fwd_dyn.final_norm_weight(),
                       fwd_dyn.trunk_hidden_buffer(),
                       fwd_dyn.normalization_weight_offset(), metallibs,
                       LinearNumericPolicy::Legacy,
                       SamplingContract::LegacyRejectionV1, kv_dtype,
                       &hybrid.catalog, &hybrid.weights, nullptr, nullptr, 0U,
                       std::nullopt, dyn_opts.rope_scaling_config, false);
    mtp_dyn.configure_rope_scaling(sc_1x);

    fwd_off.reset();
    fwd_dyn.reset();
    for (U32 off = 0U; off < 192U; off += 64U) {
      const auto chunk = std::span<const U32>(prompt192).subspan(off, 64U);
      (void)fwd_off.run(chunk, greedy);
      (void)mtp_off.prime_prefill_chunk(chunk, off == 0U);
      (void)fwd_dyn.run(chunk, greedy);
      (void)mtp_dyn.prime_prefill_chunk(chunk, off == 0U);
    }
    const std::array<U32, 1> anchor{prompt192.back()};
    const auto p_off = mtp_off.propose(anchor, 192U, 4U, greedy);
    const auto p_dyn = mtp_dyn.propose(anchor, 192U, 4U, greedy);
    require(p_off.selection.tokens == p_dyn.selection.tokens,
            "MTP dynamic_yarn <= orig_max must match off 0-ULP (" +
                std::string(kv_dtype) + ")");

    // Switch dynamically to 4.0x tier with ZERO ICB rebuild and run > 2*orig_max!
    fwd_dyn.reset();
    mtp_dyn.reset();
    const auto sc_4x = fwd_dyn.configure_rope_scaling_for_sequence(640U);
    require(sc_4x.active && std::abs(sc_4x.effective_factor - 4.0) < 1e-9 &&
                sc_4x.effective_mscale > 1.0,
            "dynamic_yarn at 640 > 2*256 must activate 4.0x tier");
    mtp_dyn.configure_rope_scaling(sc_4x);
    const auto prompt640 = make_tokens(640U, 23U, 128U);
    for (U32 off = 0U; off < 640U; off += 64U) {
      const auto chunk = std::span<const U32>(prompt640).subspan(off, 64U);
      const auto step_out = fwd_dyn.run(chunk, greedy, /*inspect_tensors=*/true);
      require_all_finite(last_row_logits(step_out.logits, 128U),
                         "dynamic_yarn 4x prefill (" + std::string(kv_dtype) + ")");
      (void)mtp_dyn.prime_prefill_chunk(chunk, off == 0U);
    }
    const std::array<U32, 1> anchor640{prompt640.back()};
    const auto p_4x = mtp_dyn.propose(anchor640, 640U, 4U, greedy);
    require(p_4x.selection.tokens.size() == 4U,
            "MTP 4x YaRN proposal width mismatch");
  }

  // 9b) Live Engine multi-turn Dynamic YaRN escalation (1.0x -> 1.0x hit ->
  //     2.0x isolated miss -> 2.0x hit -> 4.0x isolated miss) with MTP enabled!
  {
    LoadOptions opts;
    opts.model_dir = hybrid.dir.string();
    opts.max_context = kMaxCtx;
    opts.max_concurrency = 1;
    opts.kv_dtype = "bf16";
    opts.sampling_contract = kDefaultServingSamplingContract;
    opts.speculative.backend = SpeculativeBackend::mtp;
    opts.speculative.draft_tokens = 4;
    opts.rope_scaling_mode = RopeScalingMode::dynamic_yarn;
    opts.rope_yarn_original_max_position_embeddings = kOrigMax;
    opts.path_overrides["prefix_cache_bytes"] = std::to_string(64ULL << 20);
    opts.path_overrides["rolling_prefix_cache"] = "on";
    opts.path_overrides["artifact"] = hybrid.artifact_path.string();
    opts.path_overrides["kernel_directory"] = metallibs.string();

    auto eng = Engine::create(opts);
    const auto base_toks = make_tokens(640U, 59U, 128U);
    auto append_extra = [&](std::vector<std::int32_t> prompt,
                            const std::vector<std::int32_t> &reply,
                            std::size_t target_len) {
      prompt.insert(prompt.end(), reply.begin(), reply.end());
      while (prompt.size() < target_len) {
        prompt.push_back(
            static_cast<std::int32_t>(base_toks[prompt.size() % base_toks.size()]));
      }
      return prompt;
    };

    // Turn 1: 192 <= 256 -> armed (rope_yarn_active=true) at lossless 1.0x
    // (miss, saves 196-tok 1.0x rolling ckpt).
    std::vector<std::int32_t> p1;
    p1.reserve(192U);
    for (std::size_t i = 0; i < 192U; ++i) {
      p1.push_back(static_cast<std::int32_t>(base_toks[i]));
    }
    const auto t1 = run_engine_greedy(*eng, p1, 4);
    const auto s1 = eng->stats();
    require(t1.size() == 4U && s1.rope_scaling_mode == "dynamic_yarn" &&
                std::abs(s1.rope_yarn_factor_effective - 1.0) < 1e-6 &&
                s1.rope_yarn_active && s1.prefix_misses == 1U,
            "Turn 1 (1.0x armed) Dynamic YaRN stats mismatch");

    // Turn 2: p1 + t1 + 28 = 224 <= 256 -> MUST HIT 1.0x rolling prefix cache!
    const auto p2 = append_extra(p1, t1, 224U);
    const auto t2 = run_engine_greedy(*eng, p2, 4);
    const auto s2 = eng->stats();
    require(t2.size() == 4U && s2.prefix_hits >= 1U &&
                std::abs(s2.rope_yarn_factor_effective - 1.0) < 1e-6 &&
                s2.rope_yarn_active,
            "Turn 2 (same 1.0x tier) must hit warm prefix cache");

    // Turn 3: p2 + t2 + 92 = 320 > 256 (<= 512) -> 2.0x active, MUST MISS 1.0x cache!
    const auto p3 = append_extra(p2, t2, 320U);
    const U64 hits_before_t3 = s2.prefix_hits;
    const U64 misses_before_t3 = s2.prefix_misses;
    const auto t3 = run_engine_greedy(*eng, p3, 4);
    const auto s3 = eng->stats();
    require(t3.size() == 4U &&
                std::abs(s3.rope_yarn_factor_effective - 2.0) < 1e-6 &&
                s3.rope_yarn_active &&
                s3.prefix_hits == hits_before_t3 &&
                s3.prefix_misses == misses_before_t3 + 1U,
            "Turn 3 escalation (1.0x -> 2.0x) MUST isolate Post-RoPE prefix cache");

    // Turn 4: p3 + t3 + 28 = 352 <= 512 -> MUST HIT 2.0x rolling prefix cache!
    const auto p4 = append_extra(p3, t3, 352U);
    const auto t4 = run_engine_greedy(*eng, p4, 4);
    const auto s4 = eng->stats();
    require(t4.size() == 4U &&
                std::abs(s4.rope_yarn_factor_effective - 2.0) < 1e-6 &&
                s4.rope_yarn_active &&
                s4.prefix_hits > hits_before_t3,
            "Turn 4 (same 2.0x tier) must hit 2.0x prefix cache");

    // Turn 5: p4 + t4 + 244 = 600 > 512 (<= 1024) -> 4.0x active, MUST MISS 2.0x cache!
    const auto p5 = append_extra(p4, t4, 600U);
    const U64 hits_before_t5 = s4.prefix_hits;
    const U64 misses_before_t5 = s4.prefix_misses;
    const auto t5 = run_engine_greedy(*eng, p5, 4);
    const auto s5 = eng->stats();
    require(t5.size() == 4U &&
                std::abs(s5.rope_yarn_factor_effective - 4.0) < 1e-6 &&
                s5.rope_yarn_active &&
                s5.prefix_hits == hits_before_t5 &&
                s5.prefix_misses == misses_before_t5 + 1U,
            "Turn 5 escalation (2.0x -> 4.0x) MUST isolate Post-RoPE prefix cache");

    eng->shutdown();
  }
}

// ============================================================================
// Suite 10: DFlash2 Extended Context (> max_position_embeddings) & Local
//           Sliding-Window RoPE Position Re-Anchoring
// ============================================================================
void test_dflash2_extended_context_local_rope_reanchoring(
    const MetalContext &ctx, const std::filesystem::path &metallibs,
    const std::filesystem::path &tmp_root) {
  std::cout << "[10/11] Testing DFlash2 > max_position_embeddings local RoPE re-anchoring...\n";

  constexpr U32 kOrigMax = 256U;
  constexpr U32 kMaxCtx = 1024U; // 4x draft max_position_embeddings!
  constexpr U32 kSlidingWindow = 64U;

  auto hybrid = build_hybrid_gdn_full_attn_model(
      ctx, tmp_root / "dflash_ext_target", kMaxCtx, false, kOrigMax);
  auto draft_mdl = build_dflash2_draft(
      ctx, tmp_root / "dflash_ext_draft", U32(hybrid.config.hidden_size),
      U32(hybrid.config.vocab_size), kSlidingWindow, /*max_pos_emb=*/kOrigMax);

  QwenPrefillOptions dyn_opts{};
  dyn_opts.rope_scaling_config.mode = RopeScalingMode::dynamic_yarn;
  dyn_opts.rope_scaling_config.original_max_position_embeddings = kOrigMax;

  const std::array<U32, 2> taps{0U, 1U};
  QwenForward target(ctx, hybrid.weights, hybrid.catalog, hybrid.config, kMaxCtx,
                     metallibs, taps, false, /*speculative=*/true,
                     std::nullopt, false, false, std::nullopt,
                     LinearNumericPolicy::Legacy,
                     SamplingContract::LegacyRejectionV1,
                     AttentionNumericPolicy::Legacy, false, "bf16", nullptr,
                     false, 0, nullptr, nullptr, dyn_opts);

  // Must succeed even though kMaxCtx (1024) > draft.max_position_embeddings (256)!
  DFlashForward dflash(ctx, draft_mdl.weights, draft_mdl.config, kMaxCtx,
                       target.embedding_weight(), target.head_weight(),
                       target.feature_history(), metallibs);
  dflash.set_target_feature_epoch(target.feature_epoch());

  const GpuSamplingOptions greedy{.temperature = 0.0F, .top_k = 1U, .top_p = 1.0F};
  const auto all_toks = make_tokens(640U, 73U, 128U);

  const SamplingCouplingKey df_greedy{.seed = 99U, .temperature = 0.0F};

  // Phase 1: context <= draft max_position_embeddings (192 <= 256) -> rope_anchor_base == 0!
  (void)target.configure_rope_scaling_for_sequence(192U);
  (void)target.run(std::span<const U32>(all_toks).first(192U), greedy);
  const auto p1 = dflash.propose(all_toks[191U], 192U, 4U, df_greedy);
  require(p1.selection.tokens.size() == 4U, "DFlash2 <=256 proposal width mismatch");
  require(dflash.rope_anchor_base() == 0U,
          "DFlash2 <= max_position_embeddings MUST keep rope_anchor_base == 0 (0-ULP)");

  // Phase 2: advance past draft max_position_embeddings (320 > 256) -> local re-anchor!
  (void)target.run(std::span<const U32>(all_toks).subspan(192U, 128U), greedy);
  const auto p2 = dflash.propose(all_toks[319U], 320U, 4U, df_greedy);
  require(p2.selection.tokens.size() == 4U, "DFlash2 >256 proposal width mismatch");
  const U32 anchor_320 = dflash.rope_anchor_base();
  require(anchor_320 > 0U && (anchor_320 % kSlidingWindow) == 0U &&
              320U >= anchor_320 && (320U - anchor_320) <= kOrigMax,
          "DFlash2 > max_position_embeddings must ring-align local rope_anchor_base");
  // Deterministic repeat at same frontier:
  const auto p2_rep = dflash.propose(all_toks[319U], 320U, 4U, df_greedy);
  require(p2.selection.tokens == p2_rep.selection.tokens,
          "DFlash2 re-anchored proposals must be deterministic");

  // Phase 3: advance past another horizon (640 > 512) -> anchor advances cleanly!
  (void)target.run(std::span<const U32>(all_toks).subspan(320U, 320U), greedy);
  const auto p3 = dflash.propose(all_toks[639U], 640U, 4U, df_greedy);
  require(p3.selection.tokens.size() == 4U, "DFlash2 640 proposal width mismatch");
  const U32 anchor_640 = dflash.rope_anchor_base();
  require(anchor_640 > anchor_320 && (anchor_640 % kSlidingWindow) == 0U &&
              640U >= anchor_640 && (640U - anchor_640) <= kOrigMax,
          "DFlash2 re-anchor must advance cleanly across sliding horizons");

  // Phase 4: End-to-end live Engine with SpeculativeBackend::dflash2 at > max_pos_emb!
  LoadOptions opts;
  opts.model_dir = hybrid.dir.string();
  opts.draft_dir = draft_mdl.dir.string();
  opts.max_context = kMaxCtx;
  opts.max_concurrency = 1;
  opts.kv_dtype = "bf16";
  opts.sampling_contract = kDefaultServingSamplingContract;
  opts.speculative.backend = SpeculativeBackend::dflash2;
  opts.speculative.draft_tokens = 4;
  opts.rope_scaling_mode = RopeScalingMode::dynamic_yarn;
  opts.rope_yarn_original_max_position_embeddings = kOrigMax;
  opts.path_overrides["artifact"] = hybrid.artifact_path.string();
  opts.path_overrides["draft_artifact"] = draft_mdl.artifact_path.string();
  opts.path_overrides["kernel_directory"] = metallibs.string();

  auto eng = Engine::create(opts);
  std::vector<std::int32_t> prompt320;
  prompt320.reserve(320U);
  for (U32 i = 0; i < 320U; ++i) {
    prompt320.push_back(static_cast<std::int32_t>(all_toks[i]));
  }
  const auto gen = run_engine_greedy(*eng, prompt320, 8);
  const auto st = eng->stats();
  eng->shutdown();
  require(gen.size() == 8U && st.speculative_backend == "dflash2" &&
              st.rope_yarn_active &&
              std::abs(st.rope_yarn_factor_effective - 2.0) < 1e-6,
          "live Engine DFlash2 > max_position_embeddings execution failed");
}

// ============================================================================
// Suite 11: Decoupled physical_pages << logical_pages + Chunked Prefill
//           Streaming Eviction + Async NVMe Offload & Decoupled MTP Streaming
// ============================================================================
void test_decoupled_kv_pool_streaming_prefill_eviction_and_nvme_recall(
    const MetalContext &ctx, const std::filesystem::path &metallibs,
    const std::filesystem::path &tmp_root) {
  std::cout << "[11/11] Testing decoupled physical_pages << logical_pages & streaming prefill eviction...\n";

  constexpr U32 kOrigMax = 512U;
  constexpr U32 kMaxCtx = 2048U; // 32 logical pages!
  auto hybrid = build_hybrid_gdn_full_attn_model(
      ctx, tmp_root / "decoupled_stream_hybrid", kMaxCtx, /*include_mtp=*/true,
      kOrigMax);

  const auto raw_prompt = make_tokens(1024U, 89U, 128U); // 16 pages = 2x physical pool!
  std::vector<std::int32_t> prompt_1024;
  prompt_1024.reserve(raw_prompt.size());
  for (U32 t : raw_prompt) {
    prompt_1024.push_back(static_cast<std::int32_t>(t));
  }

  for (std::string_view kv_dtype : {"bf16", "affine4_g128"}) {
    for (const bool with_mtp : {false, true}) {
      const std::string tag =
          std::string(kv_dtype) + (with_mtp ? "/mtp" : "/ar");
      LoadOptions opts;
      opts.model_dir = hybrid.dir.string();
      opts.max_context = kMaxCtx;
      opts.max_concurrency = 1;
      opts.kv_dtype = std::string(kv_dtype);
      opts.sampling_contract = kDefaultServingSamplingContract;
      if (with_mtp) {
        opts.speculative.backend = SpeculativeBackend::mtp;
        opts.speculative.draft_tokens = 4;
      }
      opts.kv_accel_mode = KvAccelMode::kvmem_actkv;
      opts.actkv_budget_tokens = 256U;  // 4 pages
      opts.actkv_reserve_tokens = 64U;  // 1 page
      opts.actkv_sink_pages = 1U;
      opts.actkv_adaptive_budget = false;
      opts.kvmem_disk_gb = 0.05;
      opts.kvmem_disk_path =
          (tmp_root / ("decoupled_nvme_" + std::string(kv_dtype) + "_" +
                       (with_mtp ? "mtp" : "ar")))
              .string();
      opts.kvmem_recall_top_pages = 2U;
      opts.rope_scaling_mode = RopeScalingMode::dynamic_yarn;
      opts.rope_yarn_original_max_position_embeddings = kOrigMax;
      // Force physical pool = 8 pages (512 tok) << 32 logical pages (2048 tok)!
      opts.path_overrides["kv_pool_tokens"] = "512";
      opts.path_overrides["prefill_chunk_size"] = "256";
      opts.path_overrides["prefix_cache_bytes"] = "0";
      opts.path_overrides["artifact"] = hybrid.artifact_path.string();
      opts.path_overrides["kernel_directory"] = metallibs.string();

      auto eng = Engine::create(opts);
      const StatsReport st0 = eng->stats();
      require(st0.kv_pool_geometry_reported &&
                  st0.kv_physical_pool_pages == 8U &&
                  st0.kv_logical_max_pages == 32U,
              tag + " expected decoupled pool geometry 8 << 32, got " +
                  std::to_string(st0.kv_physical_pool_pages) + " / " +
                  std::to_string(st0.kv_logical_max_pages));

      auto submit_and_collect = [&](SubmitRequest req) {
        using namespace std::chrono_literals;
        const U64 req_id = eng->submit(std::move(req));
        std::vector<std::int32_t> out_toks;
        const auto deadline = std::chrono::steady_clock::now() + 30s;
        while (std::chrono::steady_clock::now() < deadline) {
          const auto events = eng->poll_events(50ms);
          bool finished = false;
          for (const auto &ev : events) {
            if (ev.request_id != req_id) {
              continue;
            }
            if (ev.kind == EventKind::failed) {
              throw std::runtime_error("Engine request failed: " + ev.error);
            }
            if (!ev.tokens.empty()) {
              out_toks.insert(out_toks.end(), ev.tokens.begin(),
                              ev.tokens.end());
            }
            if (ev.kind == EventKind::finished) {
              finished = true;
            }
          }
          if (finished) {
            return out_toks;
          }
        }
        throw std::runtime_error("Engine request timed out");
      };

      // Stream 1024-token prompt (16 pages = 2x physical pool!) + 16 decode tokens,
      // with a SharedPinned tool-prefix checkpoint at 896 tokens (after ActKV eviction)!
      SubmitRequest req1;
      req1.prompt_tokens = prompt_1024;
      req1.max_new_tokens = 16;
      req1.sampling.temperature = 0.0F;
      req1.sampling.top_k = 1;
      req1.sampling.top_p = 1.0F;
      req1.session_id = "sess_tools_a";
      req1.checkpoint_targets.push_back(PrefixCheckpointTarget{
          .token_offset = 896U,
          .kind = PrefixCheckpointKind::SharedPinned,
          .pin = true,
      });
      const auto gen = submit_and_collect(std::move(req1));
      require(gen.size() == 16U, tag + " expected 16 streamed decode tokens");
      for (int wait_i = 0; wait_i < 100; ++wait_i) {
        if (eng->stats().kvmem_offloaded_bytes > 0U) {
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }

      // Verify a second independent session sharing the 896-token SharedPinned
      // prefix restores >= 896 tokens from NVMe cold session tier despite
      // `has_evicted_history() == true`!
      const U64 restored_before = eng->stats().prefix_restored_tokens;
      SubmitRequest req2;
      req2.prompt_tokens = prompt_1024;
      req2.prompt_tokens.back() = (req2.prompt_tokens.back() + 1) % 64 + 4;
      req2.max_new_tokens = 4;
      req2.sampling.temperature = 0.0F;
      req2.sampling.top_k = 1;
      req2.sampling.top_p = 1.0F;
      req2.session_id = "sess_tools_b";
      const auto gen2 = submit_and_collect(std::move(req2));
      require(gen2.size() == 4U,
              tag + " req2 cross-session SharedPinned continuation failed");
      const U64 restored_delta =
          eng->stats().prefix_restored_tokens - restored_before;
      require(restored_delta >= 896U,
              tag + " SharedPinned checkpoint after ActKV eviction was not "
                    "reused across sessions (restored=" +
                  std::to_string(restored_delta) + ")");

      const StatsReport st1 = eng->stats();
      eng->shutdown();

      require(st1.kv_accel_active &&
                  st1.kv_accel_mode_effective == "kvmem_actkv",
              tag + " kvmem_actkv must stay active during streaming");
      require(st1.rope_yarn_active &&
                  std::abs(st1.rope_yarn_factor_effective - 4.0) < 1e-6,
              tag + " expected 4.0x Dynamic YaRN at 1024 + 16 = 1040 > 2*512");
      require(st1.kv_evicted_pages_total >= 8U,
              tag + " expected streaming prefill eviction >= 8 pages, got " +
                  std::to_string(st1.kv_evicted_pages_total));
      require(st1.kvmem_offloaded_bytes > 0U,
              tag + " streaming evicted pages must offload asynchronously to NVMe");
      require(st1.kvmem_recalled_pages_total >= 1U,
              tag + " Turn 1 PrefillEnd must harvest streaming cold pages & recall for Token 0");
    }
  }

  // Direct QwenForward + MtpForward decoupled sliding-window streaming,
  // per-dim Quest summary/tail-query extraction, and decoupled MTP checkpoint
  // preservation across both bf16 and affine4_g128!
  for (std::string_view kv_dtype : {"bf16", "affine4_g128"}) {
    QwenPrefillOptions opts{};
    opts.kv_accel_config.mode = KvAccelMode::actkv_lite;
    opts.kv_accel_config.actkv_budget_tokens = 256U;
    opts.kv_accel_config.actkv_reserve_tokens = 64U;
    opts.kv_accel_config.actkv_sink_pages = 1U;
    opts.kv_accel_config.actkv_adaptive_budget = false;
    opts.rope_scaling_config.mode = RopeScalingMode::dynamic_yarn;
    opts.rope_scaling_config.original_max_position_embeddings = kOrigMax;
    opts.allow_decoupled_kv_pool = true;

    QwenForward target(ctx, hybrid.weights, hybrid.catalog, hybrid.config,
                       kMaxCtx, metallibs, {}, false, true, std::nullopt,
                       false, false, std::nullopt, LinearNumericPolicy::Legacy,
                       SamplingContract::LegacyRejectionV1,
                       AttentionNumericPolicy::Legacy, false, kv_dtype, nullptr,
                       false, /*kv_pool_pages=*/8U, nullptr, nullptr, opts);
    require(target.is_kv_pool_decoupled() &&
                target.kv_physical_pool_pages() == 8U &&
                target.kv_logical_max_pages() == 32U,
            "direct QwenForward decoupled pool geometry mismatch");

    MtpForward mtp(ctx, hybrid.weights, hybrid.config, kMaxCtx,
                   target.embedding_weight(), target.head_weight(),
                   target.final_norm_weight(), target.trunk_hidden_buffer(),
                   target.normalization_weight_offset(), metallibs,
                   LinearNumericPolicy::Legacy,
                   SamplingContract::LegacyRejectionV1, kv_dtype,
                   &hybrid.catalog, &hybrid.weights, nullptr, nullptr,
                   /*shared_kv_pages=*/8U, std::nullopt,
                   opts.rope_scaling_config, /*allow_decoupled_kv_pool=*/true);
    require(mtp.is_kv_pool_decoupled() && mtp.kv_physical_pool_pages() == 8U &&
                mtp.kv_logical_max_pages() == 32U,
            "direct MtpForward decoupled pool geometry mismatch");

    const auto sc_2x = target.configure_rope_scaling_for_sequence(1024U);
    mtp.configure_rope_scaling(sc_2x);
    ActKvLiteManager actkv(opts.kv_accel_config, 256U, 64U, 64U);
    const GpuSamplingOptions greedy{.temperature = 0.0F, .top_k = 1U, .top_p = 1.0F};

    for (U32 off = 0U; off < 1024U; off += 64U) {
      auto *pool = target.kv_page_pool();
      if (!pool->can_append(64U) || pool->active_pages() >= 6U) {
        const auto scores = target.read_and_reset_kv_page_scores(true);
        actkv.observe_page_scores(scores, *pool);
        (void)actkv.maybe_evict(*pool, KvEvictionBoundary::PrefillChunk, 4U);
      }
      const auto chunk = std::span<const U32>(raw_prompt).subspan(off, 64U);
      (void)target.run(chunk, greedy);
      (void)mtp.prime_prefill_chunk(chunk, off == 0U);
    }
    require(target.logical_rope_tokens() == 1024U &&
                target.active_kv_tokens() <= 512U,
            "direct QwenForward decoupled streaming state mismatch");
    require(mtp.committed_tokens() == 1023U && mtp.has_pending_trunk(),
            "direct MtpForward decoupled streaming frontier mismatch");

    // Verify per-dim Quest key-box & 8-subband batch GPU extraction vs CPU reference.
    U32 pd_hd = 0U, cpu_hd = 0U;
    std::vector<float> pd_scales, cpu_scales;
    std::vector<std::int8_t> pd_min, pd_max, cpu_min, cpu_max;
    const U32 phys0 = target.kv_page_pool()->physical_slot(0U);
    require(target.extract_kv_page_perdim_box(phys0, 64U, pd_hd, pd_scales,
                                              pd_min, pd_max),
            "extract_kv_page_perdim_box failed on " + std::string(kv_dtype));
    require(target.extract_kv_page_perdim_box_cpu(
                phys0, 64U, cpu_hd, cpu_scales, cpu_min, cpu_max),
            "extract_kv_page_perdim_box_cpu failed on " + std::string(kv_dtype));
    require(pd_hd == U32(hybrid.config.head_dim) && pd_hd == cpu_hd &&
                pd_scales.size() == cpu_scales.size() &&
                pd_min.size() == cpu_min.size() &&
                pd_max.size() == cpu_max.size(),
            "per-dim key-box dimensions mismatch");
    for (std::size_t i = 0; i < pd_scales.size(); ++i) {
      require(std::abs(pd_scales[i] - cpu_scales[i]) <=
                  1e-5F * std::max(1.0F, std::abs(cpu_scales[i])),
              "GPU vs CPU perdim_scales mismatch on " + std::string(kv_dtype));
    }
    for (std::size_t i = 0; i < pd_min.size(); ++i) {
      require(pd_min[i] <= pd_max[i], "per-dim key-box kmin > kmax");
      require(std::abs(int(pd_min[i]) - int(cpu_min[i])) <= 1 &&
                  std::abs(int(pd_max[i]) - int(cpu_max[i])) <= 1,
              "GPU vs CPU perdim_kmin/kmax >1 LSB drift on " +
                  std::string(kv_dtype));
    }
    const U32 phys1 = target.kv_page_pool()->physical_slot(1U);
    const std::array<U32, 2> b_slots{phys0, phys1};
    const std::array<U32, 2> b_vtoks{64U, 37U};
    const auto b_out =
        target.extract_kv_pages_offload_summaries_gpu(b_slots, b_vtoks);
    require(b_out.has_perdim && b_out.has_subband && b_out.num_pages == 2U,
            "batched GPU offload summary extraction failed on " +
                std::string(kv_dtype));
    U32 cpu1_hd = 0U;
    std::vector<float> cpu1_scales;
    std::vector<std::int8_t> cpu1_min, cpu1_max;
    require(target.extract_kv_page_perdim_box_cpu(
                phys1, 37U, cpu1_hd, cpu1_scales, cpu1_min, cpu1_max),
            "CPU partial-page perdim failed");
    const std::size_t hpp = cpu1_scales.size();
    const std::size_t dpp = cpu1_min.size();
    for (std::size_t i = 0; i < hpp; ++i) {
      require(std::abs(b_out.perdim_scales[hpp + i] - cpu1_scales[i]) <=
                  1e-5F * std::max(1.0F, std::abs(cpu1_scales[i])),
              "batched partial-page GPU vs CPU scale mismatch");
    }
    for (std::size_t i = 0; i < dpp; ++i) {
      require(std::abs(int(b_out.perdim_kmin_i8[dpp + i]) - int(cpu1_min[i])) <=
                      1 &&
                  std::abs(int(b_out.perdim_kmax_i8[dpp + i]) -
                           int(cpu1_max[i])) <= 1,
              "batched partial-page GPU vs CPU kmin/kmax >1 LSB drift");
    }
    const auto cpu1_sb = target.extract_kv_page_summaries(phys1, 37U, false);
    require(cpu1_sb.size() == hpp, "CPU partial-page subband count mismatch");
    for (std::size_t h = 0; h < hpp; ++h) {
      for (std::size_t sb = 0; sb < 8U; ++sb) {
        const auto fp16_close = [](std::uint16_t a, std::uint16_t b) {
          if ((a & 0x7FFFU) == 0U && (b & 0x7FFFU) == 0U) {
            return true;
          }
          return std::abs(int(a) - int(b)) <= 1;
        };
        require(fp16_close(b_out.subband_summaries[hpp + h].subband_min_f16[sb],
                           cpu1_sb[h].subband_min_f16[sb]) &&
                    fp16_close(
                        b_out.subband_summaries[hpp + h].subband_max_f16[sb],
                        cpu1_sb[h].subband_max_f16[sb]),
                "batched GPU vs CPU 8-subband fp16 summary >1 ULP mismatch on " +
                    std::string(kv_dtype));
      }
    }

    TailQueryVectors tq;
    require(target.read_last_tail_query_vectors(
                tq.layer_count, tq.query_heads, tq.kv_heads, tq.head_dim,
                tq.window_tokens, tq.q_f32),
            "read_last_tail_query_vectors failed on " + std::string(kv_dtype));
    require(tq.layer_count == U32(hybrid.config.full_attention_layers()) &&
                tq.query_heads == U32(hybrid.config.num_attention_heads) &&
                tq.kv_heads == U32(hybrid.config.num_key_value_heads) &&
                tq.head_dim == U32(hybrid.config.head_dim) &&
                tq.window_tokens == 32U &&
                tq.q_f32.size() == U64(tq.layer_count) * tq.window_tokens *
                                       tq.query_heads * tq.head_dim,
            "tail query vectors geometry mismatch");

    // Verify decoupled MTP hot prefix checkpoint + restore keeps MTP active
    // on multi-turn warm prefix hits (no AR fallback at 512K/1M!), and cleanly
    // reclaims stale COW leases under razor-tight 8-page pool pressure.
    auto mtp_ckpt = mtp.checkpoint_prefix();
    require(mtp_ckpt.has_value() && mtp_ckpt->tokens == 1023U &&
                mtp_ckpt->active_kv_tokens > 0U &&
                mtp_ckpt->active_kv_tokens <= 512U,
            "decoupled MtpForward checkpoint_prefix must preserve active_kv_tokens");
    mtp.reset();
    mtp.restore_prefix(*mtp_ckpt, 1023U);
    require(mtp.committed_tokens() == 1023U && mtp.has_pending_trunk(),
            "decoupled MtpForward restore_prefix frontier mismatch");

    bool reclaimed_mtp_ckpt = false;
    mtp.set_kv_reclaimer([&]() {
      if (!mtp_ckpt.has_value()) {
        return false;
      }
      mtp_ckpt.reset();
      reclaimed_mtp_ckpt = true;
      return true;
    });
    const std::array<U32, 1> anchor{raw_prompt.back()};
    const auto prop = mtp.propose(anchor, 1024U, 4U, greedy);
    require(prop.selection.tokens.size() == 4U && reclaimed_mtp_ckpt,
            "direct MtpForward decoupled streaming proposal + reclaimer failed");
  }
}

void test_stage2_uma_arbiter_pressure_l1_to_l2_and_head_dim64_gpu_summaries(
    const MetalContext &ctx, const std::filesystem::path &metallibs,
    const std::filesystem::path &tmp_root) {
  std::cout << "[11/11] Testing Stage 2 Affine4 head_dim=64 GPU summaries & synthetic UmaMemoryArbiter L1->L2 pressure...\n";

  // 1) Affine4Group128 head_dim=64 GPU perdim_box + 8-subband parity vs CPU.
  {
    auto hd64_model = build_pure_full_attn_model(
        ctx, tmp_root / "pure_hd64_aff4", 512U, /*head_dim=*/64U);
    QwenPrefillOptions pf{};
    pf.kv_accel_config.mode = KvAccelMode::actkv_lite;
    pf.kv_accel_config.actkv_budget_tokens = 256U;
    pf.kv_accel_config.actkv_reserve_tokens = 64U;
    pf.kv_accel_config.actkv_sink_pages = 1U;
    QwenForward fwd(ctx, hd64_model.weights, hd64_model.catalog,
                    hd64_model.config, 512U, metallibs, {}, false, true,
                    std::nullopt, false, false, std::nullopt,
                    LinearNumericPolicy::Legacy,
                    SamplingContract::LegacyRejectionV1,
                    AttentionNumericPolicy::Legacy, false, "affine4_g128",
                    nullptr, false, 0U, nullptr, nullptr, pf);
    const auto p = make_tokens(100U, 73U, 128U);
    const GpuSamplingOptions greedy{
        .temperature = 0.0F, .top_k = 1U, .top_p = 1.0F};
    (void)fwd.run(p, greedy);
    const std::array<U32, 2> slots{fwd.kv_page_pool()->physical_slot(0U),
                                   fwd.kv_page_pool()->physical_slot(1U)};
    const std::array<U32, 2> vtoks{64U, 36U};
    const auto gpu_out = fwd.extract_kv_pages_offload_summaries_gpu(slots, vtoks);
    require(gpu_out.has_perdim && gpu_out.has_subband &&
                gpu_out.head_dim == 64U && gpu_out.num_pages == 2U,
            "head_dim=64 Affine4 GPU summary extraction did not run on GPU");
    U32 cpu_hd = 0U;
    std::vector<float> cpu_sc;
    std::vector<std::int8_t> cpu_mn, cpu_mx;
    require(fwd.extract_kv_page_perdim_box_cpu(slots[1], 36U, cpu_hd, cpu_sc,
                                               cpu_mn, cpu_mx) &&
                cpu_hd == 64U,
            "head_dim=64 CPU reference extraction failed");
    const std::size_t hpp = cpu_sc.size();
    const std::size_t dpp = cpu_mn.size();
    for (std::size_t i = 0; i < hpp; ++i) {
      require(std::abs(gpu_out.perdim_scales[hpp + i] - cpu_sc[i]) <=
                  1e-5F * std::max(1.0F, std::abs(cpu_sc[i])),
              "head_dim=64 Affine4 GPU vs CPU perdim scale mismatch");
    }
    for (std::size_t i = 0; i < dpp; ++i) {
      require(std::abs(int(gpu_out.perdim_kmin_i8[dpp + i]) - int(cpu_mn[i])) <=
                      1 &&
                  std::abs(int(gpu_out.perdim_kmax_i8[dpp + i]) -
                           int(cpu_mx[i])) <= 1,
              "head_dim=64 Affine4 GPU vs CPU perdim kmin/kmax >1 LSB drift");
    }
  }

  // 2) Synthetic tight UmaMemoryArbiter budget (>85% high-watermark) drives
  //    async L1 -> L2 NVMe cold spill + L2 -> L0 Quest recall, AND cross-model
  //    `reserve_pinned` reclaims warm prefix/L1 residency cleanly.
  {
    constexpr U32 kMaxCtx = 1024U;
    auto hybrid = build_hybrid_gdn_full_attn_model(
        ctx, tmp_root / "stage2_uma_pressure_hybrid", kMaxCtx, false);

    // Construct a shared 192 MiB UmaMemoryArbiter so Engine::create fits its
    // 64 MiB runtime reserve cleanly, then pin a sibling plugin reservation up
    // to (high_watermark - 1 KiB) so Turn 1's L1 warm pages cross >85% HWM!
    auto shared_arb =
        std::make_shared<UmaMemoryArbiter>(192ULL << 20, 0.85, 0.75);

    LoadOptions opts;
    opts.model_dir = hybrid.dir.string();
    opts.max_context = kMaxCtx;
    opts.max_concurrency = 1;
    opts.kv_dtype = "affine4_g128";
    opts.sampling_contract = kDefaultServingSamplingContract;
    opts.uma_arbiter = shared_arb;
    opts.path_overrides["prefix_cache_bytes"] = std::to_string(4ULL << 20);
    opts.path_overrides["rolling_prefix_cache"] = "on";
    opts.kv_accel_mode = KvAccelMode::kvmem_actkv;
    opts.actkv_budget_tokens = 256U;
    opts.actkv_reserve_tokens = 64U;
    opts.actkv_sink_pages = 1U;
    opts.actkv_adaptive_budget = false;
    opts.kvmem_disk_gb = 0.05;
    opts.kvmem_disk_path = (tmp_root / "stage2_tight_nvme").string();
    opts.kvmem_recall_top_pages = 2U;
    opts.path_overrides["artifact"] = hybrid.artifact_path.string();
    opts.path_overrides["kernel_directory"] = metallibs.string();

    auto eng = Engine::create(opts);
    const auto init_snap = shared_arb->snapshot();
    require(init_snap.pinned_bytes > 0ULL,
            "UmaMemoryArbiter failed to report engine pinned_bytes");
    const U64 sibling_pin_bytes =
        (init_snap.high_watermark_bytes > init_snap.pinned_bytes + 512ULL)
            ? (init_snap.high_watermark_bytes - init_snap.pinned_bytes - 512ULL)
            : 0ULL;
    auto sibling_pin = shared_arb->reserve_pinned(sibling_pin_bytes);
    require(bool(sibling_pin), "sibling plugin pinned reservation failed");

    const auto raw_p = make_tokens(384U, 91U, 128U);
    std::vector<std::int32_t> prompt_t1(raw_p.begin(), raw_p.end());
    const auto out_t1 = run_engine_greedy(*eng, prompt_t1, 16);
    require(out_t1.size() == 16U, "tight UmaMemoryArbiter T1 decode failed");

    for (int w = 0; w < 100; ++w) {
      if (eng->stats().kvmem_offloaded_bytes > 0U) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const StatsReport st1 = eng->stats();
    require(st1.kvmem_offloaded_bytes > 0U,
            "tight UmaMemoryArbiter (>85% high-watermark) failed to offload L1 pages to L2 NVMe");
    require(st1.kvmem_written_bytes_total >= st1.kvmem_offloaded_bytes,
            "L2 offload must advance the successful NVMe write counter");

    std::vector<std::int32_t> prompt_t2 = prompt_t1;
    prompt_t2.insert(prompt_t2.end(), out_t1.begin(), out_t1.end());
    for (U32 k = 0U; k < 16U; ++k) {
      prompt_t2.push_back(static_cast<std::int32_t>((3U + k * 5U) % 128U));
    }
    const auto out_t2 = run_engine_greedy(*eng, prompt_t2, 12);
    require(out_t2.size() == 12U, "tight UmaMemoryArbiter T2 decode failed");
    const StatsReport st2 = eng->stats();
    require(st2.kvmem_recalled_pages_total + st2.kv_l1_recalled_pages_total >= 1U,
            "tight UmaMemoryArbiter T2 failed to recall evicted page");

    // Cross-client reserve_pinned triggers warm cache reclamation on `eng`.
    const auto snap_before = shared_arb->snapshot();
    if (snap_before.warm_reclaimable_bytes > 0ULL) {
      const U64 ask =
          (snap_before.effective_budget_bytes > snap_before.pinned_bytes + 4096ULL)
              ? (snap_before.effective_budget_bytes - snap_before.pinned_bytes -
                 4096ULL)
              : 0ULL;
      if (ask > 0ULL) {
        auto pin_res = shared_arb->reserve_pinned(ask);
        require(bool(pin_res) && shared_arb->total_reclaimed_bytes() > 0ULL,
                "UmaMemoryArbiter::reserve_pinned failed to reclaim warm bytes from live Engine");
        pin_res.release();
      }
    }
    sibling_pin.release();
    eng->shutdown();
  }

  // 3) ActKV-Lite + prefix_cache_nvme_spill boundary & 4-slot constrained pool:
  //    must write 0 B of L1 KV page blocks (`kvmem_offloaded_bytes == 0`) while
  //    delivering 4/4 concurrent pinned-prefix requests across 2 waves without
  //    `KV physical page pool exhausted`.
  {
    constexpr U32 kMaxCtx = 1024U;
    auto hybrid = build_hybrid_gdn_full_attn_model(
        ctx, tmp_root / "actkv_lite_concur_4slot", kMaxCtx, false);

    LoadOptions opts;
    opts.model_dir = hybrid.dir.string();
    opts.max_context = kMaxCtx;
    opts.max_concurrency = 4;
    opts.kv_dtype = "affine4_g128";
    opts.sampling_contract = kDefaultServingSamplingContract;
    opts.path_overrides["prefix_cache_bytes"] = std::to_string(4ULL << 20);
    opts.path_overrides["rolling_prefix_cache"] = "on";
    opts.path_overrides["shared_kv_pool_tokens"] = "1024";
    opts.prefix_cache_nvme_spill = true;
    opts.kv_accel_mode = KvAccelMode::actkv_lite;
    opts.actkv_budget_tokens = 192U;
    opts.actkv_reserve_tokens = 64U;
    opts.actkv_sink_pages = 1U;
    opts.actkv_adaptive_budget = false;
    opts.kvmem_disk_gb = 0.05;
    opts.kvmem_disk_path = (tmp_root / "actkv_lite_spill_only").string();
    opts.path_overrides["artifact"] = hybrid.artifact_path.string();
    opts.path_overrides["kernel_directory"] = metallibs.string();

    auto eng = Engine::create(opts);
    for (U32 wave = 0U; wave < 2U; ++wave) {
      using namespace std::chrono_literals;
      std::array<U64, 4> ids{};
      std::array<std::vector<std::int32_t>, 4> outs;
      std::array<bool, 4> finished{{false, false, false, false}};
      for (U32 lane = 0U; lane < 4U; ++lane) {
        const auto raw = make_tokens(512U, 31U + wave * 17U + lane * 7U, 128U);
        SubmitRequest req;
        req.prompt_tokens.assign(raw.begin(), raw.end());
        req.max_new_tokens = 6;
        req.sampling.temperature = 0.0F;
        req.sampling.top_k = 1;
        req.sampling.top_p = 1.0F;
        req.pin_prefix = true;
        req.checkpoint_targets.push_back(PrefixCheckpointTarget{
            .token_offset = 448U,
            .kind = PrefixCheckpointKind::SharedPinned,
            .pin = true,
        });
        ids[lane] = eng->submit(std::move(req));
      }
      U32 done_cnt = 0U;
      const auto deadline = std::chrono::steady_clock::now() + 30s;
      while (done_cnt < 4U && std::chrono::steady_clock::now() < deadline) {
        for (const auto &ev : eng->poll_events(50ms)) {
          for (U32 lane = 0U; lane < 4U; ++lane) {
            if (ev.request_id != ids[lane] || finished[lane])
              continue;
            if (ev.kind == EventKind::failed || ev.kind == EventKind::aborted) {
              throw std::runtime_error(
                  "4-slot constrained ActKV-Lite wave=" + std::to_string(wave) +
                  " lane=" + std::to_string(lane) + " failed: " + ev.error);
            }
            if (!ev.tokens.empty()) {
              outs[lane].insert(outs[lane].end(), ev.tokens.begin(),
                                ev.tokens.end());
            }
            if (ev.kind == EventKind::finished) {
              finished[lane] = true;
              ++done_cnt;
            }
          }
        }
      }
      require(done_cnt == 4U,
              "4-slot constrained ActKV-Lite wave timed out");
      for (U32 lane = 0U; lane < 4U; ++lane) {
        require(outs[lane].size() == 6U,
                "4-slot constrained ActKV-Lite output token count mismatch");
      }
    }
    const StatsReport st = eng->stats();
    require(st.kvmem_offloaded_bytes == 0U,
            "actkv_lite must never write L1 KV page blocks to NVMe");
    eng->shutdown();
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc >= 3,
            "usage: omlx_m5_kv_accel_runtime_tests <metallib_dir> <mseries_backendd>");
    const std::filesystem::path metallibs = argv[1];
    const std::filesystem::path backendd_bin = argv[2];

    const TempDirGuard tmp_guard{
        std::filesystem::temp_directory_path() /
        ("omlx_m5_kv_accel_rt_" + std::to_string(::getpid()))};
    std::filesystem::create_directories(tmp_guard.path);

    MetalContext ctx = MetalContext::create();
    test_thinking_budget_frontier();
    test_off_mode_zero_regression_and_adapter_binding(ctx, metallibs,
                                                      tmp_guard.path);
    test_p1_actkv_lite_hybrid_and_pure_full_attn_gpu(ctx, metallibs,
                                                     tmp_guard.path);
    test_mla_latent_paged_runtime_and_explicit_fallback(ctx, metallibs,
                                                        tmp_guard.path);
    test_speculative_isolation_dflash2_and_mtp(ctx, metallibs, tmp_guard.path);
    test_p2_kvmem_session_cold_offload_and_crc_degradation(ctx, metallibs,
                                                           tmp_guard.path);
    test_p2_kvmem_actkv_page_offload_and_semantic_recall(ctx, metallibs,
                                                         tmp_guard.path);
    test_mseries_backendd_uds_spi_contract_and_passthrough(backendd_bin,
                                                           tmp_guard.path);
    test_engine_solo_async_ar_eviction_and_no_thrash(ctx, metallibs,
                                                     tmp_guard.path);
    test_dynamic_yarn_tier_switching_cache_isolation_and_mtp_inheritance(
        ctx, metallibs, tmp_guard.path);
    test_dflash2_extended_context_local_rope_reanchoring(ctx, metallibs,
                                                         tmp_guard.path);
    test_decoupled_kv_pool_streaming_prefill_eviction_and_nvme_recall(
        ctx, metallibs, tmp_guard.path);
    test_stage2_uma_arbiter_pressure_l1_to_l2_and_head_dim64_gpu_summaries(
        ctx, metallibs, tmp_guard.path);

    std::cout << "ALL KV ACCEL RUNTIME TESTS PASSED\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << "ERROR: " << ex.what() << "\n";
    return 1;
  }
}
