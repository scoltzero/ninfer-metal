#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "omlx_m5/deepseek_v41_forward.h"

namespace {

using json = nlohmann::json;
using namespace omlx::m5::dsv41;

class BinReader final {
public:
  explicit BinReader(const std::filesystem::path &path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
      throw std::runtime_error("failed to open input bin: " + path.string());
    }
    const auto sz = static_cast<std::size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    buf_.resize(sz);
    if (sz > 0U) {
      ifs.read(reinterpret_cast<char *>(buf_.data()),
               static_cast<std::streamsize>(sz));
    }
  }

  template <typename T>
  [[nodiscard]] std::vector<T> read_vec(const json &spec) const {
    if (spec.is_null()) {
      return {};
    }
    const auto offset = spec.at("offset").get<std::size_t>();
    const auto count = spec.at("count").get<std::size_t>();
    if (offset + count * sizeof(T) > buf_.size()) {
      throw std::out_of_range("input bin read out of range");
    }
    std::vector<T> out(count);
    if (count > 0U) {
      std::memcpy(out.data(), buf_.data() + offset, count * sizeof(T));
    }
    return out;
  }

private:
  std::vector<std::uint8_t> buf_;
};

class BinWriter final {
public:
  template <typename T>
  json write_vec(const std::vector<T> &v) {
    const std::size_t off = buf_.size();
    const std::size_t bytes = v.size() * sizeof(T);
    if (bytes > 0U) {
      const auto *raw = reinterpret_cast<const std::uint8_t *>(v.data());
      buf_.insert(buf_.end(), raw, raw + bytes);
    }
    return json{{"offset", off}, {"count", v.size()}};
  }

  void save(const std::filesystem::path &path) const {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      throw std::runtime_error("failed to open output bin: " + path.string());
    }
    if (!buf_.empty()) {
      ofs.write(reinterpret_cast<const char *>(buf_.data()),
                static_cast<std::streamsize>(buf_.size()));
    }
  }

private:
  std::vector<std::uint8_t> buf_;
};

LinearWeight parse_linear(const json &j, const BinReader &br) {
  LinearWeight lw;
  lw.out_features = j.at("out").get<std::int32_t>();
  lw.in_features = j.at("in").get<std::int32_t>();
  lw.weight = br.read_vec<float>(j.at("w"));
  return lw;
}

LayerWeights parse_layer(const json &j, const BinReader &br) {
  LayerWeights lw;
  lw.attn_norm = br.read_vec<float>(j.at("attn_norm"));
  lw.ffn_norm = br.read_vec<float>(j.at("ffn_norm"));
  lw.hc_attn_fn = br.read_vec<float>(j.at("hc_attn_fn"));
  lw.hc_attn_base = br.read_vec<float>(j.at("hc_attn_base"));
  lw.hc_attn_scale = br.read_vec<float>(j.at("hc_attn_scale"));
  lw.hc_ffn_fn = br.read_vec<float>(j.at("hc_ffn_fn"));
  lw.hc_ffn_base = br.read_vec<float>(j.at("hc_ffn_base"));
  lw.hc_ffn_scale = br.read_vec<float>(j.at("hc_ffn_scale"));
  lw.wq_a = parse_linear(j.at("wq_a"), br);
  lw.q_norm = br.read_vec<float>(j.at("q_norm"));
  lw.wq_b = parse_linear(j.at("wq_b"), br);
  lw.wkv = parse_linear(j.at("wkv"), br);
  lw.kv_norm = br.read_vec<float>(j.at("kv_norm"));
  lw.wo_a = parse_linear(j.at("wo_a"), br);
  lw.wo_b = parse_linear(j.at("wo_b"), br);
  lw.attn_sink = br.read_vec<float>(j.at("attn_sink"));

  if (j.contains("compressor") && !j.at("compressor").is_null()) {
    const auto &jc = j.at("compressor");
    CompressorWeights cp;
    cp.norm = br.read_vec<float>(jc.at("norm"));
    cp.wkv = parse_linear(jc.at("wkv"), br);
    if (jc.contains("wgate") && !jc.at("wgate").is_null()) {
      cp.wgate = parse_linear(jc.at("wgate"), br);
    }
    lw.compressor = std::move(cp);
  }
  if (j.contains("indexer") && !j.at("indexer").is_null()) {
    const auto &ji = j.at("indexer");
    IndexerWeights ix;
    ix.wq_b = parse_linear(ji.at("wq_b"), br);
    ix.weights_proj = parse_linear(ji.at("weights_proj"), br);
    if (ji.contains("wk") && !ji.at("wk").is_null()) {
      ix.wk = parse_linear(ji.at("wk"), br);
      ix.k_norm = br.read_vec<float>(ji.at("k_norm"));
    }
    lw.indexer = std::move(ix);
  }
  if (j.contains("engram") && !j.at("engram").is_null()) {
    const auto &je = j.at("engram");
    EngramWeights ew;
    ew.num_embeddings = je.at("num_embeddings").get<std::int64_t>();
    ew.embed_f32 = br.read_vec<float>(je.at("embed_f32"));
    ew.wkv = parse_linear(je.at("wkv"), br);
    ew.q_weight = br.read_vec<float>(je.at("q_weight"));
    ew.k_weight = br.read_vec<float>(je.at("k_weight"));
    lw.engram = std::move(ew);
  }

  const auto &jg = j.at("gate");
  lw.gate.weight = parse_linear(jg.at("weight"), br);
  lw.gate.bias = br.read_vec<float>(jg.at("bias"));
  if (jg.contains("bias_vl") && !jg.at("bias_vl").is_null()) {
    lw.gate.bias_vl = br.read_vec<float>(jg.at("bias_vl"));
  }
  for (const auto &je : j.at("experts")) {
    ExpertWeights ew;
    ew.w1 = parse_linear(je.at("w1"), br);
    ew.w2 = parse_linear(je.at("w2"), br);
    ew.w3 = parse_linear(je.at("w3"), br);
    lw.experts.push_back(std::move(ew));
  }
  const auto &js = j.at("shared_experts");
  lw.shared_experts.w1 = parse_linear(js.at("w1"), br);
  lw.shared_experts.w2 = parse_linear(js.at("w2"), br);
  lw.shared_experts.w3 = parse_linear(js.at("w3"), br);
  return lw;
}

DeepSeekV41Config parse_config(const json &jc) {
  DeepSeekV41Config c;
  c.vocab_size = jc.at("vocab_size").get<std::int32_t>();
  c.hidden_size = jc.at("hidden_size").get<std::int32_t>();
  c.moe_intermediate_size = jc.at("moe_intermediate_size").get<std::int32_t>();
  c.num_hidden_layers = jc.at("num_hidden_layers").get<std::int32_t>();
  c.num_attention_heads = jc.at("num_attention_heads").get<std::int32_t>();
  c.num_key_value_heads = jc.at("num_key_value_heads").get<std::int32_t>();
  c.head_dim = jc.at("head_dim").get<std::int32_t>();
  c.qk_rope_head_dim = jc.at("qk_rope_head_dim").get<std::int32_t>();
  c.q_lora_rank = jc.at("q_lora_rank").get<std::int32_t>();
  c.o_lora_rank = jc.at("o_lora_rank").get<std::int32_t>();
  c.o_groups = jc.at("o_groups").get<std::int32_t>();
  c.rms_norm_eps = jc.at("rms_norm_eps").get<double>();
  c.swiglu_limit = jc.at("swiglu_limit").get<double>();
  c.sliding_window = jc.at("sliding_window").get<std::int32_t>();
  c.n_routed_experts = jc.at("n_routed_experts").get<std::int32_t>();
  c.num_experts_per_tok = jc.at("num_experts_per_tok").get<std::int32_t>();
  c.scoring_func = jc.at("scoring_func").get<std::string>();
  c.gate_temp = jc.at("gate_temp").get<double>();
  c.norm_topk_prob = jc.at("norm_topk_prob").get<bool>();
  c.routed_scaling_factor = jc.at("routed_scaling_factor").get<double>();
  c.compress_ratios = jc.at("compress_ratios").get<std::vector<std::int32_t>>();
  c.kv_source_layer_ids =
      jc.at("kv_source_layer_ids").get<std::vector<std::int32_t>>();
  c.index_source_layer_ids =
      jc.at("index_source_layer_ids").get<std::vector<std::int32_t>>();
  c.rope_theta = jc.at("rope_theta").get<double>();
  c.compress_rope_theta = jc.at("compress_rope_theta").get<double>();
  c.rope_original_max_position_embeddings =
      jc.at("rope_original_max_position_embeddings").get<std::int32_t>();
  c.rope_scaling_factor = jc.at("rope_scaling_factor").get<double>();
  c.rope_yarn_beta_fast = jc.at("rope_yarn_beta_fast").get<double>();
  c.rope_yarn_beta_slow = jc.at("rope_yarn_beta_slow").get<double>();
  c.index_n_heads = jc.at("index_n_heads").get<std::int32_t>();
  c.index_head_dim = jc.at("index_head_dim").get<std::int32_t>();
  c.index_topk = jc.at("index_topk").get<std::int32_t>();
  c.candidate_source_layer_id =
      jc.at("candidate_source_layer_id").get<std::int32_t>();
  c.candidate_topk_blocks = jc.at("candidate_topk_blocks").get<std::int32_t>();
  c.candidate_block_size = jc.at("candidate_block_size").get<std::int32_t>();
  c.hc_mult = jc.at("hc_mult").get<std::int32_t>();
  c.hc_sinkhorn_iters = jc.at("hc_sinkhorn_iters").get<std::int32_t>();
  c.hc_eps = jc.at("hc_eps").get<double>();
  c.engram_layer_ids =
      jc.at("engram_layer_ids").get<std::vector<std::int32_t>>();
  c.engram_num_embeddings =
      jc.at("engram_num_embeddings").get<std::vector<std::int64_t>>();
  c.engram_max_ngram_size = jc.at("engram_max_ngram_size").get<std::int32_t>();
  c.engram_vocab_size = jc.at("engram_vocab_size").get<std::int64_t>();
  c.engram_n_heads = jc.at("engram_n_heads").get<std::int32_t>();
  c.engram_head_dim = jc.at("engram_head_dim").get<std::int32_t>();
  c.engram_pad_token_id = jc.at("engram_pad_token_id").get<std::int32_t>();
  c.engram_compressed_vocab_size =
      jc.at("engram_compressed_vocab_size").get<std::int32_t>();
  c.num_nextn_predict_layers =
      jc.at("num_nextn_predict_layers").get<std::int32_t>();
  c.dspark_block_size = jc.at("dspark_block_size").get<std::int32_t>();
  c.dspark_noise_token_id = jc.at("dspark_noise_token_id").get<std::int32_t>();
  c.dspark_target_layer_ids =
      jc.at("dspark_target_layer_ids").get<std::vector<std::int32_t>>();
  c.dspark_markov_rank = jc.at("dspark_markov_rank").get<std::int32_t>();
  c.dspark_n_routed_experts =
      jc.at("dspark_n_routed_experts").get<std::int32_t>();
  c.dspark_num_experts_per_tok =
      jc.at("dspark_num_experts_per_tok").get<std::int32_t>();
  c.vision_enabled = jc.at("vision_enabled").get<bool>();
  c.vision_num_layers = jc.at("vision_num_layers").get<std::int32_t>();
  c.vision_hidden_size = jc.at("vision_hidden_size").get<std::int32_t>();
  c.vision_num_heads = jc.at("vision_num_heads").get<std::int32_t>();
  c.vision_intermediate_size =
      jc.at("vision_intermediate_size").get<std::int32_t>();
  c.vision_patch_size = jc.at("vision_patch_size").get<std::int32_t>();
  c.vision_rope_theta = jc.at("vision_rope_theta").get<double>();
  c.vision_downsample_ratio =
      jc.at("vision_downsample_ratio").get<std::int32_t>();
  c.image_token_id = jc.at("image_token_id").get<std::int32_t>();
  c.max_batch_size = jc.at("max_batch_size").get<std::int32_t>();
  c.max_seq_len = jc.at("max_seq_len").get<std::int32_t>();
  return c;
}

DebugOverrides parse_overrides(const json &jo) {
  DebugOverrides ov;
  if (jo.is_null())
    return ov;
  ov.disable_rope_inverse = jo.value("disable_rope_inverse", false);
  ov.disable_attn_sink = jo.value("disable_attn_sink", false);
  ov.disable_shared_kv_owner = jo.value("disable_shared_kv_owner", false);
  ov.disable_swiglu_limit = jo.value("disable_swiglu_limit", false);
  ov.disable_engram_signed_sqrt = jo.value("disable_engram_signed_sqrt", false);
  return ov;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 5) {
    std::cerr << "usage: dsv41_stage2_oracle_runner <in.json> <in.bin> "
                 "<out.json> <out.bin>\n";
    return 2;
  }
  json req;
  {
    std::ifstream ifs(argv[1]);
    ifs >> req;
  }
  const BinReader br{std::filesystem::path(argv[2])};

  const auto cfg = parse_config(req.at("cfg"));
  DeepSeekV41Weights w;
  const auto &jw = req.at("weights");
  w.embed = parse_linear(jw.at("embed"), br);
  w.norm = br.read_vec<float>(jw.at("norm"));
  w.head = parse_linear(jw.at("head"), br);
  for (const auto &jl : jw.at("layers")) {
    w.layers.push_back(parse_layer(jl, br));
  }
  for (const auto &jm : jw.at("mtp")) {
    DSparkMtpWeights mw;
    mw.block = parse_layer(jm.at("block"), br);
    if (jm.contains("main_proj") && !jm.at("main_proj").is_null()) {
      mw.main_proj = parse_linear(jm.at("main_proj"), br);
      mw.main_norm = br.read_vec<float>(jm.at("main_norm"));
    }
    if (jm.contains("norm") && !jm.at("norm").is_null()) {
      mw.norm = br.read_vec<float>(jm.at("norm"));
      mw.markov_embed = parse_linear(jm.at("markov_embed"), br);
      mw.markov_head = parse_linear(jm.at("markov_head"), br);
      mw.confidence_proj = parse_linear(jm.at("confidence_proj"), br);
    }
    w.mtp.push_back(std::move(mw));
  }
  if (jw.contains("vision") && !jw.at("vision").is_null()) {
    const auto &jv = jw.at("vision");
    VisionWeights vw;
    vw.patch_proj = parse_linear(jv.at("patch_proj"), br);
    vw.patch_bias = br.read_vec<float>(jv.at("patch_bias"));
    for (const auto &jb : jv.at("blocks")) {
      VisionBlockWeights vb;
      vb.norm1 = br.read_vec<float>(jb.at("norm1"));
      vb.wqkv = parse_linear(jb.at("wqkv"), br);
      vb.wqkv_bias = br.read_vec<float>(jb.at("wqkv_bias"));
      vb.wo = parse_linear(jb.at("wo"), br);
      vb.wo_bias = br.read_vec<float>(jb.at("wo_bias"));
      vb.norm2 = br.read_vec<float>(jb.at("norm2"));
      vb.mlp_w1 = parse_linear(jb.at("mlp_w1"), br);
      vb.mlp_w2 = parse_linear(jb.at("mlp_w2"), br);
      vw.blocks.push_back(std::move(vb));
    }
    vw.norm = br.read_vec<float>(jv.at("norm"));
    vw.aligner_w1 = parse_linear(jv.at("aligner_w1"), br);
    vw.aligner_w1_bias = br.read_vec<float>(jv.at("aligner_w1_bias"));
    vw.aligner_w2 = parse_linear(jv.at("aligner_w2"), br);
    vw.aligner_w2_bias = br.read_vec<float>(jv.at("aligner_w2_bias"));
    vw.image_start = br.read_vec<float>(jv.at("image_start"));
    vw.image_end = br.read_vec<float>(jv.at("image_end"));
    vw.image_newline = br.read_vec<float>(jv.at("image_newline"));
    w.vision = std::move(vw);
  }
  if (req.contains("engram_hash_table") &&
      !req.at("engram_hash_table").is_null()) {
    const auto &jh = req.at("engram_hash_table");
    EngramHashTable ht;
    ht.token_map = jh.at("token_map").get<std::vector<std::int64_t>>();
    ht.compressed_vocab_size =
        jh.at("compressed_vocab_size").get<std::int64_t>();
    ht.pad_id = jh.at("pad_id").get<std::int64_t>();
    ht.multipliers = jh.at("multipliers").get<std::vector<std::int64_t>>();
    ht.primes = jh.at("primes").get<std::vector<std::int64_t>>();
    ht.offsets = jh.at("offsets").get<std::vector<std::int64_t>>();
    ht.n_hash_cols = jh.at("n_hash_cols").get<std::int32_t>();
    w.engram_hash_table = std::move(ht);
  } else {
    w.engram_hash_table = build_engram_hash_table(cfg);
  }

  auto state = DeepSeekV41State::allocate(cfg, 1, KvCacheMode::fp32);
  BinWriter bw;
  json results = json::array();

  for (const auto &cmd : req.at("commands")) {
    const auto op = cmd.at("op").get<std::string>();
    const auto mode_str = cmd.value("mode", "fp32_reference");
    const PrecisionMode mode = (mode_str == "bf16_quant_sim")
                                   ? PrecisionMode::bf16_quant_sim
                                   : PrecisionMode::fp32_reference;
    if (op == "reset") {
      const auto bsz = cmd.value("batch_size", 1);
      const auto kvm_str = cmd.value("kv_mode", "fp32");
      const KvCacheMode kvm = (kvm_str == "official_fp4_kv")
                                  ? KvCacheMode::official_fp4_kv
                                  : KvCacheMode::fp32;
      state = DeepSeekV41State::allocate(cfg, bsz, kvm);
      results.push_back(json{{"op", "reset"}});
    } else if (op == "vision_encode") {
      const auto patches = br.read_vec<float>(cmd.at("patches"));
      const auto nh = cmd.at("n_vit_h").get<std::int32_t>();
      const auto nw = cmd.at("n_vit_w").get<std::int32_t>();
      const auto out =
          encode_vision_image(cfg, w.vision.value(), patches, nh, nw, mode);
      results.push_back(json{{"op", "vision_encode"},
                             {"out", bw.write_vec(out)}});
    } else if (op == "backbone") {
      const auto input_ids =
          cmd.at("input_ids").get<std::vector<std::int32_t>>();
      const auto bsz = cmd.at("batch_size").get<std::int32_t>();
      const auto seq_len = cmd.at("seq_len").get<std::int32_t>();
      const auto start_pos = cmd.at("start_pos").get<std::int32_t>();
      const bool full_logits = cmd.value("full_logits", false);
      const bool collect_trace = cmd.value("collect_layer_trace", false);
      std::vector<DeepSeekV41ImageInput> imgs;
      if (cmd.contains("images") && !cmd.at("images").is_null()) {
        for (const auto &ji : cmd.at("images")) {
          DeepSeekV41ImageInput im;
          im.start = ji.at("start").get<std::int32_t>();
          im.n_vit_h = ji.at("n_vit_h").get<std::int32_t>();
          im.n_vit_w = ji.at("n_vit_w").get<std::int32_t>();
          im.types = ji.at("types").get<std::vector<std::int32_t>>();
          im.patches = br.read_vec<float>(ji.at("patches"));
          imgs.push_back(std::move(im));
        }
      }
      std::vector<std::int32_t> token_types;
      if (cmd.contains("token_types") && !cmd.at("token_types").is_null()) {
        token_types = cmd.at("token_types").get<std::vector<std::int32_t>>();
      }
      std::vector<std::int64_t> pre_hashes;
      if (cmd.contains("precomputed_hashes") &&
          !cmd.at("precomputed_hashes").is_null()) {
        pre_hashes =
            cmd.at("precomputed_hashes").get<std::vector<std::int64_t>>();
      }
      const auto ov = parse_overrides(cmd.value("overrides", json(nullptr)));
      const auto out = forward_backbone(cfg, w, state, input_ids, bsz, seq_len,
                                        start_pos, mode, full_logits,
                                        collect_trace, imgs, token_types,
                                        pre_hashes, ov);
      json res;
      res["op"] = "backbone";
      res["logits"] = bw.write_vec(out.logits);
      res["main_hidden"] = bw.write_vec(out.main_hidden);
      res["pre_norm_hidden"] = bw.write_vec(out.pre_norm_hidden);
      json lo = json::array();
      for (const auto &v : out.layer_outputs)
        lo.push_back(bw.write_vec(v));
      res["layer_outputs"] = std::move(lo);
      json eo = json::array();
      for (const auto &v : out.engram_outputs)
        eo.push_back(bw.write_vec(v));
      res["engram_outputs"] = std::move(eo);
      results.push_back(std::move(res));
    } else if (op == "dspark") {
      const auto input_ids =
          cmd.at("input_ids").get<std::vector<std::int32_t>>();
      const auto main_hidden = br.read_vec<float>(cmd.at("main_hidden"));
      const auto bsz = cmd.at("batch_size").get<std::int32_t>();
      const auto seq_len = cmd.at("seq_len").get<std::int32_t>();
      const auto start_pos = cmd.at("start_pos").get<std::int32_t>();
      const auto ov = parse_overrides(cmd.value("overrides", json(nullptr)));
      const auto out = forward_dspark(cfg, w, state, input_ids, main_hidden,
                                      bsz, seq_len, start_pos, mode, ov);
      json res;
      res["op"] = "dspark";
      res["has_value"] = out.has_value();
      if (out.has_value()) {
        res["output_ids"] = out->output_ids;
        res["logits"] = bw.write_vec(out->logits);
        res["confidence"] = bw.write_vec(out->confidence);
      }
      results.push_back(std::move(res));
    } else {
      throw std::runtime_error("unknown op: " + op);
    }
  }

  bw.save(std::filesystem::path(argv[4]));
  {
    std::ofstream ofs(argv[3], std::ios::trunc);
    ofs << json{{"results", results}}.dump();
  }
  return 0;
}
