#include "omlx_m5/engine.h"
#include "omlx_m5/qwen_forward.h"
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using namespace omlx::m5;
namespace {
void require(bool v, const char *s) {
  if (!v)
    throw std::runtime_error(s);
}

void exercise_qwen4_512k_1m_memory_plan() {
  QwenModelConfig cfg;
  cfg.model_type = "qwen4_exp_text";
  cfg.is_qwen4_exp = true;
  cfg.hidden_size = 2048;
  cfg.num_hidden_layers = 48;
  cfg.num_attention_heads = 24;
  cfg.num_key_value_heads = 2;
  cfg.head_dim = 256;
  cfg.linear_key_head_dim = 128;
  cfg.linear_value_head_dim = 128;
  cfg.linear_num_key_heads = 16;
  cfg.linear_num_value_heads = 32;
  cfg.linear_conv_kernel_dim = 4;
  cfg.hc_count = 4;
  cfg.hc_lowrank = 64;
  cfg.num_experts = 256;
  cfg.num_experts_per_token = 8;
  cfg.intermediate_size = 512;
  cfg.shared_expert_intermediate_size = 512;
  cfg.indexer_n_heads = 4;
  cfg.indexer_kv_heads = 1;
  cfg.indexer_head_dim = 128;
  cfg.indexer_compress_ratio = 4;
  cfg.indexer_budget = 2048;
  cfg.vocab_size = 248320;
  cfg.layer_types.resize(48, LayerType::linear_attention);
  for (std::size_t l = 3; l < 48; l += 4) {
    cfg.layer_types[l] = LayerType::full_attention;
  }

  for (const std::uint32_t max_ctx : {524288U, 1048576U}) {
    const auto plan = plan_qwen_forward_memory(
        cfg, max_ctx, 0U, false, false, true, true, false, false, 0U, 1024U,
        true, 512U, true, false, false, true, false, true);
    std::uint32_t raw_count = 0U;
    std::uint32_t pooled_count = 0U;
    for (const auto &b : plan.buffers) {
      if (b.name.starts_with("index.") && b.name.ends_with(".raw")) {
        // Fixed 64-token ring: 64 * 128 * 2 = 16,384 bytes (saves 3.22 GiB @ 1M).
        require(b.bytes == 64ULL * 128ULL * 2ULL,
                "expected 64-token index.<L>.raw ring (16 KiB) at 512K/1M");
        ++raw_count;
      } else if (b.name.starts_with("index.") && b.name.ends_with(".pooled")) {
        require(b.bytes == (std::uint64_t(max_ctx / 4U) * 128ULL * 2ULL),
                "expected full-context index.<L>.pooled residency at 512K/1M");
        ++pooled_count;
      }
    }
    require(raw_count == 12U && pooled_count == 12U,
            "expected all 12 QSA index.{raw,pooled} buffers on decoupled 512K/1M plan");
    require(plan.sage2_kv_workspace_bytes > 0ULL &&
                plan.sage2_kv_workspace_bytes <= 2048ULL * 2ULL * 256ULL * 2ULL,
            "expected Qwen4 sage2_kv_ws capped to <= 2048-token indexer_budget");
  }
}

void exercise_ring_wraparound_rollback(const std::filesystem::path &dir,
                                       const char *libs) {
  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(dir / "model.miv", true);
  auto cfg = load_qwen_model_config(dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  auto catalog = build_qwen_layer_catalog(artifact, cfg, 128);
  auto plan =
      plan_model_materialization(artifact, ctx, {.ple_residency = "resident"});
  auto weights = materialize_model(artifact, std::move(plan), ctx);
  QwenForward f(ctx, weights, catalog, cfg, 128, libs, {}, false, true);

  // 70-token prefix wraps the 64-token index.<L>.raw ring (pos 64..69 alias 0..5).
  std::vector<std::uint32_t> prefix(70);
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    const std::uint32_t tok = std::uint32_t((i * 5U + 3U) % 60U) + 8U;
    prefix[i] = tok;
  }
  const std::array<std::uint32_t, 4> speculative{13, 16, 19, 22};
  const std::array<std::uint32_t, 1> next{25};
  for (const unsigned accepted : {0U, 1U, 2U, 3U}) {
    f.reset();
    (void)f.run(prefix);
    auto checkpoint = f.checkpoint();
    auto uma = f.checkpoint_uma();
    (void)f.verify(speculative);
    if (accepted)
      (void)f.commit_prefix(accepted);
    else
      f.abort_verify();
    const auto rolled = f.run(next, {}, true).logits;

    f.restore(checkpoint);
    if (accepted)
      (void)f.run(std::span(speculative).first(accepted));
    const auto cold = f.run(next, {}, true).logits;
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < rolled.size(); ++i)
      max_diff = std::max(max_diff, std::abs(rolled[i] - cold[i]));
    require(max_diff <= 1e-2f,
            "64-token index_raw ring wraparound rollback changed next logits");

    f.restore_uma(uma);
    if (accepted)
      (void)f.run(std::span(speculative).first(accepted));
    const auto restored = f.run(next, {}, true).logits;
    require(restored == cold,
            "64-token index_raw ring wraparound UMA restore changed next logits");
    f.release(checkpoint);
    f.release_uma(uma);
  }
}

void exercise_qwen4_kvmem_actkv_engine(const std::filesystem::path &dir,
                                       const char *libs) {
  using namespace std::chrono_literals;
  const auto nvme_dir =
      std::filesystem::temp_directory_path() /
      ("omlx_q4_kvmem_test_" + std::to_string(static_cast<long>(::getpid())));
  std::filesystem::remove_all(nvme_dir);

  struct DirCleanup {
    std::filesystem::path p;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } cleanup{nvme_dir};

  LoadOptions opts;
  opts.model_dir = (dir / "source").string();
  opts.max_context = 1024;
  opts.ple_residency = "resident";
  opts.kv_accel_mode = KvAccelMode::kvmem_actkv;
  opts.actkv_budget_tokens = 128; // 2 pages of 64 tokens
  opts.actkv_reserve_tokens = 64;
  opts.actkv_sink_pages = 1;
  opts.actkv_adaptive_budget = false;
  opts.kvmem_disk_path = nvme_dir.string();
  opts.kvmem_disk_gb = 0.25;
  opts.kvmem_recall_top_pages = 1;
  opts.rope_scaling_mode = RopeScalingMode::dynamic_yarn;
  opts.rope_yarn_original_max_position_embeddings = 256;
  opts.path_overrides["artifact"] = (dir / "model.miv").string();
  opts.path_overrides["kernel_directory"] = libs;

  auto engine = Engine::create(opts);

  auto run_req = [&](const std::vector<std::int32_t> &prompt,
                     std::int32_t max_new) {
    SubmitRequest req;
    req.prompt_tokens = prompt;
    req.max_new_tokens = max_new;
    req.stop_token_seqs = {{127}}; // avoid early EOS=7 stop on random fixture
    const auto id = engine->submit(std::move(req));
    const auto deadline = std::chrono::steady_clock::now() + 15s;
    std::vector<std::int32_t> out;
    bool done = false;
    while (!done && std::chrono::steady_clock::now() < deadline) {
      for (auto &ev : engine->poll_events(20ms)) {
        require(ev.request_id == id, "unexpected request_id on Engine");
        if (ev.kind == EventKind::failed) {
          throw std::runtime_error("Engine request failed: " + ev.error);
        }
        if (ev.kind == EventKind::tokens) {
          out.insert(out.end(), ev.tokens.begin(), ev.tokens.end());
        } else {
          done = true;
        }
      }
    }
    require(done, "Engine request timed out");
    require(!out.empty(), "Engine produced zero tokens");
    return out;
  };

  // Turn 1: 270-token prompt + 20 new tokens -> crosses orig_max=256 (starts in
  // Dynamic YaRN tier 1, factor=2.0!) and exceeds 128-token ActKV budget,
  // driving QSA native page-score eviction + NVMe offload + session checkpoint!
  std::vector<std::int32_t> p1(270);
  for (std::size_t i = 0; i < p1.size(); ++i) {
    p1[i] = static_cast<std::int32_t>((i * 3U + 9U) % 50U + 8U); // >= 8 != EOS(7)
  }
  (void)run_req(p1, 20);

  const auto st1 = engine->stats();
  require(st1.kv_arch_adapter == "qwen4_qsa_hybrid",
          "expected kv_arch_adapter == qwen4_qsa_hybrid");
  require(st1.kv_accel_mode_effective == "kvmem_actkv" && st1.kv_accel_active,
          "expected kvmem_actkv active on qwen4_qsa_hybrid");
  require(st1.kv_evicted_pages_total > 0ULL && st1.kvmem_offloaded_bytes > 0ULL,
          "expected ActKV-Lite + KVMem page eviction & NVMe offload on Qwen4");
  require(st1.rope_yarn_active && st1.rope_yarn_factor_effective == 2.0,
          "expected session Dynamic YaRN tier=1 (factor=2.0) above orig_max=256");

  // Evict hot UMA prefix cache and submit Turn 2 extending p1 -> exercises cold
  // NVMe session restore (GDN + PLE + QSA index.{pooled,raw} + page RoPE pos)
  // AND QSA Indexer native cold-page recall!
  (void)engine->trim_cache(UINT64_MAX);
  std::vector<std::int32_t> p2 = p1;
  for (int i = 0; i < 12; ++i) {
    p2.push_back(15 + i);
  }
  (void)run_req(p2, 8);
  const auto st2 = engine->stats();
  require(st2.kvmem_session_restores_total >= 1ULL,
          "expected cold NVMe session checkpoint restore on Qwen4");

  // Turn 3: Short prompt (32 + 4 <= 256) stays strictly at factor=1.0 (active=false)!
  std::vector<std::int32_t> p_short(32, 11);
  (void)run_req(p_short, 4);
  const auto st3 = engine->stats();
  require(!st3.rope_yarn_active && st3.rope_yarn_factor_effective == 1.0,
          "expected short session <= orig_max=256 to stay strictly at factor=1.0");

  engine->shutdown();
}

std::vector<float> exercise(const std::filesystem::path &dir, const char *libs,
                            const char *mode) {
  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(dir / "model.miv", true);
  auto cfg = load_qwen_model_config(dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  auto catalog = build_qwen_layer_catalog(artifact, cfg, 64);
  auto plan =
      plan_model_materialization(artifact, ctx, {.ple_residency = mode});
  auto weights = materialize_model(artifact, std::move(plan), ctx);
  QwenForward f(ctx, weights, catalog, cfg, 64, libs, {}, false, true);
  const std::array<uint32_t, 9> prefix{9, 11, 7, 12, 19, 11, 23, 8, 15};
  const std::array<uint32_t, 4> speculative{13, 6, 7, 20};
  const std::array<uint32_t, 1> next{9};
  std::vector<float> all;
  for (const unsigned accepted : {0U, 1U, 2U, 3U}) {
    f.reset();
    (void)f.run(prefix);
    auto checkpoint = f.checkpoint();
    auto uma = f.checkpoint_uma();
    (void)f.verify(speculative);
    if (accepted)
      (void)f.commit_prefix(accepted);
    else
      f.abort_verify();
    const auto rolled = f.run(next, {}, true).logits;
    f.restore(checkpoint);
    if (accepted)
      (void)f.run(std::span(speculative).first(accepted));
    const auto cold = f.run(next, {}, true).logits;
    require(rolled.size() == cold.size(), "partial acceptance changed logit count");
    if (accepted == 1U) {
      // T=1 cold replay uses QMV decode while T=4 verify uses Apple10 NAX matmul2d (<= 1 BF16 ULP = 2^-8).
      float max_diff = 0.0f;
      for (std::size_t i = 0; i < rolled.size(); ++i)
        max_diff = std::max(max_diff, std::abs(rolled[i] - cold[i]));
      require(max_diff <= 1e-2f, "partial acceptance changed the next logits");
    } else {
      require(rolled == cold, "partial acceptance changed the next logits");
    }
    f.restore_uma(uma);
    if (accepted)
      (void)f.run(std::span(speculative).first(accepted));
    const auto restored = f.run(next, {}, true).logits;
    require(restored == cold, "UMA prefix restore changed the next logits");
    require(!cold.empty() &&
                std::all_of(cold.begin(), cold.end(),
                            [](float x) { return std::isfinite(x); }),
            "invalid logits");
    all.insert(all.end(), cold.begin(), cold.end());
    f.release(checkpoint);
    f.release_uma(uma);
  }
  return all;
}
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 3, "expected model and kernel directories");
    {
      auto ctx = MetalContext::create();
      auto artifact = ArtifactModel::open(std::filesystem::path(argv[1]) / "model.miv", true);
      const auto mmap_plan =
          plan_model_materialization(artifact, ctx, {.ple_residency = "mmap"});
      const auto res_plan =
          plan_model_materialization(artifact, ctx, {.ple_residency = "resident"});
      require(res_plan.resident_bytes > mmap_plan.resident_bytes,
              "expected resident PLE plan to exceed mmap plan");
      const auto auto_hi = plan_model_materialization(
          artifact, ctx,
          {.ple_residency = "auto",
           .physical_memory_override_bytes = 256ULL << 30});
      require(auto_hi.resident_bytes == res_plan.resident_bytes,
              "expected auto residency on 256 GiB host to select resident");
      const auto auto_budget = plan_model_materialization(
          artifact, ctx,
          {.ple_residency = "auto",
           .memory_budget_bytes = mmap_plan.resident_bytes + 256ULL,
           .physical_memory_override_bytes = 256ULL << 30});
      require(auto_budget.resident_bytes == mmap_plan.resident_bytes,
              "expected auto residency with tight memory budget to fall back to mmap");
    }
    require(exercise(argv[1], argv[2], "mmap") ==
                exercise(argv[1], argv[2], "resident"),
            "SSD and resident logits differ");
    exercise_qwen4_512k_1m_memory_plan();
    exercise_ring_wraparound_rollback(argv[1], argv[2]);
    exercise_qwen4_kvmem_actkv_engine(argv[1], argv[2]);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
