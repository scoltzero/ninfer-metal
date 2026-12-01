#include "omlx_m5/qwen_forward.h"
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace omlx::m5;
namespace {
void require(bool v, const char *s) {
  if (!v)
    throw std::runtime_error(s);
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
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
