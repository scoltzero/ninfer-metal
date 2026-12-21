#include "omlx_m5/artifact.h"
#include "omlx_m5/dflash_forward.h"
#include "omlx_m5/quantization.h"
#include "omlx_m5/target_verify_gpu.h"
#include "../src/affine_nax_cache.h"
#include "../src/silicon_tuning.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <optional>
using namespace omlx::m5;
using Json = nlohmann::json;
namespace {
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
} // namespace
std::vector<float> flatten(const Json &j) {
  std::vector<float> out;
  const auto visit = [&](auto &self, const Json &v) -> void {
    if (v.is_array())
      for (const auto &x : v)
        self(self, x);
    else
      out.push_back(v.get<float>());
  };
  visit(visit, j);
  return out;
}
Json compare(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size())
    throw std::runtime_error("shape mismatch");
  double maximum = 0, error = 0, scale = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
      throw std::runtime_error("nonfinite");
    double d = a[i] - b[i];
    maximum = std::max(maximum, std::abs(d));
    error += d * d;
    scale += double(b[i]) * b[i];
  }
  double relative = std::sqrt(error / std::max(scale, 1e-12));
  return {{"max_abs", maximum},
          {"relative_l2", relative},
          {"passed", std::isfinite(maximum) && std::isfinite(relative) &&
                         maximum <= 0.08 && relative <= 0.02}};
}

namespace {
struct SelectorTestParams {
  std::uint32_t vocab, hidden, rank, top_k, blocks, groups, width, anchor, position;
  float temperature;
  float uniforms[15];
};
struct SelectorTwoSpanTestParams {
  std::uint32_t active_vocab, prefix_n, tail_start, pad;
};
struct DFlashCompactHeadRowsTestParams {
  std::uint32_t count = 0, h = 0, pad0 = 0, pad1 = 0;
  std::array<std::uint32_t, 8> src_slots{};
};
struct SelectorMultiSpanTestParams {
  std::uint32_t span0_active = 0, span0_prefix_n = 0, span0_tail_start = 0;
  std::uint32_t span1_elem_off = 0, span1_vocab_start = 0, span1_n = 0;
  std::uint32_t span2_elem_off = 0, span2_vocab_start = 0, span2_n = 0;
  std::uint32_t pad0 = 0;
  std::array<std::uint32_t, 8> slot_span_count{};
  std::array<std::uint32_t, 8> slot_compact_idx{};
};
static_assert(sizeof(SelectorTestParams) == 100);
static_assert(sizeof(SelectorTwoSpanTestParams) == 16);
static_assert(sizeof(DFlashCompactHeadRowsTestParams) == 48);
static_assert(sizeof(SelectorMultiSpanTestParams) == 104);

bool run_stage2_narrow_vocab_tests(const MetalContext &context,
                                   const std::filesystem::path &libraries,
                                   Json &report) {
  using namespace omlx::m5::detail::forward;
  constexpr U32 kFullVocab = 248320u;
  constexpr U32 kTailStart = 248000u;
  constexpr U32 kTailN = 320u;
  constexpr U32 kHidden = 256u;
  constexpr U32 kGroups = kHidden / 64u;
  constexpr U32 kBn = 32u;
  constexpr U32 kTiles = kFullVocab / kBn;

  // 1. 2-Span NAX Q4 BN=32 lm_head 0-ULP parity across T=8,16,32 & Tier1/Tier2.
  const bool nax_ok = affine_nax_runtime_eligible(context, libraries);
  if (nax_ok) {
    const U64 code_bytes = U64(kTiles) * kGroups * 1024ULL;
    const U64 sb_words = U64(kFullVocab) * kGroups;
    std::vector<std::uint8_t> codes_host(code_bytes);
    for (U64 i = 0; i < code_bytes; ++i) {
      const U64 x = i * 6364136223846793005ULL + 1442695040888963407ULL;
      codes_host[i] = std::uint8_t((x >> 24) & 0xffu);
    }
    std::vector<U32> sb_untiled_host(sb_words);
    std::vector<U32> sb_tiled_host(sb_words);
    for (U32 g = 0; g < kGroups; ++g) {
      for (U32 col = 0; col < kFullVocab; ++col) {
        const float sc = 0.02f + 0.005f * float((col + g * 7u) % 13u);
        const float bi = -0.15f + 0.02f * float((col * 3u + g) % 17u);
        const U32 packed = U32(float_to_bf16(sc)) |
                           (U32(float_to_bf16(bi)) << 16u);
        sb_untiled_host[U64(g) * kFullVocab + col] = packed;
        const U32 tile = col / kBn;
        const U32 inner = col % kBn;
        sb_tiled_host[U64(tile) * kGroups * kBn + U64(g) * kBn + inner] =
            packed;
      }
    }
    auto codes_buf = context.upload(std::as_bytes(std::span(codes_host)));
    auto sb_untiled_buf =
        context.upload(std::as_bytes(std::span(sb_untiled_host)));
    auto sb_tiled_buf = context.upload(std::as_bytes(std::span(sb_tiled_host)));

    constexpr U32 kMaxRows = 32u;
    std::vector<std::uint16_t> x_host(U64(kMaxRows) * kHidden);
    for (U32 r = 0; r < kMaxRows; ++r) {
      for (U32 k = 0; k < kHidden; ++k) {
        const float val =
            std::sin(0.07f * float(r + 1u) * float(k + 1u)) * 0.5f;
        x_host[U64(r) * kHidden + k] = float_to_bf16(val);
      }
    }
    auto x_buf = context.upload(std::as_bytes(std::span(x_host)));
    auto xs_buf = context.make_buffer(U64(kMaxRows) * kGroups * 4ULL);
    auto y_full_buf = context.make_buffer(U64(kMaxRows) * kFullVocab * 2ULL);
    auto y_narrow_buf = context.make_buffer(U64(kMaxRows) * kFullVocab * 2ULL);
    const Ref x_ref{&x_buf, 0, x_buf.size()};
    const Ref xs_ref{&xs_buf, 0, xs_buf.size()};
    const Ref y_full_ref{&y_full_buf, 0, y_full_buf.size()};
    const Ref y_narrow_ref{&y_narrow_buf, 0, y_narrow_buf.size()};

    struct HeadCase {
      U32 t;
      U32 prefix_n;
      bool use_sb_tiled;
    };
    const std::array<HeadCase, 6> cases{{
        {8u, 95744u, true},
        {8u, 148288u, false},
        {16u, 95744u, true},
        {16u, 148288u, false},
        {32u, 95744u, true},
        {32u, 148288u, false},
    }};
    U32 max_ulp_mismatch = 0u;
    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
      const auto &hc = cases[ci];
      TiledAffineWeight tw{};
      tw.codes = Ref{&codes_buf, 0, codes_buf.size()};
      tw.sb = Ref{&sb_untiled_buf, 0, sb_untiled_buf.size()};
      if (hc.use_sb_tiled)
        tw.sb_tiled = Ref{&sb_tiled_buf, 0, sb_tiled_buf.size()};
      tw.n = kFullVocab;
      tw.k = kHidden;
      tw.bn = kBn;
      tw.padded_n = kFullVocab;
      tw.split_k = 2u;
      tw.bits = 4u;
      tw.group_size = 64u;

      Encoder e_full(context, libraries, hc.t,
                     "s2.head.full." + std::to_string(ci));
      linear_affine_nax(e_full, tw, x_ref, xs_ref, y_full_ref, hc.t, 80u);
      auto p_full = e_full.finish();

      Encoder e_nar(context, libraries, hc.t,
                    "s2.head.nar." + std::to_string(ci));
      const bool ok_nar = linear_affine_nax_twospan(
          e_nar, tw, x_ref, xs_ref, y_narrow_ref, hc.prefix_n, kTailStart,
          kTailN, hc.t, 80u);
      if (!ok_nar) {
        std::cerr << "linear_affine_nax_twospan returned false\n";
        return false;
      }
      auto p_nar = e_nar.finish();

      const std::array c1 = {MetalCommandInvocation{
          .plan = &p_full.plan, .bindings = p_full.bindings, .parameters = &p_full.parameters}};
      const std::array c2 = {MetalCommandInvocation{
          .plan = &p_nar.plan, .bindings = p_nar.bindings, .parameters = &p_nar.parameters}};
      static_cast<void>(context.execute_batch(c1));
      static_cast<void>(context.execute_batch(c2));

      const U32 active_n = hc.prefix_n + kTailN;
      const auto f_bytes = y_full_buf.read(0, U64(hc.t) * kFullVocab * 2ULL);
      const auto n_bytes = y_narrow_buf.read(0, U64(hc.t) * active_n * 2ULL);
      for (U32 r = 0; r < hc.t; ++r) {
        for (U32 c = 0; c < active_n; ++c) {
          const U32 full_c = (c < hc.prefix_n) ? c : (kTailStart + (c - hc.prefix_n));
          std::uint16_t u_f = 0, u_n = 0;
          std::memcpy(&u_f, f_bytes.data() + (U64(r) * kFullVocab + full_c) * 2ULL, 2);
          std::memcpy(&u_n, n_bytes.data() + (U64(r) * active_n + c) * 2ULL, 2);
          if (u_f != u_n) {
            ++max_ulp_mismatch;
            if (max_ulp_mismatch <= 4u) {
              std::cerr << "Stage2 lm_head 0-ULP mismatch ci=" << ci << " r=" << r
                        << " c=" << c << " full_c=" << full_c << " u_f=" << u_f
                        << " u_n=" << u_n << '\n';
            }
          }
        }
      }
    }
    report["stage2_lm_head_twospan_mismatches"] = max_ulp_mismatch;
    if (max_ulp_mismatch != 0u)
      return false;
  }

  // 2. 2-Span Selector Top-16 parity (single-slot + batched B=4).
  auto run_sel_check = [&](U32 batch_size, U32 prefix_n, const char *tag) -> bool {
    constexpr U32 kWidth = 8u;
    constexpr U32 kTopK = 16u;
    constexpr U32 kChunks = 64u;
    const U32 active_n = prefix_n + kTailN;
    const U32 rows = batch_size * kWidth;
    std::vector<std::uint16_t> full_logits(U64(rows) * kFullVocab, float_to_bf16(-8.0F));
    std::vector<std::uint16_t> nar_logits(U64(rows) * active_n, float_to_bf16(-8.0F));
    auto set_logit = [&](U32 r, U32 real_id, float val) {
      const std::uint16_t bf = float_to_bf16(val);
      full_logits[U64(r) * kFullVocab + real_id] = bf;
      if (real_id < prefix_n) {
        nar_logits[U64(r) * active_n + real_id] = bf;
      } else if (real_id >= kTailStart && real_id < kFullVocab) {
        nar_logits[U64(r) * active_n + prefix_n + (real_id - kTailStart)] = bf;
      }
    };
    for (U32 b = 0; b < batch_size; ++b) {
      for (U32 lr = 1u; lr < kWidth; ++lr) {
        const U32 r = b * kWidth + lr;
        for (U32 t = 0; t < 200u; ++t) {
          const U32 id = ((t * 487u + r * 37u) % (prefix_n - 8u)) + 1u;
          set_logit(r, id, -2.0F + 0.125F * float((t + r) % 15u));
        }
        if ((r % 3u) == 1u) {
          // Tier 1 + special tokens (<|im_end|>, <tool_call>, </think>) + tie across spans
          set_logit(r, 95740u, 5.5F);
          set_logit(r, 248010u, 5.5F);
          set_logit(r, 248046u, 6.25F);
          set_logit(r, 248058u, 7.5F);
          set_logit(r, 248069u, 4.75F);
          set_logit(r, 1234u + r * 11u, 6.75F);
        } else if ((r % 3u) == 2u) {
          // Tier 2 CJK tokens + specials (if prefix_n > 95744)
          set_logit(r, 42u + r * 5u, 5.0F);
          set_logit(r, 248046u, 8.0F);
          if (prefix_n > 95744u) {
            set_logit(r, 95772u, 7.25F);
            set_logit(r, 108705u, 6.5F);
            set_logit(r, 148270u, 6.25F);
          }
        }
      }
    }
    auto full_buf = context.upload(std::as_bytes(std::span(full_logits)));
    auto nar_buf = context.upload(std::as_bytes(std::span(nar_logits)));
    auto pids = context.make_buffer(U64(rows) * kChunks * kTopK * 4ULL);
    auto psc = context.make_buffer(pids.size());
    auto f_ids = context.make_buffer(U64(rows) * kTopK * 4ULL);
    auto f_sc = context.make_buffer(f_ids.size());
    auto n_ids = context.make_buffer(f_ids.size());
    auto n_sc = context.make_buffer(f_ids.size());

    std::vector<SelectorTestParams> sp_vec(
        batch_size, SelectorTestParams{.vocab = kFullVocab,
                                       .hidden = kHidden,
                                       .rank = 64u,
                                       .top_k = kTopK,
                                       .blocks = (kFullVocab + 255u) / 256u,
                                       .groups = ((kFullVocab + 255u) / 256u + 31u) / 32u,
                                       .width = kWidth});
    const SelectorTwoSpanTestParams tsp{.active_vocab = active_n,
                                        .prefix_n = prefix_n,
                                        .tail_start = kTailStart,
                                        .pad = 0u};
    const auto sp_b = std::as_bytes(std::span(sp_vec));
    const auto tsp_b = std::as_bytes(std::span(&tsp, 1));
    std::vector<std::byte> sp_bytes(sp_b.begin(), sp_b.end());
    std::vector<std::byte> tsp_bytes(tsp_b.begin(), tsp_b.end());

    const bool batched = batch_size > 1u;
    const MetalDispatchSize g1{.width = kChunks * 256u,
                               .height = batched ? U64(batch_size) * 7u : 7u};
    const MetalDispatchSize g2{.width = kChunks,
                               .height = batched ? U64(batch_size) * 7u : 7u};

    Encoder ef(context, libraries, rows, std::string("s2.sel.full.") + tag);
    auto &f1 = ef.emit("dflash_forward",
                       batched ? "omlx_m5_selector_topk16_stage1_batched"
                               : "omlx_m5_selector_topk16_stage1",
                       g1, {.width = 256u},
                       {Ref{&full_buf, 0, full_buf.size()},
                        Ref{&pids, 0, pids.size()},
                        Ref{&psc, 0, psc.size()}});
    ef.dynamic(f1, 3, sp_bytes);
    auto &f2 = ef.emit("dflash_forward",
                       batched ? "omlx_m5_selector_topk16_stage2_batched"
                               : "omlx_m5_selector_topk16_stage2",
                       g2, {.width = kChunks},
                       {Ref{&pids, 0, pids.size()},
                        Ref{&psc, 0, psc.size()},
                        Ref{&f_ids, 0, f_ids.size()},
                        Ref{&f_sc, 0, f_sc.size()}});
    ef.dynamic(f2, 4, sp_bytes);
    auto pf = ef.finish();

    Encoder en(context, libraries, rows, std::string("s2.sel.nar.") + tag);
    auto &n1 = en.emit("dflash_forward",
                       batched ? "omlx_m5_selector_topk16_stage1_batched_twospan"
                               : "omlx_m5_selector_topk16_stage1_twospan",
                       g1, {.width = 256u},
                       {Ref{&nar_buf, 0, nar_buf.size()},
                        Ref{&pids, 0, pids.size()},
                        Ref{&psc, 0, psc.size()}});
    en.dynamic(n1, 3, sp_bytes);
    en.dynamic(n1, 4, tsp_bytes);
    auto &n2 = en.emit("dflash_forward",
                       batched ? "omlx_m5_selector_topk16_stage2_batched_twospan"
                               : "omlx_m5_selector_topk16_stage2_twospan",
                       g2, {.width = kChunks},
                       {Ref{&pids, 0, pids.size()},
                        Ref{&psc, 0, psc.size()},
                        Ref{&n_ids, 0, n_ids.size()},
                        Ref{&n_sc, 0, n_sc.size()}});
    en.dynamic(n2, 4, sp_bytes);
    en.dynamic(n2, 5, tsp_bytes);
    auto pn = en.finish();

    const std::array cf = {MetalCommandInvocation{
        .plan = &pf.plan, .bindings = pf.bindings, .parameters = &pf.parameters}};
    const std::array cn = {MetalCommandInvocation{
        .plan = &pn.plan, .bindings = pn.bindings, .parameters = &pn.parameters}};
    static_cast<void>(context.execute_batch(cf));
    static_cast<void>(context.execute_batch(cn));

    const auto fb_i = f_ids.read(0, f_ids.size());
    const auto fb_s = f_sc.read(0, f_sc.size());
    const auto nb_i = n_ids.read(0, n_ids.size());
    const auto nb_s = n_sc.read(0, n_sc.size());
    for (U32 b = 0; b < batch_size; ++b) {
      for (U32 lr = 1u; lr < kWidth; ++lr) {
        const U32 r = b * kWidth + lr;
        for (U32 k = 0; k < kTopK; ++k) {
          const U64 idx = U64(r) * kTopK + k;
          U32 id_f = 0, id_n = 0;
          float sc_f = 0.0f, sc_n = 0.0f;
          std::memcpy(&id_f, fb_i.data() + idx * 4ULL, 4);
          std::memcpy(&id_n, nb_i.data() + idx * 4ULL, 4);
          std::memcpy(&sc_f, fb_s.data() + idx * 4ULL, 4);
          std::memcpy(&sc_n, nb_s.data() + idx * 4ULL, 4);
          if (id_f != id_n || sc_f != sc_n) {
            std::cerr << "Stage2 selector mismatch " << tag << " r=" << r
                      << " k=" << k << " full=(" << id_f << "," << sc_f
                      << ") nar=(" << id_n << "," << sc_n << ")\n";
            return false;
          }
        }
      }
    }
    return true;
  };

  if (!run_sel_check(1u, 95744u, "b1_t1"))
    return false;
  if (!run_sel_check(1u, 148288u, "b1_t2"))
    return false;
  if (!run_sel_check(4u, 95744u, "b4_t1"))
    return false;
  if (!run_sel_check(4u, 148288u, "b4_t2"))
    return false;
  report["stage2_selector_twospan_passed"] = true;

  // 3. WI-D1 Disjoint Multi-Span lm_head + gather_head_rows 0-ULP parity.
  U32 ms_head_mismatches = 0u;
  U32 ms_head_span0_mismatches = 0u;
  U32 ms_head_max_ulp = 0u;
  float ms_head_max_abs = 0.0f;
  if (nax_ok) {
    const U64 code_bytes = U64(kTiles) * kGroups * 1024ULL;
    const U64 sb_words = U64(kFullVocab) * kGroups;
    std::vector<std::uint8_t> codes_host(code_bytes);
    for (U64 i = 0; i < code_bytes; ++i) {
      const U64 x = i * 6364136223846793005ULL + 1442695040888963407ULL;
      codes_host[i] = std::uint8_t((x >> 24) & 0xffu);
    }
    std::vector<U32> sb_tiled_host(sb_words);
    for (U32 g = 0; g < kGroups; ++g) {
      for (U32 col = 0; col < kFullVocab; ++col) {
        const float sc = 0.02f + 0.005f * float((col + g * 7u) % 13u);
        const float bi = -0.15f + 0.02f * float((col * 3u + g) % 17u);
        const U32 packed = U32(float_to_bf16(sc)) |
                           (U32(float_to_bf16(bi)) << 16u);
        const U32 tile = col / kBn;
        const U32 inner = col % kBn;
        sb_tiled_host[U64(tile) * kGroups * kBn + U64(g) * kBn + inner] =
            packed;
      }
    }
    auto codes_buf = context.upload(std::as_bytes(std::span(codes_host)));
    auto sb_tiled_buf = context.upload(std::as_bytes(std::span(sb_tiled_host)));

    constexpr U32 kMaxB = 8u;
    constexpr U32 kMaxRows = kMaxB * 8u;
    std::vector<std::uint16_t> x_host(U64(kMaxRows) * kHidden);
    for (U32 r = 0; r < kMaxRows; ++r) {
      for (U32 k = 0; k < kHidden; ++k) {
        const float val =
            std::sin(0.05f * float(r + 1u) * float(k + 1u)) * 0.5f;
        x_host[U64(r) * kHidden + k] = float_to_bf16(val);
      }
    }
    auto x_buf = context.upload(std::as_bytes(std::span(x_host)));
    auto x_compact_buf = context.make_buffer(U64(kMaxRows) * kHidden * 2ULL);
    auto xs_buf = context.make_buffer(U64(kMaxRows) * kGroups * 4ULL);
    auto y_full_buf = context.make_buffer(U64(kMaxRows) * kFullVocab * 2ULL);
    auto y_ms_buf = context.make_buffer(U64(kMaxRows) * kFullVocab * 2ULL);

    TiledAffineWeight tw{};
    tw.codes = Ref{&codes_buf, 0, codes_buf.size()};
    tw.sb_tiled = Ref{&sb_tiled_buf, 0, sb_tiled_buf.size()};
    tw.n = kFullVocab;
    tw.k = kHidden;
    tw.bn = kBn;
    tw.padded_n = kFullVocab;
    tw.split_k = 2u;
    tw.bits = 4u;
    tw.group_size = 64u;

    struct MsHeadCase {
      const char *tag;
      U32 B;
      std::array<U32, 8> tiers; // 1=T1, 2=T2, 3=Full
    };
    const std::array<MsHeadCase, 3> head_cases{{
        {"b4_t1_f_t2_t1", 4u, {1u, 3u, 2u, 1u, 0u, 0u, 0u, 0u}},
        {"b8_7t1_1f", 8u, {1u, 1u, 3u, 1u, 1u, 1u, 1u, 1u}},
        {"b8_mixed3", 8u, {1u, 2u, 3u, 2u, 1u, 3u, 2u, 3u}},
    }};

    for (const auto &hc : head_cases) {
      U32 n1 = 0u, n2 = 0u, n3 = 0u;
      for (U32 b = 0; b < hc.B; ++b) {
        if (hc.tiers[b] == 1u) ++n1;
        else if (hc.tiers[b] == 2u) ++n2;
        else ++n3;
      }
      const U32 total_rows = hc.B * 8u;
      const U32 base_prefix = (n1 > 0u) ? 95744u : 148288u;
      const U32 base_active = base_prefix + kTailN;
      const bool has_3 = (n1 > 0u && n2 > 0u && n3 > 0u);
      const U32 ext1_count = has_3 ? (n2 + n3) : n3;
      const U32 ext2_count = has_3 ? n3 : 0u;
      const U32 span1_start = (n1 == 0u) ? 148288u : 95744u;
      const U32 span1_n = has_3 ? 52544u : ((n1 == 0u) ? 99712u : 152256u);
      const U32 span2_start = 148288u;
      const U32 span2_n = has_3 ? 99712u : 0u;
      const U32 rows1 = 7u * ext1_count;
      const U32 rows2 = 7u * ext2_count;

      const U64 span0_bytes = U64(total_rows) * base_active * 2ULL;
      const U64 off1_bytes = (span0_bytes + 255ULL) & ~255ULL;
      const U64 span1_bytes = U64(rows1) * span1_n * 2ULL;
      const U64 off2_bytes = (off1_bytes + span1_bytes + 255ULL) & ~255ULL;
      const U64 span2_bytes = U64(rows2) * span2_n * 2ULL;

      DFlashCompactHeadRowsTestParams ghp{.count = ext1_count, .h = kHidden};
      std::array<U32, 8> slot_cidx{};
      std::array<U32, 8> slot_scnt{};
      U32 ci = 0u;
      for (U32 b = 0; b < hc.B; ++b) {
        if (hc.tiers[b] == 3u) {
          ghp.src_slots[ci] = b;
          slot_cidx[b] = ci;
          slot_scnt[b] = has_3 ? 3u : 2u;
          ++ci;
        }
      }
      if (has_3) {
        for (U32 b = 0; b < hc.B; ++b) {
          if (hc.tiers[b] == 2u) {
            ghp.src_slots[ci] = b;
            slot_cidx[b] = ci;
            slot_scnt[b] = 2u;
            ++ci;
          }
        }
      }
      for (U32 b = 0; b < hc.B; ++b) {
        if (slot_scnt[b] == 0u) slot_scnt[b] = 1u;
      }

      const Ref x_ref{&x_buf, 0, U64(total_rows) * kHidden * 2ULL};
      const Ref xc_ref{&x_compact_buf, 0, U64(rows1) * kHidden * 2ULL};
      const Ref xs_ref{&xs_buf, 0, xs_buf.size()};
      const Ref yf_ref{&y_full_buf, 0, U64(total_rows) * kFullVocab * 2ULL};

      Encoder e_full(context, libraries, total_rows,
                     std::string("wid1.head.full.") + hc.tag);
      linear_affine_nax(e_full, tw, x_ref, xs_ref, yf_ref, total_rows, 80u);
      auto p_full = e_full.finish();

      Encoder e_ms(context, libraries, total_rows,
                   std::string("wid1.head.ms.") + hc.tag);
      const U64 gw = kHidden >> 2u;
      auto &gh = e_ms.emit("dflash_forward", "omlx_m5_dflash_gather_head_rows",
                           {.width = gw, .height = U64(rows1)},
                           {.width = std::min<U64>(gw, 256ULL), .height = 1ULL},
                           {x_ref, xc_ref});
      const auto ghp_b = std::as_bytes(std::span(&ghp, 1));
      e_ms.dynamic(gh, 2, std::vector<std::byte>(ghp_b.begin(), ghp_b.end()));
      const Ref y0{&y_ms_buf, 0, span0_bytes};
      const Ref y1{&y_ms_buf, off1_bytes, span1_bytes};
      bool ok_ms = linear_affine_nax_twospan(e_ms, tw, x_ref, xs_ref, y0,
                                             base_prefix, kTailStart, kTailN,
                                             total_rows, 80u);
      ok_ms = ok_ms && linear_affine_nax_twospan(e_ms, tw, xc_ref, xs_ref, y1,
                                                 0u, span1_start, span1_n,
                                                 rows1, 80u);
      if (rows2 > 0u) {
        const Ref y2{&y_ms_buf, off2_bytes, span2_bytes};
        ok_ms = ok_ms && linear_affine_nax_twospan(e_ms, tw, xc_ref, xs_ref, y2,
                                                   0u, span2_start, span2_n,
                                                   rows2, 80u);
      }
      if (!ok_ms) {
        std::cerr << "WI-D1 multispan lm_head emitted false for " << hc.tag
                  << '\n';
        return false;
      }
      auto p_ms = e_ms.finish();

      const std::array c1 = {MetalCommandInvocation{
          .plan = &p_full.plan, .bindings = p_full.bindings, .parameters = &p_full.parameters}};
      const std::array c2 = {MetalCommandInvocation{
          .plan = &p_ms.plan, .bindings = p_ms.bindings, .parameters = &p_ms.parameters}};
      static_cast<void>(context.execute_batch(c1));
      static_cast<void>(context.execute_batch(c2));

      const auto fb = y_full_buf.read(0, U64(total_rows) * kFullVocab * 2ULL);
      const auto mb = y_ms_buf.read(0, off2_bytes + span2_bytes);
      for (U32 b = 0; b < hc.B; ++b) {
        for (U32 lr = 1u; lr < 8u; ++lr) {
          const U32 grow = b * 8u + lr;
          const U32 crow = slot_cidx[b] * 7u + (lr - 1u);
          auto check_eq = [&](U32 full_c, U64 ms_byte_off, bool is_span0) {
            std::uint16_t u_f = 0, u_m = 0;
            std::memcpy(&u_f, fb.data() + (U64(grow) * kFullVocab + full_c) * 2ULL, 2);
            std::memcpy(&u_m, mb.data() + ms_byte_off, 2);
            if (u_f != u_m) {
              auto bf16_ord = [](std::uint16_t u) -> U32 {
                return (u & 0x8000u) ? (0x8000u - (u & 0x7fffu)) : (0x8000u + u);
              };
              const U32 of = bf16_ord(u_f);
              const U32 om = bf16_ord(u_m);
              const U32 ulp = (of > om) ? (of - om) : (om - of);
              const float ff = std::bit_cast<float>(U32(u_f) << 16u);
              const float fm = std::bit_cast<float>(U32(u_m) << 16u);
              const float abs_err = std::abs(ff - fm);
              ms_head_max_ulp = std::max(ms_head_max_ulp, ulp);
              ms_head_max_abs = std::max(ms_head_max_abs, abs_err);
              if (is_span0) {
                ++ms_head_span0_mismatches;
              }
              ++ms_head_mismatches;
              if (ms_head_mismatches <= 4u) {
                std::cerr << "WI-D1 lm_head mismatch " << hc.tag << " span0=" << is_span0
                          << " b=" << b << " lr=" << lr << " full_c=" << full_c
                          << " f=" << ff << " m=" << fm
                          << " ulp=" << ulp << " abs=" << abs_err << '\n';
              }
            }
          };
          for (U32 c = 0; c < base_active; ++c) {
            const U32 fc = (c < base_prefix) ? c : (kTailStart + (c - base_prefix));
            check_eq(fc, (U64(grow) * base_active + c) * 2ULL, true);
          }
          if (slot_scnt[b] >= 2u) {
            for (U32 c = 0; c < span1_n; ++c) {
              check_eq(span1_start + c,
                       off1_bytes + (U64(crow) * span1_n + c) * 2ULL, false);
            }
          }
          if (slot_scnt[b] >= 3u) {
            for (U32 c = 0; c < span2_n; ++c) {
              check_eq(span2_start + c,
                       off2_bytes + (U64(crow) * span2_n + c) * 2ULL, false);
            }
          }
        }
      }
    }
  }
  report["wi_d1_multispan_lm_head_mismatches"] = ms_head_mismatches;
  report["wi_d1_multispan_lm_head_span0_mismatches"] = ms_head_span0_mismatches;
  report["wi_d1_multispan_lm_head_max_ulp"] = ms_head_max_ulp;
  report["wi_d1_multispan_lm_head_max_abs"] = ms_head_max_abs;
  if (ms_head_span0_mismatches != 0u || ms_head_max_abs > 0.02f ||
      ms_head_max_ulp > 4u)
    return false;

  // 4. WI-D1 Multi-Span Batched Selector 0-bit exact Top-16 parity (all 4 mixes,
  // B=4 and B=8, cross-span exact ties, >4 single-thread refill, permutation reuse).
  auto run_ms_sel_case = [&](const char *tag, U32 batch_size,
                             const std::array<U32, 8> &tiers,
                             const std::array<U32, 8> *perm_tiers = nullptr) -> bool {
    constexpr U32 kWidth = 8u;
    constexpr U32 kTopK = 16u;
    constexpr U32 kChunks = 64u;
    const U32 rows = batch_size * kWidth;

    auto ms_buf = context.make_buffer(U64(rows) * kFullVocab * 2ULL);
    auto pids = context.make_buffer(U64(rows) * kChunks * kTopK * 4ULL);
    auto psc = context.make_buffer(pids.size());
    auto out_ids = context.make_buffer(U64(rows) * kTopK * 4ULL);
    auto out_sc = context.make_buffer(out_ids.size());

    Profile local_prof;
    U64 cached_msp_off = 0ULL;
    const int num_phases = (perm_tiers != nullptr) ? 2 : 1;

    for (int phase = 0; phase < num_phases; ++phase) {
      const auto &cur_tiers = (phase == 0) ? tiers : *perm_tiers;
      const char *subtag = (phase == 0) ? "base" : "perm";

      U32 n1 = 0u, n2 = 0u, n3 = 0u;
      for (U32 b = 0; b < batch_size; ++b) {
        if (cur_tiers[b] == 1u) ++n1;
        else if (cur_tiers[b] == 2u) ++n2;
        else ++n3;
      }
      const U32 base_prefix = (n1 > 0u) ? 95744u : 148288u;
      const U32 base_active = base_prefix + kTailN;
      const bool has_3 = (n1 > 0u && n2 > 0u && n3 > 0u);
      const U32 ext1_count = has_3 ? (n2 + n3) : ((n1 > 0u && n2 > 0u) ? n2 : n3);
      const U32 ext2_count = has_3 ? n3 : 0u;
      const U32 span1_start = (n1 == 0u) ? 148288u : 95744u;
      const U32 span1_n = has_3 ? 52544u
                                : ((n1 == 0u) ? 99712u
                                              : ((n3 > 0u) ? 152256u : 52544u));
      const U32 span2_start = 148288u;
      const U32 span2_n = has_3 ? 99712u : 0u;
      const U32 rows1 = 7u * ext1_count;
      const U32 rows2 = 7u * ext2_count;

      const U64 span0_bytes = U64(rows) * base_active * 2ULL;
      const U64 off1_bytes = (span0_bytes + 255ULL) & ~255ULL;
      const U64 span1_bytes = U64(rows1) * span1_n * 2ULL;
      const U64 off2_bytes = (off1_bytes + span1_bytes + 255ULL) & ~255ULL;
      const U64 span2_bytes = U64(rows2) * span2_n * 2ULL;

      std::vector<std::uint16_t> full_logits(U64(rows) * kFullVocab,
                                             float_to_bf16(-8.0F));
      std::vector<std::uint16_t> ms_logits((off2_bytes + span2_bytes) / 2ULL,
                                           float_to_bf16(-8.0F));

      SelectorMultiSpanTestParams msp{
          .span0_active = base_active,
          .span0_prefix_n = base_prefix,
          .span0_tail_start = kTailStart,
          .span1_elem_off = U32(off1_bytes / 2ULL),
          .span1_vocab_start = span1_start,
          .span1_n = span1_n,
          .span2_elem_off = has_3 ? U32(off2_bytes / 2ULL) : 0u,
          .span2_vocab_start = has_3 ? span2_start : 0u,
          .span2_n = span2_n,
      };
      U32 ci = 0u;
      if (has_3) {
        for (U32 b = 0; b < batch_size; ++b) {
          if (cur_tiers[b] == 3u) {
            msp.slot_span_count[b] = 3u;
            msp.slot_compact_idx[b] = ci++;
          }
        }
        for (U32 b = 0; b < batch_size; ++b) {
          if (cur_tiers[b] == 2u) {
            msp.slot_span_count[b] = 2u;
            msp.slot_compact_idx[b] = ci++;
          } else if (cur_tiers[b] == 1u) {
            msp.slot_span_count[b] = 1u;
            msp.slot_compact_idx[b] = 0u;
          }
        }
      } else {
        const U32 base_tier = (n1 > 0u) ? 1u : 2u;
        for (U32 b = 0; b < batch_size; ++b) {
          if (cur_tiers[b] > base_tier) {
            msp.slot_span_count[b] = 2u;
            msp.slot_compact_idx[b] = ci++;
          } else {
            msp.slot_span_count[b] = 1u;
            msp.slot_compact_idx[b] = 0u;
          }
        }
      }

      auto set_tok = [&](U32 b, U32 lr, U32 real_id, float val) {
        const U32 grow = b * kWidth + lr;
        const U32 crow = msp.slot_compact_idx[b] * 7u + (lr - 1u);
        const std::uint16_t bf = float_to_bf16(val);
        full_logits[U64(grow) * kFullVocab + real_id] = bf;
        if (real_id < base_prefix) {
          ms_logits[U64(grow) * base_active + real_id] = bf;
        } else if (real_id >= kTailStart && real_id < kFullVocab) {
          ms_logits[U64(grow) * base_active + base_prefix +
                    (real_id - kTailStart)] = bf;
        } else if (msp.slot_span_count[b] >= 2u && real_id >= span1_start &&
                   real_id < span1_start + span1_n) {
          ms_logits[U64(msp.span1_elem_off) + U64(crow) * span1_n +
                    (real_id - span1_start)] = bf;
        } else if (msp.slot_span_count[b] >= 3u && real_id >= span2_start &&
                   real_id < span2_start + span2_n) {
          ms_logits[U64(msp.span2_elem_off) + U64(crow) * span2_n +
                    (real_id - span2_start)] = bf;
        }
      };

      for (U32 b = 0; b < batch_size; ++b) {
        for (U32 lr = 1u; lr < kWidth; ++lr) {
          const U32 seed = b * 97u + lr * 31u + U32(phase) * 7u;
          for (U32 t = 0; t < 64u; ++t) {
            set_tok(b, lr, ((t * 521u + seed * 13u) % 95000u) + 8u,
                    -1.0F + 0.125F * float((t + seed) % 12u));
          }
          // Cross-span exact score ties across Span 1, Span 2, and Span 0 tail.
          set_tok(b, lr, 95744u, 7.25F);
          set_tok(b, lr, 108705u, 6.5F);
          set_tok(b, lr, 148288u, 7.25F);
          set_tok(b, lr, 200000u, 6.5F);
          set_tok(b, lr, 248010u, 7.25F);
          set_tok(b, lr, 248046u, 6.5F);
          // >4 winners mapped to the same (chunk=0, tid=0) across spans.
          if (lr == 1u) {
            for (U32 j = 0; j < 4u; ++j) {
              set_tok(b, lr, j, 9.5F - 0.125F * float(j));
              set_tok(b, lr, 65536u + j, 8.75F - 0.125F * float(j));
              set_tok(b, lr, 95744u + j, 9.25F - 0.125F * float(j));
              set_tok(b, lr, 148288u + j, 9.0F - 0.125F * float(j));
            }
          }
        }
      }

      // Compute exact per-slot CPU oracle respecting each slot's tier mask & tie-break.
      auto in_slot_tier = [&](U32 tier, U32 id) -> bool {
        if (tier == 1u) return id < 95744u || id >= kTailStart;
        if (tier == 2u) return id < 148288u || id >= kTailStart;
        return true;
      };
      auto better = [](float sa, U32 ia, float sb, U32 ib) -> bool {
        return sa > sb || (sa == sb && ia < ib);
      };

      ms_buf.write(std::as_bytes(std::span(ms_logits)));

      if (phase == 0) {
        std::vector<SelectorTestParams> sp_vec(
            batch_size, SelectorTestParams{
                            .vocab = kFullVocab,
                            .hidden = kHidden,
                            .rank = 64u,
                            .top_k = kTopK,
                            .blocks = (kFullVocab + 255u) / 256u,
                            .groups = ((kFullVocab + 255u) / 256u + 31u) / 32u,
                            .width = kWidth});
        const auto sp_b = std::as_bytes(std::span(sp_vec));
        const auto msp_b = std::as_bytes(std::span(&msp, 1));
        std::vector<std::byte> sp_bytes(sp_b.begin(), sp_b.end());
        std::vector<std::byte> msp_bytes(msp_b.begin(), msp_b.end());

        const MetalDispatchSize g1{.width = kChunks * 256u,
                                   .height = U64(batch_size) * 7u};
        const MetalDispatchSize g2{.width = kChunks,
                                   .height = U64(batch_size) * 7u};

        Encoder em(context, libraries, rows,
                   std::string("wid1.sel.ms.") + tag);
        auto &s1 = em.emit(
            "dflash_forward",
            "omlx_m5_selector_topk16_stage1_batched_multispan", g1,
            {.width = 256u},
            {Ref{&ms_buf, 0, ms_buf.size()}, Ref{&pids, 0, pids.size()},
             Ref{&psc, 0, psc.size()}});
        em.dynamic(s1, 3, sp_bytes);
        cached_msp_off = em.dynamic(s1, 4, msp_bytes);
        auto &s2 = em.emit(
            "dflash_forward", "omlx_m5_selector_topk16_stage2_batched", g2,
            {.width = kChunks},
            {Ref{&pids, 0, pids.size()}, Ref{&psc, 0, psc.size()},
             Ref{&out_ids, 0, out_ids.size()}, Ref{&out_sc, 0, out_sc.size()}});
        em.dynamic(s2, 4, sp_bytes);
        local_prof = em.finish();
      } else {
        std::memcpy(local_prof.parameter_data.data() + cached_msp_off, &msp,
                    sizeof(msp));
        local_prof.parameters.write("step", local_prof.parameter_data);
      }

      const std::array calls = {MetalCommandInvocation{
          .plan = &local_prof.plan,
          .bindings = local_prof.bindings,
          .parameters = &local_prof.parameters}};
      static_cast<void>(context.execute_batch(calls));

      const auto got_i = out_ids.read(0, out_ids.size());
      const auto got_s = out_sc.read(0, out_sc.size());
      for (U32 b = 0; b < batch_size; ++b) {
        for (U32 lr = 1u; lr < kWidth; ++lr) {
          const U32 r = b * kWidth + lr;
          std::array<float, kTopK> best_s{};
          std::array<U32, kTopK> best_i{};
          best_s.fill(-INFINITY);
          best_i.fill(0xffffffffu);
          for (U32 id = 0; id < kFullVocab; ++id) {
            if (!in_slot_tier(cur_tiers[b], id)) continue;
            const std::uint16_t raw = full_logits[U64(r) * kFullVocab + id];
            const float val = std::bit_cast<float>(U32(raw) << 16u);
            if (!better(val, id, best_s[kTopK - 1u], best_i[kTopK - 1u]))
              continue;
            U32 pos = kTopK - 1u;
            while (pos > 0u && better(val, id, best_s[pos - 1u], best_i[pos - 1u])) {
              best_s[pos] = best_s[pos - 1u];
              best_i[pos] = best_i[pos - 1u];
              --pos;
            }
            best_s[pos] = val;
            best_i[pos] = id;
          }
          for (U32 k = 0; k < kTopK; ++k) {
            const U64 idx = U64(r) * kTopK + k;
            U32 id_g = 0;
            float sc_g = 0.0f;
            std::memcpy(&id_g, got_i.data() + idx * 4ULL, 4);
            std::memcpy(&sc_g, got_s.data() + idx * 4ULL, 4);
            if (id_g != best_i[k] || sc_g != best_s[k]) {
              std::cerr << "WI-D1 selector mismatch " << tag << "." << subtag
                        << " b=" << b << " tier=" << cur_tiers[b] << " lr=" << lr
                        << " k=" << k << " exp=(" << best_i[k] << "," << best_s[k]
                        << ") got=(" << id_g << "," << sc_g << ")\n";
              return false;
            }
          }
        }
      }
    }
    return true;
  };

  const std::array<U32, 8> perm_b4{3u, 1u, 1u, 2u, 0u, 0u, 0u, 0u};
  if (!run_ms_sel_case("b4_t1_t2", 4u, {1u, 2u, 1u, 2u, 0u, 0u, 0u, 0u}))
    return false;
  if (!run_ms_sel_case("b4_t1_f", 4u, {1u, 3u, 1u, 1u, 0u, 0u, 0u, 0u}))
    return false;
  if (!run_ms_sel_case("b4_t2_f", 4u, {2u, 3u, 2u, 2u, 0u, 0u, 0u, 0u}))
    return false;
  if (!run_ms_sel_case("b4_all3_perm", 4u, {1u, 3u, 2u, 1u, 0u, 0u, 0u, 0u},
                       &perm_b4))
    return false;
  if (!run_ms_sel_case("b8_t1_t2", 8u, {1u, 2u, 1u, 1u, 2u, 1u, 2u, 1u}))
    return false;
  if (!run_ms_sel_case("b8_t1_f", 8u, {1u, 1u, 3u, 1u, 1u, 1u, 1u, 1u}))
    return false;
  if (!run_ms_sel_case("b8_t2_f", 8u, {2u, 3u, 2u, 2u, 3u, 2u, 2u, 2u}))
    return false;
  if (!run_ms_sel_case("b8_all3", 8u, {1u, 2u, 3u, 2u, 1u, 3u, 2u, 3u}))
    return false;
  report["wi_d1_multispan_selector_passed"] = true;
  return true;
}

bool run_stage5c_s1b_bench(const MetalContext &context,
                           const std::filesystem::path &libraries,
                           Json &report) {
  using namespace omlx::m5::detail::forward;
  constexpr U32 kFullVocab = 248320u;
  constexpr U32 kTailStart = 248000u;
  constexpr U32 kTailN = 320u;
  constexpr U32 kHidden = 2048u;
  constexpr U32 kGroups = kHidden / 64u;
  constexpr U32 kBn = 32u;
  constexpr U32 kTiles = kFullVocab / kBn;
  constexpr U32 kWidth = 8u;
  constexpr U32 kTopK = 16u;
  constexpr U32 kChunks = 64u;
  constexpr U32 kMaxB = 8u;
  constexpr U32 kMaxRows = kMaxB * kWidth;
  constexpr int kWarmup = 5;
  constexpr int kIters = 50;

  const U32 gpu_cores =
      std::max<U32>(1u, omlx::m5::detail::resolve_silicon_tuning(context).gpu_cores);
  const bool nax_ok = affine_nax_runtime_eligible(context, libraries);
  report["device"] = context.capabilities().device_name;
  report["gpu_cores"] = gpu_cores;
  report["nax_eligible"] = nax_ok;
  report["hidden"] = kHidden;
  report["vocab"] = kFullVocab;
  report["warmup_iters"] = kWarmup;
  report["timed_iters"] = kIters;
  if (!nax_ok) {
    report["skipped"] = "affine_nax_runtime_eligible is false";
    return true;
  }

  // Exact Qwen4-35B-A3B Q4 g64 bn=32 lm_head geometry (~242.5 MiB codes + ~30.3 MiB sb_tiled).
  const U64 code_bytes = U64(kTiles) * kGroups * 1024ULL;
  const U64 sb_words = U64(kFullVocab) * kGroups;
  std::vector<std::uint8_t> codes_host(code_bytes);
  // Fast deterministic PRNG fill (chunked uint64 writes).
  {
    auto *p64 = reinterpret_cast<std::uint64_t *>(codes_host.data());
    const std::size_t n64 = codes_host.size() / 8u;
    std::uint64_t s = 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = 0; i < n64; ++i) {
      s ^= s << 13;
      s ^= s >> 7;
      s ^= s << 17;
      p64[i] = s;
    }
  }
  std::vector<U32> sb_tiled_host(sb_words);
  for (U32 tile = 0; tile < kTiles; ++tile) {
    for (U32 g = 0; g < kGroups; ++g) {
      const U64 base = U64(tile) * kGroups * kBn + U64(g) * kBn;
      for (U32 inner = 0; inner < kBn; ++inner) {
        const U32 col = tile * kBn + inner;
        const float sc = 0.015f + 0.002f * float((col + g * 7u) % 11u);
        const float bi = -0.08f + 0.01f * float((col * 3u + g) % 17u);
        sb_tiled_host[base + inner] =
            U32(float_to_bf16(sc)) | (U32(float_to_bf16(bi)) << 16u);
      }
    }
  }
  auto codes_buf = context.upload(std::as_bytes(std::span(codes_host)));
  auto sb_tiled_buf = context.upload(std::as_bytes(std::span(sb_tiled_host)));
  codes_host.clear();
  codes_host.shrink_to_fit();
  sb_tiled_host.clear();
  sb_tiled_host.shrink_to_fit();

  std::vector<std::uint16_t> x_host(U64(kMaxRows) * kHidden);
  for (U32 r = 0; r < kMaxRows; ++r) {
    for (U32 k = 0; k < kHidden; ++k) {
      const float val = std::sin(0.031f * float(r + 1u) * float((k % 64u) + 1u) +
                                 0.007f * float(k)) *
                        0.25f;
      x_host[U64(r) * kHidden + k] = float_to_bf16(val);
    }
  }
  auto x_buf = context.upload(std::as_bytes(std::span(x_host)));
  auto x_compact_buf = context.make_buffer(U64(kMaxRows) * kHidden * 2ULL);
  auto xs_buf = context.make_buffer(U64(kMaxRows) * kGroups * 4ULL);
  auto logits_off_buf = context.make_buffer(U64(kMaxRows) * kFullVocab * 2ULL);
  auto logits_on_buf = context.make_buffer(U64(kMaxRows) * kFullVocab * 2ULL);
  auto pids_buf = context.make_buffer(U64(kMaxRows) * kChunks * kTopK * 4ULL);
  auto psc_buf = context.make_buffer(pids_buf.size());
  auto out_ids_off_buf = context.make_buffer(U64(kMaxRows) * kTopK * 4ULL);
  auto out_sc_off_buf = context.make_buffer(out_ids_off_buf.size());
  auto out_ids_on_buf = context.make_buffer(U64(kMaxRows) * kTopK * 4ULL);
  auto out_sc_on_buf = context.make_buffer(out_ids_on_buf.size());

  TiledAffineWeight tw{};
  tw.codes = Ref{&codes_buf, 0, codes_buf.size()};
  tw.sb_tiled = Ref{&sb_tiled_buf, 0, sb_tiled_buf.size()};
  tw.n = kFullVocab;
  tw.k = kHidden;
  tw.bn = kBn;
  tw.padded_n = kFullVocab;
  tw.split_k = 2u;
  tw.bits = 4u;
  tw.group_size = 64u;

  struct BenchCase {
    const char *tag;
    U32 B;
    std::array<U32, 8> tiers; // 1=Tier1, 2=Tier2, 3=Full
  };
  const std::array<BenchCase, 5> cases{{
      {"b4_3t1_1t2", 4u, {1u, 1u, 1u, 2u, 0u, 0u, 0u, 0u}},
      {"b4_3t1_1f", 4u, {1u, 1u, 1u, 3u, 0u, 0u, 0u, 0u}},
      {"b8_6t1_2t2", 8u, {1u, 1u, 1u, 2u, 1u, 1u, 1u, 2u}},
      {"b8_7t1_1f", 8u, {1u, 1u, 1u, 1u, 1u, 1u, 1u, 3u}},
      {"b8_5t1_2t2_1f", 8u, {1u, 2u, 1u, 3u, 1u, 2u, 1u, 1u}},
  }};

  auto summarize = [](std::vector<double> samples) -> Json {
    std::sort(samples.begin(), samples.end());
    double sum = 0.0;
    for (double v : samples) {
      sum += v;
    }
    const std::size_t n = samples.size();
    const double med = (n % 2u == 1u)
                           ? samples[n / 2u]
                           : 0.5 * (samples[n / 2u - 1u] + samples[n / 2u]);
    const double p10 = samples[std::min(n - 1u, (n * 10u) / 100u)];
    const double p90 = samples[std::min(n - 1u, (n * 90u) / 100u)];
    return {{"median_ms", med},
            {"mean_ms", sum / double(n)},
            {"p10_ms", p10},
            {"p90_ms", p90}};
  };

  auto sample_ms = [](const MetalSubmission &sub) -> double {
    return (sub.timing.gpu_ms > 0.0) ? sub.timing.gpu_ms : sub.timing.wall_ms;
  };

  Json case_results = Json::array();
  bool all_ok = true;
  for (const auto &bc : cases) {
    U32 n1 = 0u, n2 = 0u, n3 = 0u;
    U32 max_tier = 1u;
    for (U32 b = 0; b < bc.B; ++b) {
      max_tier = std::max(max_tier, bc.tiers[b]);
      if (bc.tiers[b] == 1u) {
        ++n1;
      } else if (bc.tiers[b] == 2u) {
        ++n2;
      } else {
        ++n3;
      }
    }
    const U32 total_rows = bc.B * kWidth;
    const bool has_3 = (n1 > 0u && n2 > 0u && n3 > 0u);
    const U32 base_prefix = (n1 > 0u) ? 95744u : 148288u;
    const U32 base_active = base_prefix + kTailN;
    const U32 ext1_count =
        has_3 ? (n2 + n3) : ((n1 > 0u && n2 > 0u) ? n2 : n3);
    const U32 ext2_count = has_3 ? n3 : 0u;
    const U32 span1_start = (n1 == 0u) ? 148288u : 95744u;
    const U32 span1_n = has_3 ? 52544u
                              : ((n1 == 0u) ? 99712u
                                            : ((n3 > 0u) ? 152256u : 52544u));
    const U32 span2_start = 148288u;
    const U32 span2_n = has_3 ? 99712u : 0u;
    const U32 rows1 = 7u * ext1_count;
    const U32 rows2 = 7u * ext2_count;

    const U64 span0_bytes = U64(total_rows) * base_active * 2ULL;
    const U64 off1_bytes = (span0_bytes + 255ULL) & ~255ULL;
    const U64 span1_bytes = U64(rows1) * span1_n * 2ULL;
    const U64 off2_bytes = (off1_bytes + span1_bytes + 255ULL) & ~255ULL;
    const U64 span2_bytes = U64(rows2) * span2_n * 2ULL;

    DFlashCompactHeadRowsTestParams ghp{.count = ext1_count, .h = kHidden};
    SelectorMultiSpanTestParams msp{
        .span0_active = base_active,
        .span0_prefix_n = base_prefix,
        .span0_tail_start = kTailStart,
        .span1_elem_off = U32(off1_bytes / 2ULL),
        .span1_vocab_start = span1_start,
        .span1_n = span1_n,
        .span2_elem_off = has_3 ? U32(off2_bytes / 2ULL) : 0u,
        .span2_vocab_start = has_3 ? span2_start : 0u,
        .span2_n = span2_n,
    };
    U32 ci = 0u;
    if (has_3) {
      for (U32 b = 0; b < bc.B; ++b) {
        if (bc.tiers[b] == 3u) {
          ghp.src_slots[ci] = b;
          msp.slot_span_count[b] = 3u;
          msp.slot_compact_idx[b] = ci++;
        }
      }
      for (U32 b = 0; b < bc.B; ++b) {
        if (bc.tiers[b] == 2u) {
          ghp.src_slots[ci] = b;
          msp.slot_span_count[b] = 2u;
          msp.slot_compact_idx[b] = ci++;
        } else if (bc.tiers[b] == 1u) {
          msp.slot_span_count[b] = 1u;
          msp.slot_compact_idx[b] = 0u;
        }
      }
    } else {
      const U32 base_tier = (n1 > 0u) ? 1u : 2u;
      for (U32 b = 0; b < bc.B; ++b) {
        if (bc.tiers[b] > base_tier) {
          ghp.src_slots[ci] = b;
          msp.slot_span_count[b] = 2u;
          msp.slot_compact_idx[b] = ci++;
        } else {
          msp.slot_span_count[b] = 1u;
          msp.slot_compact_idx[b] = 0u;
        }
      }
    }

    const Ref x_ref{&x_buf, 0, U64(total_rows) * kHidden * 2ULL};
    const Ref xc_ref{&x_compact_buf, 0, U64(rows1) * kHidden * 2ULL};
    const Ref xs_ref{&xs_buf, 0, xs_buf.size()};
    const Ref y_off_ref{&logits_off_buf, 0, logits_off_buf.size()};
    const Ref y_on_ref{&logits_on_buf, 0, logits_on_buf.size()};
    const Ref pids_ref{&pids_buf, 0, pids_buf.size()};
    const Ref psc_ref{&psc_buf, 0, psc_buf.size()};
    const Ref oid_off_ref{&out_ids_off_buf, 0, out_ids_off_buf.size()};
    const Ref osc_off_ref{&out_sc_off_buf, 0, out_sc_off_buf.size()};
    const Ref oid_on_ref{&out_ids_on_buf, 0, out_ids_on_buf.size()};
    const Ref osc_on_ref{&out_sc_on_buf, 0, out_sc_on_buf.size()};

    std::vector<SelectorTestParams> sp_vec(
        bc.B, SelectorTestParams{
                  .vocab = kFullVocab,
                  .hidden = kHidden,
                  .rank = 64u,
                  .top_k = kTopK,
                  .blocks = (kFullVocab + 255u) / 256u,
                  .groups = ((kFullVocab + 255u) / 256u + 31u) / 32u,
                  .width = kWidth});
    const auto sp_b = std::as_bytes(std::span(sp_vec));
    const std::vector<std::byte> sp_bytes(sp_b.begin(), sp_b.end());
    const auto ghp_b = std::as_bytes(std::span(&ghp, 1));
    const std::vector<std::byte> ghp_bytes(ghp_b.begin(), ghp_b.end());
    const auto msp_b = std::as_bytes(std::span(&msp, 1));
    const std::vector<std::byte> msp_bytes(msp_b.begin(), msp_b.end());

    const MetalDispatchSize g1{.width = kChunks * 256u,
                               .height = U64(bc.B) * 7u};
    const MetalDispatchSize g2{.width = kChunks, .height = U64(bc.B) * 7u};

    auto encode_off_head = [&](Encoder &e) -> bool {
      if (max_tier == 2u) {
        return linear_affine_nax_twospan(e, tw, x_ref, xs_ref, y_off_ref,
                                         148288u, kTailStart, kTailN,
                                         total_rows, gpu_cores);
      }
      linear_affine_nax(e, tw, x_ref, xs_ref, y_off_ref, total_rows, gpu_cores);
      return true;
    };

    auto encode_on_head = [&](Encoder &e) -> bool {
      const U64 gw = kHidden >> 2u;
      auto &gh = e.emit("dflash_forward", "omlx_m5_dflash_gather_head_rows",
                        {.width = gw, .height = U64(rows1)},
                        {.width = std::min<U64>(gw, 256ULL), .height = 1ULL},
                        {x_ref, xc_ref});
      e.dynamic(gh, 2, ghp_bytes);
      const Ref y0{&logits_on_buf, 0, span0_bytes};
      const Ref y1{&logits_on_buf, off1_bytes, span1_bytes};
      bool ok = linear_affine_nax_twospan(e, tw, x_ref, xs_ref, y0,
                                          base_prefix, kTailStart, kTailN,
                                          total_rows, gpu_cores);
      ok = ok && linear_affine_nax_twospan(e, tw, xc_ref, xs_ref, y1, 0u,
                                           span1_start, span1_n, rows1,
                                           gpu_cores);
      if (rows2 > 0u) {
        const Ref y2{&logits_on_buf, off2_bytes, span2_bytes};
        ok = ok && linear_affine_nax_twospan(e, tw, xc_ref, xs_ref, y2, 0u,
                                             span2_start, span2_n, rows2,
                                             gpu_cores);
      }
      return ok;
    };

    // Build 4 ICB profiles matching production dflash_forward.cpp replay_icb.
    Encoder e_off_full(context, libraries, total_rows,
                       std::string("s5c.off.full.") + bc.tag);
    if (!encode_off_head(e_off_full)) {
      report["error"] = std::string("encode_off_head failed for ") + bc.tag;
      return false;
    }
    if (max_tier == 2u) {
      const SelectorTwoSpanTestParams tsp{
          .active_vocab = 148288u + kTailN,
          .prefix_n = 148288u,
          .tail_start = kTailStart,
          .pad = 0u};
      const auto tsp_b = std::as_bytes(std::span(&tsp, 1));
      const std::vector<std::byte> tsp_bytes(tsp_b.begin(), tsp_b.end());
      auto &s1 = e_off_full.emit(
          "dflash_forward", "omlx_m5_selector_topk16_stage1_batched_twospan",
          g1, {.width = 256u}, {y_off_ref, pids_ref, psc_ref});
      e_off_full.dynamic(s1, 3, sp_bytes);
      e_off_full.dynamic(s1, 4, tsp_bytes);
      auto &s2 = e_off_full.emit(
          "dflash_forward", "omlx_m5_selector_topk16_stage2_batched_twospan",
          g2, {.width = kChunks},
          {pids_ref, psc_ref, oid_off_ref, osc_off_ref});
      e_off_full.dynamic(s2, 4, sp_bytes);
      e_off_full.dynamic(s2, 5, tsp_bytes);
    } else {
      auto &s1 = e_off_full.emit(
          "dflash_forward", "omlx_m5_selector_topk16_stage1_batched", g1,
          {.width = 256u}, {y_off_ref, pids_ref, psc_ref});
      e_off_full.dynamic(s1, 3, sp_bytes);
      auto &s2 = e_off_full.emit(
          "dflash_forward", "omlx_m5_selector_topk16_stage2_batched", g2,
          {.width = kChunks}, {pids_ref, psc_ref, oid_off_ref, osc_off_ref});
      e_off_full.dynamic(s2, 4, sp_bytes);
    }
    auto p_off_full = e_off_full.finish();
    ensure_profile_icb(context, p_off_full);

    Encoder e_on_full(context, libraries, total_rows,
                      std::string("s5c.on.full.") + bc.tag);
    if (!encode_on_head(e_on_full)) {
      report["error"] = std::string("encode_on_head failed for ") + bc.tag;
      return false;
    }
    {
      auto &s1 = e_on_full.emit(
          "dflash_forward", "omlx_m5_selector_topk16_stage1_batched_multispan",
          g1, {.width = 256u}, {y_on_ref, pids_ref, psc_ref});
      e_on_full.dynamic(s1, 3, sp_bytes);
      e_on_full.dynamic(s1, 4, msp_bytes);
      auto &s2 = e_on_full.emit(
          "dflash_forward", "omlx_m5_selector_topk16_stage2_batched", g2,
          {.width = kChunks}, {pids_ref, psc_ref, oid_on_ref, osc_on_ref});
      e_on_full.dynamic(s2, 4, sp_bytes);
    }
    auto p_on_full = e_on_full.finish();
    ensure_profile_icb(context, p_on_full);

    Encoder e_off_head(context, libraries, total_rows,
                       std::string("s5c.off.head.") + bc.tag);
    if (!encode_off_head(e_off_head)) {
      return false;
    }
    auto p_off_head = e_off_head.finish();
    ensure_profile_icb(context, p_off_head);

    Encoder e_on_head(context, libraries, total_rows,
                      std::string("s5c.on.head.") + bc.tag);
    if (!encode_on_head(e_on_head)) {
      return false;
    }
    auto p_on_head = e_on_head.finish();
    ensure_profile_icb(context, p_on_head);

    // 0-bit Top-16 parity check on all slots with tier == max_tier.
    static_cast<void>(context.replay_icb(*p_off_full.icb));
    static_cast<void>(context.replay_icb(*p_on_full.icb));
    const auto off_i = out_ids_off_buf.read(0, out_ids_off_buf.size());
    const auto off_s = out_sc_off_buf.read(0, out_sc_off_buf.size());
    const auto on_i = out_ids_on_buf.read(0, out_ids_on_buf.size());
    const auto on_s = out_sc_on_buf.read(0, out_sc_on_buf.size());
    U32 parity_mismatches = 0u;
    for (U32 b = 0; b < bc.B; ++b) {
      if (bc.tiers[b] != max_tier) {
        continue;
      }
      for (U32 lr = 1u; lr < kWidth; ++lr) {
        const U32 r = b * kWidth + lr;
        for (U32 k = 0; k < kTopK; ++k) {
          const U64 idx = U64(r) * kTopK + k;
          U32 id_off = 0, id_on = 0;
          float sc_off = 0.0f, sc_on = 0.0f;
          std::memcpy(&id_off, off_i.data() + idx * 4ULL, 4);
          std::memcpy(&id_on, on_i.data() + idx * 4ULL, 4);
          std::memcpy(&sc_off, off_s.data() + idx * 4ULL, 4);
          std::memcpy(&sc_on, on_s.data() + idx * 4ULL, 4);
          if (id_off != id_on ||
              std::bit_cast<U32>(sc_off) != std::bit_cast<U32>(sc_on)) {
            ++parity_mismatches;
            if (parity_mismatches <= 4u) {
              std::cerr << "S5C parity mismatch " << bc.tag << " b=" << b
                        << " lr=" << lr << " k=" << k << " off=(" << id_off
                        << "," << sc_off << ") on=(" << id_on << "," << sc_on
                        << ")\n";
            }
          }
        }
      }
    }
    if (parity_mismatches != 0u) {
      all_ok = false;
    }

    // Warmup & alternating timed GPU-timestamp iterations for full (lm_head + selector).
    for (int it = 0; it < kWarmup; ++it) {
      static_cast<void>(context.replay_icb(*p_off_full.icb));
      static_cast<void>(context.replay_icb(*p_on_full.icb));
    }
    std::vector<double> off_full_ms, on_full_ms;
    off_full_ms.reserve(kIters);
    on_full_ms.reserve(kIters);
    for (int it = 0; it < kIters; ++it) {
      if ((it & 1) == 0) {
        off_full_ms.push_back(sample_ms(context.replay_icb(*p_off_full.icb)));
        on_full_ms.push_back(sample_ms(context.replay_icb(*p_on_full.icb)));
      } else {
        on_full_ms.push_back(sample_ms(context.replay_icb(*p_on_full.icb)));
        off_full_ms.push_back(sample_ms(context.replay_icb(*p_off_full.icb)));
      }
    }

    // Warmup & alternating timed GPU-timestamp iterations for head_only.
    for (int it = 0; it < kWarmup; ++it) {
      static_cast<void>(context.replay_icb(*p_off_head.icb));
      static_cast<void>(context.replay_icb(*p_on_head.icb));
    }
    std::vector<double> off_head_ms, on_head_ms;
    off_head_ms.reserve(kIters);
    on_head_ms.reserve(kIters);
    for (int it = 0; it < kIters; ++it) {
      if ((it & 1) == 0) {
        off_head_ms.push_back(sample_ms(context.replay_icb(*p_off_head.icb)));
        on_head_ms.push_back(sample_ms(context.replay_icb(*p_on_head.icb)));
      } else {
        on_head_ms.push_back(sample_ms(context.replay_icb(*p_on_head.icb)));
        off_head_ms.push_back(sample_ms(context.replay_icb(*p_off_head.icb)));
      }
    }

    const Json off_full_s = summarize(off_full_ms);
    const Json on_full_s = summarize(on_full_ms);
    const Json off_head_s = summarize(off_head_ms);
    const Json on_head_s = summarize(on_head_ms);
    const double off_fm = off_full_s["median_ms"].get<double>();
    const double on_fm = on_full_s["median_ms"].get<double>();
    const double off_hm = off_head_s["median_ms"].get<double>();
    const double on_hm = on_head_s["median_ms"].get<double>();
    case_results.push_back({
        {"tag", bc.tag},
        {"B", bc.B},
        {"parity_mismatches", parity_mismatches},
        {"total_off", off_full_s},
        {"total_on", on_full_s},
        {"total_speedup_pct", (off_fm - on_fm) / off_fm * 100.0},
        {"head_off", off_head_s},
        {"head_on", on_head_s},
        {"head_speedup_pct", (off_hm - on_hm) / off_hm * 100.0},
    });
  }
  report["cases"] = case_results;
  return all_ok;
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--narrow-vocab-only") {
      auto context = MetalContext::create();
      Json report = {{"suite", "stage2_narrow_vocab"}};
      const bool ok =
          run_stage2_narrow_vocab_tests(context, std::filesystem::path(argv[2]), report);
      report["passed"] = ok;
      std::cout << report.dump(2) << '\n';
      return ok ? 0 : 1;
    }
    if (argc == 3 && std::string_view(argv[1]) == "--bench-s1b") {
      auto context = MetalContext::create();
      Json report = {{"suite", "stage5c_s1b_bench"}};
      const bool ok =
          run_stage5c_s1b_bench(context, std::filesystem::path(argv[2]), report);
      report["passed"] = ok;
      std::cout << report.dump(2) << '\n';
      return ok ? 0 : 1;
    }
    if (argc < 4 || argc > 6)
      throw std::invalid_argument(
          "dflash_forward_tests TARGET_FIXTURES DRAFT_FIXTURE LIBRARIES [--row-exact]");
    bool row_exact=false,position=false;
    for(int i=4;i<argc;++i) {
      if(std::string_view(argv[i])=="--row-exact")row_exact=true;
      else if(std::string_view(argv[i])=="--position-coupled")position=true;
      else throw std::invalid_argument("unknown draft numeric/sampling policy");
    }
    Json traces = Json::array();
    Json report = {{"cases", Json::array()}, {"replay_cases", 0}};
    bool passed = true;
    auto context = MetalContext::create();
    const auto root = std::filesystem::path(argv[1]) / "affine";
    auto artifact = ArtifactModel::open(root / "model.omlxm5", true);
    auto weights = materialize_model(
        artifact, plan_model_materialization(artifact, context), context);
    auto config = load_qwen_model_config(root / "source/config.json");
    auto layers = build_qwen_layer_catalog(artifact, config, 2048, 64);
    const std::array<std::uint32_t, 2> taps{0, 1};
    QwenForward target(context, weights, layers, config, 2048, argv[3], taps,
                       false, true);
    auto draft_artifact = ArtifactModel::open(
        std::filesystem::path(argv[2]) / "model.omlxm5", true);
    auto draft_config = load_dflash2_model_config(
        std::filesystem::path(argv[2]) / "source/config.json");
    auto valid = validate_dflash2_artifact(draft_artifact, draft_config, false);
    if (valid.shared_embedding_present || valid.proposal_head_present)
      throw std::runtime_error("fixture contains copied target weights");
    auto draft_weights = materialize_model(
        draft_artifact,
        plan_model_materialization(draft_artifact, context,
                                   {.components = {ModelComponent::speculative},
                                    .require_verified_payload = true}),
        context);
    auto test_features = context.make_buffer(4096 * 256 * 2);
    const auto before_draft = context.registry_stats();
    const auto contract = position ? SamplingContract::PositionCoupledV1
                                   : SamplingContract::LegacyRejectionV1;
    const auto skey = [&](float temp, std::uint64_t seed) {
      return SamplingCouplingKey{
          .seed = seed,
          .purpose = position ? target_sampling_purpose : draft_sampling_purpose,
          .temperature = temp,
          .contract = contract,
      };
    };
    DFlashForward draft(context, draft_weights, draft_config, 4096,
                        target.embedding_weight(), target.head_weight(),
                        test_features, argv[3], false,
                        row_exact ? LinearNumericPolicy::RowExactPortableV1
                                  : LinearNumericPolicy::Legacy,
                        contract);
    const auto installed = context.registry_stats();
    const auto draft_memory = plan_dflash_forward_memory(draft_config, 4096);
    const auto numeric_profile = draft.inspect_profile();
    if (row_exact) {
      if (numeric_profile.numeric_contract_id != "linear_row_exact_portable_v1" ||
          numeric_profile.weights.empty() || numeric_profile.whole_program_row_exact_qualified)
        throw std::runtime_error("draft row-exact metadata scope invalid");
      for (const auto &r:numeric_profile.weights) {
        const bool valid_source =
            r.source == "row_exact_portable_v1" ||
            r.source == "bf16_nax_m5_v1" ||
            r.source == "mxfp4_nax_m5_v1" ||
            r.source == "affine_nax_m5_v1";
        const bool valid_lib =
            r.library == "row_exact" ||
            r.library == "bf16_nax" ||
            r.library == "mxfp4_nax" ||
            r.library == "affine_nax";
        if (!r.row_exact_eligible || r.row_exact_group.empty() ||
            !valid_source || !valid_lib)
          throw std::runtime_error("draft real installer bypassed row-exact selector");
      }
    }
    report["linear_numeric_contract_id"] = numeric_profile.numeric_contract_id;
    report["row_exact_installer_checked"] = row_exact;
    report["whole_program_row_exact_qualified"] = false;
    report["sampling_contract_id"]=numeric_profile.sampling_contract_id;
    if (installed.current_buffer_bytes - before_draft.current_buffer_bytes !=
        draft_memory.buffer_bytes() + installed.dynamic_parameter_bytes -
            before_draft.dynamic_parameter_bytes)
      throw std::runtime_error("draft buffer plan differs from allocations");
    Json oracle;
    std::ifstream(std::filesystem::path(argv[2]) / "oracle.json") >> oracle;
    for (const auto &test : oracle.at("cases")) {
      // Each oracle case owns a different target feature history. Incremental
      // reuse is valid only within one continuous request.
      draft.reset();
      auto features = flatten(test.at("features"));
      std::vector<std::uint16_t> raw(features.size());
      for (size_t i = 0; i < raw.size(); ++i)
        raw[i] = std::bit_cast<std::uint32_t>(features[i]) >> 16;
      test_features.write(std::as_bytes(std::span(raw)));
      auto cpu = draft.propose(7, test.at("context"), test.at("k"),
                               skey(0.0F, 123), false, true, true);
      auto direct = draft.propose(7, test.at("context"), test.at("k"),
                                  skey(0.0F, 123), false, true);
      auto icb = draft.propose(7, test.at("context"), test.at("k"),
                               skey(0.0F, 123), true, true);
      if (direct.hidden != icb.hidden || direct.logits != icb.logits ||
          direct.selection.tokens != icb.selection.tokens ||
          direct.selection.tokens != cpu.selection.tokens ||
          direct.selection.steps.size() != cpu.selection.steps.size() ||
          !direct.gpu_selector)
        throw std::runtime_error("draft ICB/direct mismatch");
      for (std::size_t i = 0; i < direct.selection.steps.size(); ++i) {
        if (direct.selection.steps[i].candidate_ids !=
                cpu.selection.steps[i].candidate_ids ||
            direct.selection.steps[i].probabilities.size() !=
                cpu.selection.steps[i].probabilities.size())
          throw std::runtime_error("GPU greedy selector differs from CPU");
        for (std::size_t j = 0;
             j < direct.selection.steps[i].probabilities.size(); ++j) {
          const float lhs = direct.selection.steps[i].probabilities[j];
          const float rhs = cpu.selection.steps[i].probabilities[j];
          if (!std::isfinite(lhs) || !std::isfinite(rhs) ||
              !(std::abs(lhs - rhs) <= 2e-6f))
            throw std::runtime_error("GPU greedy selector probability drift");
        }
      }
      auto hidden = compare(direct.hidden, flatten(test.at("hidden"))),
           logits = compare(direct.logits, flatten(test.at("logits")));
      auto expected = test.at("proposals").get<std::vector<std::int32_t>>();
      passed &=
          hidden.at("passed").get<bool>() && logits.at("passed").get<bool>();
      for (float temperature : {0.0F, 0.7F}) {
        auto selected = temperature == 0
                            ? direct
                            : draft.propose(7, test.at("context"), test.at("k"),
                                            skey(temperature, 123), true, true);
        auto reference =
            temperature == 0
                ? cpu
                : draft.propose(7, test.at("context"), test.at("k"),
                                skey(temperature, 123), true, true, true);
        if (selected.selection.tokens != reference.selection.tokens ||
            selected.selection.steps.size() != reference.selection.steps.size())
          throw std::runtime_error("GPU conditional selector token mismatch");
        for (std::size_t i = 0; i < selected.selection.steps.size(); ++i) {
          const auto &a = selected.selection.steps[i];
          const auto &b = reference.selection.steps[i];
          if (a.candidate_ids != b.candidate_ids ||
              a.probabilities.size() != b.probabilities.size())
            throw std::runtime_error("GPU conditional selector top-k mismatch");
          for (std::size_t j = 0; j < a.probabilities.size(); ++j)
            if (!std::isfinite(a.probabilities[j]) ||
                !std::isfinite(b.probabilities[j]) ||
                !(std::abs(a.probabilities[j] - b.probabilities[j]) <= 2e-6f))
              throw std::runtime_error("GPU conditional q differs from CPU");
        }
        Json steps = Json::array();
        for (const auto &step : selected.selection.steps)
          steps.push_back({{"token", step.token},
                           {"ids", step.candidate_ids},
                           {"probabilities", step.probabilities}});
        traces.push_back({{"context", test.at("context")},
                          {"k", test.at("k")},
                          {"temperature", temperature},
                          {"hidden", selected.hidden},
                          {"logits", selected.logits},
                          {"steps", steps}});
      }
      report["cases"].push_back(
          {{"context", test.at("context")},
           {"k", test.at("k")},
           {"hidden", hidden},
           {"logits", logits},
           {"proposal_parity", direct.selection.tokens == expected},
           {"actual_proposals", direct.selection.tokens},
           {"expected_proposals", expected},
           {"dispatches", direct.draft_dispatches}});
    }
    // One continuous feature history: growing prefixes must reuse previously
    // committed rows, while a fresh materialization must be bit-exact.
    std::vector<std::uint16_t> stable_features(4096 * 256);
    for (std::size_t i = 0; i < stable_features.size(); ++i) {
      const float value = float(int((i * 17U) % 257U) - 128) / 1024.0F;
      stable_features[i] = std::bit_cast<std::uint32_t>(value) >> 16;
    }
    test_features.write(std::as_bytes(std::span(stable_features)));
    draft.reset();
    report["p03_compact_cases"] = Json::array();
    for (unsigned k = 1; k <= 7; ++k)
      for (float temperature : {0.0F, 0.7F}) {
        const auto seed = 123U + 17U * k;
        const auto cpu =
            draft.propose(7, 33, k, skey(temperature, seed), true, true, true);
        const auto gpu = draft.propose(7, 33, k, skey(temperature, seed));
        if (!gpu.hidden.empty() || !gpu.logits.empty() || !gpu.gpu_selector ||
            gpu.compact_cpu_fallback ||
            gpu.selection.tokens != cpu.selection.tokens ||
            gpu.selection.steps.size() != cpu.selection.steps.size() ||
            gpu.host_read_bytes >= cpu.host_read_bytes)
          throw std::runtime_error("P03 compact GPU selector boundary");
        for (std::size_t row = 0; row < gpu.selection.steps.size(); ++row) {
          const auto &a = gpu.selection.steps[row];
          const auto &b = cpu.selection.steps[row];
          if (a.candidate_ids != b.candidate_ids)
            throw std::runtime_error("P03 compact top-k IDs changed");
          for (std::size_t index = 0; index < a.probabilities.size(); ++index)
            if (!std::isfinite(a.probabilities[index]) ||
                !std::isfinite(b.probabilities[index]) ||
                !(std::abs(a.probabilities[index] - b.probabilities[index]) <=
                  2e-6F))
              throw std::runtime_error("P03 compact q probabilities changed");
        }
        report["p03_compact_cases"].push_back(
            {{"k", k},
             {"temperature", temperature},
             {"gpu_host_read_bytes", gpu.host_read_bytes},
             {"cpu_host_read_bytes", cpu.host_read_bytes},
             {"tokens", gpu.selection.tokens}});
      }
    const auto edge_reference =
        draft.propose(7, 33, 1, skey(2.0F, 0), true, true, true);
    const auto &edge_q = edge_reference.selection.steps.front().probabilities;
    std::uint64_t edge_seed = 0;
    for (std::uint64_t seed = 1; seed < 200000 && !edge_seed; ++seed) {
      if(position) {
        double best=-INFINITY,second=-INFINITY;
        const auto &ids=edge_reference.selection.steps.front().candidate_ids;
        for(std::size_t i=0;i<edge_q.size();++i) {
          const double u=position_sampling_uniform(seed,34,std::uint32_t(ids[i]),target_sampling_purpose);
          const double score=std::log(double(edge_q[i]))-std::log(-std::log(u));
          if(score>best){second=best;best=score;}else second=std::max(second,score);
        }
        if(best-second<.00005)edge_seed=seed;
        continue;
      }
      double cumulative = 0;
      const double draw = candidate_selector_uniform(seed, 33);
      for (std::size_t i = 0; i + 1 < edge_q.size(); ++i) {
        cumulative += edge_q[i];
        if (std::abs(draw - cumulative) < 0.00005) {
          edge_seed = seed;
          break;
        }
      }
    }
    if (!edge_seed)
      throw std::runtime_error("P03 could not exercise random boundary");
    const auto edge_cpu =
        draft.propose(7, 33, 1, skey(2.0F, edge_seed), true, true, true);
    const auto edge_gpu = draft.propose(7, 33, 1, skey(2.0F, edge_seed));
    if (!edge_gpu.compact_cpu_fallback ||
        edge_gpu.selection.tokens != edge_cpu.selection.tokens ||
        edge_gpu.selection.steps.front().candidate_ids !=
            edge_cpu.selection.steps.front().candidate_ids ||
        edge_gpu.selection.steps.front().probabilities !=
            edge_cpu.selection.steps.front().probabilities ||
        !edge_gpu.hidden.empty() || !edge_gpu.logits.empty())
      throw std::runtime_error(
          "P03 compact random-boundary fallback changed q");
    report["p03_boundary_fallback"] = {
        {"seed", edge_seed},
        {"gpu_host_read_bytes", edge_gpu.host_read_bytes},
        {"cpu_host_read_bytes", edge_cpu.host_read_bytes},
        {"compact", true}};
    draft.reset();
    unsigned previous = 0;
    report["incremental_cache"] = Json::array();
    for (unsigned length : {1U, 3U, 7U, 12U, 20U, 32U, 33U, 63U, 64U, 65U, 127U,
                            128U, 129U, 1023U, 1024U, 1025U, 2048U, 2049U,
                            4096U}) {
      auto incremental =
          draft.propose(7, length, 7, skey(0.0F, 123), true, true);
      const unsigned first = length >= draft_config.sliding_window
                                 ? length - draft_config.sliding_window + 1
                                 : 0;
      const unsigned expected_new = length - std::max(first, previous);
      if (incremental.context_rows_projected != expected_new ||
          incremental.context_rows_launched > 2 * std::max(1U, expected_new))
        throw std::runtime_error(
            "draft incremental context work disagrees with frontier");
      auto hot = draft.propose(7, length, 7, skey(0.0F, 123), true, true);
      if (hot.context_rows_projected || hot.hidden != incremental.hidden ||
          hot.logits != incremental.logits ||
          hot.selection.tokens != incremental.selection.tokens)
        throw std::runtime_error(
            "hot draft repeated context or changed outputs");
      draft.reset();
      auto cold = draft.propose(7, length, 7, skey(0.0F, 123), true, true);
      if (incremental.hidden != cold.hidden ||
          incremental.logits != cold.logits ||
          incremental.selection.tokens != cold.selection.tokens)
        throw std::runtime_error(
            "incremental draft differs from cold materialization");
      report["incremental_cache"].push_back(
          {{"context", length},
           {"new_rows", incremental.context_rows_projected},
           {"launched_rows", incremental.context_rows_launched},
           {"reused_rows", incremental.context_rows_reused},
           {"hot_rows", hot.context_rows_projected},
           {"hot_gpu_ms", hot.submission.timing.gpu_ms},
           {"cold_gpu_ms", cold.submission.timing.gpu_ms}});
      previous = length;
    }
    bool rewind_rejected = false;
    try {
      static_cast<void>(draft.propose(7, 1, 7, skey(0.0F, 123)));
    } catch (const std::invalid_argument &) {
      rewind_rejected = true;
    }
    if (!rewind_rejected)
      throw std::runtime_error("draft reused a rewound sequence");
    draft.reset();
    static_cast<void>(draft.propose(7, 1, 7, skey(0.0F, 123)));
    const auto after = context.registry_stats();
    if (installed.pipelines_compiled != after.pipelines_compiled ||
        installed.command_plans_built != after.command_plans_built ||
        installed.current_buffer_count != after.current_buffer_count ||
        installed.upload_count != after.upload_count)
      throw std::runtime_error("draft loop created installation resources");
    // Real GDN replay must match teacher forcing for every accepted prefix, not
    // a synthetic SequenceState hash. Verify writes no committed recurrent
    // state.
    for (const char *mode : {"affine", "mxfp4", "moe-affine", "moe-mxfp4",
                             "mixed-oq", "moe-mixed-oq"}) {
      auto path = std::filesystem::path(argv[1]) / mode;
      auto art = ArtifactModel::open(path / "model.omlxm5", true);
      auto ctx = MetalContext::create();
      auto cfg = load_qwen_model_config(path / "source/config.json");
      auto ws =
          materialize_model(art, plan_model_materialization(art, ctx), ctx);
      auto ls = build_qwen_layer_catalog(art, cfg, 1024, 64);
      QwenForward transaction(ctx, ws, ls, cfg, 1024, argv[3], taps, false,
                              true);
      // A separate context avoids plan-key aliasing between two live mutable
      // executors.
      auto tc = MetalContext::create();
      auto tw = materialize_model(art, plan_model_materialization(art, tc), tc);
      QwenForward teacher(tc, tw, ls, cfg, 1024, argv[3], taps, false, true);
      std::vector<std::uint32_t> prompt(33);
      for (unsigned i = 0; i < prompt.size(); ++i)
        prompt[i] = (71 * i + 256) % 257;
      const std::array<std::uint32_t, 8> tokens{7,   3,  100, 200,
                                                256, 44, 23,  87};
      for (unsigned n = 0; n <= 8; ++n) {
        transaction.reset();
        teacher.reset();
        static_cast<void>(transaction.run(prompt));
        static_cast<void>(teacher.run(prompt));
        auto before = transaction.inspect_recurrent_state();
        static_cast<void>(transaction.verify(tokens));
        if (before != transaction.inspect_recurrent_state() ||
            transaction.position() != 33)
          throw std::runtime_error("verification mutated committed state");
        static_cast<void>(transaction.commit_prefix(n));
        if (n)
          static_cast<void>(teacher.run(std::span(tokens).first(n)));
        if (n == 8 && transaction.inspect_recurrent_state() !=
                          teacher.inspect_recurrent_state())
          throw std::runtime_error(
              "full-prefix replay not bit-exact with teacher state");
        if (transaction.position() != teacher.position())
          throw std::runtime_error("committed frontier mismatch");
        const std::array<std::uint32_t, 1> continuation{37};
        auto a = transaction.run(continuation, {}, true),
             b = teacher.run(continuation, {}, true);
        auto error = compare(a.logits, b.logits);
        if (!error.at("passed").get<bool>())
          throw std::runtime_error(std::string(mode) +
                                   " replay continuation: " + error.dump());
        report["replay_cases"] = report["replay_cases"].get<int>() + 1;
      }
      if (std::string(mode) == "affine") {
        for (unsigned accepted = 0; accepted <= 7; ++accepted) {
          transaction.reset();
          teacher.reset();
          auto anchor = transaction.run(prompt).token;
          static_cast<void>(teacher.run(prompt));
          std::vector<std::uint32_t> input{anchor};
          for (unsigned i = 0; i < 7; ++i) {
            auto token = teacher.run(std::span(&input.back(), 1)).token;
            input.push_back(token);
          }
          if (accepted < 7)
            input[accepted + 1] = (input[accepted + 1] + 1) % 257;
          auto verification = transaction.verify(input, {}, true);
          std::vector<SelectorStep> proposals;
          std::vector<TargetDistribution> distributions;
          for (unsigned row = 0; row < 8; ++row) {
            auto begin = verification.logits.begin() + row * 257;
            auto id =
                std::uint32_t(std::max_element(begin, begin + 257) - begin);
            TargetDistribution distribution{std::vector<float>(257, 0)};
            distribution.probabilities[id] = 1;
            distributions.push_back(std::move(distribution));
            if (row < 7)
              proposals.push_back(
                  {.token = std::int32_t(input[row + 1]),
                   .candidate_ids = {std::int32_t(input[row + 1])},
                   .probabilities = {1}});
          }
          auto verified =
              verify_speculative(proposals, distributions, 0, 123, 33);
          if (verified.accepted_proposals != accepted ||
              verified.used_correction != (accepted < 7))
            throw std::runtime_error(
                "real target acceptance/correction mismatch");
          auto count = verified.licensed_outputs.size();
          static_cast<void>(transaction.commit_prefix(std::uint32_t(count)));
          teacher.reset();
          static_cast<void>(teacher.run(prompt));
          static_cast<void>(teacher.run(std::span(input).first(count)));
          auto continuation = std::uint32_t(verified.licensed_outputs.back());
          auto a = transaction.run(std::span(&continuation, 1), {}, true);
          auto b = teacher.run(std::span(&continuation, 1), {}, true);
          if (!compare(a.logits, b.logits).at("passed").get<bool>())
            throw std::runtime_error(
                "licensed real target continuation mismatch");
        }
        report["real_acceptance_cases"] = 8;
      }
      transaction.reset();
      static_cast<void>(transaction.run(prompt));
      auto before = transaction.inspect_recurrent_state();
      static_cast<void>(transaction.verify(tokens));
      transaction.abort_verify();
      if (before != transaction.inspect_recurrent_state() ||
          transaction.position() != 33)
        throw std::runtime_error("abort changed committed state");
    }
    // Regression tests for MIVE-7:
    // (1) plan_dflash_forward_memory must include o_proj input width q in "sums".
    {
      auto wide_q_cfg = draft_config;
      wide_q_cfg.hidden_size = 64;
      wide_q_cfg.intermediate_size = 64;
      wide_q_cfg.query_heads = 16;
      wide_q_cfg.head_dim = 16;
      const auto wide_plan = plan_dflash_forward_memory(wide_q_cfg, 256);
      const auto it = std::find_if(
          wide_plan.buffers.begin(), wide_plan.buffers.end(),
          [](const auto &buf) { return buf.name == "sums"; });
      if (it == wide_plan.buffers.end() ||
          it->bytes != 8ULL * ((256ULL + 31ULL) / 32ULL) * 4ULL)
        throw std::runtime_error(
            "MIVE-7: plan_dflash_forward_memory sums buffer omitted q width");
    }
    // (2) propose_packed_batch must reject duplicate slot_draft pointers and
    // secondary slots with mismatched max_context or sliding_window.
    {
      const auto expect_packed_invalid =
          [&](std::span<const DFlashPackedSlotSlice> slices,
              const char *label) {
            bool threw = false;
            try {
              static_cast<void>(draft.propose_packed_batch(slices, false));
            } catch (const std::invalid_argument &) {
              threw = true;
            }
            if (!threw)
              throw std::runtime_error(std::string("MIVE-7: ") + label);
          };
      const std::array<DFlashPackedSlotSlice, 2> dup_slices{
          DFlashPackedSlotSlice{.slot_draft = &draft,
                                .anchor = 7,
                                .context_tokens = 1,
                                .draft_tokens = 1},
          DFlashPackedSlotSlice{.slot_draft = &draft,
                                .anchor = 7,
                                .context_tokens = 1,
                                .draft_tokens = 1}};
      expect_packed_invalid(dup_slices, "duplicate slot_draft was not rejected");

      DFlashForward short_ctx_draft(
          context, draft_weights, draft_config, 2048, target.embedding_weight(),
          target.head_weight(), test_features, argv[3], false,
          row_exact ? LinearNumericPolicy::RowExactPortableV1
                    : LinearNumericPolicy::Legacy,
          position ? SamplingContract::PositionCoupledV1
                   : SamplingContract::LegacyRejectionV1);
      const std::array<DFlashPackedSlotSlice, 2> ctx_mismatch_slices{
          DFlashPackedSlotSlice{.slot_draft = &draft,
                                .anchor = 7,
                                .context_tokens = 1,
                                .draft_tokens = 1},
          DFlashPackedSlotSlice{.slot_draft = &short_ctx_draft,
                                .anchor = 7,
                                .context_tokens = 1,
                                .draft_tokens = 1}};
      expect_packed_invalid(ctx_mismatch_slices,
                            "mismatched max_context slot was not rejected");

      auto alt_win_cfg = draft_config;
      alt_win_cfg.sliding_window =
          draft_config.sliding_window > 1 ? draft_config.sliding_window - 1
                                          : draft_config.sliding_window + 1;
      DFlashForward short_win_draft(
          context, draft_weights, alt_win_cfg, 4096, target.embedding_weight(),
          target.head_weight(), test_features, argv[3], false,
          row_exact ? LinearNumericPolicy::RowExactPortableV1
                    : LinearNumericPolicy::Legacy,
          position ? SamplingContract::PositionCoupledV1
                   : SamplingContract::LegacyRejectionV1);
      const std::array<DFlashPackedSlotSlice, 2> win_mismatch_slices{
          DFlashPackedSlotSlice{.slot_draft = &draft,
                                .anchor = 7,
                                .context_tokens = 1,
                                .draft_tokens = 1},
          DFlashPackedSlotSlice{.slot_draft = &short_win_draft,
                                .anchor = 7,
                                .context_tokens = 1,
                                .draft_tokens = 1}};
      expect_packed_invalid(win_mismatch_slices,
                            "mismatched sliding_window slot was not rejected");
    }
    // Regression test for WP-3: DFlash2 compiles and runs cleanly under
    // M5 Pro 20-GPU core scaling (OMLX_M5_GPU_CORES=20 -> target_sk=2).
    {
      draft.reset();
      const auto base_ref =
          draft.propose(7, 33, 4, skey(0.0F, 123), true, true);
      ScopedEnv pro_cores("OMLX_M5_GPU_CORES", "20");
      DFlashForward pro_draft(
          context, draft_weights, draft_config, 256, target.embedding_weight(),
          target.head_weight(), test_features, argv[3], false,
          row_exact ? LinearNumericPolicy::RowExactPortableV1
                    : LinearNumericPolicy::Legacy,
          position ? SamplingContract::PositionCoupledV1
                   : SamplingContract::LegacyRejectionV1);
      const auto pro_profile = pro_draft.inspect_profile();
      if (pro_profile.weights.empty())
        throw std::runtime_error("WP-3: M5 Pro 20-GPU draft profile empty");
      if (row_exact) {
        for (const auto &r : pro_profile.weights) {
          const bool valid_source =
              r.source == "row_exact_portable_v1" ||
              r.source == "bf16_nax_m5_v1" ||
              r.source == "mxfp4_nax_m5_v1" ||
              r.source == "affine_nax_m5_v1";
          const bool valid_lib =
              r.library == "row_exact" ||
              r.library == "bf16_nax" ||
              r.library == "mxfp4_nax" ||
              r.library == "affine_nax";
          if (!r.row_exact_eligible || r.row_exact_group.empty() ||
              !valid_source || !valid_lib)
            throw std::runtime_error(
                "WP-3: M5 Pro 20-GPU draft bypassed row-exact selector");
        }
      }
      const auto pro_direct =
          pro_draft.propose(7, 33, 4, skey(0.0F, 123), false, true);
      const auto pro_icb =
          pro_draft.propose(7, 33, 4, skey(0.0F, 123), true, true);
      if (pro_direct.hidden != pro_icb.hidden ||
          pro_direct.logits != pro_icb.logits ||
          pro_direct.selection.tokens != pro_icb.selection.tokens ||
          !pro_direct.gpu_selector)
        throw std::runtime_error(
            "WP-3: M5 Pro 20-GPU draft ICB/direct mismatch");
      if (!compare(pro_direct.hidden, base_ref.hidden).at("passed").get<bool>() ||
          !compare(pro_direct.logits, base_ref.logits).at("passed").get<bool>())
        throw std::runtime_error(
            "WP-3: M5 Pro 20-GPU draft diverged from baseline");
      report["m5_pro_20gpu_checked"] = true;
    }
    // Causal intra-block attention contract (`is_causal = true`):
    // Prefix slots 0..2 (`draft_tokens = 2`) must be identical to slots 0..2 of
    // `draft_tokens = 7`, and packed batching must reject mismatched `is_causal`.
    {
      auto causal_cfg = draft_config;
      causal_cfg.is_causal = true;
      DFlashForward causal_draft(
          context, draft_weights, causal_cfg, 256, target.embedding_weight(),
          target.head_weight(), test_features, argv[3], false,
          row_exact ? LinearNumericPolicy::RowExactPortableV1
                    : LinearNumericPolicy::Legacy,
          position ? SamplingContract::PositionCoupledV1
                   : SamplingContract::LegacyRejectionV1);
      const auto ck2 =
          causal_draft.propose(7, 33, 2, skey(0.0F, 123), true, true);
      const auto ck7 =
          causal_draft.propose(7, 33, 7, skey(0.0F, 123), true, true);
      const std::size_t pref_h = 3ULL * causal_cfg.hidden_size;
      const std::size_t pref_v = 3ULL * causal_cfg.vocabulary_size;
      if (!std::equal(ck2.hidden.begin(), ck2.hidden.begin() + pref_h,
                      ck7.hidden.begin()) ||
          !std::equal(ck2.logits.begin(), ck2.logits.begin() + pref_v,
                      ck7.logits.begin())) {
        throw std::runtime_error(
            "DFlashForward is_causal=true leaked future block tokens into prefix");
      }
      bool rejected_causal_mismatch = false;
      try {
        const std::array<DFlashPackedSlotSlice, 2> mixed_slices{
            DFlashPackedSlotSlice{.slot_draft = &draft,
                                  .anchor = 7,
                                  .context_tokens = 8,
                                  .draft_tokens = 3},
            DFlashPackedSlotSlice{.slot_draft = &causal_draft,
                                  .anchor = 7,
                                  .context_tokens = 8,
                                  .draft_tokens = 3}};
        static_cast<void>(draft.propose_packed_batch(mixed_slices));
      } catch (const std::invalid_argument &) {
        rejected_causal_mismatch = true;
      }
      if (!rejected_causal_mismatch) {
        throw std::runtime_error(
            "DFlashForward packed batch accepted mismatched is_causal slots");
      }
      report["is_causal_checked"] = true;
    }
    // Single-CB `Draft -> Bridge (omlx_m5_draft_to_verify_handoff) -> Verify -> Select`
    // GPU handoff parity (greedy + Option A 16->32 strided rejection + fallback sanitization).
    if (context.capabilities().profile.compute_icb_eligible) {
      struct HandoffParamsHost {
        std::uint32_t anchor;
        std::uint32_t width;
        std::uint32_t qwen_capacity;
        std::uint32_t vocab;
        std::uint32_t selector_top_k;
        std::uint32_t max_proposal_k;
        std::uint32_t rejection;
        std::uint32_t pad;
      };
      static_assert(sizeof(HandoffParamsHost) == 32);

      const std::filesystem::path lib_dir(argv[3]);
      context.register_library(
          {.key = "test.handoff.dflash_forward",
           .path = lib_dir / "omlx_m5_dflash_forward.metallib"});
      static_cast<void>(context.warmup_pipeline(
          {.key = "test.handoff.pipe",
           .library_key = "test.handoff.dflash_forward",
           .function_name = "omlx_m5_draft_to_verify_handoff",
           .variant = "test",
           .support_indirect_command_buffers = true}));
      const auto handoff_plan = context.prepare_command_plan({
          .key = "test.handoff.plan",
          .icb_qualified = true,
          .dispatches = {MetalDispatchDescriptor{
              .pipeline_key = "test.handoff.pipe",
              .kind = MetalDispatchKind::threads,
              .barrier_before = true,
              .grid = {.width = 32U},
              .threads_per_threadgroup = {.width = 32U},
              .resources =
                  {
                      {0U, 0U, 4U},
                      {1U, 1U, 4U},
                      {2U, 2U, 4U},
                      {3U, 3U, 4U},
                      {4U, 4U, 4U},
                      {5U, 5U, 4U},
                      {6U, 6U, 4U},
                      {7U, 7U, 4U},
                  },
              .dynamic_arguments = {{8U, 0U, sizeof(HandoffParamsHost)}},
          }},
      });

      // 1) Direct kernel test: strided 16->32 copy, padding, and sel_fallback!=0 sanitization.
      {
        const std::uint32_t vocab_sz = draft_config.vocabulary_size;
        auto b_tok = context.make_buffer(8 * 4);
        auto b_ids = context.make_buffer(8 * 16 * 4);
        auto b_prb = context.make_buffer(8 * 16 * 4);
        auto b_fb = context.make_buffer(4);
        auto b_qtok = context.make_buffer(8 * 4);
        auto b_ptok = context.make_buffer(7 * 4);
        auto b_pids = context.make_buffer(7 * 32 * 4);
        auto b_pq = context.make_buffer(7 * 32 * 4);
        auto ptab = context.make_parameter_table({
            .key = "test.handoff.unit.params",
            .byte_size = 256,
            .fields = {{.key = "step",
                        .offset = 0,
                        .size = sizeof(HandoffParamsHost),
                        .alignment = 4}},
        });
        auto u_icb = context.prepare_icb_profile(
            "test.handoff.unit.icb",
            {.plan = &handoff_plan,
             .bindings = {{0, &b_tok, 0},
                          {1, &b_ids, 0},
                          {2, &b_prb, 0},
                          {3, &b_fb, 0},
                          {4, &b_qtok, 0},
                          {5, &b_ptok, 0},
                          {6, &b_pids, 0},
                          {7, &b_pq, 0}},
             .parameters = &ptab});

        std::array<std::uint32_t, 8> in_tok{99, 11, 22, vocab_sz + 5U, 44, 0, 0, 0};
        std::array<std::uint32_t, 128> in_ids{};
        std::array<float, 128> in_prb{};
        for (std::uint32_t r = 1; r <= 4; ++r) {
          for (std::uint32_t j = 0; j < 16; ++j) {
            in_ids[r * 16 + j] = (j == 15) ? (vocab_sz + 9U) : ((r * 3 + j) % vocab_sz);
            in_prb[r * 16 + j] = (j == 14) ? -0.5F : (0.05F * float(j + 1));
          }
        }
        b_tok.write(std::as_bytes(std::span(in_tok)));
        b_ids.write(std::as_bytes(std::span(in_ids)));
        b_prb.write(std::as_bytes(std::span(in_prb)));

        std::uint32_t fb_val = 0U;
        b_fb.write(std::as_bytes(std::span(&fb_val, 1)));
        HandoffParamsHost hp{.anchor = 7U,
                             .width = 5U,
                             .qwen_capacity = 8U,
                             .vocab = vocab_sz,
                             .selector_top_k = 16U,
                             .max_proposal_k = 32U,
                             .rejection = 1U,
                             .pad = 0U};
        ptab.write("step", std::as_bytes(std::span(&hp, 1)));
        static_cast<void>(context.replay_icb(u_icb));

        std::array<std::uint32_t, 8> out_qtok{};
        std::array<std::uint32_t, 4> out_ptok{};
        std::array<std::uint32_t, 4 * 32> out_pids{};
        std::array<float, 4 * 32> out_pq{};
        std::memcpy(out_qtok.data(), b_qtok.read(0, 32).data(), 32);
        std::memcpy(out_ptok.data(), b_ptok.read(0, 16).data(), 16);
        std::memcpy(out_pids.data(), b_pids.read(0, 4 * 32 * 4).data(), 4 * 32 * 4);
        std::memcpy(out_pq.data(), b_pq.read(0, 4 * 32 * 4).data(), 4 * 32 * 4);
        const std::array<std::uint32_t, 8> exp_qtok{7U, 11U, 22U, 7U, 44U, 0U, 0U, 0U};
        const std::array<std::uint32_t, 4> exp_ptok{11U, 22U, 7U, 44U};
        if (out_qtok != exp_qtok || out_ptok != exp_ptok)
          throw std::runtime_error("handoff token/padding sanitization mismatch");
        for (std::uint32_t r = 0; r < 4; ++r) {
          for (std::uint32_t j = 0; j < 32; ++j) {
            const auto got_id = out_pids[r * 32 + j];
            const auto got_p = out_pq[r * 32 + j];
            if (j < 14U) {
              if (got_id != in_ids[(r + 1) * 16 + j] ||
                  got_p != in_prb[(r + 1) * 16 + j])
                throw std::runtime_error("handoff 16->32 strided copy mismatch");
            } else {
              if (got_id != 0xffffffffU || got_p != 0.0F)
                throw std::runtime_error("handoff 16->32 invalid/tail clear mismatch");
            }
          }
        }

        // Now set sel_fallback = 1 and verify full fallback sanitization.
        fb_val = 1U;
        b_fb.write(std::as_bytes(std::span(&fb_val, 1)));
        static_cast<void>(context.replay_icb(u_icb));
        std::memcpy(out_qtok.data(), b_qtok.read(0, 32).data(), 32);
        std::memcpy(out_pids.data(), b_pids.read(0, 4 * 32 * 4).data(), 4 * 32 * 4);
        const std::array<std::uint32_t, 8> exp_fb_qtok{7U, 7U, 7U, 7U, 7U, 0U, 0U, 0U};
        if (out_qtok != exp_fb_qtok ||
            std::any_of(out_pids.begin(), out_pids.end(),
                        [](std::uint32_t id) { return id != 0xffffffffU; })) {
          throw std::runtime_error("handoff sel_fallback=1 sanitization failed");
        }
      }

      // 2) End-to-end 4-ICB single-CB chain vs unchained parity (greedy + Option A bounded & unlimited top_k=0).
      const auto pol = row_exact ? LinearNumericPolicy::RowExactPortableV1
                                 : LinearNumericPolicy::Legacy;
      for (int chain_mode = 0; chain_mode < 3; ++chain_mode) {
        const bool test_rej = (chain_mode > 0);
        const std::uint32_t test_top_k =
            (chain_mode == 0) ? 1U : ((chain_mode == 1) ? 16U : 0U);
        const char *mode_tag =
            (chain_mode == 0) ? "gdy" : ((chain_mode == 1) ? "rej16" : "rej0");
        QwenForward ref_t(context, weights, layers, config, 256, argv[3], taps,
                          false, true, false, {}, false, false, {}, pol,
                          SamplingContract::PositionCoupledV1);
        QwenForward chn_t(context, weights, layers, config, 256, argv[3], taps,
                          false, true, false, {}, false, false, {}, pol,
                          SamplingContract::PositionCoupledV1);
        TargetGpuVerifier ref_v(context, ref_t.verification_logits_buffer(),
                                draft_config.vocabulary_size, argv[3],
                                SamplingContract::PositionCoupledV1);
        TargetGpuVerifier chn_v(context, chn_t.verification_logits_buffer(),
                                draft_config.vocabulary_size, argv[3],
                                SamplingContract::PositionCoupledV1);
        auto c_cfg = draft_config;
        c_cfg.is_causal = true;
        DFlashForward ref_d(context, draft_weights, c_cfg, 256,
                            ref_t.embedding_weight(), ref_t.head_weight(),
                            ref_t.feature_history(), argv[3], false, pol,
                            SamplingContract::PositionCoupledV1);
        DFlashForward chn_d(context, draft_weights, c_cfg, 256,
                            chn_t.embedding_weight(), chn_t.head_weight(),
                            chn_t.feature_history(), argv[3], false, pol,
                            SamplingContract::PositionCoupledV1);

        const auto df_hb = chn_d.handoff_buffers();
        const auto vf_hb = chn_v.handoff_buffers();
        const auto &q_toks = chn_t.token_ids_buffer();
        auto bridge_params = context.make_parameter_table({
            .key = std::string("test.handoff.chain.params.") + mode_tag,
            .byte_size = 256,
            .fields = {{.key = "step",
                        .offset = 0,
                        .size = sizeof(HandoffParamsHost),
                        .alignment = 4}},
        });
        auto bridge_icb = context.prepare_icb_profile(
            std::string("test.handoff.chain.icb.") + mode_tag,
            {.plan = &handoff_plan,
             .bindings = {{0, df_hb.sel_tokens, 0},
                          {1, df_hb.sel_ids, 0},
                          {2, df_hb.sel_probs, 0},
                          {3, df_hb.sel_fallback, 0},
                          {4, &q_toks, 0},
                          {5, vf_hb.proposal_tokens, 0},
                          {6, vf_hb.proposal_ids, 0},
                          {7, vf_hb.proposal_q, 0}},
             .parameters = &bridge_params});

        const std::array<std::uint32_t, 6> prompt{1U, 2U, 3U, 4U, 5U, 6U};
        GpuSamplingOptions samp{
            .temperature = test_rej ? 0.6F : 0.0F,
            .top_k = test_top_k,
            .top_p = 0.95F,
            .seed = 20261209ULL,
            .contract = SamplingContract::PositionCoupledV1,
        };
        const auto p_ref = ref_t.run(prompt, samp);
        const auto p_chn = chn_t.run(prompt, samp);
        if (p_ref.token != p_chn.token)
          throw std::runtime_error("chain parity prefill anchor mismatch");
        std::uint32_t anchor = p_ref.token;
        SamplingCouplingKey dkey =
            make_target_coupling_key(samp, SamplingContract::PositionCoupledV1,
                                     /*legacy_draft=*/true);
        if (test_rej)
          dkey.top_k |= 0x80000000U;

        for (const std::uint32_t k : {4U, 7U, 3U}) {
          const std::uint32_t pos = ref_t.position();
          const std::uint32_t width = k + 1U;
          const bool tok_only = !test_rej;

          // Unchained reference round.
          const auto ref_prop =
              ref_d.propose(anchor, pos, k, dkey, true, false, false, tok_only);
          std::vector<std::uint32_t> ref_in{anchor};
          ref_in.insert(ref_in.end(), ref_prop.selection.tokens.begin(),
                        ref_prop.selection.tokens.end());
          static_cast<void>(ref_t.verify(ref_in, samp));
          const auto ref_sel =
              ref_v.select(ref_prop.selection.steps, samp, pos, true);
          static_cast<void>(ref_t.commit_prefix(
              std::uint32_t(ref_sel.verification.licensed_outputs.size())));

          // Single-CB 4-ICB chained round.
          auto d_prep = chn_d.prepare_propose(anchor, pos, k, dkey, true, false,
                                              false, tok_only);
          std::uint32_t q_cap = width;
          auto *v_icb = chn_t.prepare_verify_gpu_tokens(width, samp, &q_cap);
          const HandoffParamsHost hp{.anchor = anchor,
                                     .width = width,
                                     .qwen_capacity = q_cap,
                                     .vocab = draft_config.vocabulary_size,
                                     .selector_top_k = df_hb.selector_top_k,
                                     .max_proposal_k = vf_hb.max_proposal_k,
                                     .rejection = test_rej ? 1U : 0U,
                                     .pad = 0U};
          bridge_params.write("step", std::as_bytes(std::span(&hp, 1)));
          auto s_prep =
              chn_v.prepare_select_gpu_proposals(width, samp, pos, test_rej, true);
          const std::array<MetalIcbProfile *, 4> batch{
              d_prep.icb, &bridge_icb, v_icb, s_prep.icb};
          const auto bsub = context.replay_icb_batch(batch);
          const auto chn_prop = chn_d.finish_propose(std::move(d_prep), true, {});
          static_cast<void>(chn_t.finish_prepared_verify(width, bsub));
          const auto chn_sel = chn_v.finish_prepared_select(
              std::move(s_prep), true, {}, chn_prop.selection.steps, &samp);
          static_cast<void>(chn_t.commit_prefix(
              std::uint32_t(chn_sel.verification.licensed_outputs.size())));

          if (chn_prop.selection.tokens != ref_prop.selection.tokens ||
              chn_sel.verification.licensed_outputs !=
                  ref_sel.verification.licensed_outputs ||
              chn_sel.verification.accepted_proposals !=
                  ref_sel.verification.accepted_proposals ||
              chn_sel.verification.used_correction !=
                  ref_sel.verification.used_correction) {
            throw std::runtime_error(
                std::string("Single-CB chain vs unchained mismatch (rej=") +
                (test_rej ? "1" : "0") + ")");
          }
          anchor =
              std::uint32_t(chn_sel.verification.licensed_outputs.back());
        }
        if (ref_t.inspect_state() != chn_t.inspect_state()) {
          throw std::runtime_error("Single-CB chain post-commit state mismatch");
        }
      }
      report["single_cb_handoff_chain_checked"] = true;
    }

    // [MODEL:Qwen3.8-Flash-Next] WI4.1: Direct Metal kernel parity test for
    // omlx_m5_draft_attention_gqa4_t4_split + merge vs omlx_m5_draft_attention
    // across GQA=4 (32Q/8KV, hd=128, window=2048, splits=15 -> 240 TGs),
    // is_causal in {false, true}, tokens in {1, 2, 3, 5, 8}, and ring-wrap
    // contexts in {0, 17, 2048, 2500}.
    {
      const std::filesystem::path lib_dir(argv[3]);
      context.register_library(
          {.key = "test.gqa4t4.dflash_forward",
           .path = lib_dir / "omlx_m5_dflash_forward.metallib"});
      static_cast<void>(context.warmup_pipeline(
          {.key = "test.gqa4t4.ref",
           .library_key = "test.gqa4t4.dflash_forward",
           .function_name = "omlx_m5_draft_attention",
           .variant = "test",
           .support_indirect_command_buffers = false}));
      static_cast<void>(context.warmup_pipeline(
          {.key = "test.gqa4t4.split",
           .library_key = "test.gqa4t4.dflash_forward",
           .function_name = "omlx_m5_draft_attention_gqa4_t4_split",
           .variant = "test",
           .support_indirect_command_buffers = false}));
      static_cast<void>(context.warmup_pipeline(
          {.key = "test.gqa4t4.merge",
           .library_key = "test.gqa4t4.dflash_forward",
           .function_name = "omlx_m5_draft_attention_gqa_merge",
           .variant = "test",
           .support_indirect_command_buffers = false}));

      struct RefAttnParamsHost {
        std::uint32_t tokens, context, query_heads, kv_heads, dim, window,
            capacity, q_stride, nk_stride, is_causal;
      };
      struct SplitAttnParamsHost {
        std::uint32_t tokens, context, query_heads, kv_heads, dim, window,
            capacity, q_stride, nk_stride, is_causal, num_splits, g_tiles;
      };
      struct MergeAttnParamsHost {
        std::uint32_t tokens, query_heads, num_splits, pad;
      };

      constexpr std::uint32_t kMaxTok = 8U;
      constexpr std::uint32_t kQHeads = 32U;
      constexpr std::uint32_t kKvHeads = 8U;
      constexpr std::uint32_t kDim = 128U;
      constexpr std::uint32_t kWin = 2048U;
      constexpr std::uint32_t kCap = 2048U;
      constexpr std::uint32_t kSplits = 15U; // 8 KV * 2 * 15 = 240 TGs (3.0x80c)
      constexpr std::uint32_t kQStride = kQHeads * kDim;
      constexpr std::uint32_t kKvStride = kKvHeads * kDim;

      const auto float_to_bf16 = [](float v) -> std::uint16_t {
        const float rounded = float(v);
        std::uint32_t u = std::bit_cast<std::uint32_t>(rounded);
        u += 0x7FFFU + ((u >> 16U) & 1U);
        return std::uint16_t(u >> 16U);
      };
      const auto bf16_to_float = [](std::uint16_t b) -> float {
        return std::bit_cast<float>(std::uint32_t(b) << 16U);
      };
      auto make_bf16_vec = [&](std::size_t n, std::uint32_t seed) {
        std::vector<std::uint16_t> v(n);
        std::uint32_t s = seed;
        for (std::size_t i = 0; i < n; ++i) {
          s = s * 1664525U + 1013904223U;
          const float f =
              (float(std::int32_t((s >> 8U) & 0xFFFFU) - 32768) / 32768.0F) *
              0.75F;
          v[i] = float_to_bf16(f);
        }
        return v;
      };

      auto q_host = make_bf16_vec(std::size_t(kMaxTok) * kQStride, 1337U);
      auto nk_host = make_bf16_vec(std::size_t(kMaxTok) * kKvStride, 4242U);
      auto nv_host = make_bf16_vec(std::size_t(kMaxTok) * kKvStride, 9001U);
      auto ck_host = make_bf16_vec(std::size_t(kCap) * kKvStride, 7777U);
      auto cv_host = make_bf16_vec(std::size_t(kCap) * kKvStride, 8888U);

      auto b_q = context.make_buffer(q_host.size() * 2ULL);
      auto b_nk = context.make_buffer(nk_host.size() * 2ULL);
      auto b_nv = context.make_buffer(nv_host.size() * 2ULL);
      auto b_ck = context.make_buffer(ck_host.size() * 2ULL);
      auto b_cv = context.make_buffer(cv_host.size() * 2ULL);
      auto b_out_ref = context.make_buffer(std::size_t(kMaxTok) * kQStride * 2ULL);
      auto b_out_gqa4 = context.make_buffer(std::size_t(kMaxTok) * kQStride * 2ULL);
      auto b_pout =
          context.make_buffer(std::size_t(kMaxTok) * kQHeads * kSplits * 128ULL * 4ULL);
      auto b_plse =
          context.make_buffer(std::size_t(kMaxTok) * kQHeads * kSplits * 8ULL);

      b_q.write(std::as_bytes(std::span(q_host)));
      b_nk.write(std::as_bytes(std::span(nk_host)));
      b_nv.write(std::as_bytes(std::span(nv_host)));
      b_ck.write(std::as_bytes(std::span(ck_host)));
      b_cv.write(std::as_bytes(std::span(cv_host)));

      auto ref_plan = context.prepare_command_plan({
          .key = "test.gqa4t4.ref.plan",
          .icb_qualified = false,
          .dispatches = {MetalDispatchDescriptor{
              .pipeline_key = "test.gqa4t4.ref",
              .kind = MetalDispatchKind::threadgroups,
              .barrier_before = false,
              .grid = {.width = 1U, .height = kMaxTok * kQHeads},
              .threads_per_threadgroup = {.width = 256U},
              .resources = {{0, 0, 8}, {1, 1, 8}, {2, 2, 8},
                            {3, 3, 8}, {4, 4, 8}, {5, 5, 8}},
              .dynamic_arguments = {{6, 0, sizeof(RefAttnParamsHost)}},
          }},
      });
      auto gqa4_plan = context.prepare_command_plan({
          .key = "test.gqa4t4.fast.plan",
          .icb_qualified = false,
          .dispatches = {
              MetalDispatchDescriptor{
                  .pipeline_key = "test.gqa4t4.split",
                  .kind = MetalDispatchKind::threadgroups,
                  .barrier_before = false,
                  .grid = {.width = kSplits, .height = kKvHeads * 2U},
                  .threads_per_threadgroup = {.width = 256U},
                  .resources = {{0, 0, 8}, {1, 1, 8}, {2, 2, 8}, {3, 3, 8},
                                {4, 4, 8}, {5, 5, 16}, {6, 6, 8}},
                  .dynamic_arguments = {{7, 0, sizeof(SplitAttnParamsHost)}},
              },
              MetalDispatchDescriptor{
                  .pipeline_key = "test.gqa4t4.merge",
                  .kind = MetalDispatchKind::threadgroups,
                  .barrier_before = true,
                  .grid = {.width = 1U, .height = (kMaxTok * kQHeads + 1U) / 2U},
                  .threads_per_threadgroup = {.width = 64U},
                  .resources = {{0, 5, 16}, {1, 6, 8}, {2, 7, 8}},
                  .dynamic_arguments = {{3, 256, sizeof(MergeAttnParamsHost)}},
              },
          },
      });
      auto p_ref_tab = context.make_parameter_table({
          .key = "test.gqa4t4.ref.params",
          .byte_size = 256,
          .fields = {{.key = "step", .offset = 0, .size = sizeof(RefAttnParamsHost), .alignment = 4}},
      });
      auto p_gqa4_tab = context.make_parameter_table({
          .key = "test.gqa4t4.fast.params",
          .byte_size = 512,
          .fields = {{.key = "step", .offset = 0, .size = 512, .alignment = 4}},
      });

      double min_cos = 1.0;
      double worst_max_abs = 0.0;
      for (const bool causal : {false, true}) {
        for (const std::uint32_t tok : {1U, 2U, 3U, 5U, 8U}) {
          for (const std::uint32_t ctx : {0U, 17U, 2048U, 2500U}) {
            const RefAttnParamsHost rp{tok, ctx, kQHeads, kKvHeads, kDim, kWin,
                                       kCap, kQStride, kKvStride,
                                       causal ? 1U : 0U};
            const SplitAttnParamsHost sp{tok, ctx, kQHeads, kKvHeads, kDim, kWin,
                                         kCap, kQStride, kKvStride,
                                         causal ? 1U : 0U, kSplits, 1U};
            const MergeAttnParamsHost mp{tok, kQHeads, kSplits, 0U};
            p_ref_tab.write("step", std::as_bytes(std::span(&rp, 1)));
            std::vector<std::byte> gqa4_bytes(512, std::byte{0});
            std::memcpy(gqa4_bytes.data() + 0U, &sp, sizeof(sp));
            std::memcpy(gqa4_bytes.data() + 256U, &mp, sizeof(mp));
            p_gqa4_tab.write("step", gqa4_bytes);

            const std::vector<MetalBufferBinding> ref_bind{
                MetalBufferBinding{0, &b_q, 0},
                MetalBufferBinding{1, &b_nk, 0},
                MetalBufferBinding{2, &b_nv, 0},
                MetalBufferBinding{3, &b_ck, 0},
                MetalBufferBinding{4, &b_cv, 0},
                MetalBufferBinding{5, &b_out_ref, 0},
            };
            const std::vector<MetalBufferBinding> gqa4_bind{
                MetalBufferBinding{0, &b_q, 0},
                MetalBufferBinding{1, &b_nk, 0},
                MetalBufferBinding{2, &b_nv, 0},
                MetalBufferBinding{3, &b_ck, 0},
                MetalBufferBinding{4, &b_cv, 0},
                MetalBufferBinding{5, &b_pout, 0},
                MetalBufferBinding{6, &b_plse, 0},
                MetalBufferBinding{7, &b_out_gqa4, 0},
            };
            static_cast<void>(context.execute_batch(std::array{
                MetalCommandInvocation{&ref_plan, ref_bind, &p_ref_tab},
                MetalCommandInvocation{&gqa4_plan, gqa4_bind, &p_gqa4_tab},
            }));

            const std::size_t elems = std::size_t(tok) * kQStride;
            const auto ref_b = b_out_ref.read(0, elems * 2ULL);
            const auto got_b = b_out_gqa4.read(0, elems * 2ULL);
            std::vector<std::uint16_t> ref_u16(elems), got_u16(elems);
            std::memcpy(ref_u16.data(), ref_b.data(), elems * 2ULL);
            std::memcpy(got_u16.data(), got_b.data(), elems * 2ULL);

            double dot = 0.0, nr = 0.0, ng = 0.0, mabs = 0.0;
            for (std::size_t i = 0; i < elems; ++i) {
              const double a = bf16_to_float(ref_u16[i]);
              const double g = bf16_to_float(got_u16[i]);
              if (!std::isfinite(a) || !std::isfinite(g)) {
                throw std::runtime_error("gqa4_t4 nonfinite output");
              }
              dot += a * g;
              nr += a * a;
              ng += g * g;
              mabs = std::max(mabs, std::abs(a - g));
            }
            const double cos_sim =
                (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 1.0;
            min_cos = std::min(min_cos, cos_sim);
            worst_max_abs = std::max(worst_max_abs, mabs);
            if (cos_sim < 0.99999 || mabs > 1.0e-2) {
              throw std::runtime_error(
                  "WI4.1 gqa4_t4 parity failed (causal=" +
                  std::to_string(causal ? 1 : 0) + " tok=" + std::to_string(tok) +
                  " ctx=" + std::to_string(ctx) +
                  " cos=" + std::to_string(cos_sim) +
                  " max_abs=" + std::to_string(mabs) + ")");
            }
          }
        }
      }
      report["wi41_gqa4_t4_checked"] = true;
      report["wi41_gqa4_t4_min_cos"] = min_cos;
      report["wi41_gqa4_t4_worst_max_abs"] = worst_max_abs;
    }
    // WI9.2a kernel parity test: omlx_m5_draft_attention_gqa_split (GQA=8 B=4 geometry)
    // vs omlx_m5_draft_attention reference across causal=false/true & ring wraparound.
    {
      const std::filesystem::path lib_dir(argv[3]);
      context.register_library(
          {.key = "test.wi92a.dflash_forward",
           .path = lib_dir / "omlx_m5_dflash_forward.metallib"});
      static_cast<void>(context.warmup_pipeline(
          {.key = "test.wi92a.ref",
           .library_key = "test.wi92a.dflash_forward",
           .function_name = "omlx_m5_draft_attention",
           .variant = "test",
           .support_indirect_command_buffers = false}));
      static_cast<void>(context.warmup_pipeline(
          {.key = "test.wi92a.split",
           .library_key = "test.wi92a.dflash_forward",
           .function_name = "omlx_m5_draft_attention_gqa_split",
           .variant = "test",
           .support_indirect_command_buffers = false}));
      static_cast<void>(context.warmup_pipeline(
          {.key = "test.wi92a.merge",
           .library_key = "test.wi92a.dflash_forward",
           .function_name = "omlx_m5_draft_attention_gqa_merge",
           .variant = "test",
           .support_indirect_command_buffers = false}));

      struct RefAttnParamsHost {
        std::uint32_t tokens, context, query_heads, kv_heads, dim, window,
            capacity, q_stride, nk_stride, is_causal;
      };
      struct SplitAttnParamsHost {
        std::uint32_t tokens, context, query_heads, kv_heads, dim, window,
            capacity, q_stride, nk_stride, is_causal, num_splits, g_tiles;
      };
      struct MergeAttnParamsHost {
        std::uint32_t tokens, query_heads, num_splits, pad;
      };

      constexpr std::uint32_t kMaxTok = 8U;
      constexpr std::uint32_t kQHeads = 16U;
      constexpr std::uint32_t kKvHeads = 2U;
      constexpr std::uint32_t kDim = 128U;
      constexpr std::uint32_t kWin = 2048U;
      constexpr std::uint32_t kCap = 2048U;
      constexpr std::uint32_t kSplits = 8U; // B=4 Qwen4-35B-A3B splits (3*80/(4*8)=8)
      constexpr std::uint32_t kQStride = kQHeads * kDim;
      constexpr std::uint32_t kKvStride = kKvHeads * kDim;

      const auto float_to_bf16 = [](float v) -> std::uint16_t {
        std::uint32_t u = std::bit_cast<std::uint32_t>(v);
        u += 0x7FFFU + ((u >> 16U) & 1U);
        return std::uint16_t(u >> 16U);
      };
      const auto bf16_to_float = [](std::uint16_t b) -> float {
        return std::bit_cast<float>(std::uint32_t(b) << 16U);
      };
      auto make_bf16_vec = [&](std::size_t n, std::uint32_t seed) {
        std::vector<std::uint16_t> v(n);
        std::uint32_t s = seed;
        for (std::size_t i = 0; i < n; ++i) {
          s = s * 1664525U + 1013904223U;
          const float f =
              (float(std::int32_t((s >> 8U) & 0xFFFFU) - 32768) / 32768.0F) *
              0.75F;
          v[i] = float_to_bf16(f);
        }
        return v;
      };

      auto q_host = make_bf16_vec(std::size_t(kMaxTok) * kQStride, 2137U);
      auto nk_host = make_bf16_vec(std::size_t(kMaxTok) * kKvStride, 5242U);
      auto nv_host = make_bf16_vec(std::size_t(kMaxTok) * kKvStride, 8001U);
      auto ck_host = make_bf16_vec(std::size_t(kCap) * kKvStride, 6777U);
      auto cv_host = make_bf16_vec(std::size_t(kCap) * kKvStride, 9888U);

      auto b_q = context.make_buffer(q_host.size() * 2ULL);
      auto b_nk = context.make_buffer(nk_host.size() * 2ULL);
      auto b_nv = context.make_buffer(nv_host.size() * 2ULL);
      auto b_ck = context.make_buffer(ck_host.size() * 2ULL);
      auto b_cv = context.make_buffer(cv_host.size() * 2ULL);
      auto b_out_ref = context.make_buffer(std::size_t(kMaxTok) * kQStride * 2ULL);
      auto b_out_gqa8 = context.make_buffer(std::size_t(kMaxTok) * kQStride * 2ULL);
      auto b_pout =
          context.make_buffer(std::size_t(kMaxTok) * kQHeads * kSplits * 128ULL * 4ULL);
      auto b_plse =
          context.make_buffer(std::size_t(kMaxTok) * kQHeads * kSplits * 8ULL);

      b_q.write(std::as_bytes(std::span(q_host)));
      b_nk.write(std::as_bytes(std::span(nk_host)));
      b_nv.write(std::as_bytes(std::span(nv_host)));
      b_ck.write(std::as_bytes(std::span(ck_host)));
      b_cv.write(std::as_bytes(std::span(cv_host)));

      auto ref_plan = context.prepare_command_plan({
          .key = "test.wi92a.ref.plan",
          .icb_qualified = false,
          .dispatches = {MetalDispatchDescriptor{
              .pipeline_key = "test.wi92a.ref",
              .kind = MetalDispatchKind::threadgroups,
              .barrier_before = false,
              .grid = {.width = 1U, .height = kMaxTok * kQHeads},
              .threads_per_threadgroup = {.width = 256U},
              .resources = {{0, 0, 8}, {1, 1, 8}, {2, 2, 8},
                            {3, 3, 8}, {4, 4, 8}, {5, 5, 8}},
              .dynamic_arguments = {{6, 0, sizeof(RefAttnParamsHost)}},
          }},
      });
      auto gqa8_plan = context.prepare_command_plan({
          .key = "test.wi92a.fast.plan",
          .icb_qualified = false,
          .dispatches = {
              MetalDispatchDescriptor{
                  .pipeline_key = "test.wi92a.split",
                  .kind = MetalDispatchKind::threadgroups,
                  .barrier_before = false,
                  .grid = {.width = kSplits, .height = kKvHeads * 4U},
                  .threads_per_threadgroup = {.width = 256U},
                  .resources = {{0, 0, 8}, {1, 1, 8}, {2, 2, 8}, {3, 3, 8},
                                {4, 4, 8}, {5, 5, 16}, {6, 6, 8}},
                  .dynamic_arguments = {{7, 0, sizeof(SplitAttnParamsHost)}},
              },
              MetalDispatchDescriptor{
                  .pipeline_key = "test.wi92a.merge",
                  .kind = MetalDispatchKind::threadgroups,
                  .barrier_before = true,
                  .grid = {.width = 1U, .height = (kMaxTok * kQHeads + 1U) / 2U},
                  .threads_per_threadgroup = {.width = 64U},
                  .resources = {{0, 5, 16}, {1, 6, 8}, {2, 7, 8}},
                  .dynamic_arguments = {{3, 256, sizeof(MergeAttnParamsHost)}},
              },
          },
      });
      auto p_ref_tab = context.make_parameter_table({
          .key = "test.wi92a.ref.params",
          .byte_size = 256,
          .fields = {{.key = "step", .offset = 0, .size = sizeof(RefAttnParamsHost), .alignment = 4}},
      });
      auto p_gqa8_tab = context.make_parameter_table({
          .key = "test.wi92a.fast.params",
          .byte_size = 512,
          .fields = {{.key = "step", .offset = 0, .size = 512, .alignment = 4}},
      });

      double min_cos = 1.0;
      double worst_max_abs = 0.0;
      for (const bool causal : {false, true}) {
        for (const std::uint32_t tok : {1U, 4U, 5U, 8U}) {
          for (const std::uint32_t ctx : {0U, 17U, 2048U, 2500U}) {
            const RefAttnParamsHost rp{tok, ctx, kQHeads, kKvHeads, kDim, kWin,
                                       kCap, kQStride, kKvStride,
                                       causal ? 1U : 0U};
            const SplitAttnParamsHost sp{tok, ctx, kQHeads, kKvHeads, kDim, kWin,
                                         kCap, kQStride, kKvStride,
                                         causal ? 1U : 0U, kSplits, 1U | (4U << 16U)};
            const MergeAttnParamsHost mp{tok, kQHeads, kSplits, 0U};
            p_ref_tab.write("step", std::as_bytes(std::span(&rp, 1)));
            std::vector<std::byte> gqa8_bytes(512, std::byte{0});
            std::memcpy(gqa8_bytes.data() + 0U, &sp, sizeof(sp));
            std::memcpy(gqa8_bytes.data() + 256U, &mp, sizeof(mp));
            p_gqa8_tab.write("step", gqa8_bytes);

            const std::vector<MetalBufferBinding> ref_bind{
                MetalBufferBinding{0, &b_q, 0},
                MetalBufferBinding{1, &b_nk, 0},
                MetalBufferBinding{2, &b_nv, 0},
                MetalBufferBinding{3, &b_ck, 0},
                MetalBufferBinding{4, &b_cv, 0},
                MetalBufferBinding{5, &b_out_ref, 0},
            };
            const std::vector<MetalBufferBinding> gqa8_bind{
                MetalBufferBinding{0, &b_q, 0},
                MetalBufferBinding{1, &b_nk, 0},
                MetalBufferBinding{2, &b_nv, 0},
                MetalBufferBinding{3, &b_ck, 0},
                MetalBufferBinding{4, &b_cv, 0},
                MetalBufferBinding{5, &b_pout, 0},
                MetalBufferBinding{6, &b_plse, 0},
                MetalBufferBinding{7, &b_out_gqa8, 0},
            };
            static_cast<void>(context.execute_batch(std::array{
                MetalCommandInvocation{&ref_plan, ref_bind, &p_ref_tab},
                MetalCommandInvocation{&gqa8_plan, gqa8_bind, &p_gqa8_tab},
            }));

            const std::size_t elems = std::size_t(tok) * kQStride;
            const auto ref_b = b_out_ref.read(0, elems * 2ULL);
            const auto got_b = b_out_gqa8.read(0, elems * 2ULL);
            std::vector<std::uint16_t> ref_u16(elems), got_u16(elems);
            std::memcpy(ref_u16.data(), ref_b.data(), elems * 2ULL);
            std::memcpy(got_u16.data(), got_b.data(), elems * 2ULL);

            double dot = 0.0, nr = 0.0, ng = 0.0, mabs = 0.0;
            for (std::size_t i = 0; i < elems; ++i) {
              const double a = bf16_to_float(ref_u16[i]);
              const double g = bf16_to_float(got_u16[i]);
              if (!std::isfinite(a) || !std::isfinite(g)) {
                throw std::runtime_error("wi92a gqa8_split nonfinite output");
              }
              dot += a * g;
              nr += a * a;
              ng += g * g;
              mabs = std::max(mabs, std::abs(a - g));
            }
            const double cos_sim =
                (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 1.0;
            min_cos = std::min(min_cos, cos_sim);
            worst_max_abs = std::max(worst_max_abs, mabs);
            if (cos_sim < 0.99999 || mabs > 1.0e-2) {
              throw std::runtime_error(
                  "WI9.2a gqa8_split parity failed (causal=" +
                  std::to_string(causal ? 1 : 0) + " tok=" + std::to_string(tok) +
                  " ctx=" + std::to_string(ctx) +
                  " cos=" + std::to_string(cos_sim) +
                  " max_abs=" + std::to_string(mabs) + ")");
            }
          }
        }
      }
      report["wi92a_gqa8_pb_checked"] = true;
      report["wi92a_gqa8_pb_min_cos"] = min_cos;
      report["wi92a_gqa8_pb_worst_max_abs"] = worst_max_abs;
    }
    // WI9.2b kernel parity test: omlx_m5_draft_attention_gqa8_t8_nax_split
    // (16Q/2KV GQA=8, T<=8) vs omlx_m5_draft_attention reference when Apple10
    // NAX + omlx_m5_attention_nax_prefill.metallib are present.
    {
      const std::filesystem::path lib_dir(argv[3]);
      const std::filesystem::path nax_lib =
          lib_dir / "omlx_m5_attention_nax_prefill.metallib";
      const auto &caps = context.capabilities();
      const bool apple10_nax =
          (caps.device_name.starts_with("Apple M5") ||
           caps.profile.probe.apple_gpu_family >= 10) &&
          caps.profile.probe.runtime_os_major >= 27 &&
          caps.profile.probe.metal4_compiler && caps.profile.probe.tensor_api;
      if (apple10_nax && std::filesystem::is_regular_file(nax_lib)) {
        context.register_library(
            {.key = "test.wi92b.dflash_forward",
             .path = lib_dir / "omlx_m5_dflash_forward.metallib"});
        context.register_library(
            {.key = "test.wi92b.attention_nax_prefill", .path = nax_lib});
        static_cast<void>(context.warmup_pipeline(
            {.key = "test.wi92b.ref",
             .library_key = "test.wi92b.dflash_forward",
             .function_name = "omlx_m5_draft_attention",
             .variant = "test",
             .support_indirect_command_buffers = false}));
        static_cast<void>(context.warmup_pipeline(
            {.key = "test.wi92b.split",
             .library_key = "test.wi92b.attention_nax_prefill",
             .function_name = "omlx_m5_draft_attention_gqa8_t8_nax_split",
             .variant = "test",
             .support_indirect_command_buffers = false}));
        static_cast<void>(context.warmup_pipeline(
            {.key = "test.wi92b.merge",
             .library_key = "test.wi92b.dflash_forward",
             .function_name = "omlx_m5_draft_attention_gqa_merge",
             .variant = "test",
             .support_indirect_command_buffers = false}));

        struct RefAttnParamsHost {
          std::uint32_t tokens, context, query_heads, kv_heads, dim, window,
              capacity, q_stride, nk_stride, is_causal;
        };
        struct SplitAttnParamsHost {
          std::uint32_t tokens, context, query_heads, kv_heads, dim, window,
              capacity, q_stride, nk_stride, is_causal, num_splits, g_tiles;
        };
        struct MergeAttnParamsHost {
          std::uint32_t tokens, query_heads, num_splits, pad;
        };

        constexpr std::uint32_t kMaxTok = 8U;
        constexpr std::uint32_t kQHeads = 16U;
        constexpr std::uint32_t kKvHeads = 2U;
        constexpr std::uint32_t kDim = 128U;
        constexpr std::uint32_t kWin = 2048U;
        constexpr std::uint32_t kCap = 2048U;
        constexpr std::uint32_t kSplits = 32U;
        constexpr std::uint32_t kQStride = kQHeads * kDim;
        constexpr std::uint32_t kKvStride = kKvHeads * kDim;

        auto make_bf16 = [](std::size_t n, std::uint32_t seed) {
          std::vector<std::uint16_t> out(n);
          for (std::size_t i = 0; i < n; ++i) {
            seed = seed * 1664525U + 1013904223U;
            const float f =
                (float((seed >> 16U) & 0xFFU) / 255.0F - 0.5F) * 1.5F;
            std::uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            out[i] = std::uint16_t(u >> 16U);
          }
          return out;
        };
        auto bf16_to_float = [](std::uint16_t v) {
          const std::uint32_t u = std::uint32_t(v) << 16U;
          float f = 0.0F;
          std::memcpy(&f, &u, 4);
          return f;
        };

        auto q_h = make_bf16(kMaxTok * kQStride, 19U);
        auto nk_h = make_bf16(kMaxTok * kKvStride, 47U);
        auto nv_h = make_bf16(kMaxTok * kKvStride, 71U);
        auto ck_h = make_bf16(kCap * kKvStride, 103U);
        auto cv_h = make_bf16(kCap * kKvStride, 137U);

        auto b_q = context.make_buffer(q_h.size() * 2ULL);
        auto b_nk = context.make_buffer(nk_h.size() * 2ULL);
        auto b_nv = context.make_buffer(nv_h.size() * 2ULL);
        auto b_ck = context.make_buffer(ck_h.size() * 2ULL);
        auto b_cv = context.make_buffer(cv_h.size() * 2ULL);
        auto b_pout = context.make_buffer(
            std::size_t(kMaxTok) * kQHeads * kSplits * kDim * sizeof(float));
        auto b_plse = context.make_buffer(
            std::size_t(kMaxTok) * kQHeads * kSplits * 2ULL * sizeof(float));
        auto b_out_ref = context.make_buffer(kMaxTok * kQStride * 2ULL);
        auto b_out_nax = context.make_buffer(kMaxTok * kQStride * 2ULL);
        b_q.write(std::as_bytes(std::span(q_h)));
        b_nk.write(std::as_bytes(std::span(nk_h)));
        b_nv.write(std::as_bytes(std::span(nv_h)));
        b_ck.write(std::as_bytes(std::span(ck_h)));
        b_cv.write(std::as_bytes(std::span(cv_h)));

        auto ref_plan = context.prepare_command_plan({
            .key = "test.wi92b.ref.plan",
            .icb_qualified = false,
            .dispatches = {MetalDispatchDescriptor{
                .pipeline_key = "test.wi92b.ref",
                .kind = MetalDispatchKind::threadgroups,
                .barrier_before = false,
                .grid = {.width = 1U,
                         .height = std::uint64_t(kMaxTok) * kQHeads},
                .threads_per_threadgroup = {.width = 256U},
                .resources = {{0, 0, 8},
                              {1, 1, 8},
                              {2, 2, 8},
                              {3, 3, 8},
                              {4, 4, 8},
                              {5, 5, 16}},
                .dynamic_arguments = {{6, 0, sizeof(RefAttnParamsHost)}},
            }},
        });
        auto nax_plan = context.prepare_command_plan({
            .key = "test.wi92b.nax.plan",
            .icb_qualified = false,
            .dispatches = {
                MetalDispatchDescriptor{
                    .pipeline_key = "test.wi92b.split",
                    .kind = MetalDispatchKind::threadgroups,
                    .barrier_before = false,
                    .grid = {.width = kSplits, .height = kKvHeads},
                    .threads_per_threadgroup = {.width = 256U},
                    .resources = {{0, 0, 8},
                                  {1, 1, 8},
                                  {2, 2, 8},
                                  {3, 3, 8},
                                  {4, 4, 8},
                                  {5, 5, 16},
                                  {6, 6, 16}},
                    .dynamic_arguments = {{7, 0, sizeof(SplitAttnParamsHost)}},
                },
                MetalDispatchDescriptor{
                    .pipeline_key = "test.wi92b.merge",
                    .kind = MetalDispatchKind::threadgroups,
                    .barrier_before = true,
                    .grid = {.width = 1U,
                             .height =
                                 (std::uint64_t(kMaxTok) * kQHeads + 1ULL) /
                                 2ULL},
                    .threads_per_threadgroup = {.width = 64U},
                    .resources = {{0, 5, 16}, {1, 6, 8}, {2, 7, 16}},
                    .dynamic_arguments = {
                        {3, 256, sizeof(MergeAttnParamsHost)}},
                },
            },
        });
        auto p_ref_tab = context.make_parameter_table({
            .key = "test.wi92b.ref.params",
            .byte_size = 256,
            .fields = {{.key = "step",
                        .offset = 0,
                        .size = sizeof(RefAttnParamsHost),
                        .alignment = 4}},
        });
        auto p_nax_tab = context.make_parameter_table({
            .key = "test.wi92b.nax.params",
            .byte_size = 512,
            .fields = {
                {.key = "step", .offset = 0, .size = 512, .alignment = 4}},
        });

        double min_cos = 1.0;
        double worst_max_abs = 0.0;
        for (const bool causal : {false, true}) {
          for (const std::uint32_t tok : {1U, 2U, 3U, 4U, 5U, 7U, 8U}) {
            for (const std::uint32_t ctx : {0U, 17U, 63U, 2048U, 2500U}) {
              const RefAttnParamsHost rp{tok,      ctx,       kQHeads,
                                         kKvHeads, kDim,      kWin,
                                         kCap,     kQStride,  kKvStride,
                                         causal ? 1U : 0U};
              const SplitAttnParamsHost sp{tok,      ctx,       kQHeads,
                                           kKvHeads, kDim,      kWin,
                                           kCap,     kQStride,  kKvStride,
                                           causal ? 1U : 0U,    kSplits,
                                           1U};
              const MergeAttnParamsHost mp{tok, kQHeads, kSplits, 0U};
              p_ref_tab.write("step", std::as_bytes(std::span(&rp, 1)));
              std::vector<std::byte> nax_bytes(512, std::byte{0});
              std::memcpy(nax_bytes.data() + 0U, &sp, sizeof(sp));
              std::memcpy(nax_bytes.data() + 256U, &mp, sizeof(mp));
              p_nax_tab.write("step", nax_bytes);

              const std::vector<MetalBufferBinding> ref_bind{
                  MetalBufferBinding{0, &b_q, 0},
                  MetalBufferBinding{1, &b_nk, 0},
                  MetalBufferBinding{2, &b_nv, 0},
                  MetalBufferBinding{3, &b_ck, 0},
                  MetalBufferBinding{4, &b_cv, 0},
                  MetalBufferBinding{5, &b_out_ref, 0},
              };
              const std::vector<MetalBufferBinding> nax_bind{
                  MetalBufferBinding{0, &b_q, 0},
                  MetalBufferBinding{1, &b_nk, 0},
                  MetalBufferBinding{2, &b_nv, 0},
                  MetalBufferBinding{3, &b_ck, 0},
                  MetalBufferBinding{4, &b_cv, 0},
                  MetalBufferBinding{5, &b_pout, 0},
                  MetalBufferBinding{6, &b_plse, 0},
                  MetalBufferBinding{7, &b_out_nax, 0},
              };
              static_cast<void>(context.execute_batch(std::array{
                  MetalCommandInvocation{&ref_plan, ref_bind, &p_ref_tab},
                  MetalCommandInvocation{&nax_plan, nax_bind, &p_nax_tab},
              }));

              const std::size_t elems = std::size_t(tok) * kQStride;
              const auto ref_b = b_out_ref.read(0, elems * 2ULL);
              const auto got_b = b_out_nax.read(0, elems * 2ULL);
              std::vector<std::uint16_t> ref_u16(elems), got_u16(elems);
              std::memcpy(ref_u16.data(), ref_b.data(), elems * 2ULL);
              std::memcpy(got_u16.data(), got_b.data(), elems * 2ULL);

              double dot = 0.0, nr = 0.0, ng = 0.0, mabs = 0.0;
              for (std::size_t i = 0; i < elems; ++i) {
                const double a = bf16_to_float(ref_u16[i]);
                const double g = bf16_to_float(got_u16[i]);
                if (!std::isfinite(a) || !std::isfinite(g)) {
                  throw std::runtime_error("wi92b gqa8_t8_nax nonfinite output");
                }
                dot += a * g;
                nr += a * a;
                ng += g * g;
                mabs = std::max(mabs, std::abs(a - g));
              }
              const double cos_sim =
                  (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 1.0;
              min_cos = std::min(min_cos, cos_sim);
              worst_max_abs = std::max(worst_max_abs, mabs);
              if (cos_sim < 0.99999 || mabs > 1.0e-2) {
                throw std::runtime_error(
                    "WI9.2b gqa8_t8_nax parity failed (causal=" +
                    std::to_string(causal ? 1 : 0) +
                    " tok=" + std::to_string(tok) +
                    " ctx=" + std::to_string(ctx) +
                    " cos=" + std::to_string(cos_sim) +
                    " max_abs=" + std::to_string(mabs) + ")");
              }
            }
          }
        }
        report["wi92b_gqa8_t8_nax_checked"] = true;
        report["wi92b_gqa8_t8_nax_min_cos"] = min_cos;
        report["wi92b_gqa8_t8_nax_worst_max_abs"] = worst_max_abs;
      }
    }
    // WI6.4a kernel parity + 5-layer cold-DRAM microbench:
    // omlx_m5_draft_attention_gqa4_t8_nax_split (32Q/8KV GQA=4, T<=8)
    // vs omlx_m5_draft_attention reference and gqa4_t4_split baseline.
    {
      const std::filesystem::path lib_dir(argv[3]);
      const std::filesystem::path nax_lib =
          lib_dir / "omlx_m5_attention_nax_prefill.metallib";
      const auto &caps = context.capabilities();
      const bool apple10_nax =
          (caps.device_name.starts_with("Apple M5") ||
           caps.profile.probe.apple_gpu_family >= 10) &&
          caps.profile.probe.runtime_os_major >= 27 &&
          caps.profile.probe.metal4_compiler && caps.profile.probe.tensor_api;
      if (apple10_nax && std::filesystem::is_regular_file(nax_lib)) {
        context.register_library(
            {.key = "test.wi64a.dflash_forward",
             .path = lib_dir / "omlx_m5_dflash_forward.metallib"});
        context.register_library(
            {.key = "test.wi64a.attention_nax_prefill", .path = nax_lib});
        static_cast<void>(context.warmup_pipeline(
            {.key = "test.wi64a.ref",
             .library_key = "test.wi64a.dflash_forward",
             .function_name = "omlx_m5_draft_attention",
             .variant = "test",
             .support_indirect_command_buffers = false}));
        static_cast<void>(context.warmup_pipeline(
            {.key = "test.wi64a.t4_split",
             .library_key = "test.wi64a.dflash_forward",
             .function_name = "omlx_m5_draft_attention_gqa4_t4_split",
             .variant = "test",
             .support_indirect_command_buffers = false}));
        static_cast<void>(context.warmup_pipeline(
            {.key = "test.wi64a.nax_split",
             .library_key = "test.wi64a.attention_nax_prefill",
             .function_name = "omlx_m5_draft_attention_gqa4_t8_nax_split",
             .variant = "test",
             .support_indirect_command_buffers = false}));
        static_cast<void>(context.warmup_pipeline(
            {.key = "test.wi64a.merge",
             .library_key = "test.wi64a.dflash_forward",
             .function_name = "omlx_m5_draft_attention_gqa_merge",
             .variant = "test",
             .support_indirect_command_buffers = false}));

        struct RefAttnParamsHost {
          std::uint32_t tokens, context, query_heads, kv_heads, dim, window,
              capacity, q_stride, nk_stride, is_causal;
        };
        struct SplitAttnParamsHost {
          std::uint32_t tokens, context, query_heads, kv_heads, dim, window,
              capacity, q_stride, nk_stride, is_causal, num_splits, g_tiles;
        };
        struct MergeAttnParamsHost {
          std::uint32_t tokens, query_heads, num_splits, pad;
        };

        constexpr std::uint32_t kMaxTok = 8U;
        constexpr std::uint32_t kQHeads = 32U;
        constexpr std::uint32_t kKvHeads = 8U;
        constexpr std::uint32_t kDim = 128U;
        constexpr std::uint32_t kWin = 2048U;
        constexpr std::uint32_t kCap = 2048U;
        constexpr std::uint32_t kMaxSplits = 32U;
        constexpr std::uint32_t kParitySplits = 20U;
        constexpr std::uint32_t kQStride = kQHeads * kDim;
        constexpr std::uint32_t kKvStride = kKvHeads * kDim;

        auto make_bf16 = [](std::size_t n, std::uint32_t seed) {
          std::vector<std::uint16_t> out(n);
          for (std::size_t i = 0; i < n; ++i) {
            seed = seed * 1664525U + 1013904223U;
            const float f =
                (float((seed >> 16U) & 0xFFU) / 255.0F - 0.5F) * 1.5F;
            std::uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            out[i] = std::uint16_t(u >> 16U);
          }
          return out;
        };
        auto bf16_to_float = [](std::uint16_t v) {
          const std::uint32_t u = std::uint32_t(v) << 16U;
          float f = 0.0F;
          std::memcpy(&f, &u, 4);
          return f;
        };

        auto q_h = make_bf16(kMaxTok * kQStride, 29U);
        auto nk_h = make_bf16(kMaxTok * kKvStride, 53U);
        auto nv_h = make_bf16(kMaxTok * kKvStride, 89U);
        auto ck_h = make_bf16(kCap * kKvStride, 113U);
        auto cv_h = make_bf16(kCap * kKvStride, 149U);

        auto b_q = context.make_buffer(q_h.size() * 2ULL);
        auto b_nk = context.make_buffer(nk_h.size() * 2ULL);
        auto b_nv = context.make_buffer(nv_h.size() * 2ULL);
        auto b_ck = context.make_buffer(ck_h.size() * 2ULL);
        auto b_cv = context.make_buffer(cv_h.size() * 2ULL);
        auto b_pout = context.make_buffer(
            std::size_t(kMaxTok) * kQHeads * kMaxSplits * kDim * sizeof(float));
        auto b_plse = context.make_buffer(
            std::size_t(kMaxTok) * kQHeads * kMaxSplits * 2ULL * sizeof(float));
        auto b_out_ref = context.make_buffer(kMaxTok * kQStride * 2ULL);
        auto b_out_nax = context.make_buffer(kMaxTok * kQStride * 2ULL);
        b_q.write(std::as_bytes(std::span(q_h)));
        b_nk.write(std::as_bytes(std::span(nk_h)));
        b_nv.write(std::as_bytes(std::span(nv_h)));
        b_ck.write(std::as_bytes(std::span(ck_h)));
        b_cv.write(std::as_bytes(std::span(cv_h)));

        auto ref_plan = context.prepare_command_plan({
            .key = "test.wi64a.ref.plan",
            .icb_qualified = false,
            .dispatches = {MetalDispatchDescriptor{
                .pipeline_key = "test.wi64a.ref",
                .kind = MetalDispatchKind::threadgroups,
                .barrier_before = false,
                .grid = {.width = 1U,
                         .height = std::uint64_t(kMaxTok) * kQHeads},
                .threads_per_threadgroup = {.width = 256U},
                .resources = {{0, 0, 8},
                              {1, 1, 8},
                              {2, 2, 8},
                              {3, 3, 8},
                              {4, 4, 8},
                              {5, 5, 16}},
                .dynamic_arguments = {{6, 0, sizeof(RefAttnParamsHost)}},
            }},
        });
        auto nax_plan = context.prepare_command_plan({
            .key = "test.wi64a.nax.parity.plan",
            .icb_qualified = false,
            .dispatches = {
                MetalDispatchDescriptor{
                    .pipeline_key = "test.wi64a.nax_split",
                    .kind = MetalDispatchKind::threadgroups,
                    .barrier_before = false,
                    .grid = {.width = kParitySplits, .height = kKvHeads},
                    .threads_per_threadgroup = {.width = 128U},
                    .resources = {{0, 0, 8},
                                  {1, 1, 8},
                                  {2, 2, 8},
                                  {3, 3, 8},
                                  {4, 4, 8},
                                  {5, 5, 16},
                                  {6, 6, 16}},
                    .dynamic_arguments = {{7, 0, sizeof(SplitAttnParamsHost)}},
                },
                MetalDispatchDescriptor{
                    .pipeline_key = "test.wi64a.merge",
                    .kind = MetalDispatchKind::threadgroups,
                    .barrier_before = true,
                    .grid = {.width = 1U,
                             .height =
                                 (std::uint64_t(kMaxTok) * kQHeads + 1ULL) /
                                 2ULL},
                    .threads_per_threadgroup = {.width = 64U},
                    .resources = {{0, 5, 16}, {1, 6, 8}, {2, 7, 16}},
                    .dynamic_arguments = {
                        {3, 256, sizeof(MergeAttnParamsHost)}},
                },
            },
        });
        auto p_ref_tab = context.make_parameter_table({
            .key = "test.wi64a.ref.params",
            .byte_size = 256,
            .fields = {{.key = "step",
                        .offset = 0,
                        .size = sizeof(RefAttnParamsHost),
                        .alignment = 4}},
        });
        auto p_nax_tab = context.make_parameter_table({
            .key = "test.wi64a.nax.params",
            .byte_size = 512,
            .fields = {
                {.key = "step", .offset = 0, .size = 512, .alignment = 4}},
        });

        double min_cos = 1.0;
        double worst_max_abs = 0.0;
        for (const bool causal : {false, true}) {
          for (const std::uint32_t tok : {1U, 4U, 7U, 8U}) {
            for (const std::uint32_t ctx : {0U, 7U, 513U, 2040U, 2048U, 3000U}) {
              const RefAttnParamsHost rp{tok,      ctx,       kQHeads,
                                         kKvHeads, kDim,      kWin,
                                         kCap,     kQStride,  kKvStride,
                                         causal ? 1U : 0U};
              const SplitAttnParamsHost sp{tok,           ctx,      kQHeads,
                                           kKvHeads,      kDim,     kWin,
                                           kCap,          kQStride, kKvStride,
                                           causal ? 1U : 0U, kParitySplits,
                                           1U};
              const MergeAttnParamsHost mp{tok, kQHeads, kParitySplits, 0U};
              p_ref_tab.write("step", std::as_bytes(std::span(&rp, 1)));
              std::vector<std::byte> nax_bytes(512, std::byte{0});
              std::memcpy(nax_bytes.data() + 0U, &sp, sizeof(sp));
              std::memcpy(nax_bytes.data() + 256U, &mp, sizeof(mp));
              p_nax_tab.write("step", nax_bytes);

              const std::vector<MetalBufferBinding> ref_bind{
                  MetalBufferBinding{0, &b_q, 0},
                  MetalBufferBinding{1, &b_nk, 0},
                  MetalBufferBinding{2, &b_nv, 0},
                  MetalBufferBinding{3, &b_ck, 0},
                  MetalBufferBinding{4, &b_cv, 0},
                  MetalBufferBinding{5, &b_out_ref, 0},
              };
              const std::vector<MetalBufferBinding> nax_bind{
                  MetalBufferBinding{0, &b_q, 0},
                  MetalBufferBinding{1, &b_nk, 0},
                  MetalBufferBinding{2, &b_nv, 0},
                  MetalBufferBinding{3, &b_ck, 0},
                  MetalBufferBinding{4, &b_cv, 0},
                  MetalBufferBinding{5, &b_pout, 0},
                  MetalBufferBinding{6, &b_plse, 0},
                  MetalBufferBinding{7, &b_out_nax, 0},
              };
              static_cast<void>(context.execute_batch(std::array{
                  MetalCommandInvocation{&ref_plan, ref_bind, &p_ref_tab},
                  MetalCommandInvocation{&nax_plan, nax_bind, &p_nax_tab},
              }));

              const std::size_t elems = std::size_t(tok) * kQStride;
              const auto ref_b = b_out_ref.read(0, elems * 2ULL);
              const auto got_b = b_out_nax.read(0, elems * 2ULL);
              std::vector<std::uint16_t> ref_u16(elems), got_u16(elems);
              std::memcpy(ref_u16.data(), ref_b.data(), elems * 2ULL);
              std::memcpy(got_u16.data(), got_b.data(), elems * 2ULL);

              double dot = 0.0, nr = 0.0, ng = 0.0, mabs = 0.0;
              for (std::size_t i = 0; i < elems; ++i) {
                const double a = bf16_to_float(ref_u16[i]);
                const double g = bf16_to_float(got_u16[i]);
                if (!std::isfinite(a) || !std::isfinite(g)) {
                  throw std::runtime_error("wi64a gqa4_t8_nax nonfinite output");
                }
                dot += a * g;
                nr += a * a;
                ng += g * g;
                mabs = std::max(mabs, std::abs(a - g));
              }
              const double cos_sim =
                  (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 1.0;
              min_cos = std::min(min_cos, cos_sim);
              worst_max_abs = std::max(worst_max_abs, mabs);
              if (cos_sim < 0.9999 || mabs > 2.0e-2) {
                throw std::runtime_error(
                    "WI6.4a gqa4_t8_nax parity failed (causal=" +
                    std::to_string(causal ? 1 : 0) +
                    " tok=" + std::to_string(tok) +
                    " ctx=" + std::to_string(ctx) +
                    " cos=" + std::to_string(cos_sim) +
                    " max_abs=" + std::to_string(mabs) + ")");
              }
            }
          }
        }
        report["wi64a_gqa4_t8_nax_checked"] = true;
        report["wi64a_gqa4_t8_nax_min_cos"] = min_cos;
        report["wi64a_gqa4_t8_nax_worst_max_abs"] = worst_max_abs;

        // 5-layer cold-DRAM rotating-set microbenchmark (4 sets x 5 layers =
        // 167.8 MB > 128 MB M5 Ultra SLC) comparing gqa4_t4_s15 vs gqa4_t8_nax.
        constexpr std::uint32_t kLayers = 5U;
        constexpr std::uint32_t kRotSets = 4U;
        std::vector<MetalBuffer> cold_ck, cold_cv;
        cold_ck.reserve(kRotSets * kLayers);
        cold_cv.reserve(kRotSets * kLayers);
        for (std::uint32_t s = 0; s < kRotSets * kLayers; ++s) {
          cold_ck.push_back(context.make_buffer(ck_h.size() * 2ULL));
          cold_cv.push_back(context.make_buffer(cv_h.size() * 2ULL));
          cold_ck.back().write(std::as_bytes(std::span(ck_h)));
          cold_cv.back().write(std::as_bytes(std::span(cv_h)));
        }

        auto bench_5l = [&](bool nax, std::uint32_t sp_cnt) -> double {
          const std::string tag =
              std::string(nax ? "nax" : "t4") + "_s" + std::to_string(sp_cnt);
          auto plan = context.prepare_command_plan({
              .key = "test.wi64a.bench." + tag,
              .icb_qualified = false,
              .dispatches = {
                  MetalDispatchDescriptor{
                      .pipeline_key = nax ? "test.wi64a.nax_split"
                                          : "test.wi64a.t4_split",
                      .kind = MetalDispatchKind::threadgroups,
                      .barrier_before = false,
                      .grid = {.width = sp_cnt,
                               .height = nax ? std::uint64_t(kKvHeads)
                                             : (std::uint64_t(kKvHeads) * 2ULL)},
                      .threads_per_threadgroup = {.width = nax ? 128U : 256U},
                      .resources = {{0, 0, 8},
                                    {1, 1, 8},
                                    {2, 2, 8},
                                    {3, 3, 8},
                                    {4, 4, 8},
                                    {5, 5, 16},
                                    {6, 6, 16}},
                      .dynamic_arguments = {{7, 0, sizeof(SplitAttnParamsHost)}},
                  },
                  MetalDispatchDescriptor{
                      .pipeline_key = "test.wi64a.merge",
                      .kind = MetalDispatchKind::threadgroups,
                      .barrier_before = true,
                      .grid = {.width = 1U,
                               .height =
                                   (std::uint64_t(kMaxTok) * kQHeads + 1ULL) /
                                   2ULL},
                      .threads_per_threadgroup = {.width = 64U},
                      .resources = {{0, 5, 16}, {1, 6, 8}, {2, 7, 16}},
                      .dynamic_arguments = {
                          {3, 256, sizeof(MergeAttnParamsHost)}},
                  },
              },
          });
          auto ptab = context.make_parameter_table({
              .key = "test.wi64a.bench.params." + tag,
              .byte_size = 512,
              .fields = {
                  {.key = "step", .offset = 0, .size = 512, .alignment = 4}},
          });
          const SplitAttnParamsHost sp{kMaxTok,   2048U,    kQHeads,
                                       kKvHeads,  kDim,     kWin,
                                       kCap,      kQStride, kKvStride,
                                       0U,        sp_cnt,   nax ? 1U : 2U};
          const MergeAttnParamsHost mp{kMaxTok, kQHeads, sp_cnt, 0U};
          std::vector<std::byte> bytes(512, std::byte{0});
          std::memcpy(bytes.data() + 0U, &sp, sizeof(sp));
          std::memcpy(bytes.data() + 256U, &mp, sizeof(mp));
          ptab.write("step", bytes);

          std::vector<std::vector<MetalBufferBinding>> binds(kRotSets * kLayers);
          std::vector<std::array<MetalCommandInvocation, kLayers>> batches(
              kRotSets);
          for (std::uint32_t r = 0; r < kRotSets; ++r) {
            for (std::uint32_t l = 0; l < kLayers; ++l) {
              const std::uint32_t idx = r * kLayers + l;
              binds[idx] = {
                  MetalBufferBinding{0, &b_q, 0},
                  MetalBufferBinding{1, &b_nk, 0},
                  MetalBufferBinding{2, &b_nv, 0},
                  MetalBufferBinding{3, &cold_ck[idx], 0},
                  MetalBufferBinding{4, &cold_cv[idx], 0},
                  MetalBufferBinding{5, &b_pout, 0},
                  MetalBufferBinding{6, &b_plse, 0},
                  MetalBufferBinding{7, &b_out_nax, 0},
              };
              batches[r][l] = MetalCommandInvocation{&plan, binds[idx], &ptab};
            }
          }
          for (std::uint32_t w = 0; w < 4U; ++w) {
            static_cast<void>(context.execute_batch(batches[w % kRotSets]));
          }
          std::vector<double> samples;
          samples.reserve(16);
          for (std::uint32_t rep = 0; rep < 16U; ++rep) {
            const auto sub = context.execute_batch(batches[rep % kRotSets]);
            samples.push_back(sub.timing.gpu_ms > 0.0 ? sub.timing.gpu_ms
                                                      : sub.timing.wall_ms);
          }
          std::sort(samples.begin(), samples.end());
          return (samples[7] + samples[8]) * 0.5;
        };

        const double base_t4_ms = bench_5l(false, 15U);
        report["wi64a_5l_gqa4_t4_s15_ms"] = base_t4_ms;
        double best_ms = base_t4_ms;
        std::uint32_t best_sp = 0U;
        for (const std::uint32_t sp_cnt : {10U, 15U, 20U, 30U, 32U}) {
          const double nax_ms = bench_5l(true, sp_cnt);
          report["wi64a_5l_gqa4_t8_nax_s" + std::to_string(sp_cnt) + "_ms"] =
              nax_ms;
          if (nax_ms < best_ms) {
            best_ms = nax_ms;
            best_sp = sp_cnt;
          }
        }
        report["wi64a_5l_best_splits"] = best_sp;
        report["wi64a_5l_best_ms"] = best_ms;
        report["wi64a_5l_saved_ms"] = base_t4_ms - best_ms;
        report["wi64a_5l_speedup"] =
            best_ms > 0.0 ? (base_t4_ms / best_ms) : 0.0;
      }
    }
    std::ofstream(std::filesystem::path(argv[2]) / "native-traces.json")
        << traces.dump();
    if (!run_stage2_narrow_vocab_tests(context, std::filesystem::path(argv[3]),
                                       report)) {
      passed = false;
    }
    report["passed"] = passed;
    std::cout << report.dump(2) << '\n';
    return passed ? 0 : 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
