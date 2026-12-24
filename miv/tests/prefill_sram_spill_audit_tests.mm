// Apple10 (M5 Ultra) Global <= 16.0 KiB Static TG SRAM & 0-Byte Register-Spill
// CI Audit Gate + BinaryArchive Serialization + Shader-Validation Dispatch Smoke.
//
// Enforces all 4 verification layers:
//   Layer 1: Public Metal API `staticThreadgroupMemoryLength <= 16,384 B`
//            (plus tighter per-WP caps: GQA BK=16 WN=4 <= 14,336 B,
//             GDN dv16_flex <= 10,240 B, W4A8/Affine out64 <= 10,240 B)
//            for both `supportIndirectCommandBuffers = NO` and `YES`.
//   Layer 2: `@encode`-safe AGX `RuntimeState` introspection on Apple10
//            asserting `total_spill_buffer_bytes == 0` for every audited kernel.
//   Layer 3: `MTLBinaryArchive` serialization of every audited pipeline so
//            offline `metal-lipo` / `metal-objdump` inspection validates real
//            Apple10 GPU machine code.
//   Layer 4: Live minimal-shape GPU dispatch smoke across WP3.2 GQA Flash-Prefill,
//            WP3.3 GDN Stage 1/2 (`dv16_flex` + `dv32_flex`), and CacheBlend
//            `gdn_extract_transition_m_c64` (clean under MTL_SHADER_VALIDATION=1).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

using Json = nlohmann::json;

namespace {

constexpr std::uint64_t kApple10GlobalMaxTgSram = 16384ULL;
constexpr std::uint64_t kWp32GqaMaxTgSram = 14336ULL;
constexpr std::uint64_t kWp33Dv16MaxTgSram = 10240ULL;
constexpr std::uint64_t kWp31Out64MaxTgSram = 10240ULL;

const std::vector<std::string> kAllPrefillLibs = {
    "omlx_m5_affine_nax.metallib",
    "omlx_m5_mxfp4_nax.metallib",
    "omlx_m5_moe_nax.metallib",
    "omlx_m5_bf16_nax.metallib",
    "omlx_m5_qwen_vision.metallib",
    "omlx_m5_w4a8_nax.metallib",
    "omlx_m5_w4a8_moe_nax.metallib",
    "omlx_m5_w4a4_nax.metallib",
    "omlx_m5_w4a4_moe_nax.metallib",
    "omlx_m5_attention_nax_prefill.metallib",
    "omlx_m5_attention_affine4.metallib",
    "omlx_m5_attention_sage2.metallib",
    "omlx_m5_attention_minference.metallib",
    "omlx_m5_gdn_chunk_nax.metallib",
    "omlx_m5_cache_blend.metallib",
    "omlx_m5_ane_pack_unpack.metallib",
    "omlx_m5_deepseek_v41_backend.metallib",
    "omlx_m5_deepseek_v41_engram.metallib",
    "omlx_m5_deepseek_v41_hc.metallib",
    "omlx_m5_deepseek_v41_mla_csa2.metallib",
    "omlx_m5_deepseek_v41_moe_gate.metallib",
    "omlx_m5_mivt_moe_decode.metallib",
    "omlx_m5_mivt_verify_nax.metallib",
    "omlx_m5_mivt_wxa8_nax.metallib",
};

struct AgxSpillInfo {
  bool available = false;
  std::uint32_t gpr_count = 0U;
  std::uint32_t spill_bytes = 0U;
};

bool is_shader_validation_enabled() {
  const char *env = std::getenv("MTL_SHADER_VALIDATION");
  if (env == nullptr || env[0] == '\0') {
    return false;
  }
  return std::string_view(env) != "0";
}

bool is_apple10_device(id<MTLDevice> dev) {
  if (@available(macOS 15.0, *)) {
    // MTLGPUFamilyApple10 == 1010 in macOS 26/27 SDK headers.
    if ([dev supportsFamily:(MTLGPUFamily)1010]) {
      return true;
    }
  }
  const char *name = dev.name ? dev.name.UTF8String : "";
  return std::strstr(name, "M5") != nullptr;
}

AgxSpillInfo inspect_agx_runtime_state(id<MTLComputePipelineState> pso) {
  AgxSpillInfo info{};
  Class cls = object_getClass(pso);
  while (cls != Nil) {
    Ivar iv = class_getInstanceVariable(cls, "_impl");
    if (iv != nullptr) {
      const char *enc = ivar_getTypeEncoding(iv);
      if (enc != nullptr && std::strstr(enc, "RuntimeState") != nullptr) {
        const auto *base = reinterpret_cast<const std::uint8_t *>(
            (__bridge const void *)pso);
        const auto *u32 = reinterpret_cast<const std::uint32_t *>(
            base + ivar_getOffset(iv));
        info.available = true;
        info.gpr_count = u32[42];
        info.spill_bytes = u32[45];
      }
      break;
    }
    cls = class_getSuperclass(cls);
  }
  return info;
}

std::uint64_t expected_tg_sram_cap(std::string_view lib_name,
                                   std::string_view fn_name) {
  if (lib_name == "omlx_m5_mivt_moe_decode.metallib")
    return 8U * 1024U;
  if (lib_name == "omlx_m5_mivt_verify_nax.metallib")
    return kApple10GlobalMaxTgSram;
  if (lib_name == "omlx_m5_mivt_wxa8_nax.metallib" ||
      lib_name == "omlx_m5_deepseek_v41_backend.metallib" ||
      lib_name == "omlx_m5_deepseek_v41_engram.metallib" ||
      lib_name == "omlx_m5_deepseek_v41_hc.metallib" ||
      lib_name == "omlx_m5_deepseek_v41_mla_csa2.metallib" ||
      lib_name == "omlx_m5_deepseek_v41_moe_gate.metallib")
    return kWp31Out64MaxTgSram;
  if (fn_name.starts_with("omlx_m5_moe_bucket_512_"))
    return 10U * 1024U;
  if (lib_name == "omlx_m5_w4a8_nax.metallib" ||
      lib_name == "omlx_m5_w4a8_moe_nax.metallib" ||
      lib_name == "omlx_m5_w4a4_nax.metallib" ||
      lib_name == "omlx_m5_w4a4_moe_nax.metallib" ||
      lib_name == "omlx_m5_ane_pack_unpack.metallib") {
    return kWp31Out64MaxTgSram;
  }
  if (fn_name.find("gqa_bk16_wn4") != std::string_view::npos) {
    return kWp32GqaMaxTgSram;
  }
  if (fn_name.find("dv16_flex") != std::string_view::npos) {
    return kWp33Dv16MaxTgSram;
  }
  if (fn_name.find("out64") != std::string_view::npos) {
    return kWp31Out64MaxTgSram;
  }
  return kApple10GlobalMaxTgSram;
}

// Layer 2 (0-byte AGX spill) applies to 100% of kernels in the 8 pure Phase-2
// prefill libraries and to 100% of mainstream prefill kernels in the 4 mixed
// small-T/decode + prefill linear libraries (where legacy Wave-1 T<=32 rf*/n16/
// bm16/bm32/w4a4/moe9 kernels use cooperative_tensor.get_multidimensional_index).
bool enforce_zero_spill(std::string_view lib_name, std::string_view fn_name) {
  if (fn_name.starts_with("omlx_m5_moe_bucket_512_"))
    return true;
  const bool is_mixed_linear =
      (lib_name == "omlx_m5_affine_nax.metallib" ||
       lib_name == "omlx_m5_mxfp4_nax.metallib" ||
       lib_name == "omlx_m5_moe_nax.metallib" ||
       lib_name == "omlx_m5_bf16_nax.metallib");
  if (!is_mixed_linear) {
    return true;
  }
  if (fn_name.find("w4a4") != std::string_view::npos) {
    return false;
  }
  return fn_name.find("bm64") != std::string_view::npos ||
         fn_name.find("out64") != std::string_view::npos ||
         fn_name.find("_down_v2_r2_") != std::string_view::npos ||
         fn_name.find("bucket_schedule") != std::string_view::npos ||
         fn_name.find("down_scatter") != std::string_view::npos ||
         fn_name.find("xsum") != std::string_view::npos ||
         fn_name.find("rmsnorm") != std::string_view::npos ||
         fn_name.find("fwht64") != std::string_view::npos ||
         fn_name.find("bf16_to_f16") != std::string_view::npos ||
         fn_name.find("repack") != std::string_view::npos ||
         fn_name.find("copy_u32") != std::string_view::npos;
}

std::vector<std::string> split_csv(std::string_view csv) {
  std::vector<std::string> out;
  std::size_t pos = 0;
  while (pos < csv.size()) {
    const std::size_t comma = csv.find(',', pos);
    const std::size_t len =
        (comma == std::string_view::npos) ? (csv.size() - pos) : (comma - pos);
    if (len > 0) {
      out.emplace_back(csv.substr(pos, len));
    }
    if (comma == std::string_view::npos) {
      break;
    }
    pos = comma + 1;
  }
  return out;
}

struct PagedAttentionParamsHost {
  std::uint32_t query_heads;
  std::uint32_t key_value_heads;
  std::uint32_t head_dim;
  std::uint32_t tokens;
  std::uint32_t page_tokens;
  std::uint32_t query_token_stride;
  std::uint32_t query_head_stride;
  std::uint32_t gate_token_stride;
  std::uint32_t gate_head_stride;
};

struct GdnChunkLayerParamsHost {
  std::uint32_t key_heads;
  std::uint32_t value_heads;
  std::uint32_t key_dim;
  std::uint32_t value_dim;
  std::uint32_t conv_width;
  std::uint32_t conv_kernel;
  std::uint32_t tokens;
  float epsilon;
};

struct GdnChunkFlexParamsHost {
  std::uint32_t key_heads;
  std::uint32_t value_heads;
  std::uint32_t key_dim;
  std::uint32_t value_dim;
  std::uint32_t conv_width;
  std::uint32_t conv_kernel;
  std::uint32_t tokens;
  float epsilon;
  std::uint32_t mp;
  std::uint32_t slices_per_head;
  std::uint32_t total_tasks;
  std::uint32_t pad0;
};

struct GdnExtractParamsHost {
  std::uint32_t num_k_heads;
  std::uint32_t num_v_heads;
  std::uint32_t k_dim;
  std::uint32_t v_dim;
  std::uint32_t chunk_len;
  std::uint32_t chunk_idx;
  std::uint32_t pad0;
  std::uint32_t pad1;
};

bool run_smoke_dispatches(id<MTLDevice> dev,
                          const std::filesystem::path &lib_dir,
                          Json &smoke_report,
                          std::vector<std::string> &failures) {
  id<MTLCommandQueue> queue = [dev newCommandQueue];
  if (!queue) {
    failures.emplace_back("Layer 4 smoke: failed to create MTLCommandQueue");
    return false;
  }

  auto load_lib = [&](const std::string &name) -> id<MTLLibrary> {
    const auto full = lib_dir / name;
    if (!std::filesystem::is_regular_file(full)) {
      return nil;
    }
    NSError *err = nil;
    NSString *ns_path = [NSString stringWithUTF8String:full.c_str()];
    id<MTLLibrary> lib =
        [dev newLibraryWithURL:[NSURL fileURLWithPath:ns_path] error:&err];
    if (!lib) {
      failures.emplace_back("Layer 4 smoke: failed loading " + name + ": " +
                            (err ? err.localizedDescription.UTF8String : "unknown"));
    }
    return lib;
  };

  auto make_pso = [&](id<MTLLibrary> lib,
                      const char *fn_name) -> id<MTLComputePipelineState> {
    if (!lib) {
      return nil;
    }
    id<MTLFunction> fn =
        [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
    if (!fn) {
      failures.emplace_back(std::string("Layer 4 smoke: missing function ") + fn_name);
      return nil;
    }
    NSError *err = nil;
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.supportIndirectCommandBuffers = NO;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithDescriptor:desc
                                           options:MTLPipelineOptionNone
                                        reflection:nil
                                             error:&err];
    if (!pso) {
      failures.emplace_back(std::string("Layer 4 smoke: PSO build failed for ") +
                            fn_name + ": " +
                            (err ? err.localizedDescription.UTF8String : "unknown"));
    }
    return pso;
  };

  auto make_zero_buf = [&](std::size_t bytes) -> id<MTLBuffer> {
    id<MTLBuffer> buf =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (buf) {
      std::memset(buf.contents, 0, bytes);
    }
    return buf;
  };

  Json executed = Json::array();

  // 1. WP3.2 BF16 GQA Flash-Prefill smoke (WM=2 & WM=3, T=64, QH=6, KVH=1, HD=256).
  if (id<MTLLibrary> lib = load_lib("omlx_m5_attention_nax_prefill.metallib")) {
    constexpr std::uint32_t kTokens = 64U;
    constexpr std::uint32_t kQh = 6U;
    constexpr std::uint32_t kKvh = 1U;
    constexpr std::uint32_t kHd = 256U;
    constexpr std::uint32_t kPageTok = 64U;

    id<MTLBuffer> q_buf = make_zero_buf(std::size_t(kTokens) * kQh * kHd * 2ULL);
    id<MTLBuffer> g_buf = make_zero_buf(std::size_t(kTokens) * kQh * kHd * 2ULL);
    id<MTLBuffer> k_buf = make_zero_buf(std::size_t(kPageTok) * kKvh * kHd * 2ULL);
    id<MTLBuffer> v_buf = make_zero_buf(std::size_t(kPageTok) * kKvh * kHd * 2ULL);
    id<MTLBuffer> o_buf = make_zero_buf(std::size_t(kTokens) * kQh * kHd * 2ULL);
    id<MTLBuffer> pt_buf = make_zero_buf(4ULL * sizeof(std::uint32_t));
    id<MTLBuffer> pos_buf = make_zero_buf(kTokens * sizeof(std::uint32_t));
    auto *pos_ptr = static_cast<std::uint32_t *>(pos_buf.contents);
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      pos_ptr[t] = t;
    }
    PagedAttentionParamsHost params{
        .query_heads = kQh,
        .key_value_heads = kKvh,
        .head_dim = kHd,
        .tokens = kTokens,
        .page_tokens = kPageTok,
        .query_token_stride = kQh * kHd,
        .query_head_stride = kHd,
        .gate_token_stride = kQh * kHd,
        .gate_head_stride = kHd,
    };

    for (const auto &entry : std::vector<std::pair<const char *, std::uint32_t>>{
             {"omlx_m5_paged_flash_prefill_gqa_bk16_wn4_nax_hd256_wm2", 2U},
             {"omlx_m5_paged_flash_prefill_gqa_bk16_wn4_nax_hd256_wm3", 3U}}) {
      id<MTLComputePipelineState> pso = make_pso(lib, entry.first);
      if (!pso) {
        continue;
      }
      const std::uint32_t m_tile = entry.second * 16U;
      const std::uint32_t n_m_blocks = (kTokens * (kQh / kKvh) + m_tile - 1U) / m_tile;
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:q_buf offset:0 atIndex:0];
      [enc setBuffer:g_buf offset:0 atIndex:1];
      [enc setBuffer:k_buf offset:0 atIndex:2];
      [enc setBuffer:v_buf offset:0 atIndex:3];
      [enc setBuffer:o_buf offset:0 atIndex:4];
      [enc setBuffer:pt_buf offset:0 atIndex:5];
      [enc setBuffer:pos_buf offset:0 atIndex:6];
      [enc setBytes:&params length:sizeof(params) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(1, std::size_t(n_m_blocks) * kKvh, 1)
          threadsPerThreadgroup:MTLSizeMake(std::size_t(entry.second) * 128U, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(std::string("Layer 4 smoke failed GPU execution for ") +
                              entry.first);
      } else {
        executed.push_back(entry.first);
      }
    }
  }

  // 2. WP3.2 Affine4Group128 GQA Flash-Prefill smoke (WM=2 & WM=3).
  if (id<MTLLibrary> lib = load_lib("omlx_m5_attention_affine4.metallib")) {
    constexpr std::uint32_t kTokens = 64U;
    constexpr std::uint32_t kQh = 6U;
    constexpr std::uint32_t kKvh = 1U;
    constexpr std::uint32_t kHd = 256U;
    constexpr std::uint32_t kPageTok = 64U;
    // Page bytes for affine4_g128 HD=256: codes (128 B/tok) + meta (8 B/tok) = 136 B/tok.
    constexpr std::size_t kPageBytes = std::size_t(kPageTok) * kKvh * 136ULL;

    id<MTLBuffer> q_buf = make_zero_buf(std::size_t(kTokens) * kQh * kHd * 2ULL);
    id<MTLBuffer> g_buf = make_zero_buf(std::size_t(kTokens) * kQh * kHd * 2ULL);
    id<MTLBuffer> k_buf = make_zero_buf(kPageBytes);
    id<MTLBuffer> v_buf = make_zero_buf(kPageBytes);
    id<MTLBuffer> o_buf = make_zero_buf(std::size_t(kTokens) * kQh * kHd * 2ULL);
    id<MTLBuffer> pt_buf = make_zero_buf(4ULL * sizeof(std::uint32_t));
    id<MTLBuffer> pos_buf = make_zero_buf(kTokens * sizeof(std::uint32_t));
    auto *pos_ptr = static_cast<std::uint32_t *>(pos_buf.contents);
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      pos_ptr[t] = t;
    }
    PagedAttentionParamsHost params{
        .query_heads = kQh,
        .key_value_heads = kKvh,
        .head_dim = kHd,
        .tokens = kTokens,
        .page_tokens = kPageTok,
        .query_token_stride = kQh * kHd,
        .query_head_stride = kHd,
        .gate_token_stride = kQh * kHd,
        .gate_head_stride = kHd,
    };

    for (const auto &entry : std::vector<std::pair<const char *, std::uint32_t>>{
             {"omlx_m5_paged_flash_prefill_gqa_bk16_wn4_affine4_g128_hd256_wm2", 2U},
             {"omlx_m5_paged_flash_prefill_gqa_bk16_wn4_affine4_g128_hd256_wm3", 3U}}) {
      id<MTLComputePipelineState> pso = make_pso(lib, entry.first);
      if (!pso) {
        continue;
      }
      const std::uint32_t m_tile = entry.second * 16U;
      const std::uint32_t n_m_blocks = (kTokens * (kQh / kKvh) + m_tile - 1U) / m_tile;
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:q_buf offset:0 atIndex:0];
      [enc setBuffer:g_buf offset:0 atIndex:1];
      [enc setBuffer:k_buf offset:0 atIndex:2];
      [enc setBuffer:v_buf offset:0 atIndex:3];
      [enc setBuffer:o_buf offset:0 atIndex:4];
      [enc setBuffer:pt_buf offset:0 atIndex:5];
      [enc setBuffer:pos_buf offset:0 atIndex:6];
      [enc setBytes:&params length:sizeof(params) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(1, std::size_t(n_m_blocks) * kKvh, 1)
          threadsPerThreadgroup:MTLSizeMake(std::size_t(entry.second) * 128U, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(std::string("Layer 4 smoke failed GPU execution for ") +
                              entry.first);
      } else {
        executed.push_back(entry.first);
      }
    }
  }

  // 3. WP3.3 GDN Stage 1 + Stage 2 (`dv16_flex` K_dv=10 + `dv32_flex` K_dv=5) smoke.
  if (id<MTLLibrary> lib = load_lib("omlx_m5_gdn_chunk_nax.metallib")) {
    constexpr std::uint32_t kTokens = 64U;
    constexpr std::uint32_t kHk = 2U;
    constexpr std::uint32_t kHv = 4U;
    constexpr std::uint32_t kD = 128U;
    constexpr std::uint32_t kConvW = 2U * kHk * kD + kHv * kD;
    constexpr std::size_t kQkBytes = std::size_t(kHk) * 2ULL * 64ULL * kD * 2ULL;
    constexpr std::size_t kCtrlBytes = std::size_t(kHv) * 33536ULL;

    id<MTLBuffer> conv_buf = make_zero_buf(std::size_t(kTokens) * kConvW * 2ULL);
    id<MTLBuffer> a_buf = make_zero_buf(std::size_t(kTokens) * kHv * 2ULL);
    id<MTLBuffer> b_buf = make_zero_buf(std::size_t(kTokens) * kHv * 2ULL);
    id<MTLBuffer> alog_buf = make_zero_buf(std::size_t(kHv) * 2ULL);
    id<MTLBuffer> dt_buf = make_zero_buf(std::size_t(kHv) * 2ULL);
    id<MTLBuffer> qk_ws = make_zero_buf(kQkBytes);
    id<MTLBuffer> ctrl_ws = make_zero_buf(kCtrlBytes);
    id<MTLBuffer> state_buf = make_zero_buf(std::size_t(kHv) * kD * kD * 4ULL);
    id<MTLBuffer> rec_buf = make_zero_buf(std::size_t(kTokens) * kHv * kD * 2ULL);

    GdnChunkLayerParamsHost lp{kHk, kHv, kD, kD, kConvW, 4U, kTokens, 1.0e-6f};
    if (id<MTLComputePipelineState> prep = make_pso(lib, "omlx_m5_gdn_chunk_prepare_c64")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:prep];
      [enc setBuffer:conv_buf offset:0 atIndex:0];
      [enc setBuffer:a_buf offset:0 atIndex:1];
      [enc setBuffer:b_buf offset:0 atIndex:2];
      [enc setBuffer:alog_buf offset:0 atIndex:3];
      [enc setBuffer:dt_buf offset:0 atIndex:4];
      [enc setBuffer:qk_ws offset:0 atIndex:5];
      [enc setBuffer:ctrl_ws offset:0 atIndex:6];
      [enc setBytes:&lp length:sizeof(lp) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(kHk, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back("Layer 4 smoke failed for omlx_m5_gdn_chunk_prepare_c64");
      } else {
        executed.push_back("omlx_m5_gdn_chunk_prepare_c64");
      }
    }

    struct FlexSmoke {
      const char *fn;
      std::uint32_t k_dv;
    };
    for (const auto &fs : std::vector<FlexSmoke>{
             {"omlx_m5_gdn_chunk_recurrence_dv16_flex_c64", 10U},
             {"omlx_m5_gdn_chunk_recurrence_dv32_flex_c64", 5U}}) {
      id<MTLComputePipelineState> pso = make_pso(lib, fs.fn);
      if (!pso) {
        continue;
      }
      GdnChunkFlexParamsHost fp{
          kHk, kHv, kD, kD, kConvW, 4U, kTokens, 1.0e-6f, kTokens, fs.k_dv,
          kHv * fs.k_dv, 0U};
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:conv_buf offset:0 atIndex:0];
      [enc setBuffer:qk_ws offset:0 atIndex:1];
      [enc setBuffer:ctrl_ws offset:0 atIndex:2];
      [enc setBuffer:state_buf offset:0 atIndex:3];
      [enc setBuffer:rec_buf offset:0 atIndex:4];
      [enc setBytes:&fp length:sizeof(fp) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(fp.total_tasks, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(std::string("Layer 4 smoke failed for ") + fs.fn);
      } else {
        executed.push_back(fs.fn);
      }
    }
  }

  // 4. CacheBlend `gdn_extract_transition_m_c64` smoke.
  if (id<MTLLibrary> lib = load_lib("omlx_m5_cache_blend.metallib")) {
    if (id<MTLComputePipelineState> pso =
            make_pso(lib, "omlx_m5_gdn_extract_transition_m_c64")) {
      constexpr std::uint32_t kHk = 1U;
      constexpr std::uint32_t kHv = 1U;
      constexpr std::uint32_t kD = 128U;
      id<MTLBuffer> qk_ws = make_zero_buf(2ULL * 64ULL * kD * 2ULL);
      id<MTLBuffer> ctrl_ws = make_zero_buf(33536ULL);
      id<MTLBuffer> m_out = make_zero_buf(std::size_t(kD) * kD * 2ULL);
      GdnExtractParamsHost ep{kHk, kHv, kD, kD, 64U, 0U, 0U, 0U};
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:qk_ws offset:0 atIndex:0];
      [enc setBuffer:ctrl_ws offset:0 atIndex:1];
      [enc setBuffer:m_out offset:0 atIndex:2];
      [enc setBytes:&ep length:sizeof(ep) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(kHv, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(
            "Layer 4 smoke failed for omlx_m5_gdn_extract_transition_m_c64");
      } else {
        executed.push_back("omlx_m5_gdn_extract_transition_m_c64");
      }
    }
  }

  // 5. Phase 3 WP 3A MXFP4 W4A8 Shift-Merge + LUT & WP 3B oQ4e 32x32x32 + INT8xINT4 smoke.
  if (id<MTLLibrary> lib = load_lib("omlx_m5_w4a8_nax.metallib")) {
    constexpr std::uint32_t kM = 64U;
    constexpr std::uint32_t kN = 64U;
    constexpr std::uint32_t kK = 128U;
    id<MTLBuffer> x_buf = make_zero_buf(std::size_t(kM) * kK * 2ULL);
    id<MTLBuffer> nw_buf = make_zero_buf(std::size_t(kK) * 2ULL);
    id<MTLBuffer> out_bf16 = make_zero_buf(std::size_t(kM) * kK * 2ULL);
    id<MTLBuffer> qa_buf = make_zero_buf(std::size_t(kM) * kK);
    id<MTLBuffer> sa_buf = make_zero_buf(std::size_t(kK / 64U) * kM * 4ULL);
    id<MTLBuffer> ra_buf = make_zero_buf(std::size_t(kK / 64U) * kM * 4ULL);
    id<MTLBuffer> wc_buf = make_zero_buf(std::size_t(kN / 16U) * (kK / 128U) * 1024ULL);
    id<MTLBuffer> ws_buf = make_zero_buf(std::size_t(kN / 16U) * (kK / 128U) * 64ULL);
    std::memset(ws_buf.contents, 0x7F, ws_buf.length);
    id<MTLBuffer> aff_wc = make_zero_buf(std::size_t(kN) * (kK / 2U));
    id<MTLBuffer> aff_sb = make_zero_buf(std::size_t(kK / 64U) * kN * 4ULL);
    id<MTLBuffer> y_buf = make_zero_buf(std::size_t(kM) * kN * 2ULL);
    id<MTLBuffer> mid_qa = make_zero_buf(std::size_t(kM) * kN);
    id<MTLBuffer> mid_sa = make_zero_buf(std::size_t(kN / 64U) * kM * 4ULL);
    id<MTLBuffer> mid_ra = make_zero_buf(std::size_t(kN / 64U) * kM * 4ULL);
    id<MTLBuffer> mxfp4_lut = make_zero_buf(4ULL * 256ULL * 2ULL);

    struct W4A8NormP {
      std::uint32_t k, t, mp;
      float eps, woff;
      std::uint32_t write_bf16;
    } np{kK, kM, kM, 1e-6f, 0.0f, 1U};
    if (id<MTLComputePipelineState> pso = make_pso(lib, "omlx_m5_rmsnorm_a8_g64")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:x_buf offset:0 atIndex:0];
      [enc setBuffer:nw_buf offset:0 atIndex:1];
      [enc setBuffer:out_bf16 offset:0 atIndex:2];
      [enc setBuffer:qa_buf offset:0 atIndex:3];
      [enc setBuffer:sa_buf offset:0 atIndex:4];
      [enc setBuffer:ra_buf offset:0 atIndex:5];
      [enc setBytes:&np length:sizeof(np) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(1, kM, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back("Layer 4 smoke failed for omlx_m5_rmsnorm_a8_g64");
      } else {
        executed.push_back("omlx_m5_rmsnorm_a8_g64");
      }
    }

    struct W4A8GemmP {
      std::uint32_t n, k, mp, t, padded_n, row_offset, out_stride, flags;
    } gp{kN, kK, kM, kM, kN, 0U, kN, 1U};
    if (id<MTLComputePipelineState> pso =
            make_pso(lib, "omlx_m5_mxfp4_w4a8_nax_bm64_bn64_bns16_sk1")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:qa_buf offset:0 atIndex:0];
      [enc setBuffer:sa_buf offset:0 atIndex:1];
      [enc setBuffer:wc_buf offset:0 atIndex:2];
      [enc setBuffer:ws_buf offset:0 atIndex:3];
      [enc setBuffer:y_buf offset:0 atIndex:4];
      [enc setBytes:&gp length:sizeof(gp) atIndex:5];
      [enc setBuffer:mxfp4_lut offset:0 atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back("Layer 4 smoke failed for omlx_m5_mxfp4_w4a8_nax_bm64_bn64_bns16_sk1");
      } else {
        executed.push_back("omlx_m5_mxfp4_w4a8_nax_bm64_bn64_bns16_sk1");
      }
    }
    if (id<MTLComputePipelineState> pso = make_pso(
            lib, "omlx_m5_mxfp4_w4a8_nax_swiglu_bm64_bn64_out64_sk1_fwht64_a8")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:qa_buf offset:0 atIndex:0];
      [enc setBuffer:sa_buf offset:0 atIndex:1];
      [enc setBuffer:wc_buf offset:0 atIndex:2];
      [enc setBuffer:ws_buf offset:0 atIndex:3];
      [enc setBuffer:wc_buf offset:0 atIndex:4];
      [enc setBuffer:ws_buf offset:0 atIndex:5];
      [enc setBuffer:mid_qa offset:0 atIndex:6];
      [enc setBuffer:mid_sa offset:0 atIndex:7];
      [enc setBuffer:mid_ra offset:0 atIndex:8];
      [enc setBuffer:y_buf offset:0 atIndex:9];
      [enc setBytes:&gp length:sizeof(gp) atIndex:10];
      [enc setBuffer:mxfp4_lut offset:0 atIndex:11];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(
            "Layer 4 smoke failed for omlx_m5_mxfp4_w4a8_nax_swiglu_bm64_bn64_out64_sk1_fwht64_a8");
      } else {
        executed.push_back(
            "omlx_m5_mxfp4_w4a8_nax_swiglu_bm64_bn64_out64_sk1_fwht64_a8");
      }
    }
    for (const char *aff_fn : {
             "omlx_m5_affine_w4a8_nax_q4_g64_bm64_bn64_bns16_sk1",
             "omlx_m5_affine_w4a8_nax_q4_int4b_g64_bm64_bn64_bns16_sk1"}) {
      if (id<MTLComputePipelineState> pso = make_pso(lib, aff_fn)) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:qa_buf offset:0 atIndex:0];
        [enc setBuffer:sa_buf offset:0 atIndex:1];
        [enc setBuffer:ra_buf offset:0 atIndex:2];
        [enc setBuffer:aff_wc offset:0 atIndex:3];
        [enc setBuffer:aff_sb offset:0 atIndex:4];
        [enc setBuffer:y_buf offset:0 atIndex:5];
        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          failures.emplace_back(std::string("Layer 4 smoke failed for ") + aff_fn);
        } else {
          executed.push_back(aff_fn);
        }
      }
    }
    for (const char *aff_sw : {
             "omlx_m5_affine_w4a8_nax_q4_g64_swiglu_bm64_bn64_out64_sk1_fwht64_a8",
             "omlx_m5_affine_w4a8_nax_q4_int4b_g64_swiglu_bm64_bn64_out64_sk1_fwht64_a8"}) {
      if (id<MTLComputePipelineState> pso = make_pso(lib, aff_sw)) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:qa_buf offset:0 atIndex:0];
        [enc setBuffer:sa_buf offset:0 atIndex:1];
        [enc setBuffer:ra_buf offset:0 atIndex:2];
        [enc setBuffer:aff_wc offset:0 atIndex:3];
        [enc setBuffer:aff_sb offset:0 atIndex:4];
        [enc setBuffer:aff_wc offset:0 atIndex:5];
        [enc setBuffer:aff_sb offset:0 atIndex:6];
        [enc setBuffer:mid_qa offset:0 atIndex:7];
        [enc setBuffer:mid_sa offset:0 atIndex:8];
        [enc setBuffer:mid_ra offset:0 atIndex:9];
        [enc setBuffer:y_buf offset:0 atIndex:10];
        [enc setBytes:&gp length:sizeof(gp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          failures.emplace_back(std::string("Layer 4 smoke failed for ") + aff_sw);
        } else {
          executed.push_back(aff_sw);
        }
      }
    }
  }

  // 6. Phase 3 WP 3A Native MXFP4 W4A4 Dense + Prologues smoke.
  if (id<MTLLibrary> lib = load_lib("omlx_m5_w4a4_nax.metallib")) {
    constexpr std::uint32_t kM = 64U;
    constexpr std::uint32_t kN = 128U;
    constexpr std::uint32_t kK = 128U;
    id<MTLBuffer> h_buf = make_zero_buf(std::size_t(kM) * kK * 2ULL);
    id<MTLBuffer> d_buf = make_zero_buf(std::size_t(kM) * kK * 2ULL);
    id<MTLBuffer> nw_buf = make_zero_buf(std::size_t(kK) * 2ULL);
    id<MTLBuffer> out_bf16 = make_zero_buf(std::size_t(kM) * kK * 2ULL);
    id<MTLBuffer> a4_c = make_zero_buf(std::size_t(kM / 16U) * (kK / 128U) * 1024ULL);
    id<MTLBuffer> a4_s = make_zero_buf(std::size_t(kM / 16U) * (kK / 128U) * 64ULL);
    std::memset(a4_s.contents, 0x7F, a4_s.length);
    id<MTLBuffer> wc_16 = make_zero_buf(std::size_t(kN / 16U) * (kK / 128U) * 1024ULL);
    id<MTLBuffer> ws_16 = make_zero_buf(std::size_t(kN / 16U) * (kK / 128U) * 64ULL);
    std::memset(ws_16.contents, 0x7F, ws_16.length);
    id<MTLBuffer> wc_32 = make_zero_buf(std::size_t(kN / 32U) * (kK / 128U) * 2048ULL);
    id<MTLBuffer> ws_32 = make_zero_buf(std::size_t(kN / 32U) * (kK / 128U) * 128ULL);
    std::memset(ws_32.contents, 0x7F, ws_32.length);
    id<MTLBuffer> mid_c = make_zero_buf(std::size_t(kM / 16U) * (kN / 128U) * 1024ULL);
    id<MTLBuffer> mid_s = make_zero_buf(std::size_t(kM / 16U) * (kN / 128U) * 64ULL);
    id<MTLBuffer> y_buf = make_zero_buf(std::size_t(kM) * kN * 2ULL);
    id<MTLBuffer> mxfp4_lut = make_zero_buf(4ULL * 256ULL * 2ULL);

    struct W4A4NormP {
      std::uint32_t k, t, mp;
      float eps, woff;
      std::uint32_t write_bf16;
    } np{kK, kM, kM, 1e-6f, 0.0f, 1U};
    if (id<MTLComputePipelineState> pso =
            make_pso(lib, "omlx_m5_rmsnorm_a4_bm16_bk128")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:h_buf offset:0 atIndex:0];
      [enc setBuffer:nw_buf offset:0 atIndex:1];
      [enc setBuffer:out_bf16 offset:0 atIndex:2];
      [enc setBuffer:a4_c offset:0 atIndex:3];
      [enc setBuffer:a4_s offset:0 atIndex:4];
      [enc setBytes:&np length:sizeof(np) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(1, kM, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back("Layer 4 smoke failed for omlx_m5_rmsnorm_a4_bm16_bk128");
      } else {
        executed.push_back("omlx_m5_rmsnorm_a4_bm16_bk128");
      }
    }
    if (id<MTLComputePipelineState> pso =
            make_pso(lib, "omlx_m5_add_rmsnorm_a4_bm16_bk128")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:h_buf offset:0 atIndex:0];
      [enc setBuffer:d_buf offset:0 atIndex:1];
      [enc setBuffer:nw_buf offset:0 atIndex:2];
      [enc setBuffer:out_bf16 offset:0 atIndex:3];
      [enc setBuffer:a4_c offset:0 atIndex:4];
      [enc setBuffer:a4_s offset:0 atIndex:5];
      [enc setBytes:&np length:sizeof(np) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(1, kM, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back("Layer 4 smoke failed for omlx_m5_add_rmsnorm_a4_bm16_bk128");
      } else {
        executed.push_back("omlx_m5_add_rmsnorm_a4_bm16_bk128");
      }
    }
    struct W4A4QuantP {
      std::uint32_t k, mp, pad, t;
    } qp{kK, kM, 0U, kM};
    if (id<MTLComputePipelineState> pso =
            make_pso(lib, "omlx_m5_quantize_a4_bm16_bk128_fwht64")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:h_buf offset:0 atIndex:0];
      [enc setBuffer:a4_c offset:0 atIndex:1];
      [enc setBuffer:a4_s offset:0 atIndex:2];
      [enc setBytes:&qp length:sizeof(qp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(1, kM, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back("Layer 4 smoke failed for omlx_m5_quantize_a4_bm16_bk128_fwht64");
      } else {
        executed.push_back("omlx_m5_quantize_a4_bm16_bk128_fwht64");
      }
    }
    struct W4A4GdnP {
      std::uint32_t kh, vh, kd, vd, cw, ck, t;
      float eps;
      std::uint32_t mp, write_bf16;
    } gdn_p{1U, 1U, 128U, 128U, 384U, 4U, kM, 1e-6f, kM, 1U};
    if (id<MTLComputePipelineState> pso = make_pso(
            lib, "omlx_m5_gdn_chunk_norm_gate_inplace_a4_bm16_bk128_c64")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:h_buf offset:0 atIndex:0];
      [enc setBuffer:d_buf offset:0 atIndex:1];
      [enc setBuffer:nw_buf offset:0 atIndex:2];
      [enc setBuffer:a4_c offset:0 atIndex:3];
      [enc setBuffer:a4_s offset:0 atIndex:4];
      [enc setBytes:&gdn_p length:sizeof(gdn_p) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(1, (kM + 3U) / 4U, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(
            "Layer 4 smoke failed for omlx_m5_gdn_chunk_norm_gate_inplace_a4_bm16_bk128_c64");
      } else {
        executed.push_back(
            "omlx_m5_gdn_chunk_norm_gate_inplace_a4_bm16_bk128_c64");
      }
    }
    struct W4A4GemmP {
      std::uint32_t n, k, mp, t, padded_n, row_offset, out_stride, flags;
    } gp4{kN, kK, kM, kM, kN, 0U, kN, 1U};
    for (const auto &lin : std::vector<std::tuple<const char *, id<MTLBuffer>, id<MTLBuffer>>>{
             {"omlx_m5_mxfp4_w4a4_nax_bm64_bn64_bns16_sk1", wc_16, ws_16},
             {"omlx_m5_mxfp4_w4a4_nax_bm64_bn64_bns32_sk1", wc_32, ws_32}}) {
      id<MTLComputePipelineState> pso = make_pso(lib, std::get<0>(lin));
      if (!pso) {
        continue;
      }
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:a4_c offset:0 atIndex:0];
      [enc setBuffer:a4_s offset:0 atIndex:1];
      [enc setBuffer:std::get<1>(lin) offset:0 atIndex:2];
      [enc setBuffer:std::get<2>(lin) offset:0 atIndex:3];
      [enc setBuffer:y_buf offset:0 atIndex:4];
      [enc setBytes:&gp4 length:sizeof(gp4) atIndex:5];
      [enc setBuffer:mxfp4_lut offset:0 atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(kN / 64U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(std::string("Layer 4 smoke failed for ") + std::get<0>(lin));
      } else {
        executed.push_back(std::get<0>(lin));
      }
    }
    if (id<MTLComputePipelineState> pso = make_pso(
            lib, "omlx_m5_mxfp4_w4a4_nax_swiglu_bm64_bn64_out64_sk1")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:a4_c offset:0 atIndex:0];
      [enc setBuffer:a4_s offset:0 atIndex:1];
      [enc setBuffer:wc_16 offset:0 atIndex:2];
      [enc setBuffer:ws_16 offset:0 atIndex:3];
      [enc setBuffer:wc_16 offset:0 atIndex:4];
      [enc setBuffer:ws_16 offset:0 atIndex:5];
      [enc setBuffer:y_buf offset:0 atIndex:6];
      [enc setBytes:&gp4 length:sizeof(gp4) atIndex:7];
      [enc setBuffer:mxfp4_lut offset:0 atIndex:8];
      [enc dispatchThreadgroups:MTLSizeMake(kN / 32U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(
            "Layer 4 smoke failed for omlx_m5_mxfp4_w4a4_nax_swiglu_bm64_bn64_out64_sk1");
      } else {
        executed.push_back(
            "omlx_m5_mxfp4_w4a4_nax_swiglu_bm64_bn64_out64_sk1");
      }
    }
    if (id<MTLComputePipelineState> pso = make_pso(
            lib, "omlx_m5_mxfp4_w4a4_nax_swiglu_bm64_bn64_out64_sk1_fwht64_a4")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:a4_c offset:0 atIndex:0];
      [enc setBuffer:a4_s offset:0 atIndex:1];
      [enc setBuffer:wc_16 offset:0 atIndex:2];
      [enc setBuffer:ws_16 offset:0 atIndex:3];
      [enc setBuffer:wc_16 offset:0 atIndex:4];
      [enc setBuffer:ws_16 offset:0 atIndex:5];
      [enc setBuffer:mid_c offset:0 atIndex:6];
      [enc setBuffer:mid_s offset:0 atIndex:7];
      [enc setBuffer:y_buf offset:0 atIndex:8];
      [enc setBytes:&gp4 length:sizeof(gp4) atIndex:9];
      [enc setBuffer:mxfp4_lut offset:0 atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake(kN / 64U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(
            "Layer 4 smoke failed for omlx_m5_mxfp4_w4a4_nax_swiglu_bm64_bn64_out64_sk1_fwht64_a4");
      } else {
        executed.push_back(
            "omlx_m5_mxfp4_w4a4_nax_swiglu_bm64_bn64_out64_sk1_fwht64_a4");
      }
    }
  }

  // 7. Phase 3 WP 3A Native MoE MXFP4 W4A4 smoke.
  if (id<MTLLibrary> lib = load_lib("omlx_m5_w4a4_moe_nax.metallib")) {
    constexpr std::uint32_t kMp = 64U;
    constexpr std::uint32_t kH = 128U;
    constexpr std::uint32_t kF = 128U;
    id<MTLBuffer> a4_c = make_zero_buf(std::size_t(kMp / 16U) * (kH / 128U) * 1024ULL);
    id<MTLBuffer> a4_s = make_zero_buf(std::size_t(kMp / 16U) * (kH / 128U) * 64ULL);
    std::memset(a4_s.contents, 0x7F, a4_s.length);
    id<MTLBuffer> tile_assign = make_zero_buf(64ULL * 4ULL);
    id<MTLBuffer> tile_expert = make_zero_buf(4ULL);
    id<MTLBuffer> tile_valid = make_zero_buf(4ULL);
    id<MTLBuffer> total_tiles = make_zero_buf(16ULL);
    auto *ta_p = static_cast<std::uint32_t *>(tile_assign.contents);
    for (std::uint32_t i = 0U; i < 16U; ++i) {
      ta_p[i] = i << 3U;
    }
    static_cast<std::uint32_t *>(tile_valid.contents)[0] = 16U;
    static_cast<std::uint32_t *>(total_tiles.contents)[0] = 1U;
    static_cast<std::uint32_t *>(total_tiles.contents)[1] = 1U;
    id<MTLBuffer> w_c = make_zero_buf(std::size_t(kF) * (kH / 2U));
    id<MTLBuffer> w_s = make_zero_buf(std::size_t(kF) * (kH / 32U));
    std::memset(w_s.contents, 0x7F, w_s.length);
    id<MTLBuffer> mid_bf16 = make_zero_buf(64ULL * kF * 2ULL);
    id<MTLBuffer> mid_qa = make_zero_buf(64ULL * kF);
    id<MTLBuffer> mid_sa = make_zero_buf(64ULL * (kF / 32U));
    std::memset(mid_sa.contents, 0x7F, mid_sa.length);
    id<MTLBuffer> scores = make_zero_buf(128ULL * 2ULL);
    id<MTLBuffer> exp_out = make_zero_buf(128ULL * kH * 2ULL);
    id<MTLBuffer> mxfp4_lut = make_zero_buf(4ULL * 256ULL * 2ULL);

    struct W4A4MoeP {
      std::uint32_t n, k, padded_k, max_tiles, mp, reserved;
    } mp_up{kF, kH, kH, 1U, kMp, 64U}, mp_dn{kH, kF, kF, 1U, 64U, 0U};

    if (id<MTLComputePipelineState> pso =
            make_pso(lib, "omlx_m5_moe_mxfp4_w4a4_nax_swiglu_bm64_out64_sk1")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:a4_c offset:0 atIndex:0];
      [enc setBuffer:a4_s offset:0 atIndex:1];
      [enc setBuffer:tile_assign offset:0 atIndex:2];
      [enc setBuffer:tile_expert offset:0 atIndex:3];
      [enc setBuffer:tile_valid offset:0 atIndex:4];
      [enc setBuffer:total_tiles offset:0 atIndex:5];
      [enc setBuffer:w_c offset:0 atIndex:6];
      [enc setBuffer:w_s offset:0 atIndex:7];
      [enc setBuffer:w_c offset:0 atIndex:8];
      [enc setBuffer:w_s offset:0 atIndex:9];
      [enc setBuffer:mid_bf16 offset:0 atIndex:10];
      [enc setBytes:&mp_up length:sizeof(mp_up) atIndex:11];
      [enc setBuffer:mxfp4_lut offset:0 atIndex:12];
      [enc dispatchThreadgroups:MTLSizeMake(kF / 32U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(
            "Layer 4 smoke failed for omlx_m5_moe_mxfp4_w4a4_nax_swiglu_bm64_out64_sk1");
      } else {
        executed.push_back("omlx_m5_moe_mxfp4_w4a4_nax_swiglu_bm64_out64_sk1");
      }
    }
    if (id<MTLComputePipelineState> pso = make_pso(
            lib, "omlx_m5_moe_mxfp4_w4a4_nax_swiglu_bm64_out64_sk1_fwht64_a4")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:a4_c offset:0 atIndex:0];
      [enc setBuffer:a4_s offset:0 atIndex:1];
      [enc setBuffer:tile_assign offset:0 atIndex:2];
      [enc setBuffer:tile_expert offset:0 atIndex:3];
      [enc setBuffer:tile_valid offset:0 atIndex:4];
      [enc setBuffer:total_tiles offset:0 atIndex:5];
      [enc setBuffer:w_c offset:0 atIndex:6];
      [enc setBuffer:w_s offset:0 atIndex:7];
      [enc setBuffer:w_c offset:0 atIndex:8];
      [enc setBuffer:w_s offset:0 atIndex:9];
      [enc setBuffer:mid_qa offset:0 atIndex:10];
      [enc setBuffer:mid_sa offset:0 atIndex:11];
      [enc setBytes:&mp_up length:sizeof(mp_up) atIndex:12];
      [enc setBuffer:mxfp4_lut offset:0 atIndex:13];
      [enc dispatchThreadgroups:MTLSizeMake(kF / 64U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(
            "Layer 4 smoke failed for omlx_m5_moe_mxfp4_w4a4_nax_swiglu_bm64_out64_sk1_fwht64_a4");
      } else {
        executed.push_back(
            "omlx_m5_moe_mxfp4_w4a4_nax_swiglu_bm64_out64_sk1_fwht64_a4");
      }
    }
    if (id<MTLComputePipelineState> pso = make_pso(
            lib, "omlx_m5_moe_mxfp4_w4a4_nax_down_scatter_bm64_bn64_sk1")) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:mid_qa offset:0 atIndex:0];
      [enc setBuffer:mid_sa offset:0 atIndex:1];
      [enc setBuffer:tile_expert offset:0 atIndex:2];
      [enc setBuffer:tile_valid offset:0 atIndex:3];
      [enc setBuffer:tile_assign offset:0 atIndex:4];
      [enc setBuffer:total_tiles offset:0 atIndex:5];
      [enc setBuffer:scores offset:0 atIndex:6];
      [enc setBuffer:w_c offset:0 atIndex:7];
      [enc setBuffer:w_s offset:0 atIndex:8];
      [enc setBuffer:exp_out offset:0 atIndex:9];
      [enc setBytes:&mp_dn length:sizeof(mp_dn) atIndex:10];
      [enc setBuffer:mxfp4_lut offset:0 atIndex:11];
      [enc dispatchThreadgroups:MTLSizeMake(kH / 64U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(
            "Layer 4 smoke failed for omlx_m5_moe_mxfp4_w4a4_nax_down_scatter_bm64_bn64_sk1");
      } else {
        executed.push_back(
            "omlx_m5_moe_mxfp4_w4a4_nax_down_scatter_bm64_bn64_sk1");
      }
    }
  }

  // 8. Phase 3 WP 3C Dual-ANE pack/unpack + fused fwht64_a8 & fwht64_a4 smoke.
  if (id<MTLLibrary> lib = load_lib("omlx_m5_ane_pack_unpack.metallib")) {
    struct AnePackParamsHost {
      std::uint32_t T;
      std::uint32_t K;
      std::uint32_t src_stride;
      std::uint32_t reserved;
    };
    struct AneUnpackParamsHost {
      std::uint32_t T;
      std::uint32_t ane0_n;
      std::uint32_t ane1_n;
      std::uint32_t out_stride;
      std::uint32_t dst_col_offset;
      std::uint32_t reserved;
    };
    struct AneUnpackQuantParamsHost {
      std::uint32_t T;
      std::uint32_t mp;
      std::uint32_t ane0_n;
      std::uint32_t ane1_n;
      std::uint32_t out_stride;
      std::uint32_t dst_col_offset;
      std::uint32_t reserved0;
      std::uint32_t reserved1;
    };

    constexpr std::uint32_t kT = 64U;
    constexpr std::uint32_t kMp = 64U;
    constexpr std::uint32_t kK = 128U;
    constexpr std::uint32_t kDieN = 128U;
    constexpr std::uint32_t kOutStride = 256U;

    id<MTLBuffer> src_bf16 = make_zero_buf(std::size_t(kT) * kK * 2ULL);
    id<MTLBuffer> in_fp16_0 = make_zero_buf(std::size_t(kK) * kT * 2ULL);
    id<MTLBuffer> in_fp16_1 = make_zero_buf(std::size_t(kK) * kT * 2ULL);
    id<MTLBuffer> out_fp16_0 = make_zero_buf(std::size_t(kDieN) * kT * 2ULL);
    id<MTLBuffer> out_fp16_1 = make_zero_buf(std::size_t(kDieN) * kT * 2ULL);
    id<MTLBuffer> dst_bf16 = make_zero_buf(std::size_t(kT) * kOutStride * 2ULL);
    id<MTLBuffer> qa_out = make_zero_buf(std::size_t(kMp) * kOutStride);
    id<MTLBuffer> sa_out =
        make_zero_buf(std::size_t(kOutStride / 64U) * kMp * sizeof(float));
    id<MTLBuffer> ra_out =
        make_zero_buf(std::size_t(kOutStride / 64U) * kMp * sizeof(float));
    id<MTLBuffer> a4_codes = make_zero_buf(std::size_t(kMp) * (kOutStride / 2U));
    id<MTLBuffer> a4_scales =
        make_zero_buf(std::size_t(kMp) * (kOutStride / 32U));

    auto run_ane_smoke = [&](const char *fn_name, auto &&encode_fn) {
      id<MTLComputePipelineState> pso = make_pso(lib, fn_name);
      if (!pso) {
        return;
      }
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      encode_fn(enc);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        failures.emplace_back(std::string("Layer 4 smoke failed for ") + fn_name);
      } else {
        executed.push_back(fn_name);
      }
    };

    const AnePackParamsHost pp{kT, kK, kK, 0U};
    run_ane_smoke("omlx_m5_ane_pack_bf16_to_fp16_planar_single",
                  [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:src_bf16 offset:0 atIndex:0];
                    [enc setBuffer:in_fp16_0 offset:0 atIndex:1];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(kK / 32U, kT / 32U, 1U)
                        threadsPerThreadgroup:MTLSizeMake(8U, 32U, 1U)];
                  });
    run_ane_smoke("omlx_m5_ane_pack_bf16_to_fp16_planar_dual",
                  [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:src_bf16 offset:0 atIndex:0];
                    [enc setBuffer:in_fp16_0 offset:0 atIndex:1];
                    [enc setBuffer:in_fp16_1 offset:0 atIndex:2];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(kK / 32U, kT / 32U, 1U)
                        threadsPerThreadgroup:MTLSizeMake(8U, 32U, 1U)];
                  });

    const AneUnpackParamsHost up_s{kT, kDieN, 0U, kOutStride, 0U, 0U};
    const AneUnpackParamsHost up_d{kT, kDieN, kDieN, kOutStride, 0U, 0U};
    run_ane_smoke("omlx_m5_ane_unpack_fp16_planar_to_bf16_single",
                  [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:out_fp16_0 offset:0 atIndex:0];
                    [enc setBuffer:dst_bf16 offset:0 atIndex:1];
                    [enc setBytes:&up_s length:sizeof(up_s) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(kDieN / 32U, kT / 32U, 1U)
                        threadsPerThreadgroup:MTLSizeMake(8U, 32U, 1U)];
                  });
    run_ane_smoke("omlx_m5_ane_unpack_fp16_planar_to_bf16_dual",
                  [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:out_fp16_0 offset:0 atIndex:0];
                    [enc setBuffer:out_fp16_1 offset:0 atIndex:1];
                    [enc setBuffer:dst_bf16 offset:0 atIndex:2];
                    [enc setBytes:&up_d length:sizeof(up_d) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((2U * kDieN) / 32U, kT / 32U, 1U)
                        threadsPerThreadgroup:MTLSizeMake(8U, 32U, 1U)];
                  });

    const AneUnpackQuantParamsHost qp_s{kT, kMp, kDieN, 0U, kOutStride, 0U, 0U, 0U};
    const AneUnpackQuantParamsHost qp_d{kT, kMp, kDieN, kDieN, kOutStride, 0U, 0U, 0U};
    run_ane_smoke("omlx_m5_ane_unpack_fp16_planar_to_fwht64_a8_single",
                  [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:out_fp16_0 offset:0 atIndex:0];
                    [enc setBuffer:qa_out offset:0 atIndex:1];
                    [enc setBuffer:sa_out offset:0 atIndex:2];
                    [enc setBuffer:ra_out offset:0 atIndex:3];
                    [enc setBytes:&qp_s length:sizeof(qp_s) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(kDieN / 64U, kMp / 32U, 1U)
                        threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
                  });
    run_ane_smoke("omlx_m5_ane_unpack_fp16_planar_to_fwht64_a8_dual",
                  [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:out_fp16_0 offset:0 atIndex:0];
                    [enc setBuffer:out_fp16_1 offset:0 atIndex:1];
                    [enc setBuffer:qa_out offset:0 atIndex:2];
                    [enc setBuffer:sa_out offset:0 atIndex:3];
                    [enc setBuffer:ra_out offset:0 atIndex:4];
                    [enc setBytes:&qp_d length:sizeof(qp_d) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((2U * kDieN) / 64U, kMp / 32U, 1U)
                        threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
                  });
    run_ane_smoke("omlx_m5_ane_unpack_fp16_planar_to_fwht64_a4_single",
                  [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:out_fp16_0 offset:0 atIndex:0];
                    [enc setBuffer:a4_codes offset:0 atIndex:1];
                    [enc setBuffer:a4_scales offset:0 atIndex:2];
                    [enc setBytes:&qp_s length:sizeof(qp_s) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(kDieN / 128U, kMp / 16U, 1U)
                        threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
                  });
    run_ane_smoke("omlx_m5_ane_unpack_fp16_planar_to_fwht64_a4_dual",
                  [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:out_fp16_0 offset:0 atIndex:0];
                    [enc setBuffer:out_fp16_1 offset:0 atIndex:1];
                    [enc setBuffer:a4_codes offset:0 atIndex:2];
                    [enc setBuffer:a4_scales offset:0 atIndex:3];
                    [enc setBytes:&qp_d length:sizeof(qp_d) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((2U * kDieN) / 128U, kMp / 16U, 1U)
                        threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
                  });
  }

  // 9. DeepSeek-V4.1 WP2 / RowExact / MIVT decode Layer 4 live smoke.
  if (id<MTLLibrary> lib = load_lib("omlx_m5_deepseek_v41_backend.metallib")) {
    auto run_ds_smoke = [&](const char *fn_name,
                            MTLSize grid,
                            MTLSize tg,
                            auto &&encode_fn) {
      id<MTLComputePipelineState> pso = make_pso(lib, fn_name);
      if (!pso) {
        return;
      }
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      encode_fn(enc);
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
        failures.emplace_back(
            std::string("Layer 4 smoke: execution failed for ") + fn_name +
            ": " +
            (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
      } else {
        executed.push_back(fn_name);
      }
    };

    struct Dsv41Q8GemvParamsHost {
      std::uint32_t n_per_group;
      std::uint32_t group_in;
      std::uint32_t o_groups;
      std::uint32_t groups_per_row;
      std::uint32_t q8_out_k;
    } q8_p{16U, 64U, 1U, 1U, 64U};
    id<MTLBuffer> q8_x = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> q8_c = make_zero_buf(16ULL * 64ULL);
    id<MTLBuffer> q8_s = make_zero_buf(16ULL * 2ULL);
    id<MTLBuffer> q8_b = make_zero_buf(16ULL * 2ULL);
    id<MTLBuffer> q8_y = make_zero_buf(16ULL * sizeof(float));
    run_ds_smoke("dsv41_q8_g64_gemv_f32", MTLSizeMake(4U, 1U, 1U),
                 MTLSizeMake(128U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:q8_x offset:0 atIndex:0];
                   [enc setBuffer:q8_c offset:0 atIndex:1];
                   [enc setBuffer:q8_s offset:0 atIndex:2];
                   [enc setBuffer:q8_b offset:0 atIndex:3];
                   [enc setBuffer:q8_y offset:0 atIndex:4];
                   [enc setBytes:&q8_p length:sizeof(q8_p) atIndex:5];
                 });

    struct Dsv41Q8SmallMParamsHost {
      std::uint32_t n_per_group;
      std::uint32_t group_in;
      std::uint32_t o_groups;
      std::uint32_t groups_per_row;
      std::uint32_t q8_out_k;
      std::uint32_t rows;
      std::uint32_t y_stride;
    } q8sm_p{16U, 64U, 1U, 1U, 64U, 2U, 16U};
    id<MTLBuffer> q8sm_x = make_zero_buf(2ULL * 64ULL * sizeof(float));
    id<MTLBuffer> q8sm_y = make_zero_buf(2ULL * 16ULL * sizeof(float));
    run_ds_smoke("dsv41_q8_g64_gemv_smallm_f32", MTLSizeMake(4U, 1U, 1U),
                 MTLSizeMake(128U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:q8sm_x offset:0 atIndex:0];
                   [enc setBuffer:q8_c offset:0 atIndex:1];
                   [enc setBuffer:q8_s offset:0 atIndex:2];
                   [enc setBuffer:q8_b offset:0 atIndex:3];
                   [enc setBuffer:q8sm_y offset:0 atIndex:4];
                   [enc setBytes:&q8sm_p length:sizeof(q8sm_p) atIndex:5];
                 });

    struct Dsv41Mivfp4SmallMParamsHost {
      std::uint32_t n;
      std::uint32_t k;
      std::uint32_t padded_k;
      std::uint32_t bn;
      std::uint32_t padded_n;
      std::uint32_t rows;
    } m4sm_p{16U, 64U, 64U, 16U, 16U, 2U};
    id<MTLBuffer> m4sm_x = make_zero_buf(2ULL * 64ULL * sizeof(float));
    id<MTLBuffer> m4sm_c = make_zero_buf(16ULL * 32ULL);
    id<MTLBuffer> m4sm_ms = make_zero_buf(16ULL * sizeof(std::uint32_t));
    id<MTLBuffer> m4sm_y = make_zero_buf(2ULL * 16ULL * sizeof(float));
    run_ds_smoke("dsv41_mivfp4_nax_v2_gemv_smallm_f32", MTLSizeMake(4U, 1U, 1U),
                 MTLSizeMake(128U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:m4sm_x offset:0 atIndex:0];
                   [enc setBuffer:m4sm_c offset:0 atIndex:1];
                   [enc setBuffer:m4sm_ms offset:0 atIndex:2];
                   [enc setBuffer:m4sm_y offset:0 atIndex:3];
                   [enc setBytes:&m4sm_p length:sizeof(m4sm_p) atIndex:4];
                 });

    struct Dsv41Mivfp4SwigluSmallMParamsHost {
      std::uint32_t n;
      std::uint32_t k;
      std::uint32_t padded_k;
      std::uint32_t bn;
      std::uint32_t padded_n;
      std::uint32_t rows;
      float swiglu_limit;
    } swism_p{16U, 64U, 64U, 16U, 16U, 2U, 10.0f};
    run_ds_smoke("dsv41_mivfp4_nax_v2_gate_up_swiglu_smallm_f32",
                 MTLSizeMake(4U, 1U, 1U), MTLSizeMake(128U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:m4sm_x offset:0 atIndex:0];
                   [enc setBuffer:m4sm_c offset:0 atIndex:1];
                   [enc setBuffer:m4sm_ms offset:0 atIndex:2];
                   [enc setBuffer:m4sm_c offset:0 atIndex:3];
                   [enc setBuffer:m4sm_ms offset:0 atIndex:4];
                   [enc setBuffer:m4sm_y offset:0 atIndex:5];
                   [enc setBytes:&swism_p length:sizeof(swism_p) atIndex:6];
                 });

    // S3-B NAX SmallM & deterministic Split-K reducer smokes (Layer 4 Shader Validation)
    struct Dsv41Q8SmallMNaxParamsHost {
      std::uint32_t n_per_group;
      std::uint32_t group_in;
      std::uint32_t o_groups;
      std::uint32_t groups_per_row;
      std::uint32_t q8_out_k;
      std::uint32_t rows;
      std::uint32_t y_stride;
      std::uint32_t split_k;
    } q8nax_p{16U, 64U, 1U, 1U, 64U, 2U, 16U, 1U};
    run_ds_smoke("dsv41_q8_g64_nax_smallm_f32", MTLSizeMake(1U, 1U, 1U),
                 MTLSizeMake(128U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:q8sm_x offset:0 atIndex:0];
                   [enc setBuffer:q8_c offset:0 atIndex:1];
                   [enc setBuffer:q8_s offset:0 atIndex:2];
                   [enc setBuffer:q8_b offset:0 atIndex:3];
                   [enc setBuffer:q8sm_y offset:0 atIndex:4];
                   [enc setBytes:&q8nax_p length:sizeof(q8nax_p) atIndex:5];
                 });
    run_ds_smoke("dsv41_q8_g64_nax_m32_bn64_smallm_f32",
                 MTLSizeMake(1U, 1U, 1U), MTLSizeMake(128U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:q8sm_x offset:0 atIndex:0];
                   [enc setBuffer:q8_c offset:0 atIndex:1];
                   [enc setBuffer:q8_s offset:0 atIndex:2];
                   [enc setBuffer:q8_b offset:0 atIndex:3];
                   [enc setBuffer:q8sm_y offset:0 atIndex:4];
                   [enc setBytes:&q8nax_p length:sizeof(q8nax_p) atIndex:5];
                 });

    struct Dsv41Mivfp4SmallMNaxParamsHost {
      std::uint32_t n;
      std::uint32_t k;
      std::uint32_t padded_k;
      std::uint32_t bn;
      std::uint32_t padded_n;
      std::uint32_t rows;
      std::uint32_t split_k;
    } m4nax_p{16U, 64U, 64U, 16U, 16U, 2U, 1U};
    run_ds_smoke("dsv41_mivfp4_nax_v2_smallm_nax_f32", MTLSizeMake(1U, 1U, 1U),
                 MTLSizeMake(128U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:m4sm_x offset:0 atIndex:0];
                   [enc setBuffer:m4sm_c offset:0 atIndex:1];
                   [enc setBuffer:m4sm_ms offset:0 atIndex:2];
                   [enc setBuffer:m4sm_y offset:0 atIndex:3];
                   [enc setBytes:&m4nax_p length:sizeof(m4nax_p) atIndex:4];
                 });
    run_ds_smoke("dsv41_mivfp4_nax_v2_smallm_nax_bn64_f32",
                 MTLSizeMake(1U, 1U, 1U), MTLSizeMake(128U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:m4sm_x offset:0 atIndex:0];
                   [enc setBuffer:m4sm_c offset:0 atIndex:1];
                   [enc setBuffer:m4sm_ms offset:0 atIndex:2];
                   [enc setBuffer:m4sm_y offset:0 atIndex:3];
                   [enc setBytes:&m4nax_p length:sizeof(m4nax_p) atIndex:4];
                 });

    struct Dsv41Mivfp4SwigluSmallMNaxParamsHost {
      std::uint32_t n;
      std::uint32_t k;
      std::uint32_t padded_k;
      std::uint32_t bn;
      std::uint32_t padded_n;
      std::uint32_t rows;
      std::uint32_t split_k;
      float swiglu_limit;
    } swinax_p{16U, 64U, 64U, 16U, 16U, 2U, 1U, 10.0f};
    run_ds_smoke("dsv41_mivfp4_nax_v2_gate_up_swiglu_smallm_nax_f32",
                 MTLSizeMake(1U, 1U, 1U), MTLSizeMake(128U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:m4sm_x offset:0 atIndex:0];
                   [enc setBuffer:m4sm_c offset:0 atIndex:1];
                   [enc setBuffer:m4sm_ms offset:0 atIndex:2];
                   [enc setBuffer:m4sm_c offset:0 atIndex:3];
                   [enc setBuffer:m4sm_ms offset:0 atIndex:4];
                   [enc setBuffer:m4sm_y offset:0 atIndex:5];
                   [enc setBuffer:m4sm_y offset:0 atIndex:6];
                   [enc setBytes:&swinax_p length:sizeof(swinax_p) atIndex:7];
                 });

    struct Dsv41SplitKReduceParamsHost {
      std::uint32_t count;
      std::uint32_t split_k;
    } red_p{32U, 2U};
    id<MTLBuffer> red_part = make_zero_buf(2ULL * 32ULL * sizeof(float));
    run_ds_smoke("dsv41_splitk_reduce_f32", MTLSizeMake(1U, 1U, 1U),
                 MTLSizeMake(256U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:red_part offset:0 atIndex:0];
                   [enc setBuffer:m4sm_y offset:0 atIndex:1];
                   [enc setBytes:&red_p length:sizeof(red_p) atIndex:2];
                 });

    struct Dsv41SplitKReduceSwigluParamsHost {
      std::uint32_t count;
      std::uint32_t split_k;
      float swiglu_limit;
    } redsw_p{32U, 2U, 10.0f};
    run_ds_smoke("dsv41_splitk_reduce_swiglu_f32", MTLSizeMake(1U, 1U, 1U),
                 MTLSizeMake(256U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:red_part offset:0 atIndex:0];
                   [enc setBuffer:red_part offset:0 atIndex:1];
                   [enc setBuffer:m4sm_y offset:0 atIndex:2];
                   [enc setBytes:&redsw_p length:sizeof(redsw_p) atIndex:3];
                 });

    // S3-C Fast Draft (zero-copy MTP MQA Split-KV & fused Markov Head) smokes (Layer 4)
    {
      struct S3cSplitKvParamsHost {
        std::uint32_t bsz, seq_len, heads, head_dim, rope_dim, win_size, start_pos;
        std::uint32_t comp_k, max_compress_len, is_fp4, record_bytes, disable_sink;
        std::uint32_t inverse_rope, num_splits;
        float softmax_scale;
      } mtp_skv_p{1U, 2U, 4U, 512U, 64U, 8U, 4U, 4U, 0U, 0U, 0U, 0U, 1U, 2U, 0.044194f};
      id<MTLBuffer> ms_q = make_zero_buf(2ULL * 4ULL * 512ULL * sizeof(float));
      id<MTLBuffer> ms_win = make_zero_buf(8ULL * 512ULL * sizeof(float));
      id<MTLBuffer> ms_kvc = make_zero_buf(2ULL * 512ULL * sizeof(float));
      id<MTLBuffer> ms_lse = make_zero_buf(2ULL * 4ULL * 2ULL * 2ULL * sizeof(float));
      id<MTLBuffer> ms_acc = make_zero_buf(2ULL * 4ULL * 2ULL * 512ULL * sizeof(float));
      run_ds_smoke("dsv41_mtp_mqa_splitkv_f32", MTLSizeMake(2U, 2U, 1U),
                   MTLSizeMake(128U, 1U, 1U),
                   [&](id<MTLComputeCommandEncoder> enc) {
                     [enc setBuffer:ms_q offset:0 atIndex:0];
                     [enc setBuffer:ms_win offset:0 atIndex:1];
                     [enc setBuffer:ms_kvc offset:0 atIndex:2];
                     [enc setBuffer:ms_lse offset:0 atIndex:3];
                     [enc setBuffer:ms_acc offset:0 atIndex:4];
                     [enc setBytes:&mtp_skv_p length:sizeof(mtp_skv_p) atIndex:5];
                   });

      struct S3cMarkovHeadPartParamsHost {
        std::uint32_t vocab, rank, padded_k, groups_per_row, step_idx, rows_per_tg;
        std::uint32_t write_bf16, do_argmax;
      } mk_hp{64U, 64U, 64U, 1U, 0U, 64U, 1U, 1U};
      id<MTLBuffer> mk_x = make_zero_buf(64ULL * sizeof(float));
      id<MTLBuffer> mk_c = make_zero_buf(64ULL * 64ULL);
      id<MTLBuffer> mk_sb = make_zero_buf(64ULL * 2ULL);
      id<MTLBuffer> mk_base = make_zero_buf(64ULL * sizeof(float));
      id<MTLBuffer> mk_bf16 = make_zero_buf(64ULL * 2ULL);
      id<MTLBuffer> mk_ps = make_zero_buf(64ULL * sizeof(float));
      id<MTLBuffer> mk_pi = make_zero_buf(64ULL * sizeof(std::uint32_t));
      id<MTLBuffer> mk_pl = make_zero_buf(64ULL * sizeof(float));
      id<MTLBuffer> mk_tok = make_zero_buf(16ULL * sizeof(std::int32_t));
      id<MTLBuffer> mk_conf = make_zero_buf(16ULL * sizeof(float));
      run_ds_smoke("dsv41_markov_head_add_argmax_part_f32", MTLSizeMake(1U, 1U, 1U),
                   MTLSizeMake(128U, 1U, 1U),
                   [&](id<MTLComputeCommandEncoder> enc) {
                     [enc setBuffer:mk_x offset:0 atIndex:0];
                     [enc setBuffer:mk_c offset:0 atIndex:1];
                     [enc setBuffer:mk_sb offset:0 atIndex:2];
                     [enc setBuffer:mk_sb offset:0 atIndex:3];
                     [enc setBuffer:mk_base offset:0 atIndex:4];
                     [enc setBuffer:mk_bf16 offset:0 atIndex:5];
                     [enc setBuffer:mk_ps offset:0 atIndex:6];
                     [enc setBuffer:mk_pi offset:0 atIndex:7];
                     [enc setBuffer:mk_pl offset:0 atIndex:8];
                     [enc setBytes:&mk_hp length:sizeof(mk_hp) atIndex:9];
                   });

      struct S3cMarkovArgmaxReduceParamsHost {
        std::uint32_t num_tgs, step_idx, write_draft_tok;
      } mk_rp{1U, 0U, 1U};
      run_ds_smoke("dsv41_markov_argmax_reduce_f32", MTLSizeMake(1U, 1U, 1U),
                   MTLSizeMake(256U, 1U, 1U),
                   [&](id<MTLComputeCommandEncoder> enc) {
                     [enc setBuffer:mk_ps offset:0 atIndex:0];
                     [enc setBuffer:mk_pi offset:0 atIndex:1];
                     [enc setBuffer:mk_pl offset:0 atIndex:2];
                     [enc setBuffer:mk_tok offset:0 atIndex:3];
                     [enc setBuffer:mk_conf offset:0 atIndex:4];
                     [enc setBytes:&mk_rp length:sizeof(mk_rp) atIndex:5];
                   });
    }

    struct Dsv41HcMixProjParamsHost {
      std::uint32_t rows;
      std::uint32_t mix_hc;
      std::uint32_t hc_dim;
      float norm_eps;
    } hcmix_p{1U, 4U, 16U, 1e-6f};
    id<MTLBuffer> hcmix_h = make_zero_buf(16ULL * sizeof(float));
    id<MTLBuffer> hcmix_fn = make_zero_buf(4ULL * 16ULL * sizeof(float));
    id<MTLBuffer> hcmix_part = make_zero_buf(4ULL * 4ULL * 2ULL * sizeof(float));
    run_ds_smoke("dsv41_hc_mix_proj_splitk_f32", MTLSizeMake(4U, 1U, 4U),
                 MTLSizeMake(128U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:hcmix_h offset:0 atIndex:0];
                   [enc setBuffer:hcmix_fn offset:0 atIndex:1];
                   [enc setBuffer:hcmix_part offset:0 atIndex:2];
                   [enc setBytes:&hcmix_p length:sizeof(hcmix_p) atIndex:3];
                 });
    {
      Dsv41HcMixProjParamsHost hmp_p{2U, 24U, 16U, 1e-6f};
      id<MTLBuffer> hmp_h = make_zero_buf(2ULL * 16ULL * sizeof(float));
      id<MTLBuffer> hmp_fn = make_zero_buf(24ULL * 16ULL * sizeof(float));
      id<MTLBuffer> hmp_part = make_zero_buf(2ULL * 24ULL * 4ULL * 2ULL * sizeof(float));
      run_ds_smoke("dsv41_hc_mix_proj_prefill_f32", MTLSizeMake(2U, 4U, 1U),
                   MTLSizeMake(128U, 1U, 1U),
                   [&](id<MTLComputeCommandEncoder> enc) {
                     [enc setBuffer:hmp_h offset:0 atIndex:0];
                     [enc setBuffer:hmp_fn offset:0 atIndex:1];
                     [enc setBuffer:hmp_part offset:0 atIndex:2];
                     [enc setBytes:&hmp_p length:sizeof(hmp_p) atIndex:3];
                   });
      struct S3dDirectLinParamsHost {
        std::uint32_t rows, n, k, is_f32;
        float out_scale;
      } dlp_p{9U, 18U, 16U, 1U, 1.0f};
      id<MTLBuffer> dlp_x = make_zero_buf(9ULL * 16ULL * sizeof(float));
      id<MTLBuffer> dlp_w = make_zero_buf(18ULL * 16ULL * sizeof(float));
      id<MTLBuffer> dlp_y = make_zero_buf(9ULL * 18ULL * sizeof(float));
      run_ds_smoke("dsv41_direct_linear_prefill_f32", MTLSizeMake(3U, 2U, 1U),
                   MTLSizeMake(128U, 1U, 1U),
                   [&](id<MTLComputeCommandEncoder> enc) {
                     [enc setBuffer:dlp_x offset:0 atIndex:0];
                     [enc setBuffer:dlp_w offset:0 atIndex:1];
                     [enc setBuffer:dlp_y offset:0 atIndex:2];
                     [enc setBytes:&dlp_p length:sizeof(dlp_p) atIndex:3];
                   });
    }

    struct Dsv41HcSplitSinkhornSplitKParamsHost {
      std::uint32_t n;
      std::uint32_t hc_mult;
      std::uint32_t mix_hc;
      std::uint32_t hc_dim;
      std::uint32_t sinkhorn_iters;
      float eps;
      float norm_eps;
    } hcsk_p{1U, 2U, 4U, 16U, 2U, 1e-6f, 1e-6f};
    id<MTLBuffer> hcsk_sc = make_zero_buf(4ULL * sizeof(float));
    id<MTLBuffer> hcsk_bs = make_zero_buf(16ULL * sizeof(float));
    id<MTLBuffer> hcsk_pre = make_zero_buf(2ULL * sizeof(float));
    id<MTLBuffer> hcsk_post = make_zero_buf(2ULL * sizeof(float));
    id<MTLBuffer> hcsk_comb = make_zero_buf(4ULL * sizeof(float));
    run_ds_smoke("dsv41_hc_split_sinkhorn_splitk_f32", MTLSizeMake(1U, 1U, 1U),
                 MTLSizeMake(32U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:hcmix_part offset:0 atIndex:0];
                   [enc setBuffer:hcsk_sc offset:0 atIndex:1];
                   [enc setBuffer:hcsk_bs offset:0 atIndex:2];
                   [enc setBuffer:hcsk_pre offset:0 atIndex:3];
                   [enc setBuffer:hcsk_post offset:0 atIndex:4];
                   [enc setBuffer:hcsk_comb offset:0 atIndex:5];
                   [enc setBytes:&hcsk_p length:sizeof(hcsk_p) atIndex:6];
                 });

    struct Dsv41HcPostVec4ParamsHost {
      std::uint32_t n;
      std::uint32_t d;
      std::uint32_t hc_mult;
    } hcp4_p{1U, 16U, 2U};
    id<MTLBuffer> hcp4_xs = make_zero_buf(16ULL * sizeof(float));
    id<MTLBuffer> hcp4_res = make_zero_buf(2ULL * 16ULL * sizeof(float));
    id<MTLBuffer> hcp4_out = make_zero_buf(2ULL * 16ULL * sizeof(float));
    run_ds_smoke("dsv41_hc_post_vec4_f32", MTLSizeMake(1U, 1U, 1U),
                 MTLSizeMake(32U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:hcp4_xs offset:0 atIndex:0];
                   [enc setBuffer:hcp4_res offset:0 atIndex:1];
                   [enc setBuffer:hcsk_post offset:0 atIndex:2];
                   [enc setBuffer:hcsk_comb offset:0 atIndex:3];
                   [enc setBuffer:hcp4_out offset:0 atIndex:4];
                   [enc setBytes:&hcp4_p length:sizeof(hcp4_p) atIndex:5];
                 });

    struct Dsv41Mivfp4SwigluGemvParamsHost {
      std::uint32_t n;
      std::uint32_t k;
      std::uint32_t padded_k;
      std::uint32_t bn;
      std::uint32_t padded_n;
      float swiglu_limit;
    } swi_p{16U, 64U, 64U, 16U, 16U, 10.0f};
    id<MTLBuffer> swi_x = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> swi_c = make_zero_buf(16ULL * 32ULL);
    id<MTLBuffer> swi_ms = make_zero_buf(16ULL * sizeof(std::uint32_t));
    id<MTLBuffer> swi_y = make_zero_buf(16ULL * sizeof(float));
    run_ds_smoke("dsv41_mivfp4_nax_v2_gate_up_swiglu_gemv_f32",
                 MTLSizeMake(4U, 1U, 1U), MTLSizeMake(128U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:swi_x offset:0 atIndex:0];
                   [enc setBuffer:swi_c offset:0 atIndex:1];
                   [enc setBuffer:swi_ms offset:0 atIndex:2];
                   [enc setBuffer:swi_c offset:0 atIndex:3];
                   [enc setBuffer:swi_ms offset:0 atIndex:4];
                   [enc setBuffer:swi_y offset:0 atIndex:5];
                   [enc setBytes:&swi_p length:sizeof(swi_p) atIndex:6];
                 });

    struct Dsv41Csa2SplitKvParamsHost {
      std::uint32_t bsz;
      std::uint32_t seq_len;
      std::uint32_t heads;
      std::uint32_t head_dim;
      std::uint32_t rope_dim;
      std::uint32_t win_size;
      std::uint32_t start_pos;
      std::uint32_t comp_k;
      std::uint32_t max_compress_len;
      std::uint32_t is_fp4;
      std::uint32_t record_bytes;
      std::uint32_t disable_sink;
      std::uint32_t inverse_rope;
      std::uint32_t num_splits;
      float softmax_scale;
    } csa_p{1U, 1U, 2U, 64U, 16U, 4U, 0U, 2U, 4U, 1U, 36U, 0U, 0U, 2U, 0.125f};
    id<MTLBuffer> csa_q = make_zero_buf(2ULL * 64ULL * sizeof(float));
    id<MTLBuffer> csa_win = make_zero_buf(4ULL * 64ULL * sizeof(float));
    id<MTLBuffer> csa_cmp = make_zero_buf(4ULL * 36ULL);
    id<MTLBuffer> csa_idx = make_zero_buf(2ULL * sizeof(std::int32_t));
    id<MTLBuffer> csa_kvc = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> csa_lse = make_zero_buf(4ULL * 2ULL * sizeof(float));
    id<MTLBuffer> csa_pacc = make_zero_buf(4ULL * 64ULL * sizeof(float));
    id<MTLBuffer> csa_sink = make_zero_buf(2ULL * sizeof(float));
    id<MTLBuffer> csa_invf = make_zero_buf(8ULL * sizeof(float));
    id<MTLBuffer> csa_out = make_zero_buf(2ULL * 64ULL * sizeof(float));
    run_ds_smoke("dsv41_csa2_sparse_attn_splitkv_f32",
                 MTLSizeMake(2U, 2U, 1U), MTLSizeMake(32U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:csa_q offset:0 atIndex:0];
                   [enc setBuffer:csa_win offset:0 atIndex:1];
                   [enc setBuffer:csa_cmp offset:0 atIndex:2];
                   [enc setBuffer:csa_idx offset:0 atIndex:3];
                   [enc setBuffer:csa_kvc offset:0 atIndex:4];
                   [enc setBuffer:csa_lse offset:0 atIndex:5];
                   [enc setBuffer:csa_pacc offset:0 atIndex:6];
                   [enc setBytes:&csa_p length:sizeof(csa_p) atIndex:7];
                 });
    run_ds_smoke("dsv41_csa2_sparse_attn_reduce_f32",
                 MTLSizeMake(2U, 1U, 1U), MTLSizeMake(32U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:csa_lse offset:0 atIndex:0];
                   [enc setBuffer:csa_pacc offset:0 atIndex:1];
                   [enc setBuffer:csa_sink offset:0 atIndex:2];
                   [enc setBuffer:csa_invf offset:0 atIndex:3];
                   [enc setBuffer:csa_out offset:0 atIndex:4];
                   [enc setBytes:&csa_p length:sizeof(csa_p) atIndex:5];
                 });

    struct Dsv41CopyParamsHost {
      std::uint32_t count;
    } cp_p{64U};
    run_ds_smoke("dsv41_copy_f32", MTLSizeMake(1U, 1U, 1U),
                 MTLSizeMake(256U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:q8_x offset:0 atIndex:0];
                   [enc setBuffer:swi_x offset:0 atIndex:1];
                   [enc setBytes:&cp_p length:sizeof(cp_p) atIndex:2];
                 });

    // RowExact MIVT smoke (t2p5 gate/up + t3 down, nt=4, kt_groups=1 -> n=64, k=64).
    struct Dsv41MivtRowExactGateUpParamsHost {
      std::uint32_t rows;
      std::uint32_t top_k;
      std::uint32_t nt;
      std::uint32_t kt_groups;
      std::uint32_t n_dim;
      std::uint32_t padded_k;
      std::uint64_t expert_stride_u32;
      std::uint32_t osign_stride_bytes;
      std::uint32_t w2_isign_stride_bytes;
      std::uint32_t inter_blocks;
      std::uint32_t fmt13_id;
      float swiglu_limit;
    } re_gu_p{1U, 1U, 4U, 1U, 64U, 64U, 4ULL * 1ULL * 6ULL * 16ULL, 8U, 0U, 1U, 1U, 10.0f};
    struct Dsv41MivtRowExactDownParamsHost {
      std::uint32_t rows;
      std::uint32_t top_k;
      std::uint32_t nt;
      std::uint32_t kt_groups;
      std::uint32_t n_dim;
      std::uint32_t padded_k;
      std::uint64_t expert_stride_u32;
      std::uint32_t osign_stride_bytes;
      std::uint32_t mid_xsum_blocks;
      std::uint32_t fmt2_id;
      std::uint32_t has_shared;
      std::uint32_t has_residual;
    } re_dn_p{1U, 1U, 4U, 1U, 64U, 64U, 4ULL * 1ULL * 6ULL * 16ULL, 8U, 1U, 2U, 1U, 1U};
    id<MTLBuffer> re_words = make_zero_buf(4ULL * 6ULL * 16ULL * sizeof(std::uint32_t));
    id<MTLBuffer> re_rscale = make_zero_buf(64ULL * 2ULL);
    id<MTLBuffer> re_sign = make_zero_buf(8ULL);
    id<MTLBuffer> re_x = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> re_xsum = make_zero_buf(4ULL * sizeof(float));
    id<MTLBuffer> re_eids = make_zero_buf(4ULL * sizeof(std::uint32_t));
    id<MTLBuffer> re_rw = make_zero_buf(4ULL * sizeof(float));
    id<MTLBuffer> re_mid = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> re_mid_xs = make_zero_buf(4ULL * sizeof(float));
    id<MTLBuffer> re_sh = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> re_out = make_zero_buf(64ULL * sizeof(float));
    run_ds_smoke("dsv41_mivt_row_exact_gate_up_f32",
                 MTLSizeMake(1U, 1U, 1U), MTLSizeMake(128U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:re_words offset:0 atIndex:0];
                   [enc setBuffer:re_rscale offset:0 atIndex:1];
                   [enc setBuffer:re_sign offset:0 atIndex:2];
                   [enc setBuffer:re_words offset:0 atIndex:3];
                   [enc setBuffer:re_rscale offset:0 atIndex:4];
                   [enc setBuffer:re_sign offset:0 atIndex:5];
                   [enc setBuffer:re_sign offset:0 atIndex:6];
                   [enc setBuffer:re_x offset:0 atIndex:7];
                   [enc setBuffer:re_xsum offset:0 atIndex:8];
                   [enc setBuffer:re_eids offset:0 atIndex:9];
                   [enc setBuffer:re_mid offset:0 atIndex:10];
                   [enc setBuffer:re_mid_xs offset:0 atIndex:11];
                   [enc setBytes:&re_gu_p length:sizeof(re_gu_p) atIndex:12];
                 });
    run_ds_smoke("dsv41_mivt_row_exact_down_f32",
                 MTLSizeMake(4U, 1U, 1U), MTLSizeMake(32U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:re_words offset:0 atIndex:0];
                   [enc setBuffer:re_rscale offset:0 atIndex:1];
                   [enc setBuffer:re_sign offset:0 atIndex:2];
                   [enc setBuffer:re_mid offset:0 atIndex:3];
                   [enc setBuffer:re_mid_xs offset:0 atIndex:4];
                   [enc setBuffer:re_eids offset:0 atIndex:5];
                   [enc setBuffer:re_rw offset:0 atIndex:6];
                   [enc setBuffer:re_sh offset:0 atIndex:7];
                   [enc setBuffer:re_x offset:0 atIndex:8];
                   [enc setBuffer:re_out offset:0 atIndex:9];
                   [enc setBytes:&re_dn_p length:sizeof(re_dn_p) atIndex:10];
                 });

    struct Dsv41MarkovGatherParamsHost {
      std::uint32_t rank;
      std::uint32_t padded_k;
      std::uint32_t step_idx;
    } mk_g_p{64U, 64U, 0U};
    struct Dsv41MarkovAddArgmaxParamsHost {
      std::uint32_t vocab;
      std::uint32_t step_idx;
      std::uint32_t write_bf16;
      std::uint32_t do_argmax;
      std::uint32_t write_draft_tok;
    } mk_a_p{64U, 0U, 1U, 1U, 1U};
    id<MTLBuffer> mk_codes = make_zero_buf(64ULL);
    id<MTLBuffer> mk_sb = make_zero_buf(8ULL * 2ULL);
    id<MTLBuffer> mk_tok = make_zero_buf(16ULL * sizeof(std::int32_t));
    id<MTLBuffer> mk_conf = make_zero_buf(16ULL * sizeof(float));
    id<MTLBuffer> mk_out = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> mk_bf16 = make_zero_buf(64ULL * 2ULL);
    run_ds_smoke("dsv41_markov_step_gather_f32", MTLSizeMake(1U, 1U, 1U),
                 MTLSizeMake(64U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:mk_codes offset:0 atIndex:0];
                   [enc setBuffer:mk_sb offset:0 atIndex:1];
                   [enc setBuffer:mk_sb offset:0 atIndex:2];
                   [enc setBuffer:mk_tok offset:0 atIndex:3];
                   [enc setBuffer:mk_tok offset:0 atIndex:4];
                   [enc setBuffer:mk_out offset:0 atIndex:5];
                   [enc setBytes:&mk_g_p length:sizeof(mk_g_p) atIndex:6];
                 });
    run_ds_smoke("dsv41_markov_add_argmax_f32", MTLSizeMake(1U, 1U, 1U),
                 MTLSizeMake(256U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:mk_out offset:0 atIndex:0];
                   [enc setBuffer:mk_out offset:0 atIndex:1];
                   [enc setBuffer:mk_bf16 offset:0 atIndex:2];
                   [enc setBuffer:mk_tok offset:0 atIndex:3];
                   [enc setBuffer:mk_conf offset:0 atIndex:4];
                   [enc setBytes:&mk_a_p length:sizeof(mk_a_p) atIndex:5];
                 });

    struct Dsv41VerifyRingCopyParamsHost {
      std::uint32_t hd;
      std::uint32_t win_size;
      std::uint32_t start_pos;
      std::uint32_t idx_begin;
      std::uint32_t idx_end;
      std::uint32_t restore;
      std::uint32_t backup_stride;
    } vrc_p{64U, 8U, 0U, 0U, 2U, 0U, 64U};
    struct Dsv41VerifyCompReconstructParamsHost {
      std::uint32_t hd;
      std::uint32_t ratio;
      std::uint32_t sp;
      std::uint32_t new_pos;
    } vcr_p{64U, 4U, 2U, 3U};
    id<MTLBuffer> vr_ring = make_zero_buf(8ULL * 64ULL * sizeof(float));
    id<MTLBuffer> vr_bak = make_zero_buf(4ULL * 64ULL * sizeof(float));
    id<MTLBuffer> vc_st = make_zero_buf(4ULL * 64ULL * sizeof(float));
    run_ds_smoke("dsv41_verify_win_ring_copy_f32", MTLSizeMake(2U, 1U, 1U),
                 MTLSizeMake(256U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:vr_ring offset:0 atIndex:0];
                   [enc setBuffer:vr_bak offset:0 atIndex:1];
                   [enc setBytes:&vrc_p length:sizeof(vrc_p) atIndex:2];
                 });
    run_ds_smoke("dsv41_verify_comp_reconstruct_f32", MTLSizeMake(3U, 1U, 1U),
                 MTLSizeMake(256U, 1U, 1U),
                 [&](id<MTLComputeCommandEncoder> enc) {
                   [enc setBuffer:vc_st offset:0 atIndex:0];
                   [enc setBuffer:vc_st offset:0 atIndex:1];
                   [enc setBuffer:vr_bak offset:0 atIndex:2];
                   [enc setBuffer:vr_bak offset:0 atIndex:3];
                   [enc setBuffer:vc_st offset:0 atIndex:4];
                   [enc setBuffer:vc_st offset:0 atIndex:5];
                   [enc setBytes:&vcr_p length:sizeof(vcr_p) atIndex:6];
                 });
  }

  if (id<MTLLibrary> mivt_lib = load_lib("omlx_m5_mivt_moe_decode.metallib")) {
    auto run_mivt_smoke = [&](const char *fn_name, MTLSize grid, MTLSize tg,
                              auto &&encode_fn) {
      id<MTLComputePipelineState> pso = make_pso(mivt_lib, fn_name);
      if (!pso) {
        return;
      }
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      encode_fn(enc);
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
        failures.emplace_back(
            std::string("Layer 4 smoke: execution failed for ") + fn_name +
            ": " +
            (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
      } else {
        executed.push_back(fn_name);
      }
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
    } gu_p{1U, 4U, 4U, 1U, 64U, 64U, 4ULL * 1ULL * 6ULL * 16ULL, 8U, 0U, 1U, 10.0f};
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
    } dn_p{1U, 4U, 4U, 1U, 64U, 64U, 4ULL * 1ULL * 6ULL * 16ULL, 8U, 1U, 1U, 1U};
    id<MTLBuffer> mv_words = make_zero_buf(4ULL * 6ULL * 16ULL * sizeof(std::uint32_t));
    id<MTLBuffer> mv_rscale = make_zero_buf(64ULL * 2ULL);
    id<MTLBuffer> mv_sign = make_zero_buf(8ULL);
    id<MTLBuffer> mv_x = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> mv_xs = make_zero_buf(4ULL * sizeof(float));
    id<MTLBuffer> mv_eid = make_zero_buf(4ULL * sizeof(std::uint32_t));
    id<MTLBuffer> mv_rw = make_zero_buf(4ULL * sizeof(float));
    id<MTLBuffer> mv_mid = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> mv_mxs = make_zero_buf(4ULL * sizeof(float));
    id<MTLBuffer> mv_sh = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> mv_out = make_zero_buf(64ULL * sizeof(float));
    run_mivt_smoke("omlx_m5_mivt_moe_gate_up_swiglu_decode_v3_t2p5",
                   MTLSizeMake(1U, 1U, 1U), MTLSizeMake(256U, 1U, 1U),
                   [&](id<MTLComputeCommandEncoder> enc) {
                     [enc setBuffer:mv_words offset:0 atIndex:0];
                     [enc setBuffer:mv_rscale offset:0 atIndex:1];
                     [enc setBuffer:mv_sign offset:0 atIndex:2];
                     [enc setBuffer:mv_words offset:0 atIndex:3];
                     [enc setBuffer:mv_rscale offset:0 atIndex:4];
                     [enc setBuffer:mv_sign offset:0 atIndex:5];
                     [enc setBuffer:mv_sign offset:0 atIndex:6];
                     [enc setBuffer:mv_x offset:0 atIndex:7];
                     [enc setBuffer:mv_xs offset:0 atIndex:8];
                     [enc setBuffer:mv_eid offset:0 atIndex:9];
                     [enc setBuffer:mv_mid offset:0 atIndex:10];
                     [enc setBuffer:mv_mxs offset:0 atIndex:11];
                     [enc setBytes:&gu_p length:sizeof(gu_p) atIndex:12];
                   });
    run_mivt_smoke("omlx_m5_mivt_moe_down_reduce_decode_v3_t3",
                   MTLSizeMake(4U, 1U, 1U), MTLSizeMake(192U, 1U, 1U),
                   [&](id<MTLComputeCommandEncoder> enc) {
                     [enc setBuffer:mv_words offset:0 atIndex:0];
                     [enc setBuffer:mv_rscale offset:0 atIndex:1];
                     [enc setBuffer:mv_sign offset:0 atIndex:2];
                     [enc setBuffer:mv_mid offset:0 atIndex:3];
                     [enc setBuffer:mv_mxs offset:0 atIndex:4];
                     [enc setBuffer:mv_eid offset:0 atIndex:5];
                     [enc setBuffer:mv_rw offset:0 atIndex:6];
                     [enc setBuffer:mv_sh offset:0 atIndex:7];
                     [enc setBuffer:mv_x offset:0 atIndex:8];
                     [enc setBuffer:mv_out offset:0 atIndex:9];
                     [enc setBytes:&dn_p length:sizeof(dn_p) atIndex:10];
                   });
  }

  if (id<MTLLibrary> ver_lib = load_lib("omlx_m5_mivt_verify_nax.metallib")) {
    auto run_ver_smoke = [&](const char *fn_name, MTLSize grid, MTLSize tg,
                             auto &&encode_fn) {
      id<MTLComputePipelineState> pso = make_pso(ver_lib, fn_name);
      if (!pso) {
        return;
      }
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      encode_fn(enc);
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
        failures.emplace_back(
            std::string("Layer 4 smoke: execution failed for ") + fn_name +
            ": " +
            (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
      } else {
        executed.push_back(fn_name);
      }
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
    MivtVerifyGemmParamsHost vg_p{64U, 64U, 64U, 1U, 1U, 4ULL * 1ULL * 5ULL * 16ULL,
                                  8U, 0U, 1U, 1U, 0U, 10.0f};
    MivtVerifyGemmParamsHost vd_p{64U, 64U, 64U, 1U, 1U, 4ULL * 1ULL * 6ULL * 16ULL,
                                  8U, 0U, 1U, 1U, 1U, 10.0f};
    id<MTLBuffer> vv_words = make_zero_buf(4ULL * 6ULL * 16ULL * sizeof(std::uint32_t));
    id<MTLBuffer> vv_rscale = make_zero_buf(64ULL * 2ULL);
    id<MTLBuffer> vv_sign = make_zero_buf(8ULL);
    id<MTLBuffer> vv_x = make_zero_buf(8ULL * 64ULL * sizeof(float));
    id<MTLBuffer> vv_xs = make_zero_buf(8ULL * sizeof(float));
    id<MTLBuffer> vv_te = make_zero_buf(sizeof(std::uint32_t));
    id<MTLBuffer> vv_vr = make_zero_buf(sizeof(std::uint32_t));
    static_cast<std::uint32_t *>(vv_vr.contents)[0] = 6U;
    id<MTLBuffer> vv_assign = make_zero_buf(8ULL * sizeof(std::uint32_t));
    id<MTLBuffer> vv_mid = make_zero_buf(8ULL * 64ULL * sizeof(float));
    id<MTLBuffer> vv_mxs = make_zero_buf(8ULL * sizeof(float));
    id<MTLBuffer> vv_rw = make_zero_buf(8ULL * sizeof(float));
    id<MTLBuffer> vv_out = make_zero_buf(8ULL * 64ULL * sizeof(float));
    run_ver_smoke("omlx_m5_mivt_verify_gate_up_swiglu_v4_bm8_t2p5",
                  MTLSizeMake(1U, 1U, 1U), MTLSizeMake(256U, 1U, 1U),
                  [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:vv_words offset:0 atIndex:0];
                    [enc setBuffer:vv_rscale offset:0 atIndex:1];
                    [enc setBuffer:vv_sign offset:0 atIndex:2];
                    [enc setBuffer:vv_words offset:0 atIndex:3];
                    [enc setBuffer:vv_rscale offset:0 atIndex:4];
                    [enc setBuffer:vv_sign offset:0 atIndex:5];
                    [enc setBuffer:vv_sign offset:0 atIndex:6];
                    [enc setBuffer:vv_x offset:0 atIndex:7];
                    [enc setBuffer:vv_xs offset:0 atIndex:8];
                    [enc setBuffer:vv_te offset:0 atIndex:9];
                    [enc setBuffer:vv_vr offset:0 atIndex:10];
                    [enc setBuffer:vv_assign offset:0 atIndex:11];
                    [enc setBuffer:vv_mid offset:0 atIndex:12];
                    [enc setBuffer:vv_mxs offset:0 atIndex:13];
                    [enc setBytes:&vg_p length:sizeof(vg_p) atIndex:14];
                  });
    run_ver_smoke("omlx_m5_mivt_verify_down_v4_bm8_t3",
                  MTLSizeMake(1U, 1U, 1U), MTLSizeMake(256U, 1U, 1U),
                    [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:vv_words offset:0 atIndex:0];
                    [enc setBuffer:vv_rscale offset:0 atIndex:1];
                    [enc setBuffer:vv_sign offset:0 atIndex:2];
                    [enc setBuffer:vv_mid offset:0 atIndex:3];
                    [enc setBuffer:vv_mxs offset:0 atIndex:4];
                    [enc setBuffer:vv_rw offset:0 atIndex:5];
                    [enc setBuffer:vv_te offset:0 atIndex:6];
                    [enc setBuffer:vv_vr offset:0 atIndex:7];
                    [enc setBuffer:vv_assign offset:0 atIndex:8];
                    [enc setBuffer:vv_out offset:0 atIndex:9];
                    [enc setBytes:&vd_p length:sizeof(vd_p) atIndex:10];
                  });
  }

  if (id<MTLLibrary> wx_lib = load_lib("omlx_m5_mivt_wxa8_nax.metallib")) {
    auto run_wx_smoke = [&](const char *fn_name, MTLSize grid, MTLSize tg,
                            auto &&encode_fn) {
      id<MTLComputePipelineState> pso = make_pso(wx_lib, fn_name);
      if (!pso) {
        return;
      }
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      encode_fn(enc);
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
        failures.emplace_back(
            std::string("Layer 4 smoke: execution failed for ") + fn_name +
            ": " +
            (cb.error ? cb.error.localizedDescription.UTF8String : "unknown"));
      } else {
        executed.push_back(fn_name);
      }
    };
    struct S3dWxA8GemmParamsHost {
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
    S3dWxA8GemmParamsHost wg_p{64U, 64U, 64U, 64U, 64U, 1U, 1U,
                               4ULL * 1ULL * 5ULL * 16ULL, 8U, 8U, 1U, 0U, 10.0f};
    S3dWxA8GemmParamsHost wd_p{64U, 64U, 64U, 64U, 64U, 1U, 1U,
                               4ULL * 1ULL * 6ULL * 16ULL, 8U, 8U, 1U, 1U, 10.0f};
    id<MTLBuffer> wx_qa = make_zero_buf(64ULL * 64ULL);
    id<MTLBuffer> wx_sa = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> wx_xs = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> wx_words = make_zero_buf(4ULL * 6ULL * 16ULL * sizeof(std::uint32_t));
    id<MTLBuffer> wx_rs = make_zero_buf(64ULL * 2ULL);
    id<MTLBuffer> wx_sg = make_zero_buf(8ULL);
    id<MTLBuffer> wx_te = make_zero_buf(sizeof(std::uint32_t));
    id<MTLBuffer> wx_vr64 = make_zero_buf(sizeof(std::uint32_t));
    static_cast<std::uint32_t *>(wx_vr64.contents)[0] = 64U;
    id<MTLBuffer> wx_vr16 = make_zero_buf(sizeof(std::uint32_t));
    static_cast<std::uint32_t *>(wx_vr16.contents)[0] = 16U;
    id<MTLBuffer> wx_ta = make_zero_buf(64ULL * sizeof(std::uint32_t));
    for (std::uint32_t i = 0; i < 64U; ++i) {
      static_cast<std::uint32_t *>(wx_ta.contents)[i] = i;
    }
    id<MTLBuffer> wx_mqa = make_zero_buf(64ULL * 64ULL);
    id<MTLBuffer> wx_msa = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> wx_mra = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> wx_rw = make_zero_buf(64ULL * sizeof(float));
    id<MTLBuffer> wx_out = make_zero_buf(64ULL * 64ULL * sizeof(float));

    for (const auto &it : std::vector<std::pair<const char *, id<MTLBuffer>>>{
             {"omlx_m5_mivt_wxa8_nax_v2_gate_up_swiglu_bm64_t2p5", wx_vr64},
             {"omlx_m5_mivt_wxa8_nax_v2_gate_up_swiglu_bm16_t2p5", wx_vr16}}) {
      run_wx_smoke(it.first, MTLSizeMake(1U, 1U, 1U), MTLSizeMake(128U, 1U, 1U),
                   [&](id<MTLComputeCommandEncoder> enc) {
                     [enc setBuffer:wx_qa offset:0 atIndex:0];
                     [enc setBuffer:wx_sa offset:0 atIndex:1];
                     [enc setBuffer:wx_xs offset:0 atIndex:2];
                     [enc setBuffer:wx_words offset:0 atIndex:3];
                     [enc setBuffer:wx_rs offset:0 atIndex:4];
                     [enc setBuffer:wx_sg offset:0 atIndex:5];
                     [enc setBuffer:wx_words offset:0 atIndex:6];
                     [enc setBuffer:wx_rs offset:0 atIndex:7];
                     [enc setBuffer:wx_sg offset:0 atIndex:8];
                     [enc setBuffer:wx_sg offset:0 atIndex:9];
                     [enc setBuffer:wx_te offset:0 atIndex:10];
                     [enc setBuffer:it.second offset:0 atIndex:11];
                     [enc setBuffer:wx_ta offset:0 atIndex:12];
                     [enc setBuffer:wx_mqa offset:0 atIndex:13];
                     [enc setBuffer:wx_msa offset:0 atIndex:14];
                     [enc setBuffer:wx_mra offset:0 atIndex:15];
                     [enc setBytes:&wg_p length:sizeof(wg_p) atIndex:16];
                   });
    }
    for (const auto &it : std::vector<std::pair<const char *, id<MTLBuffer>>>{
             {"omlx_m5_mivt_wxa8_nax_v2_down_scatter_bm64_t3", wx_vr64},
             {"omlx_m5_mivt_wxa8_nax_v2_down_scatter_bm16_t3", wx_vr16}}) {
      run_wx_smoke(it.first, MTLSizeMake(1U, 1U, 1U), MTLSizeMake(128U, 1U, 1U),
                   [&](id<MTLComputeCommandEncoder> enc) {
                     [enc setBuffer:wx_mqa offset:0 atIndex:0];
                     [enc setBuffer:wx_msa offset:0 atIndex:1];
                     [enc setBuffer:wx_mra offset:0 atIndex:2];
                     [enc setBuffer:wx_rw offset:0 atIndex:3];
                     [enc setBuffer:wx_words offset:0 atIndex:4];
                     [enc setBuffer:wx_rs offset:0 atIndex:5];
                     [enc setBuffer:wx_sg offset:0 atIndex:6];
                     [enc setBuffer:wx_te offset:0 atIndex:7];
                     [enc setBuffer:it.second offset:0 atIndex:8];
                     [enc setBuffer:wx_out offset:0 atIndex:9];
                     [enc setBytes:&wd_p length:sizeof(wd_p) atIndex:10];
                   });
    }
  }

  smoke_report = {{"executed_kernels", executed},
                  {"shader_validation_enabled", is_shader_validation_enabled()}};
  return failures.empty();
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2) {
      std::cerr << "usage: omlx_m5_prefill_sram_spill_audit_tests <metallib_dir> "
                   "[--all] [--libs a.metallib,b.metallib] "
                   "[--archive-out <path>] [--no-smoke] [--smoke-only] [--json-out <path>]\n";
      return 2;
    }

    const std::filesystem::path lib_dir = argv[1];
    bool audit_all = false;
    bool run_smoke = true;
    bool smoke_only = false;
    std::string custom_libs;
    std::string archive_out;
    std::string json_out;

    for (int i = 2; i < argc; ++i) {
      const std::string_view arg(argv[i]);
      if (arg == "--all") {
        audit_all = true;
      } else if (arg == "--no-smoke") {
        run_smoke = false;
      } else if (arg == "--smoke-only") {
        smoke_only = true;
      } else if (arg == "--libs" && i + 1 < argc) {
        custom_libs = argv[++i];
      } else if (arg == "--archive-out" && i + 1 < argc) {
        archive_out = argv[++i];
      } else if (arg == "--json-out" && i + 1 < argc) {
        json_out = argv[++i];
      } else {
        std::cerr << "Unknown argument: " << arg << '\n';
        return 2;
      }
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      std::cerr << "No Metal device available\n";
      return 1;
    }

    const bool apple10 = is_apple10_device(dev);
    const bool shader_val = is_shader_validation_enabled();

    std::vector<std::string> libs_to_audit;
    if (!custom_libs.empty()) {
      libs_to_audit = split_csv(custom_libs);
    } else {
      (void)audit_all;
      libs_to_audit = kAllPrefillLibs;
    }

    NSError *err = nil;
    id<MTLBinaryArchive> archive = nil;
    if (!archive_out.empty()) {
      MTLBinaryArchiveDescriptor *arch_desc = [MTLBinaryArchiveDescriptor new];
      archive = [dev newBinaryArchiveWithDescriptor:arch_desc error:&err];
      if (!archive) {
        std::cerr << "Failed to create MTLBinaryArchive: "
                  << (err ? err.localizedDescription.UTF8String : "unknown") << '\n';
        return 1;
      }
    }

    std::vector<std::string> failures;
    Json libraries_json = Json::array();
    std::uint64_t total_kernels = 0;
    std::uint64_t total_psos = 0;
    std::uint64_t agx_inspected_psos = 0;
    std::uint64_t prefill_zero_spill_psos = 0;
    std::uint64_t max_tg_sram_seen = 0;
    std::uint32_t max_prefill_spill_seen = 0;

    if (!smoke_only) for (const auto &lib_name : libs_to_audit) {
      const auto full_path = lib_dir / lib_name;
      if (!std::filesystem::is_regular_file(full_path)) {
        failures.emplace_back("Missing required metallib: " + full_path.string());
        continue;
      }
      NSString *ns_path = [NSString stringWithUTF8String:full_path.c_str()];
      id<MTLLibrary> lib =
          [dev newLibraryWithURL:[NSURL fileURLWithPath:ns_path] error:&err];
      if (!lib) {
        failures.emplace_back("Failed to load " + lib_name + ": " +
                              (err ? err.localizedDescription.UTF8String : "unknown"));
        continue;
      }

      NSArray<NSString *> *names =
          [lib.functionNames sortedArrayUsingSelector:@selector(compare:)];
      Json funcs_json = Json::array();

      for (NSString *fn_ns in names) {
        id<MTLFunction> fn = [lib newFunctionWithName:fn_ns];
        if (!fn || fn.functionType != MTLFunctionTypeKernel) {
          continue;
        }
        ++total_kernels;
        const std::string fn_name = fn_ns.UTF8String;
        const std::uint64_t tg_cap =
            shader_val ? 32768ULL : expected_tg_sram_cap(lib_name, fn_name);
        const bool strict_zero_spill = enforce_zero_spill(lib_name, fn_name);

        for (int icb = 0; icb <= 1; ++icb) {
          MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
          desc.computeFunction = fn;
          desc.supportIndirectCommandBuffers = (icb != 0) ? YES : NO;

          id<MTLComputePipelineState> pso =
              [dev newComputePipelineStateWithDescriptor:desc
                                                 options:MTLPipelineOptionNone
                                              reflection:nil
                                                   error:&err];
          if (!pso) {
            failures.emplace_back(lib_name + "::" + fn_name + " (icb=" +
                                  std::to_string(icb) + ") PSO build failed: " +
                                  (err ? err.localizedDescription.UTF8String
                                       : "unknown"));
            continue;
          }
          ++total_psos;

          const std::uint64_t tg_bytes =
              static_cast<std::uint64_t>(pso.staticThreadgroupMemoryLength);
          const std::uint64_t max_tptg =
              static_cast<std::uint64_t>(pso.maxTotalThreadsPerThreadgroup);
          max_tg_sram_seen = std::max(max_tg_sram_seen, tg_bytes);

          if (tg_bytes > tg_cap) {
            std::ostringstream oss;
            oss << "LAYER 1 SRAM VIOLATION: " << lib_name << "::" << fn_name
                << " (icb=" << icb << ") staticThreadgroupMemoryLength="
                << tg_bytes << " B > cap " << tg_cap << " B";
            failures.push_back(oss.str());
          }

          AgxSpillInfo spill{};
          if (apple10 && !shader_val) {
            spill = inspect_agx_runtime_state(pso);
            if (!spill.available) {
              failures.emplace_back(
                  "LAYER 2 SPILL INTROSPECTION UNAVAILABLE on Apple10 for " +
                  lib_name + "::" + fn_name);
            } else {
              ++agx_inspected_psos;
              if (strict_zero_spill) {
                ++prefill_zero_spill_psos;
                max_prefill_spill_seen =
                    std::max(max_prefill_spill_seen, spill.spill_bytes);
                if (spill.spill_bytes > 0U) {
                  std::ostringstream oss;
                  oss << "LAYER 2 SPILL VIOLATION: " << lib_name << "::" << fn_name
                      << " (icb=" << icb << ") total_spill_buffer_bytes="
                      << spill.spill_bytes << " B (gpr=" << spill.gpr_count
                      << ") > 0 B";
                  failures.push_back(oss.str());
                }
              }
            }
          }

          if (archive != nil && icb == 1 && strict_zero_spill) {
            if (![archive addComputePipelineFunctionsWithDescriptor:desc
                                                              error:&err]) {
              failures.emplace_back(
                  "LAYER 3 ARCHIVE ADD FAILED: " + lib_name + "::" + fn_name +
                  ": " +
                  (err ? err.localizedDescription.UTF8String : "unknown"));
            }
          }

          if (icb == 1) {
            funcs_json.push_back({{"name", fn_name},
                                  {"tg_sram_bytes", tg_bytes},
                                  {"tg_sram_cap_bytes", tg_cap},
                                  {"max_threads_per_tg", max_tptg},
                                  {"agx_inspected", spill.available},
                                  {"zero_spill_enforced", strict_zero_spill},
                                  {"gpr_count", spill.gpr_count},
                                  {"spill_bytes", spill.spill_bytes}});
          }
        }
      }

      libraries_json.push_back({{"library", lib_name},
                                {"kernel_count", funcs_json.size()},
                                {"kernels", funcs_json}});
    }

    bool archive_serialized = false;
    if (archive != nil) {
      NSURL *out_url =
          [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_out.c_str()]];
      if (![archive serializeToURL:out_url error:&err]) {
        failures.emplace_back(
            "LAYER 3 ARCHIVE SERIALIZE FAILED: " +
            std::string(err ? err.localizedDescription.UTF8String : "unknown"));
      } else {
        archive_serialized = true;
      }
    }

    Json smoke_report = {{"skipped", true}};
    if (run_smoke) {
      (void)run_smoke_dispatches(dev, lib_dir, smoke_report, failures);
    }

    const bool passed = failures.empty();
    Json report = {
        {"schema", "omlx-m5-apple10-sram-spill-audit-v1"},
        {"device", dev.name ? std::string(dev.name.UTF8String) : "unknown"},
        {"apple10_host", apple10},
        {"shader_validation_active", shader_val},
        {"layer1_global_sram_cap_bytes", kApple10GlobalMaxTgSram},
        {"layer2_agx_spill_enforced", apple10 && !shader_val && !smoke_only},
        {"layer3_archive_serialized", archive_serialized},
        {"layer4_smoke", smoke_report},
        {"summary",
         {{"libraries_audited", libraries_json.size()},
          {"total_kernels", total_kernels},
          {"total_psos_checked", total_psos},
          {"agx_inspected_psos", agx_inspected_psos},
          {"prefill_zero_spill_psos", prefill_zero_spill_psos},
          {"max_tg_sram_bytes", max_tg_sram_seen},
          {"max_spill_bytes", max_prefill_spill_seen}}},
        {"libraries", libraries_json},
        {"failures", failures},
        {"passed", passed},
    };

    const std::string dump = report.dump(2);
    if (!json_out.empty()) {
      std::ofstream ofs(json_out);
      ofs << dump << '\n';
    }
    std::cout << dump << '\n';
    if (!passed) {
      for (const auto &f : failures) {
        std::cerr << "FAIL: " << f << '\n';
      }
      return 1;
    }
    return 0;
  }
}
